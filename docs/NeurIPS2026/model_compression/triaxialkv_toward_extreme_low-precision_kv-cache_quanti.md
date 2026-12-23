---
title: >-
  [Paper Note] TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for Agentic Inference Tasks
description: >-
  [NeurIPS 2026][model_compression][KV Cache Quantization] Addressing the degradation of sensitive tokens caused by single-axis quantization in agentic long contexts, TriAxialKV proposes a triaxial mixed-precision quantization framework spanning temporal recency, modality, and semantic role, achieving a 4.5x KV cache footprint reduction and up to 1.52x throughput speedup while matching BF16 accuracy.
tags:
  - NeurIPS 2026
  - model_compression
  - KV Cache Quantization
  - Agentic Inference
  - Mixed-Precision
  - Triton Kernel
date: 2026-10-30
content_hash: 260517170triaxkv
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/triaxialkv_toward_extreme_low-precision_kv-cache_quanti/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/triaxialkv_toward_extreme_low-precision_kv-cache_quanti/) for clean math rendering, diagrams, and cross-venue search.

# TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for Agentic Inference Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2605.17170](https://arxiv.org/abs/2605.17170)  
**Paper**: [arXiv 2605.17170](https://arxiv.org/abs/2605.17170)  
**Area**: Model Compression  
**Keywords**: KV Cache Quantization, Agentic Inference, Mixed-Precision Quantization, Semantic Sensitivity, Fused Decode Kernel  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/triaxialkv_toward_extreme_low-precision_kv-cache_quanti/](https://en.papernotes.org/NeurIPS2026/model_compression/triaxialkv_toward_extreme_low-precision_kv-cache_quanti/)  

## TL;DR
Addressing the accuracy collapse of vulnerable tokens under single-axis compression in long-context agentic workloads, TriAxialKV introduces a joint temporal-modal-semantic mixed-precision quantization scheme, expanding KV cache capacity by 4.5x and boosting end-to-end throughput by up to 1.52x on Qwen3-VL without compromising BF16 task accuracy.

## Background & Motivation
As large language models transition from single-turn conversational chatbots to autonomous agentic systems—such as computer-use agents, autonomous web navigators, and multi-turn code generation assistants—inference engines encounter an unprecedented context explosion. In complex interactive loops, agents must plan, invoke tools, ingest diverse environment feedback (such as high-resolution screenshots and execution logs), and produce extended chain-of-thought traces over dozens of turns. When evaluating models like LLaMA-3-70B or Qwen3-VL-32B on benchmarks such as OSWorld, context windows regularly exceed 100K tokens. At standard FP16 precision, the key-value (KV) cache alone requires more than 30 GB of GPU high-bandwidth memory (HBM) for a single sequence, quickly exhausting GPU memory capacity and strictly bounding concurrent batch size and service throughput.

Existing KV-cache compression techniques predominantly rely on uniform low-bit quantization (such as KIVI and FP4), attention eviction heuristics, or mixed-precision policies operating along an isolated dimension (such as PM-KVQ along temporal decay or VL-Cache across visual versus textual modalities). However, these approaches treat agentic contexts as homogeneous token streams, ignoring the sharp structural heterogeneity inherent in agent traces: system prompts and tool schemas, historical interaction rounds, image tokens, internal reasoning spans, and external environment observations exhibit quantization error sensitivities that diverge by more than an order of magnitude. Applying a uniform low-bit width (such as 2-bit across all tokens) destroys fragile structural metadata like function signatures, triggering argument hallucinations and task failure. Meanwhile, single-axis methods cannot differentiate tokens with disparate semantic roles within the same turn or modality.

This paper tackles this gap by breaking away from single-axis compression assumptions and jointly modeling the structural properties of each token. The authors demonstrate through systematic profiling that the variance in per-token quantization sensitivity is almost completely captured by three orthogonal axes: temporal recency, modality, and semantic role. **Core idea: By leveraging zero-inference chat-template parsing to map agent prefill tokens onto an orthogonal "temporal x modal x semantic" tag space, TriAxialKV allocates INT2 and INT4 bitwidths according to offline-calibrated marginal attention distortion gains, supported by a unified virtual address memory pool and fused flash-decoding Triton kernels to deliver hardware-efficient, extreme low-bit KV-cache compression without accuracy degradation.**

## Method

### Overall Architecture
TriAxialKV delivers an end-to-end mixed-precision serving framework consisting of an offline sensitivity calibration phase and an online serving system. During offline calibration, the framework profiles KV traces from a small calibration subset, hooks attention inputs across representative layers, and records the attention output mean-squared error (MSE) induced when quantizing each triaxial tag to 2-bit or 4-bit against the full-precision reference, generating a compact distortion lookup table. At inference time, incoming requests are parsed by a lightweight chat-template preprocessor on the CPU to assign per-token tags and corresponding INT2/INT4 bitwidths without model evaluation. Tokens are routed into a paged mixed-precision memory pool, and during autoregressive decoding, custom fused Triton flash-decoding kernels perform fast on-the-fly dequantization and attention computation over bitwidth-homogeneous splits.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Request Preprocessing<br/>Single-Pass Chat-Template Tagging"] --> B["Triaxial Tagging & Bit Allocation<br/>Joint Temporal × Modal × Semantic Space"]
    B --> C["Mixed-Precision Memory Pool<br/>Unified Virtual Address Space (INT2 / INT4)"]
    C --> D["Groupwise Asymmetric Storage<br/>Per-Channel Key / Per-Token Value & Residual Fallback"]
    D --> E["Page Table Partitioning & Fused Decoding<br/>Homogeneous Flash-Decoding Splits & Online Dequant"]
    E --> F["High-Throughput Low-Memory Serving<br/>Full BF16 Accuracy / 4.5× KV Capacity"]
```

### Key Designs

**1. Triaxial Orthogonal Tagging Taxonomy: Deconstructing Context Across Time, Modality, and Semantic Role**

To represent the structural heterogeneity of agentic prefills, TriAxialKV constructs an orthogonal Cartesian tag space $\mathcal{S} = \mathcal{A}_{\mathrm{temporal}} \times \mathcal{A}_{\mathrm{modal}} \times \mathcal{A}_{\mathrm{semantic}}$. The temporal axis $\mathcal{A}_{\mathrm{temporal}} = \{\mathtt{older}, \mathtt{turn\_m2}, \mathtt{turn\_m1}, \mathtt{current}\}$ captures recency dynamics and the natural attention decay across conversation rounds. The modal axis $\mathcal{A}_{\mathrm{modal}} = \{\mathtt{text}, \mathtt{image}\}$ separates tokens generated by vision encoders from token embeddings, which exhibit distinct variance and outlier statistics. The semantic role axis $\mathcal{A}_{\mathrm{semantic}} = \{\mathtt{inst}, \mathtt{user}, \mathtt{assistant}, \mathtt{reasoning}, \mathtt{tool\_call}, \mathtt{obs}, \mathtt{delim}\}$ isolates specific functional roles in the agent loop. Critically, these tags are parsed via tokenizer special tokens (such as role boundaries, `<think>`, and `<tool_call>` brackets) in a single CPU pass, requiring zero neural network inference overhead.

**2. Attention-Output Distortion Calibration and Greedy Bit Allocation: Protecting Sensitive Metadata under Fixed Budgets**

Because raw KV quantization error and final attention output perturbation are not monotonically aligned, TriAxialKV formulates bit allocation by expanding attention output error to first-order quantization noise, transforming the objective into minimizing cumulative attention MSE under a global budget:
$$
\min_{\mathbf{b}\in\{2,4\}^{|\mathcal{S}|}}\;\;\sum_{k\in\mathcal{S}}D_{k}(b_{k})\qquad\text{s.t.}\qquad\sum_{k\in\mathcal{S}}N_{k}\,b_{k}\;\leq\;B\sum_{k\in\mathcal{S}}N_{k}
$$
where $D_k(b_k)$ represents the attention MSE when only tokens tagged with $k$ are quantized to $b_k \in \{2, 4\}$ bits. Calibration aggregates errors by taking the maximum across attention heads (preventing weakest-subspace bottlenecks) and summing across layers. The allocator initializes all tags to 2-bit, computes the marginal error reduction per additional bit:
$$
\rho_{k}\;\triangleq\;\frac{D_{k}(2)-D_{k}(4)}{2\,N_{k}}
$$
and greedily upgrades tags in descending order of $\rho_k$ (prioritizing vulnerable segments like $\mathtt{inst}$) until the average target bitwidth $B$ is satisfied.

**3. Tailored Quantization Layout and INT4 Residual Policy: Balancing Channel Variance and Memory Footprint**

The framework applies asymmetric groupwise quantization with group size $G=32$. For INT4, both keys and values are quantized per-token across channel groups. For INT2, because extreme low-bit keys suffer severe distortion from channel-specific outliers, keys are quantized per-channel across groups of $G$ tokens, while INT2 values remain per-token. Crucially, tokens that cannot form a complete group of $G=32$ (residual tokens) are routed directly to the INT4 per-token path. This eliminates the need for KIVI's bulky full-precision residual buffers (which store 128 FP16 tokens per layer and degrade memory savings on short requests), keeping buffer logic lightweight and uniform.

**4. Unified Address Space Dual-Pool Management and Flash-Decoding Kernel Fusion: Eliminating SIMT Control Divergence**

To eliminate memory fragmentation and dynamic branching in the GPU runtime, INT2 and INT4 paged pools reside within a single continuous virtual address space split by an offset. In Phase 1 of request decoding, the per-request page table partitions physical pointers so that all INT2 entries precede INT4 entries. In Phase 2, a custom Triton flash-decoding kernel processes contiguous token splits in parallel: leading splits execute pure INT2 bit-shift unpacking and dequantization, while trailing splits execute pure INT4 routines. Both streams merge their partial attention results via online Log-Sum-Exp reduction without internal SIMT thread divergence, while newly decoded autoregressive tokens are directly appended to the INT4 pool.

## Key Experimental Results

### Main Results
TriAxialKV was evaluated on two challenging agentic benchmarks: **BFCL Memory** (complex function-calling and tool use) and **OSWorld** (multimodal computer-use trajectories across OS, Office, and Daily apps). Baselines include lossless SGLang BF16, uniform low-bit SGLang FP4, and asymmetric 2-bit KIVI.

| Task / Evaluated Model | Metric (Task Success Rate) | SGLang BF16 (Reference) | SGLang FP4 | KIVI (2-bit) | TriAxialKV Mixed (Ours) |
|---|---|---|---|---|---|
| **BFCL Memory** (Falcon3-10B-Instruct) | Accuracy (%) | 24.00 | 28.22 | 22.89 | **24.00** ($\pm 0.00$) |
| **BFCL Memory** (Qwen3-14B) | Accuracy (%) | 25.11 | 18.00 | 20.67 | **24.22** ($-0.89$) |
| **BFCL Memory** (Qwen3-32B) | Accuracy (%) | 25.78 | 20.22 | 21.56 | **25.11** ($-0.67$) |
| **BFCL Memory** (Qwen3-235B-A22B) | Accuracy (%) | 23.78 | 23.56 | 23.33 | **22.67** ($-1.11$) |
| **OSWorld** (Qwen3-VL-8B-Thinking) | Success Rate (%) | 34.02 | 29.52 | 34.61 | **35.78** ($+1.76$) |
| **OSWorld** (Qwen3-VL-32B-Thinking) | Success Rate (%) | 39.20 | 40.54 | 41.49 | **40.59** ($+1.39$) |
| **OSWorld** (InternVL3.5-38B) | Success Rate (%) | 12.22 | 12.13 | 12.26 | **12.77** ($+0.55$) |

Regarding serving system performance on real hardware, serving Qwen3-VL-32B on an NVIDIA H100 GPU (80GB HBM3) achieved **1.52x** end-to-end throughput over BF16. On an NVIDIA B200 GPU (180GB HBM3e), TriAxialKV achieved **1.26x** and **1.32x** speedups on Qwen3-VL-8B and 32B respectively, expanding concurrent in-flight requests on 32B from 29.79 to 118.82 (a ~4x increase in concurrency capacity).

### Ablation Study
The authors conducted an axis ablation on BFCL Memory across Qwen3-14B and Qwen3-32B, alongside a memory budget sweep:

| Configuration / Ablation | Qwen3-14B Accuracy (%) | Qwen3-32B Accuracy (%) | Description & Impact |
|---|---|---|---|
| **TriAxialKV Full (Full Model)** | **24.22** | **25.11** | Joint temporal, modal, and semantic allocation ($B \approx 2.7$ bits) |
| **w/o Temporal (No Temporal Axis)** | 22.00 | 24.00 | Treats all tokens in a single turn; accuracy drops by 1.11 - 2.22% |
| **w/o Semantic (No Semantic Axis)** | 18.00 | 20.89 | Collapses all roles; accuracy collapses severely by 4.22 - 6.22% |
| **Budget Sweep: $B = 2.7$ bits** | 24.22 | - | Calibrated stable operating point; closely matches BF16 |
| **Budget Sweep: $B = 2.6$ bits** | 19.56 | - | Steep degradation slope: losing ~5% accuracy per 0.1-bit reduction |
| **Budget Sweep: $B = 2.5$ bits** | 16.22 | - | Severe under-allocation starves critical prompt tokens |

### Key Findings
- **Semantic role dominates compression sensitivity**: Removing the semantic axis incurs a 6.22-point drop on Qwen3-14B, approximately triple the degradation from removing the temporal axis (2.22 points). Critical tool signatures and system schemas must be protected at 4-bit, which round-level temporal heuristics fail to isolate.
- **Unpredictability of uniform FP4**: SGLang FP4 suffers an erratic 7.11-point collapse on Qwen3-14B while scoring artificially high on Falcon3-10B, proving that uniform floating-point quantization interacts unpredictably with model weight/activation profiles. TriAxialKV consistently stays within 1.1% of BF16 across all tested architectures.
- **Greater throughput gains under memory bandwidth constraints**: Speedups are substantially higher on H100 (1.52x) than B200 (1.26-1.32x), because the lower HBM bandwidth of H100 makes KV-cache compression and arithmetic intensity enhancement especially impactful.

## Highlights & Insights
- **Agent Prompts as Heterogeneous Structured ASTs**: Instead of treating KV caches as flat sequential tensors, the authors recognize that agentic prompts possess rich structural hierarchies akin to compiler ASTs, making chat-template metadata parsing a zero-cost, high-leverage abstraction for systems optimization.
- **Pragmatic INT4 Residual Fallback**: Rejecting KIVI's 128-token full-precision residual buffers—which degrade memory efficiency on short prompts—TriAxialKV routes incomplete groups into INT4 per-token memory, preserving low memory footprints without kernel bloat.
- **Hardware-Conscious Page Table Partitioning**: Rearranging page table pointers in Phase 1 to group INT2 splits ahead of INT4 splits guarantees homogeneous parallel execution in Flash-Decoding, avoiding GPU warp divergence and non-coalesced memory transactions.

## Limitations & Future Work
- **Workload Calibration Overhead**: The per-tag sensitivity table requires a one-time forward pass over 5% of task calibration data, preventing immediate zero-shot deployment onto completely unseen agent environments.
- **Discrete Coarse-Grained Bitwidths**: Current bit choices are limited to INT2 and INT4. Supporting finer bitwidths (such as INT3 or FP3/FP2) could push Pareto efficiency further, though it would increase Triton kernel packing complexity.
- **Chat Template Standardization Dependency**: The single-pass tagging relies on standardized special delimiter tokens; non-standard or unstructured conversational prompts require manual regex adaptation.

## Related Work & Insights
- **vs KIVI (ICML 2024)**: KIVI pioneered asymmetric per-channel Key / per-token Value 2-bit quantization, but enforced uniform bitwidths across all tokens and required expensive FP16 residual buffers. TriAxialKV adaptively allocates bits across three axes and falls back to INT4 for residuals, safeguarding sensitive tool definitions.
- **vs PM-KVQ (ICLR 2026)**: PM-KVQ adjusts bitwidths solely along reasoning chain length. TriAxialKV shows that neglecting semantic roles causes catastrophic drops (triple the impact of the temporal axis), establishing multi-axial modeling as a prerequisite for sub-3-bit quantization.
- **vs VL-Cache / LOOK-M**: Prior multimodal compression schemes focus on binary text-versus-image splits. TriAxialKV embeds modality into an orthogonal product space with temporal recency and semantic roles, preventing degradation on long-horizon multimodal trajectories.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first triaxial structural quantization framework combining time, modality, and semantics for agentic KV caches.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across 7 model sizes (Qwen3, Falcon3, InternVL) on text-based tool execution and multimodal GUI interaction with real GPU throughput benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured with clear mathematical derivations and lucid hardware systems co-design explanations.
- Value: ⭐⭐⭐⭐⭐ Delivers an end-to-end open serving architecture directly addressing the primary memory bottleneck in real-world agent deployments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] KVmix: Gradient-Based Layer Importance-Aware Mixed-Precision Quantization for KV Cache](../../AAAI2026/model_compression/kvmix_gradient-based_layer_importance-aware_mixed-precision_.md)
- [\[NeurIPS 2026\] Training Transformers for KV Cache Compressibility](training_transformers_for_kv-cache_compressibility.md)
- [\[NeurIPS 2026\] MoBiQuant: Mixture-of-Bits Quantization for Token-Adaptive Any-Precision LLM Inference](https://en.papernotes.org/NeurIPS2026/model_compression/mobiquant_mixture_of_bits_quantization_for_token_adaptive_any_precision_llm/)
- [\[NeurIPS 2026\] Alignment Collapse Under KV Cache Quantization: Diagnosis and Mitigation](https://en.papernotes.org/NeurIPS2026/model_compression/alignment_collapse_under_kv_cache_quantization_diagnosis_and_mitigation/)
- [\[ICLR 2026\] PM-KVQ: Progressive Mixed-Precision KV Cache Quantization for Long-CoT LLMs](../../ICLR2026/model_compression/pm-kvq_progressive_mixed-precision_kv_cache_quantization_for_long-cot_llms.md)

</div>

<!-- RELATED:END -->
