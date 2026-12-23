---
title: >-
  [Paper Note] RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies
description: >-
  [ICLR 2027][LLM Efficiency][KV Cache Compression] RACE converts pretrained RoPE attention into a natively low-dimensional layer by selecting complete rotary pairs via joint Q/K activation energy and folding them into weights, cutting 256K-context FLOPs by 47.8% without runtime reconstruction or custom kernels.
tags:
  - ICLR 2027
  - LLM Efficiency
  - KV Cache Compression
  - RoPE
  - Head-Dimension Compression
date: 2026-12-19
content_hash: bd5ef20d743ecf1b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/race_rope-aligned_attention_compression_based_on_query-key_activation_energies/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/race_rope-aligned_attention_compression_based_on_query-key_activation_energies/) for clean math rendering, diagrams, and cross-venue search.

# RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies

**Conference**: ICLR 2027  
**arXiv**: [2610.28385](https://arxiv.org/abs/2610.28385)  
**OpenReview**: [https://openreview.net/forum?id=MLdEdeBNWU](https://openreview.net/forum?id=MLdEdeBNWU)  
**Area**: LLM Efficiency  
**Keywords**: KV Cache Compression, RoPE, Head-Dimension Compression, Approximate Matrix Multiplication, Long-Context Inference  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/race_rope-aligned_attention_compression_based_on_query-key_activation_energies/](https://en.papernotes.org/ICLR2027/llm_efficiency/race_rope-aligned_attention_compression_based_on_query-key_activation_energies/)  

## TL;DR
RACE is a post-training head-dimension compression method that proves coordinate selection commutes with pretrained RoPE if and only if complete rotary pairs are retained, ranks those pairs by joint Q/K activation energy, and folds the reduced Q/K and SVD-compressed V subspaces into the projection weights—cutting total inference FLOPs by 47.8% and boosting throughput by 1.79x at 50% KV-cache retention and 256K context without runtime reconstruction or custom kernels.

## Background & Motivation
Autoregressive LLM inference over long contexts is increasingly bottlenecked by KV-cache memory and bandwidth. Compressing keys and values along the head dimension (e.g., EigenAttention, PALU) promises to shrink both cache storage and attention computation, yet existing dense low-rank subspace methods hit a fundamental obstacle: their learned subspaces are not invariant under pretrained Rotary Positional Embeddings (RoPE). Consequently, they must decompress low-dimensional cached keys back to the full head dimension during inference before applying RoPE and computing attention. Even when PALU uses custom fused kernels to avoid materializing the full tensor, decoding arithmetic remains dominated by the dense reconstruction basis, inflating decoding attention FLOPs to 21.92x full attention at 50% cache retention (and 11.42x for EigenAttention).

This exposes a core tension: shrinking KV-cache storage does not automatically reduce inference compute. To unlock native reduced-dimensional attention—simultaneously reducing KV-cache footprint, FLOPs, and attention parameters while running on standard PyTorch or FlashAttention backends—the Q/K reduction must be realizable *before* RoPE so it can be folded directly into pretrained weights. Meanwhile, existing or concurrent reconstruction-free approaches either compress only keys while leaving values full-dimensional (Thin Keys, which limits savings and degrades accuracy severely) or rely on gradient-based, key-only empirical Fisher scores (RAP, which requires backpropagation and a task loss).

This paper approaches native attention compression from a constrained approximate matrix multiplication (AMM) perspective: because attention logits depend on the post-RoPE product $QK^\top$, queries and keys should share a single reduced subspace chosen jointly from both operands, while commuting with the pretrained RoPE operator. **Core idea: prove that a coordinate-selection map commutes with pretrained RoPE if and only if it retains complete 2D rotary pairs, select top pairs within this admissible family via forward-only joint Q/K activation energy, and fold both the Q/K selector and an SVD-compressed Value subspace directly into model weights for native low-dimensional execution.**

## Method

### Overall Architecture
RACE is a post-training compression pipeline that takes a pretrained LLM, a small unlabeled calibration set (32,768 FineWeb-Edu tokens by default), and target head dimensions $r_k, r_v$, and outputs a natively compressed checkpoint. In a single forward pass over the calibration data, RACE collects per-layer Q/K/V activations, selects complete RoPE pairs using joint Q/K activation energy under the RoPE-compatibility constraint, and computes a low-rank Value subspace via SVD. Both transformations are then folded statically into $W_Q, W_K, W_V, W_O$ alongside the corresponding subset of original RoPE frequencies, with an optional brief KL-distillation recovery step for aggressive (50%) compression.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained Model + Calibration Set<br/>Collect per-layer Q/K/V activations"] --> B["RoPE-Compatible Coordinate Selection<br/>Retain complete rotary pairs & frequencies"]
    B --> C["Joint Q/K Activation Energy Selection<br/>Select top rk/2 pairs by Em"]
    A --> D["Value Low-Rank Projection & Folding<br/>SVD on V for top rv singular vectors"]
    C --> D
    D --> E["Native Low-Dim Weights & Restricted RoPE<br/>Fold into WQ, WK, WV, WO"]
    E -->|Optional at 50% retention| F["Lightweight KL Recovery<br/>1M tokens on attention weights only"]
    E -->|Direct inference| G["Standard SDPA / FlashAttention<br/>No reconstruction or custom kernels"]
    F --> G
```

### Key Designs

**1. RoPE-Compatible Coordinate Selection: Moving reduction before RoPE without reconstruction**

To eliminate key decompression at runtime, the shared Q/K reduction matrix $P_{QK} \in \mathbb{R}^{d_k \times r_k}$ must commute with the pretrained RoPE operator $R_t$ at every position $t$: $R_t P_{QK} = P_{QK} R_t^{(\mathcal{S})}$, where $R_t^{(\mathcal{S})}$ is the original rotary operator restricted to the retained pair index set $\mathcal{S}$. Grounded in the constrained-AMM view, Theorem 1 proves that under the mild assumption that every rotary pair undergoes a nontrivial rotation at some position ($\sin \phi_{m,t} \neq 0$), a coordinate-selection matrix satisfies this commutation relation **if and only if it selects a union of complete 2D rotary pairs**. If only one coordinate of a pair were kept, the rotation would leak components into the discarded coordinate, violating subspace invariance.

In implementation, RACE operates on logical rotary pairs rather than assuming contiguous memory layout, seamlessly handling both split-half layouts $(m, m+M)$ (e.g., Llama, Qwen) and adjacent-pair layouts $(2m-1, 2m)$ (e.g., GPT-J). It also extends cleanly to partial-RoPE architectures (non-rotary coordinates can be selected individually) and Grouped-Query Attention (GQA), where statistics are pooled across a KV head and all its associated query heads so every query in the group shares the exact same pair set $\mathcal{S}_g$. Crucially, RACE copies the original rotary frequencies $\theta_m$ and scaling rules for retained pairs instead of re-initializing RoPE for dimension $r_k$, ensuring an exact algebraic restriction of the pretrained positional encoding.

**2. Joint Q/K Activation Energy Selection: Forward-only minimization of a post-RoPE product error bound**

Within the admissible family of complete rotary pairs, RACE must rank which $r_k/2$ pairs best preserve the post-RoPE interaction $\widetilde{Q}\widetilde{K}^\top$. Because selecting from Q or K alone can discard features critical to their joint inner product, RACE assigns each rotary pair $m$ a joint query-key activation energy:

$$
E_m = \|Q_m\|_F^2 + \|K_m\|_F^2
$$

where $Q_m, K_m$ denote the two calibration activation columns for pair $m$, and retains the top $r_k/2$ pairs to build the binary selector $P_{QK}$. Proposition 1 justifies this rule by decomposing the product block-wise and applying the triangle and AM-GM inequalities to obtain a separable calibration-dependent upper bound:

$$
\left\|\widetilde{Q}\widetilde{K}^{\top}-\sum_{m\in\mathcal{S}}\widetilde{Q}_{m}\widetilde{K}_{m}^{\top}\right\|_{F} \leq \sum_{m\notin\mathcal{S}}\|\widetilde{Q}_{m}\|_{F}\|\widetilde{K}_{m}\|_{F} \leq \frac{1}{2}\sum_{m\notin\mathcal{S}} E_{m}
$$

Because each 2x2 RoPE block is orthogonal and norm-preserving ($\|\widetilde{Q}_m\|_F = \|Q_m\|_F$ and $\|\widetilde{K}_m\|_F = \|K_m\|_F$), $E_m$ yields identical values whether computed pre-RoPE or post-RoPE. Compared to explicit $O(S^2)$ attention-product scoring or backpropagation-based gradient Fisher scoring (as in RAP), RACE is purely forward-only, task-loss-free, and substantially faster and lighter to calibrate (2.72s vs. 11.62s / 8.29s).

**3. Value Low-Rank Projection & Folding: Absorbing compression into a native architecture**

Since Value vectors are not rotated by RoPE, they are not restricted to coordinate selection. Following standard activation-subspace compression, RACE runs SVD on calibration Value activations and retains the top-$r_v$ right singular vectors as $P_V \in \mathbb{R}^{d_v \times r_v}$. Both $P_{QK}$ and $P_V$ are then statically folded into the pretrained projections: $W_Q^{\mathrm{fold}} = W_Q P_{QK}$, $W_K^{\mathrm{fold}} = W_K P_{QK}$, $W_V^{\mathrm{fold}} = W_V P_V$, and $W_O^{\mathrm{fold}} = P_V^\top W_O$.

The resulting checkpoint is a native attention layer with head dimensions $r_k$ and $r_v$ (preserving the original $1/\sqrt{d_k}$ logit scaling). During prefill and decoding, restricted RoPE, KV caching, dot-product attention, and output projection all execute directly in the reduced dimensions without materializing discarded coordinates or requiring custom CUDA/Triton kernels—running out of the box on PyTorch SDPA, Eager, or FlashAttention-3. At 50% retention, KV-cache memory, attention parameters, dominant prefill FLOPs, and dominant decode FLOPs all drop by half.

### Loss & Training
RACE produces a valid reconstruction-free compressed model immediately after weight folding. At 75% and 87.5% KV-cache retention, the directly folded checkpoint already stays close to its fine-tuned counterpart, whereas at 50% retention the discrete dimension drop noticeably increases perplexity. For aggressive compression, the authors apply an optional one-time recovery stage: keeping the original uncompressed model as a frozen teacher and freezing all non-attention layers, they optimize only the folded attention weights ($W_Q^{\mathrm{fold}}, W_K^{\mathrm{fold}}, W_V^{\mathrm{fold}}, W_O^{\mathrm{fold}}$) via KL distillation (temperature $T=2$) over ~1M FineWeb-Edu tokens (sequence length 512, micro-batch 2, 4-step gradient accumulation, 250 steps). Both RACE and the concurrent RAP baseline use this identical recovery setup in the main evaluations for fair comparison.

## Key Experimental Results

### Main Results
Evaluated across Qwen2.5-7B, Llama-3.2-3B-Instruct, and Granite-4.1-3B on WikiText perplexity (lower is better), mean accuracy across 15 zero-shot tasks, and mean score across 16 English LongBench tasks (higher is better). Representative balanced-dimension results at 75% and 50% KV-cache retention:

| Model / Retention | Metric | RACE (Ours) | RAP (No Reconst.) | PALU (Reconst.) | EigenAttention (Reconst.) | Base (100%) |
|---|---|---|---|---|---|---|
| Qwen2.5-7B (75%, 96/96) | WikiText PPL ↓ / 15-Task Avg ↑ | **10.968** / **0.660** | 12.023 / 0.628 | 12.290 / 0.650 | 11.043 / 0.647 | 10.976 / 0.671 |
| Qwen2.5-7B (50%, 64/64) | WikiText PPL ↓ / 15-Task Avg ↑ | **13.538** / 0.600 | 14.691 / 0.549 | 17.240 / **0.605** | 21.050 / 0.519 | 10.976 / 0.671 |
| Llama-3.2-3B (75%, 96/96) | WikiText PPL ↓ / 15-Task Avg ↑ | **14.520** / 0.584 | 15.226 / 0.548 | 14.719 / **0.585** | 16.347 / 0.576 | 13.397 / 0.599 |
| Llama-3.2-3B (50%, 64/64) | WikiText PPL ↓ / 15-Task Avg ↑ | **16.016** / **0.522** | 18.540 / 0.460 | 22.435 / **0.522** | 30.778 / 0.476 | 13.397 / 0.599 |
| Granite-4.1-3B (75%, 48/48) | WikiText PPL ↓ / 15-Task Avg ↑ | 13.148 / **0.607** | **12.795** / 0.577 | 13.615 / 0.601 | 13.481 / 0.601 | 11.578 / 0.629 |
| Granite-4.1-3B (50%, 32/32) | WikiText PPL ↓ / 15-Task Avg ↑ | **16.210** / 0.537 | 17.766 / 0.460 | 17.483 / **0.551** | 23.361 / 0.465 | 11.578 / 0.629 |
| Llama-3.2-3B LongBench (75% / 50%) | 16-Task Avg ↑ | **38.88** / 26.51 | 34.33 / 14.64 | 37.07 / **28.63** | - | 43.03 |
| Qwen2.5-7B LongBench (75% / 50%) | 16-Task Avg ↑ | **33.80** / **25.70** | 28.12 / 21.18 | 31.02 / 24.15 | - | 34.23 |

Measured end-to-end systems gains on a single NVIDIA H100 80GB (Llama-3.2-3B-Instruct, 256K prompt + 128 output tokens, 50% KV retention): **1.76x** prefill throughput, **1.90x** decode throughput, **1.79x** overall throughput, **43.22%** lower TTFT, **28.06%** lower allocated GPU memory, and **47.75%** fewer total inference FLOPs.

### Ablation Study
Comparison of RoPE-pair selection criteria at 50% KV-cache retention (all retaining complete rotary pairs), reporting WikiText perplexity, 9-task zero-shot average accuracy, and calibration cost:

| Config (Selection Criterion) | WikiText PPL ↓ | 9-Task Avg ↑ | Calib. Time (s) | Calib. Mem (GB) | Note |
|---|---|---|---|---|---|
| Joint QK Energy (RACE) | **16.02** | **0.54** | **2.717** | **6.142** | Full method; forward-only, task-loss-free, best overall |
| Energy K only | 20.32 | 0.52 | - | - | Key-only energy degrades PPL by +4.30 |
| Energy Q only | 21.01 | 0.52 | - | - | Query-only energy yields highest $QK^\top$ error (0.1159 vs. 0.1051) |
| Gradient Fisher | 17.80 | 0.48 | 8.290 | 9.218 | Requires backprop & task loss; trails RACE by 6 pts |
| Attention Score | 17.86 | 0.48 | 11.616 | 10.592 | Explicit $O(S^2)$ scoring; 4.3x slower with lower accuracy |
| Magnitude | 18.73 | 0.45 | 2.925 | 6.142 | Simple magnitude degrades heavily under aggressive compression |
| Random | 26.09 | 0.41 | - | - | Data-oblivious baseline collapses |

### Key Findings
- **Joint Q/K statistics are essential**: Joint selection yields the lowest normalized layer-wise $QK^\top$ approximation error (0.1051 vs. 0.1120 for K-only and 0.1159 for Q-only) and consistently outperforms single-sided selectors in perplexity and accuracy, with the gap widening at 50% retention.
- **Forward-only energy beats costlier gradient and attention-score selectors**: Without backpropagation or explicit $O(S^2)$ attention computation, $E_m$ achieves the fastest calibration, lowest peak memory, and best downstream quality, indicating that minimizing the RoPE-pair truncation upper bound is more robust than noisy Fisher estimates.
- **Complementary to token eviction and quantization**: Stacking 75% RACE onto 50%-cache H2O, SnapKV, and 4-bit KIVI on Qwen2.5-7B reduces total KV cache to 37.5% while cutting feature-dependent FLOPs by an extra 25%. RACE pairs particularly well with KIVI quantization (5-task avg accuracy shifts gently from 0.702 to 0.678, PPL from 15.70 to 16.58), whereas combining with token eviction causes slightly steeper degradation.
- **Architectural insight—fewer, wider heads compress better**: Across three matched ~245M GPT-NeoX models pretrained from scratch (wide $4\times 256$, standard $8\times 128$, narrow $16\times 64$) with similar uncompressed perplexity, wider heads retain perplexity markedly better under aggressive RACE compression because they expose more rotary pairs for structured selection.
- **Modest sensitivity to calibration data**: In-domain calibration improves over generic FineWeb-Edu by up to +5.4%, but differences stay under 6% on most tasks, making FineWeb-Edu a reliable default when target distributions are unknown.

## Highlights & Insights
- **Turning an engineering bottleneck into an exact algebraic characterization**: Prior head-dimension compression work treated RoPE incompatibility as an unavoidable reason to decompress keys at runtime or write custom kernels; Theorem 1 cleanly proves that retaining complete rotary pairs is both necessary and sufficient for RoPE-commuting coordinate selection, unlocking native low-dimensional attention on standard backends.
- **Pre-/post-RoPE invariance via orthogonal norm preservation**: Because 2D rotary blocks preserve Frobenius norm, the joint energy $E_m$ both minimizes a separable post-RoPE product error bound and evaluates identically before or after RoPE in a single lightweight forward pass.
- **Actionable guidance for pretraining compressible LLMs**: Showing that allocating attention capacity into fewer, wider heads improves post-training compressibility transfers directly to designing foundation models intended for elastic deployment across memory-constrained or ultra-long-context regimes.

## Limitations & Future Work
- **Aggressive compression still benefits from brief fine-tuning**: At 50% KV-cache retention, directly folded checkpoints without the 1M-token KL recovery stage suffer noticeable perplexity degradation, leaving purely zero-shot 2x+ compression an open challenge.
- **Uniform rank allocation across layers and heads**: RACE applies fixed target dimensions $r_k, r_v$ uniformly rather than allocating heterogeneous budgets based on each layer's or head's energy spectrum (as in MatryoshkaKV or STAR-KV).
- **Restricted to binary coordinate selection**: Enforcing exact commutation with standard RoPE restricts Q/K compression to coordinate selection rather than general low-rank projections; exploring block-diagonal orthogonal transforms or lightweight reparameterization within frequency groups could further close the expressivity gap.

## Related Work & Insights
- **vs PALU / EigenAttention**: Both compress KV caches via dense low-rank projections that do not commute with RoPE, forcing full-dimensional key reconstruction during decoding (11x–22x decode FLOPs and custom kernels in PALU). RACE achieves comparable zero-shot accuracy and better perplexity/LongBench scores while executing natively in reduced dimensions with standard attention kernels.
- **vs RAP (Xin et al., 2026)**: Concurrent work RAP arrives at a similar RoPE-aligned native architecture via structured parameter pruning using gradient-based empirical Fisher scores on $W_K$ alone. RACE derives its selector from constrained AMM using forward-only, task-loss-free joint Q/K activation energy, consistently outperforming RAP across all models and retention ratios with lower calibration cost.
- **vs Thin Keys (Yao et al., 2026)**: Thin Keys also avoids key reconstruction but leaves Values uncompressed and selects dimensions one-sidedly, capping cache savings at 75% and suffering severe accuracy collapse; RACE compresses both Q/K and V natively while preserving strong downstream quality.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly formulates native RoPE-compatible attention compression as constrained AMM with an exact necessary-and-sufficient characterization and separable error bound, though coordinate selection and Value SVD themselves are straightforward.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across three model families, 15 zero-shot and 16 LongBench tasks, 256K H100 systems benchmarks, composition with eviction/quantization, and from-scratch head-width pretraining.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, rigorous proofs, and transparent FLOP derivations and implementation details in the appendix.
- Value: ⭐⭐⭐⭐⭐ Simultaneously reduces KV-cache memory, attention parameters, and long-context FLOPs without custom kernels, offering high practical deployment value.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] KVpop - Key-Value Cache Compression with Predictive Online Pruning](kvpop_-_key-value_cache_compression_with_predictive_online_pruning.md)
- [\[ICLR 2027\] BasisKV: Value Latents for Communication and Key Routing](basiskv_value_latents_for_communication_and_key_routing.md)
- [\[ICLR 2027\] EchoPress: Query-Agnostic KV Cache Pruning via Virtual Context Reconstruction](echopress_query-agnostic_kv_cache_pruning_via_virtual_context_reconstruction.md)
- [\[ICLR 2027\] MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens](msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100.md)
- [\[ACL 2025\] Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](../../ACL2025/llm_efficiency/native_sparse_attention.md)

</div>

<!-- RELATED:END -->
