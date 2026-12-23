---
title: >-
  [Paper Note] BasisKV: Value Latents for Communication and Key Routing
description: >-
  [ICLR 2027][LLM Efficiency][KV Cache Compression] BasisKV jointly fits low-rank Value latents against the full tensor-parallel attention output to simultaneously compress Value caches, reduce AllGather communication, and drive sparse Key page routing with up to 1.42x 8-GPU TP speedup.
tags:
  - ICLR 2027
  - LLM Efficiency
  - KV Cache Compression
  - Tensor Parallelism
  - Sparse Attention
date: 2026-12-19
content_hash: def4012e3789e317
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/basiskv_value_latents_for_communication_and_key_routing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/basiskv_value_latents_for_communication_and_key_routing/) for clean math rendering, diagrams, and cross-venue search.

# BasisKV: Value Latents for Communication and Key Routing

**Conference**: ICLR 2027  
**arXiv**: [2611.02583](https://arxiv.org/abs/2611.02583)  
**OpenReview**: [https://openreview.net/forum?id=rkwjB4SHlt](https://openreview.net/forum?id=rkwjB4SHlt)  
**Code**: [https://github.com/alexz949/BasisKV](https://github.com/alexz949/BasisKV)  
**Area**: LLM Efficiency  
**Keywords**: KV cache compression, tensor-parallel communication, low-rank factorization, sparse attention, Key routing  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/basiskv_value_latents_for_communication_and_key_routing/](https://en.papernotes.org/ICLR2027/llm_efficiency/basiskv_value_latents_for_communication_and_key_routing/)  

## TL;DR
BasisKV introduces a communication-aware, post-training low-rank KV cache method that jointly fits source-preserving low-rank factors against the complete tensor-parallel attention output so the same compressed Value latent simultaneously reduces Value-cache width, cuts AllGather communication, and assists sparse Key page routing—achieving up to $1.42\times$ end-to-end speedup on 8-GPU L40S tensor-parallel inference and $1.63\times$ attention-block ($1.25\times$ full-model) decode speedup at 128K context.

## Background & Motivation
Long-context large language model (LLM) inference is increasingly bottlenecked by the memory capacity and bandwidth demands of an ever-growing KV cache. Recent low-rank KV cache approaches such as PaLU, Eigen Attention, MatryoshkaKV, and XKV factorize or transform Key and Value projection matrices so that inference directly produces and stores low-dimensional K/V representations with modest quality degradation. Yet prior work has optimized KV cache compression almost exclusively in isolation, overlooking distributed inference—particularly tensor parallelism (TP), where attention heads are sharded across GPUs. Under standard row-parallel execution of the output projection $W_O$, each GPU maps its local attention shard back to the full model width $d$ before invoking AllReduce. Consequently, even when $W_O$ is factorized offline, evaluating both factors locally leaves cross-GPU communication volume completely unchanged.

This exposes a core tension in distributed long-context serving: cache compression, tensor-parallel communication, and long-context sparse retrieval all traverse the same attention pathway, yet they have been treated as separate problems. Fitting low-rank projections independently per GPU or head group ignores cross-source error cancellation terms in the summed attention output, causing quality to degrade quickly under tighter budgets. Meanwhile, existing sparse attention and KV routing schemes (such as Loki, ShadowKV, and LRQK) maintain a dedicated low-dimensional Key metadata cache solely for routing, adding per-token storage and full-context scan traffic.

BasisKV approaches this bottleneck through the associativity of linear Value paths and output projections: the low-rank encoder placed before TP communication can be folded straight into the Value projection, and the resulting compressed Value latent already carries substantial predictive signal for pre-RoPE Keys. **Core idea: jointly optimize source-preserving low-rank AllGather factors against the complete tensor-parallel attention output so that a single compressed Value latent simultaneously reduces TP communication, shrinks persistent Value-cache width, and serves as the base signal for sparse Key page routing paired with a Page-Fisher low-rank Key residual and exact Key recomputation.**

## Method

### Overall Architecture
BasisKV consists of an offline post-training calibration stage and an online inference pipeline. During inference, hidden states pass through a Value projection with the folded low-rank encoder and routing-aligned orthogonal rotation to directly produce and cache compressed Value latents. In long-context decoding, the router scans only the first $r_b$ coordinates of each cached Value latent together with an $r_q$-dimensional Key residual code to score KV pages, retrieves exact post-RoPE Keys exclusively for the top-scoring pages to recompute exact QK scores, and weights the corresponding compressed Values. Under tensor parallelism, each GPU communicates its low-dimensional local attention output via a source-preserving AllGather and reconstructs the full-width output afterward using per-source decoders.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Hidden States X"] --> B["Folded Value Encoder &<br/>Routing-Aligned Basis Rotation"]
    B --> C["Compressed Value Cache<br/>First r_b Coords for Routing"]
    C --> D["Value-Assisted Key Prediction +<br/>Page-Fisher Residual Routing"]
    D -->|Top-K Pages Only| E["Exact Key QK Recomputation &<br/>Compressed Value Weighting"]
    E --> F["Source-Preserving Low-Rank<br/>AllGather Communication"]
    F --> G["Jointly Fitted Per-Source Decoders<br/>Full Output Reconstruction Y"]
```

### Key Designs

**1. Collective-Aware Joint Fitting and Source-Preserving AllGather: Moving TP communication into latent space while modeling cross-source error interactions**

In standard tensor parallelism, GPU $p$ computes a full-width local contribution $Z_p W_{O,p}$ before AllReduce, communicating width $d$ per token. Placing the collective between the two factors of $W_{O,p} \approx E_p D_p$ lets each GPU send only a low-rank latent $U_p = Z_p E_p \in \mathbb{R}^{T \times r}$. Comparing collective primitives at matched ideal ring traffic, low-rank AllReduce sums latents prior to reconstruction and forces a single shared decoder $D$, whereas a source-preserving AllGather keeps each TP shard's latent distinct after communication and pairs it with a source-specific decoder $D_p$, yielding consistently lower perplexity—especially at tight communication budgets.

Fitting each shard independently misses the cross-source inner-product terms $2\sum_{p<q}\langle \epsilon_p, \epsilon_q \rangle_F$ in the total output error. BasisKV therefore minimizes the complete attention-output reconstruction loss jointly across all sources:

$$\min_{\{E_p, D_p\}_{p=1}^P} \left\| Y - \sum_{p=1}^P Z_p E_p D_p \right\|_F^2$$

This objective is bilinear and becomes a convex linear least-squares problem when either factor family is fixed, solved via alternating least squares (ALS). With encoders $\{E_p\}$ fixed, calibration covariance statistics assemble a coupled block normal system that is solved jointly for all decoders $\{D_p\}$ via Cholesky factorization. With decoders fixed, each encoder $E_p$ is updated sequentially against the conditional residual using matrix-free conjugate gradient (CG) to avoid materializing the large Kronecker matrix, followed by thin QR orthonormalization that absorbs scaling into $D_p$ to prevent scale drift.

**2. Value Encoder Folding and KL-Sensitivity DP Rank Allocation: Unifying cache-width compression and communication compression**

For standard attention blocks with a linear Value path ($Z_h = S_h V_h$), the pre-communication encoder $E_h$ reassociates across the attention matrix without approximation: $S_h V_h E_h D_h = S_h (V_h E_h) D_h$. Folding $E_h$ offline into the Value projection ($\widehat{W}_{V,h} = W_{V,h} E_h$) allows the model to directly produce and cache compressed Value latents $\widehat{V}_h = V_h E_h$. Under GQA, all query heads sharing a physical KV head share one Value encoder $E_g$ while keeping head-specific decoders $D_h$, ensuring only one compressed Value latent is stored per physical KV head. When an elementwise output gate breaks linearity (such as Qwen3.5's gated attention), BasisKV fits a separate Value-side factorization before the gate and applies the standard collective-aware $W_O$ factorization after the gate; sequence blocks with linear output projections such as Gated DeltaNet or Mamba directly adopt the output-side factorization.

Because layers exhibit uneven compression sensitivity, BasisKV replaces uniform rank assignment with a forward-only global rank allocator. Around a reference rank $r_0$, it runs just two single-layer probes per layer (one lower rank, one higher rank) to measure one-sided sensitivities $s_\ell^{\pm}$, defined as the ratio of end-to-end output KL change to layer reconstruction-error change. Weighting each layer's reconstruction curve by $s_\ell^{\pm}$ yields per-layer KL cost estimates, and dynamic programming finds the minimum-cost discrete rank schedule under a fixed global rank budget $B$ with profiling cost linear in model depth.

**3. Value-Assisted Key Prediction and Routing-Aligned Value Basis: Reusing compressed Values to shrink routing scan traffic**

Empirical diagnostics show that local compressed Values retain substantial predictive energy for the corresponding pre-RoPE Keys. BasisKV fits a rank-$r_b$ reduced-rank regression matrix $M^\star$ between centered compressed Values $\widehat{V}_c$ and centered pre-RoPE Keys $K_c$ via truncated SVD of $G^{\dagger/2} H$, producing predicted Keys $\widehat{K} = \mu_K + \widehat{V}_c M^\star$ to which the model's native RoPE is subsequently applied.

Evaluating this predictor naively would still read all $r_V$ coordinates of every cached Value during full-context routing. Exploiting the low-rank form of $M^\star$, BasisKV applies thin QR to its left factor and completes it into an orthogonal matrix $Q = [Q_b \; Q_\perp]$, offline-rotating the Value latent as $\overline{V} = \widehat{V} Q$ and the decoder as $\overline{D} = Q^\top D$. Because $QQ^\top = I$, this basis change leaves Value reconstruction mathematically identical while concentrating all information needed for Key prediction into the first $r_b$ coordinates (16 by default), cutting context-wide Value read traffic from $r_V$ down to $r_b$.

**4. Page-Fisher Low-Rank Key Residual and Exact Selected-Page Key Retrieval: Optimizing residuals directly for page-level attention mass**

To capture Key information unrecoverable from Value, BasisKV defines the post-RoPE residual $e_t = k_t - \widehat{k}_t$ and factorizes its score contribution with query-side factor $U_h$ and residual-side factor $F_h$ of rank $r_q$ (16 by default), caching only the $r_q$-dimensional residual code $e_t F_h$ per token:

$$\widehat{s}_{ht} = \frac{1}{\sqrt{d_h}}\left[q_h \widehat{k}_t^\top + (q_h U_h)(e_t F_h)^\top\right]$$

Rather than minimizing raw Key MSE, the residual is fitted to preserve page-level routing probabilities measured by $D_{\mathrm{KL}}(\operatorname{softmax}(\ell)\,\|\,\operatorname{softmax}(\widehat{\ell}))$. A second-order expansion around the exact page logits yields the convex quadratic **Page-Fisher** objective:

$$\mathcal{L}_{\mathrm{PF}} = \frac{1}{2d_h}\sum_{a,h} q_{a,h}(U_h F_h^\top - I)\Gamma_{a,h}(U_h F_h^\top - I)^\top q_{a,h}^\top$$

where $\Gamma_{a,h}$ is the covariance of attention-weighted per-page mean residuals under the exact page attention distribution $\pi_p$. Alternating updates for $U_h$ and $F_h$ are solved via matrix-free preconditioned CG. To avoid redundant calibration over 128K-token windows, BasisKV whitens candidate query positions by each head's query second moment, forms a position Gram matrix, and selects 64 representative query positions across positional strata via diagonal-pivoted Cholesky. At decode time, each page (size 4 by default) is scored by $\log\sum_{t\in\mathcal{P}_j}\exp(\widehat{s}_{ht})$, and exact post-RoPE Keys are retrieved only for the top-scoring pages (plus 64 recent tokens) to recompute exact QK scores—leaving unselected Keys untouched and offloadable to slower memory tiers.

### Loss & Training
BasisKV is strictly post-training with no model fine-tuning. Value compression calibrates on 256 C4 sequences of 2,048 tokens in FP32 using activation-aware initialization, 6 ALS sweeps (12 on Qwen3.5-9B), 16 CG iterations per encoder update, covariance damping $10^{-7}$, and final BF16 factor export. Key routing calibrates on 32 128K-token windows (16 document-disjoint C4 concatenations and 16 benchmark-independent synthetic retrieval windows), running 40 block-coordinate sweeps with preconditioned CG (up to 100 iterations, relative damping $10^{-5}$) over the 64 selected query positions.

## Key Experimental Results

### Main Results
In cross-model Value compression (Table 1, 75% and 50% global Value-retention budgets), BasisKV delivers the highest 7-task general MCQ average among compressed methods across all three models while cutting $W_O$ tensor-parallel traffic to 25%–60% of dense (PaLU variants remain at 1.00):

| Model | Value Budget | Method | WikiText-2 PPL ↓ | C4 PPL ↓ | 7-Task MCQ Avg. ↑ | Relative $W_O$ Comm. ↓ |
|-------|--------------|--------|-----------------|----------|-------------------|------------------------|
| Qwen3-8B-Base | 100% | Dense | 7.00 | 9.17 | 0.704 | 1.000 |
| Qwen3-8B-Base | 75% | PaLU M-LRD | 8.66 | 10.75 | 0.674 | 1.000 |
| Qwen3-8B-Base | 75% | PaLU G-LRD | 8.24 | 10.40 | 0.690 | 1.000 |
| Qwen3-8B-Base | 75% | **BasisKV** | **7.28** | **9.34** | **0.696** | **0.375** |
| Qwen3-8B-Base | 50% | PaLU G-LRD | 10.65 | 12.87 | 0.651 | 1.000 |
| Qwen3-8B-Base | 50% | **BasisKV** | **8.26** | **10.06** | **0.676** | **0.250** |
| Llama-3.1-8B-Instruct | 100% | Dense | 7.22 | 9.77 | 0.709 | 1.000 |
| Llama-3.1-8B-Instruct | 75% | PaLU G-LRD | **7.98** | **10.66** | 0.698 | 1.000 |
| Llama-3.1-8B-Instruct | 75% | **BasisKV** | 8.61 | **10.66** | **0.704** | **0.375** |
| Llama-3.1-8B-Instruct | 50% | PaLU G-LRD | **10.61** | 12.90 | 0.656 | 1.000 |
| Llama-3.1-8B-Instruct | 50% | **BasisKV** | 11.50 | **12.45** | **0.673** | **0.250** |
| Qwen3-32B | 100% | Dense | 7.61 | 10.81 | 0.735 | 1.000 |
| Qwen3-32B | 75% | PaLU G-LRD | 8.24 | 11.27 | 0.729 | 1.000 |
| Qwen3-32B | 75% | **BasisKV** | **7.76** | **10.92** | **0.735** | **0.600** |
| Qwen3-32B | 50% | PaLU G-LRD | 9.16 | 12.07 | 0.708 | 1.000 |
| Qwen3-32B | 50% | **BasisKV** | **8.62** | **11.62** | **0.717** | **0.400** |

For long-context sparse routing (Table 2; RULER-128K 10 tasks with 2,048 routed + 64 recent tokens; LongBench 9 tasks >4K tokens with 256 routed + 64 recent tokens), BasisKV (B16R16, Page4) stays close to Full-K and ranks among the strongest sparse baselines:

| Model | Method | RULER-128K Avg. ↑ | LongBench Avg. ↑ |
|-------|--------|-------------------|------------------|
| Llama-3.1-8B-Instruct | Full-K | 82.75 | 47.02 |
| Llama-3.1-8B-Instruct | Loki | 55.21 | 46.54 |
| Llama-3.1-8B-Instruct | ShadowKV | 75.41 | 46.72 |
| Llama-3.1-8B-Instruct | LRQK | 79.15 | 46.62 |
| Llama-3.1-8B-Instruct | **BasisKV** | **80.32** | **46.91** |
| Qwen3-8B | Full-K | 80.84 | 46.20 |
| Qwen3-8B | ShadowKV | 74.52 | 44.49 |
| Qwen3-8B | LRQK | **79.08** | **45.79** |
| Qwen3-8B | BasisKV | 78.63 | 45.27 |
| Qwen3.5-9B | Full-K | 94.20 | 41.30 |
| Qwen3.5-9B | ShadowKV | 92.85 | **41.83** |
| Qwen3.5-9B | LRQK | **93.70** | 41.08 |
| Qwen3.5-9B | **BasisKV** | **93.70** | 41.32 |

On system performance, 8×L40S TP8 serving (PCIe 4.0×16 without NVLink; 4K prompts, 128 output tokens) achieves $1.42\times$ end-to-end speedup on Llama-3.1-8B-Instruct and $1.31\times$ on Qwen3-32B with V64 at batch size 256; at 64K/128K TP8 decode, throughput reaches $2.06\times$ (Llama-3.1-8B-Instruct) and $1.99\times$ (Qwen3-8B) at comparable peak GPU memory. On a single L40S (TP1/B1), 128K sparse decoding accelerates the attention block by $1.63\times$ (23.85 ms → 14.67 ms) and full-model decoding by $1.25\times$ (47.31 ms → 37.87 ms).

### Ablation Study
The table below summarizes joint fitting vs. per-group Group-SVD (Qwen3-8B-Base, Table 7) and Base/Residual routing contributions (Llama-3.1-8B-Instruct, V96, 11-task RULER-128K with 30 shared prompts/task, Table 9):

| Dimension | Config | Key Metric | Note |
|-----------|--------|------------|------|
| Joint vs. Independent Fit (R64) | Group-SVD | Rel. MSE 0.16806 / PPL 9.25 / MCQ 0.655 | Per-KV-group activation-aware SVD |
| Joint vs. Independent Fit (R64) | **BasisKV S6** | **Rel. MSE 0.13681 / PPL 8.67 / MCQ 0.667** | Joint fit markedly cuts error and PPL |
| Joint vs. Independent Fit (R96) | Group-SVD | Rel. MSE 0.06932 / PPL 7.38 / MCQ 0.690 | Misses cross-source error cancellation |
| Joint vs. Independent Fit (R96) | **BasisKV S6** | **Rel. MSE 0.05523 / PPL 7.27 / MCQ 0.696** | 6 ALS sweeps outperform Group-SVD |
| Routing Components (RULER-128K) | Full-K | 82.57 | Dense-Key upper bound |
| Routing Components (RULER-128K) | B16 (Value Base only) | 46.78 | Value prediction alone is insufficient |
| Routing Components (RULER-128K) | R16 (16-dim residual only) | 76.48 | Residual recovers most routing accuracy |
| Routing Components (RULER-128K) | R32 (32-dim residual only) | 79.52 | Reference with 2x dedicated Key residual |
| Routing Components (RULER-128K) | **B16R16 (Base + residual)** | **79.48** | +3.00 over R16, matching R32 at half residual width |

### Key Findings
- **Source-preserving AllGather clearly beats low-rank AllReduce**: At matched ideal ring traffic (TP4 on Qwen3-8B-Base), retaining per-source latents and decoders produces substantially lower WikiText-2 perplexity, especially in the low-traffic regime.
- **Joint optimization and Value reuse both deliver measurable gains**: Joint ALS fitting reduces relative MSE and perplexity over Group-SVD at both R64 and R96. For routing, B16 alone scores 46.78, but combining it with R16 reaches 79.48—essentially matching R32 (79.52) with a paired 95% bootstrap gain of $[0.80, 5.17]$ points over R16 while halving dedicated Key-residual dimensions.
- **Balanced page granularity and strong quantization compatibility**: Page4 provides the best balance across tasks (Page1 helps MK2, whereas Page32 helps FWE at the expense of LongBench). BasisKV composes cleanly with FP8 and 4-bit KVQuant: adding 4-bit KVQuant increases WikiText-2 PPL by only +0.019 to +0.055 and shifts LongBench average modestly from 46.91 to 46.50.
- **Calibration domain matters for structured reasoning**: Pure C4 calibration degrades math and code generation (GSM8K/MATH500/MBPP+), whereas Mixed/Reasoning calibration with self-generated math/code responses restores Qwen3-32B MATH500 from 58.00% to 83.00%.

## Highlights & Insights
- **Unified three-way Value latent reuse**: Serving Value-cache compression, TP communication compression, and sparse Key routing with a single low-rank Value representation eliminates redundant projections and state across previously siloed inference boundaries.
- **Zero-loss routing-aligned orthogonal basis**: Rotating the Value latent and decoder offline with an orthogonal matrix built from thin QR concentrates all Key-prediction signal into the first $r_b$ coordinates, cutting full-context Value scan width from $r_V$ to $r_b$ without altering attention reconstruction.
- **Page-Fisher second-order KL objective**: Expanding page-softmax KL divergence to second order produces a tractable convex quadratic objective solved by alternating matrix-free CG, directly aligning low-rank residual fitting with page selection rather than uniform per-token MSE.
- **Transferable technique**: Offline orthogonal basis alignment is broadly applicable whenever a primary cached representation must also feed an auxiliary router, gate, or predictor with minimal read bandwidth.

## Limitations & Future Work
- **Dependence on linear Value paths and communication-bound interconnects**: Output-gated attention (e.g., Qwen3.5) breaks encoder folding into $W_V$ and requires separate Value-side and $W_O$-side factorizations; additionally, TP8 speedups are measured on PCIe 4.0×16 without NVLink, so end-to-end gains may narrow on high-bandwidth NVLink fabrics.
- **Exact Keys remain required on selected pages without measured CPU offload**: Although unselected Key pages are never touched during decode and could reside in slower memory tiers, all exact Keys remain on GPU in the reported benchmarks, leaving PCIe CPU-offload latency unmeasured.
- **Calibration-domain sensitivity**: Table 6 shows that C4-only calibration underperforms on math and code generation compared to domain-mixed calibration, motivating lightweight domain-adaptive calibration that avoids generating long target-model responses.

## Related Work & Insights
- **vs PaLU**: PaLU also compresses KV caches via low-rank decomposition and absorbs Value reconstruction into $W_O$, but fits heads/groups independently and leaves TP communication at 1.00×; BasisKV uses source-preserving low-rank AllGather and joint output-level ALS fitting to achieve higher accuracy while cutting $W_O$ traffic to 25%–60%.
- **vs Loki / ShadowKV / LRQK**: These sparse attention methods rely on dedicated low-dimensional Key caches for retrieval; BasisKV exploits the linear predictability of pre-RoPE Keys from compressed Values via a rotated basis, cutting dedicated Key-residual dimensionality in half while staying competitive or stronger on RULER-128K.
- **vs TP activation quantization (e.g., Hansen-Palmus et al.)**: Prior TP communication methods quantize activations before AllReduce, whereas BasisKV compresses communication dimensionally via source-preserving AllGather aligned with KV caching—making precision and rank reduction complementary.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First post-training framework to unify low-rank Value caching, tensor-parallel communication compression, and sparse Key routing in one latent space, backed by clean orthogonal-basis and Page-Fisher derivations.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Strong coverage across Llama-3.1, Qwen3, and Qwen3.5, spanning PPL, MCQ, RULER-128K, LongBench, 8-GPU TP serving, 128K decode latency, and thorough ablations including quantization.
- Writing Quality: ⭐⭐⭐⭐☆ Concise, mathematically rigorous main text with complete derivations in the appendix, though several key ablations and throughput details are deferred to the appendix.
- Value: ⭐⭐⭐⭐⭐ Tuning-free with released code, offering practical systems-level guidance for co-optimizing memory, communication, and bandwidth in distributed long-context LLM serving.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] KVpop - Key-Value Cache Compression with Predictive Online Pruning](kvpop_-_key-value_cache_compression_with_predictive_online_pruning.md)
- [\[ICLR 2027\] RACE: RoPE-Aligned Attention Compression Based On Query-Key Activation Energies](race_rope-aligned_attention_compression_based_on_query-key_activation_energies.md)
- [\[ICML 2026\] Q-Delta: Beyond Key–Value Associative State Evolution](../../ICML2026/llm_efficiency/q-delta_beyond_key-value_associative_state_evolution.md)
- [\[ICLR 2027\] MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens](msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100.md)
- [\[ICLR 2027\] Scaling Parameter and Context in Attention: Native Sparse Attention from Mixture-of-Head](scaling_parameter_and_context_in_attention_native_sparse_attention_from_mixture-.md)

</div>

<!-- RELATED:END -->
