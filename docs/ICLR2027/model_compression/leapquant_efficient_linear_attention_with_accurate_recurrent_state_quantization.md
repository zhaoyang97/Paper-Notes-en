---
title: >-
  [Paper Note] LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization
description: >-
  [ICLR 2027][Model Compression][Recurrent State Quantization] Training-free per-window quantization with Compensator Tokens and residual smoothing achieves near-lossless 8-bit and 6-bit linear attention states with 2.05-3.70x kernel and 1.51x end-to-end speedups.
tags:
  - ICLR 2027
  - Model Compression
  - Recurrent State Quantization
  - Linear Attention
  - Post-Training Quantization
date: 2026-12-19
content_hash: 98a2178990b268f7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization/) for clean math rendering, diagrams, and cross-venue search.

# LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization

**Conference**: ICLR 2027  
**arXiv**: [2609.38166](https://arxiv.org/abs/2609.38166)  
**OpenReview**: [https://openreview.net/forum?id=9a4dEL5xo8](https://openreview.net/forum?id=9a4dEL5xo8)  
**Area**: Model Compression  
**Keywords**: Recurrent State Quantization, Linear Attention, Post-Training Quantization, Inference Acceleration, Outlier Mitigation  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization/](https://en.papernotes.org/ICLR2027/model_compression/leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization/)  

## TL;DR
LeapQuant is a training-free, calibration-free quantization method for linear attention recurrent states that combines per-window quantization, high-precision Compensator Tokens, and residual smoothing to match FP32 accuracy at 8-bit and 6-bit while delivering 2.05–3.70× average kernel speedups and 1.51× end-to-end inference speedups.

## Background & Motivation
Recent long-context large language models—including the Qwen3.5/3.8, Kimi-Linear, and GLM-5.3 families—widely adopt hybrid architectures that replace most standard softmax attention layers with recurrent linear attention layers such as Gated DeltaNet (GDN) and Kimi Delta Attention (KDA). While compressing token history into a fixed-size recurrent state avoids quadratic attention and linear KV-cache growth, decoding still requires loading the entire state matrix from HBM, applying a lightweight rank-one update, computing the output, and writing the updated state back to HBM at every token. Because arithmetic intensity is low, recurrent-state traffic severely bottlenecks decoding throughput on HBM bandwidth, and prefix caching further inflates GPU memory by storing a separate state checkpoint per cached prefix segment.

Quantizing the recurrent state is the natural way to cut both memory traffic and footprint, yet naive per-token quantization causes catastrophic accuracy degradation on long reasoning traces. The authors trace this failure to two compounding error mechanisms. First, rounding errors accumulate coherently across recurrence steps: because each step updates an already quantized state and re-quantizes the result, small updates are repeatedly truncated in correlated directions, driving the state far from its FP32 trajectory—even storing Qwen3.5-9B states in BF16 drops AIME 2026 accuracy from 87.9% to 72.1%, while per-step INT8 and FP8 collapse below 4%. Second, large-magnitude outliers concentrate in a handful of state rows, columns, and singular components (reaching up to 176× the median magnitude), stretching the quantization range and forcing most entries onto coarse levels.

Preserving accuracy under low-bit state storage therefore requires reducing both how frequently quantization noise is injected and how large each quantization step's error is. **Core idea: leap over a window of tokens with a frozen low-bit boundary state and high-precision buffered rank-one updates, then at the window boundary absorb dominant outliers into a few high-precision Compensator Tokens that share the real-token update path and smooth the remaining residual before quantization.**

## Method

### Overall Architecture
LeapQuant targets linear attention recurrences formulated as a diagonal decay followed by a rank-one delta-rule update, covering GDN and KDA directly and generalizing to RetNet, Mamba2, GLA, DeltaNet, and RWKV6/7. During decoding, LeapQuant partitions consecutive tokens into fixed windows of length $p$. At the start of each window, the recurrent state is represented by a low-bit quantized residual, a small set of high-precision Compensator Tokens, and per-row smoothing scales; throughout the window, the low-bit state stays frozen while each token's lightweight update is buffered in BF16 and read out directly. Only at step $p$ does the kernel reconstruct the full dense state, refit fresh Compensator Tokens, smooth the residual, and quantize it to initialize the next window.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Previous Quantized Residual +<br/>Compensator Tokens"] --> B["Per-Window Quantization<br/>Freeze low-bit state, buffer p updates"]
    B --> C["Direct Intra-Window Readout o_t"]
    B -->|At step p| D["Window-End Full State Reconstruction S_p"]
    D --> E["Compensator Tokens<br/>Power iteration fits top-r outer products"]
    E --> F["Residual Smoothing<br/>Key-row rescaling + symmetric quantization"]
    F --> G["Next Window Boundary State<br/>Low-bit residual + new tokens + scales"]
```

### Key Designs

**1. Per-Window Quantization: Break coherent per-step error accumulation by quantizing only at window boundaries**

Per-step quantization fails even at BF16 because each single-token update is tiny relative to the state magnitude, so rounding after every step systematically truncates updates and causes correlated drift over thousands of tokens. Drawing on the chunkwise unrolling used in linear attention training and prefill, LeapQuant expresses every step as a diagonal decay plus a rank-one outer product of the key and a correction vector computed from the previous state.

Over a window of $p$ tokens (default $p=16$), LeapQuant holds the quantized boundary state $\hat{S}_0$ fixed and buffers only the $p$ high-precision (BF16) update tuples $(\alpha_i, k_i, u_i)$. Any intermediate state $S_\ell$ within the window can be unrolled from $\hat{S}_0$ and the buffered updates using cumulative diagonal decays $\Gamma_{a:b}$:

$$S_{\ell} = \Gamma_{1:\ell}\hat{S}_0 + \sum_{j=1}^{\ell}\Gamma_{j+1:\ell} k_j u_j^{\top}, \qquad \hat{S}_p = \operatorname{\mathtt{quant}}_b(S_p)$$

Computing the readout $S_\ell^\top q_\ell$ requires one matrix-vector multiply against the frozen low-bit boundary state plus at most $p$ lightweight $O(d_k+d_v)$ vector inner products and accumulations, never materializing or rewriting dense intermediate states in HBM. Materializing and quantizing $S_p$ only once at $\ell = p$ cuts quantization frequency by $p\times$ and rounds aggregated updates rather than individual tiny deltas, reducing 64K-token state MSE on PG-19 by 100× for BF16 and 39× for INT8.

**2. Compensator Tokens: Absorb dominant state outliers using rank-one tokens that reuse the native decode path**

Even when quantization happens only once per window, the reconstructed state $S_p$ exhibits extreme row/column outliers whose energy concentrates in the top few singular vectors, dominating the quantization scale. Before quantizing $S_p$, LeapQuant fits $r$ rank-one outer products $\tilde{K}\tilde{U}^\top = \sum_{h=1}^r \tilde{k}_h \tilde{u}_h^\top$ (default $r=4$ in FP16 for 8-bit, $r=6$ for 6-bit and 4-bit) via power iteration on tensor cores to minimize $\|S_p - \tilde{K}\tilde{U}^\top\|_F$, subtracting them so only the lower-range residual $R_p = S_p - \tilde{K}\tilde{U}^\top$ is quantized.

Crucially, each compensator pair $(\tilde{k}_h, \tilde{u}_h)$ paired with identity decay has the exact same rank-one update form as a real token. Rather than introducing a separate low-rank inference branch or model-specific kernel, LeapQuant simply prepends these virtual tokens ahead of the next window's real-token buffer so the single decode kernel processes both seamlessly. At the end of the next window, the old Compensator Tokens are discarded and refitted on the newly reconstructed state. For $r \le 8$, refitting adds at most 7% kernel overhead (and at $r=4$ on B200 is completely hidden behind memory reads), while cutting peak outlier magnitude in an inspected Qwen3.5-9B head from 176× down to 47× the median.

**3. Residual Smoothing: Rebalance key-row magnitudes dynamically before symmetric quantization**

After removing the top-$r$ singular components, the remaining residual $R_0$ still suffers from uneven magnitudes across key rows, which degrades per-value-channel symmetric quantization. At each window boundary, LeapQuant computes a positive smoothing vector $c \in \mathbb{R}_{>0}^{d_k}$ whose entries are the square roots of each key row's mean absolute value (clamped by a small floor), forms $C = \mathrm{Diag}(c)$, quantizes the rescaled residual $C^{-1}R_0$, and stores the FP32 scales $c$ alongside the quantized payload:

$$\hat{R}_0^C = \operatorname{\mathtt{quant}}_b(C^{-1}R_0), \qquad S_p = \Gamma_{1:p}\bigl[C\,\operatorname{\mathtt{dequant}}_b(\hat{R}_0^C) + \tilde{K}\tilde{U}^{\top}\bigr] + \sum_{j=1}^{p}\Gamma_{j+1:p} k_j u_j^{\top}$$

Because both $C$ and the cumulative decay $\Gamma_{1:\ell}$ act diagonally on key coordinates, the decode kernel folds them directly onto the query vector before multiplying by the integer residual and applying the value-channel dequantization scales; neither real nor Compensator Token records are affected since they remain in original coordinates. This step lowers the inspected head's peak outlier ratio from 47× further down to 5.3× the median, closing the final accuracy gap to FP32.

## Key Experimental Results

### Main Results
The authors evaluate LeapQuant across three primary hybrid LLMs—Qwen3.5-9B (GDN), GLM-5.3-Flash (KDA), and Qwen3.8-Flash-Next (GDN)—on four long-reasoning and coding benchmarks (AIME 2026, BeyondAIME, GPQA-Diamond, LiveCodeBench v6, averaged over 3 seeds), with Appendix E adding Qwen3.5-35B-A3B, Kimi-Linear-48B-A3B, HMMT, MMLU-Pro, USACO, and OJBench.

| Bit-Width / Method | Qwen3.5-9B (AIME / Beyond / GPQA / LCB) | GLM-5.3-Flash (AIME / Beyond / GPQA / LCB) | Qwen3.8-Flash-Next (AIME / Beyond / GPQA / LCB) | 12-Pair Avg. |
|---|---|---|---|---|
| FP32 Baseline | 87.9 / 63.3 / 81.3 / 64.1 | 92.2 / 80.7 / 92.1 / 85.2 | 98.5 / 85.1 / 91.4 / 86.8 | 84.0 |
| BF16 Per-Step | 72.1 / 33.7 / 66.2 / 49.6 | 76.7 / 57.2 / 90.6 / 74.6 | 96.8 / 78.8 / 90.2 / 84.0 | 72.5 |
| **8-bit LeapQuant (Ours)** | **87.9 / 64.0 / 81.8 / 64.1** | **91.1 / 83.2 / 91.2 / 87.5** | **99.0 / 85.3 / 91.6 / 85.8** | **84.4** |
| 8-bit KVQuant | 70.3 / 39.9 / 66.8 / 55.5 | 87.9 / 72.8 / 90.6 / 83.0 | 94.7 / 74.2 / 87.2 / 79.9 | 75.2 |
| 8-bit TurboQuant | 67.9 / 43.2 / 62.0 / 42.2 | 83.8 / 67.3 / 89.9 / 73.8 | 95.4 / 78.4 / 89.9 / 84.7 | 73.2 |
| 8-bit QuaRot | 11.4 / 7.4 / 38.2 / 35.6 | 91.0 / 76.2 / 90.9 / 78.6 | 88.3 / 61.0 / 84.7 / 72.0 | 61.3 |
| 8-bit INT8 / FP8 (Best) | 3.9 / 1.8 / 17.2 / 10.7 (INT8) | 87.4 / 66.8 / 90.4 / 67.4 (INT8) | 82.5 / 52.8 / 76.8 / 71.5 (FP8) | 47.7 / 45.1 |
| **6-bit LeapQuant (Ours)** | **87.9 / 63.6 / 81.0 / 65.4** | **92.9 / 82.7 / 91.2 / 86.3** | **98.8 / 85.8 / 89.9 / 86.8** | **84.4** |
| 6-bit TurboQuant | 19.3 / 7.2 / 33.2 / 13.0 | 88.1 / 66.8 / 88.0 / 66.2 | 94.4 / 73.1 / 88.2 / 83.7 | 60.1 |
| **4-bit LeapQuant (Ours)** | **85.0 / 60.1 / 80.0 / 61.3** | **85.0 / 67.6 / 91.6 / 72.8** | **92.5 / 72.6 / 90.6 / 79.9** | **78.3** |
| 4-bit TurboQuant / MXFP4 | 3.5 / 1.4 / 26.8 / 11.5 (Turbo) | 59.7 / 43.2 / 77.9 / 49.4 (Turbo) | 79.3 / 49.8 / 74.9 / 62.8 (Turbo) | 45.0 / 16.7 |

For efficiency, TileLang kernels integrated into vLLM deliver 2.05–3.70× average kernel speedups over FP32 FLA across NVIDIA B200, RTX PRO 6000, and RTX 5090 GPUs (at batch size 512: 2.68× / 3.95× / 4.25× on GDN and 2.41× / 3.38× / 3.64× on KDA). Pure decode-step throughput rises by 1.22–1.29× on B200 and 1.22–1.57× on RTX PRO 6000. Storing boundary states at 1.19 bytes per element instead of 4 bytes cuts state traffic by 3.4× and reduces end-to-end memory under default prefix caching (1 checkpoint per 1K tokens) by 41%, 51%, and 56% on Qwen3.5-9B, Qwen3.5-35B-A3B, and Kimi-Linear-48B-A3B. Combining higher concurrency with faster decode steps yields 1.51× average end-to-end offline throughput gains (1.23–2.17× on B200, 1.31–1.65× on RTX PRO 6000), raising average concurrent requests on GPQA from 24 to 50 on GLM-5.3-Flash and from 63 to 115 on Qwen3.8-Flash-Next.

### Ablation Study
Ablations are conducted on the most sensitive model, Qwen3.5-9B, on AIME 2026 and LiveCodeBench v6, with kernel speedups measured against the FP32 FLA kernel at batch size 256.

| Config (Component Ablation) | AIME 2026 (%) | LiveCodeBench v6 (%) | Kernel Speedup | Note |
|---|---|---|---|---|
| FP32 per-step | 87.9 | 64.1 | 1.00× | Full-precision baseline |
| BF16 per-step | 72.1 | 49.6 | 1.64× | Severe drop even at 16 bits |
| BF16 + Per-window | 87.8 | 62.9 | 1.71× | Per-window recovers BF16 accuracy |
| INT8 per-step | 7.1 | 9.2 | 2.43× | Per-step 8-bit collapses |
| + Per-window ($p=16$) | 82.4 | 60.6 | 2.64× | Largest accuracy jump and faster kernel |
| + Compensator Tokens ($r=4$) | 86.6 | 61.5 | 2.56× | Absorbs outliers with minor cost |
| + Smoothing (Full LeapQuant) | 87.9 | 64.1 | 2.52× | Matches FP32 accuracy |

| Config (Window $p$ / Tokens $r$) | AIME 2026 (%) | LiveCodeBench v6 (%) | Kernel Speedup | Note |
|---|---|---|---|---|
| $p=4$ ($r=4$) | 86.2 | 62.8 | 1.59× | Frequent boundary reconstruction |
| $p=8$ ($r=4$) | 87.1 | 63.2 | 2.13× | Both accuracy and speed improve |
| $p=16$ ($r=4$, default) | 87.9 | 64.1 | 2.52× | Accuracy saturates at peak speed |
| $p=32$ ($r=4$) | 87.9 | 64.2 | 2.20× | Larger buffer hurts shared-memory pipelining |
| $r=2$ ($p=16$) | 85.7 | 63.4 | 2.57× | Under-captures state outliers |
| $r=4$ ($p=16$, default) | 87.9 | 64.1 | 2.52× | Saturates accuracy; hidden behind reads |
| $r=8$ ($p=16$) | 88.1 | 64.0 | 2.37× | No extra gain; overhead emerges |
| $r=16$ ($p=16$) | 87.9 | 62.8 | 0.74× | Power iteration slower than FP32 |

### Key Findings
- Per-window quantization accounts for the lion's share of recovery, lifting INT8 AIME accuracy from 7.1% to 82.4% while accelerating the kernel over per-step INT8 (2.43× to 2.64×) by eliminating per-token state writebacks; Compensator Tokens and residual smoothing then close the remaining 5.5% gap for less than 5% kernel cost.
- Both $p$ and $r$ exhibit sharp hardware sweet spots at $p=16, r=4$: shorter windows reconstruct too often, longer windows bloat the per-step buffer read and crowd shared memory, and more than 4 Compensator Tokens expose power-iteration compute beyond HBM read latency.
- Speedups hold at extreme context lengths on modern sparse-attention hybrids: while dense-attention hybrids see slightly narrower end-to-end gains at 8K as full attention grows (still 1.18× on Kimi-Linear), sparse-attention hybrids (GLM-5.3-Flash at 128K, Qwen3.8-Flash-Next at 96K) sustain 1.23× and 1.20× decode-step speedups.

## Highlights & Insights
- Pinpointing why recurrent-state quantization diverges from static KV-cache quantization is a key insight: the 64K-token MSE trajectory shows that coherent per-step truncation of small updates—not just dynamic range—drives collapse even at BF16, making reduced quantization frequency essential.
- Treating low-rank outlier factors as virtual Compensator Tokens is an elegant systems-algorithm co-design: because each rank-one factor matches a real token's algebraic form, it rides the existing window-update kernel without separate low-rank operators or model-specific forks.
- The "frozen low-bit checkpoint + short high-precision delta buffer + boundary low-rank absorption" pattern transfers cleanly to any fixed-size recurrent state architecture with lightweight rank-one updates, including Mamba2, RWKV7, fast-weight memory models, and streaming video state networks.

## Limitations & Future Work
- Aggressive 4-bit quantization still degrades accuracy on certain reasoning models: while Qwen3.5-9B stays within 3.2% of FP32 across all tasks, GLM-5.3-Flash and Qwen3.8-Flash-Next lose roughly 7–13% on BeyondAIME and LiveCodeBench, leaving room for non-uniform quantization or finer-grained smoothing at 4 bits.
- Several long-context efficiency benchmarks on sparse-attention hybrids use 8-layer subsets due to GPU memory limits, and Kimi-Linear's end-to-end throughput evaluation borrows Qwen3.5-9B's output-length distribution; full-scale online serving benchmarks with request preemption and prefix-tree sharing would further validate production behavior.
- Window length $p$ and compensator count $r$ are currently uniform across all layers and heads; adapting $r$ per layer or head according to singular-value decay could improve accuracy-memory Pareto efficiency at 4 bits.

## Related Work & Insights
- **vs KVQuant / QuaRot / TurboQuant**: These methods target static KV caches or activations; when adapted to recurrent states with per-step re-quantization, error accumulation caps the best 8-bit baseline at 75.2% average accuracy (and below 60.1% at 6-bit), whereas LeapQuant reaches 84.4% at both 8-bit and 6-bit.
- **vs Quamba2 / Q-Mamba**: Both target Mamba's selective SSM state update specifically; LeapQuant handles modern delta-rule linear attention (GDN, KDA) and generalizes across major linear RNN families without training or calibration data.
- **vs ReplaySSM / Marconi**: ReplaySSM checkpoints states and replays recent inputs for speculative-decoding rollback, while Marconi checkpoints states for hybrid prefix caching; LeapQuant adapts the same boundary-plus-replay structure to suppress quantization drift while cutting Marconi-style prefix-cache memory by 41%–56%.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Unifies chunkwise unrolling, isomorphic Compensator Tokens, and dynamic residual smoothing into a clean, training-free state quantization scheme.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 5 hybrid LLMs, 9 challenging reasoning/coding benchmarks, and both TileLang kernel and vLLM end-to-end evaluations across 3 GPUs.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear error diagnosis, rigorous derivations, and well-grounded hardware-level analysis throughout.
- Value: ⭐⭐⭐⭐⭐ Directly practical as a drop-in default for serving hybrid linear-attention LLMs at substantially lower memory and higher throughput.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] On State Reduction in Linear Attention](on_state_reduction_in_linear_attention.md)
- [\[ICLR 2027\] MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models](matgptq_efficient_and_accurate_inference_over_nested_quantized_models.md)
- [\[ICLR 2027\] LinQuant: Functional Invariances for Low-Precision Linear Recurrences](linquant_functional_invariances_for_low-precision_linear_recurrences.md)
- [\[ICLR 2026\] SSDi8: Accurate and Efficient 8-bit Quantization for State Space Duality](../../ICLR2026/model_compression/ssdi8_accurate_and_efficient_8-bit_quantization_for_state_space_duality.md)
- [\[ICLR 2027\] Do Vision Transformers Need All-to-All Attention? Global Communication Through Elastic Learned Cores](do_vision_transformers_need_all-to-all_attention_global_communication_through_el.md)

</div>

<!-- RELATED:END -->
