---
title: >-
  [Paper Note] SAGE: Pushing 2-Bit Vector-Quantized LLMs toward Real-World Usability
description: >-
  [ICLR 2027][Model Compression][2-Bit Quantization] SAGE combines Energy-Stratified Grouping and per-matrix Adaptive Bit Split with fused CUDA kernels for 2-bit spherical vector quantization, retaining 95.3% of BF16 average score on Qwen3-30B-A3B and achieving up to 2.55x end-to-end speedup over FP16.
tags:
  - ICLR 2027
  - Model Compression
  - 2-Bit Quantization
  - Vector Quantization
  - Post-Training Quantization
  - CUDA Kernel
date: 2026-12-19
content_hash: b20307ed7bbe4600
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/sage_pushing_2-bit_vector-quantized_llms_toward_real-world_usability/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/sage_pushing_2-bit_vector-quantized_llms_toward_real-world_usability/) for clean math rendering, diagrams, and cross-venue search.

# SAGE: Pushing 2-Bit Vector-Quantized LLMs toward Real-World Usability

**Conference**: ICLR 2027  
**arXiv**: [2610.14745](https://arxiv.org/abs/2610.14745)  
**OpenReview**: [https://openreview.net/forum?id=K6mOMIOghl](https://openreview.net/forum?id=K6mOMIOghl)  
**Code**: [https://github.com/Zincwolf/sage](https://github.com/Zincwolf/sage)  
**Area**: Model Compression  
**Keywords**: 2-bit quantization, vector quantization, post-training quantization, channel grouping, adaptive bit allocation, CUDA kernel  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/sage_pushing_2-bit_vector-quantized_llms_toward_real-world_usability/](https://en.papernotes.org/ICLR2027/model_compression/sage_pushing_2-bit_vector-quantized_llms_toward_real-world_usability/)  

## TL;DR
SAGE introduces Energy-Stratified Grouping (ESG) and per-matrix Adaptive Bit Split (ABS) on top of sign-separated spherical vector quantization, paired with fused CUDA kernels, achieving state-of-the-art 2-bit generative accuracy across five LLMs and six real-world benchmarks (retaining 95.3% of BF16 average score on Qwen3-30B-A3B) alongside up to 2.55x non-streaming end-to-end speedup over FP16 on an RTX 4090.

## Background & Motivation
In local and small-batch LLM deployment, decoding has minimal weight reuse across requests, making memory bandwidth rather than compute the primary bottleneck. Weight-only post-training quantization (PTQ) directly reduces memory footprint and weight traffic. Scalar methods such as GPTQ and AWQ make 3-4-bit weights practical with little accuracy drop, yet below 3 bits each scalar weight retains only a few discrete grid values and accuracy collapses. Vector quantization (VQ) encodes groups of weights jointly against a shared codebook to better match the weight distribution at the same bit budget. Among VQ approaches, SPHQuant decomposes each 8-weight subvector into 8 explicit sign bits, a 6-bit index into a non-negative unit direction codebook, and a 4-bit quantized radius (a nominal 2.25 BPW), keeping its 64-entry (1 KiB) codebook resident in shared memory for fast decoding.

Nevertheless, existing 2-bit VQ methods still suffer substantial degradation on real-world generative tasks such as coding, complex mathematical reasoning, instruction following, and tool use due to two coupled limitations. First, protecting sensitive channels inside jointly encoded subvectors does not carry over from scalar quantization: AWQ rescales channels and PT2-LLM groups channels with similar ranges to share a scalar scale, whereas in VQ eight channels share one codeword and one radius—putting high-energy channels together equalizes their within-subvector weights, causing weighted fitting to degenerate back to unweighted Euclidean reconstruction. Second, after paying 8 bits for signs, the remaining 10 bits must be divided between direction-codebook capacity and radius precision: shifting 1 bit from radius to direction doubles the codebook size, yet prior work locks every weight matrix to a single fixed `(64, 4)` split regardless of matrix-specific distributions. Moreover, perplexity and multiple-choice accuracy mask generative failures, making direct evaluation on practical generation benchmarks essential.

This paper uses calibration activation energy to co-design both subvector composition and per-matrix bit allocation. **Core idea: apply Energy-Stratified Grouping (ESG) to interleave channels from different activation-energy tiers into each 8-dimensional subvector so activation-weighted fitting prioritizes sensitive channels, then apply Adaptive Bit Split (ABS) under the same 2.25-bit budget to select each matrix's optimal direction/radius split by activation-weighted error, followed by blockwise optimization and fused CUDA inference kernels.**

## Method

### Overall Architecture
SAGE builds on sign-separated spherical vector quantization with subvector dimension 8 and a fixed 18-bit payload per subvector (2.25 BPW). Offline quantization runs in four stages: collecting per-channel activation energies from self-generated full-precision calibration dialogues; reordering input channels via Energy-Stratified Grouping (ESG) and fitting activation-weighted spherical k-means codebooks; choosing a per-matrix `(K, V)` allocation via Adaptive Bit Split (ABS) among three equal-budget candidates; and sequentially optimizing continuous radii and codebook angles per Transformer block to compensate for upstream quantization error. At inference time, custom CUDA kernels fuse channel permutation and specialized dequantized matrix multiplication.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Full-precision LLM + multi-domain prompts"] --> B["Self-generated calibration & energy stats<br/>Estimate per-channel mean squared energy"]
    B --> C["Energy-Stratified Grouping (ESG)<br/>8-tier interleaved grouping + weighted k-means"]
    C --> D["Adaptive Bit Split (ABS)<br/>Per-matrix choice in (64,4)/(128,3)/(256,2)"]
    D --> E["Blockwise Sequential Optimization<br/>Fix codes & splits, tune radii and angles"]
    E --> F["Fused CUDA Inference Kernels<br/>Graph-fused permute + unified 16+2 bit layout"]
```

### Key Designs

**1. Energy-Stratified Grouping (ESG): making activation-weighted fitting prioritize sensitive channels inside VQ subvectors**

In spherical VQ, each weight row is partitioned along the input axis into 8-dimensional subvectors reconstructed from exact signs, a quantized radius, and a non-negative unit direction codeword. Running activation-weighted fitting in the original channel order—or grouping channels of similar energy as in scalar quantization—yields nearly uniform normalized weights within each subvector, collapsing the weighted objective into plain Euclidean distance and leaving high-energy channels unprotected.

SAGE estimates each input channel's calibration energy as $e_c = \mathbb{E}[x_c^2]$, sorts channels in descending energy order, and splits them into $v=8$ equal tiers of $m = d_{\mathrm{in}} / 8$ channels. ESG constructs an interleaved permutation $\pi$ that draws one channel from each tier to form every subvector, ensuring wide within-subvector energy variation ordered consistently from high to low. In this permuted order, SAGE computes tempered, unit-mean position weights with $\gamma = 0.75$, fits the codebook via weighted spherical k-means, and solves in closed form for the optimal continuous radius and direction index of each magnitude vector $\mathbf{p} = |\mathbf{w}|$:

$$\omega_i = \frac{e_{a_i}^{\gamma}}{\frac{1}{v}\sum_{j=1}^{v} e_{a_j}^{\gamma}}, \qquad \tilde{r}_k^{\star} = \frac{\sum_i \omega_i p_i c_{k,i}}{\sum_i \omega_i c_{k,i}^2}, \qquad z = \arg\max_k \frac{\left(\sum_i \omega_i p_i c_{k,i}\right)^2}{\sum_i \omega_i c_{k,i}^2}$$

By deliberately maximizing within-subvector energy spread, the shared direction and radius allocate local capacity to the leading high-energy coordinates and push residual error onto low-energy channels. Empirical diagnostics confirm that most of the initialization weighted-error reduction comes from the top 10% highest-energy channels.

**2. Adaptive Bit Split (ABS): balancing direction capacity and radius precision per matrix under a fixed 2.25-bit budget**

Because ESG reshapes subvector structure and reconstruction priorities, different linear layers benefit differently from finer direction codebooks versus higher radius resolution. Under a fixed 18-bit budget per 8 weights (10 bits remaining after 8 sign bits), locking the entire model to `(64, 4)` leaves representational capacity underutilized.

ABS evaluates three equal-payload candidate splits satisfying $\log_2 K + V = 10$: $\mathcal{F} = \{(64, 4), (128, 3), (256, 2)\}$. For each matrix, SAGE fits the codebook and assigns directions in the ESG-permuted order, quantizes continuous radii onto a shared uniform $2^V$-level grid per 128-weight group, maps the reconstructed matrix back to original channel order, and picks the split minimizing relative activation-weighted reconstruction error:

$$\mathcal{E}_{\mathbf{W}}(K, V) = \frac{\sum_c e_c \left\|\mathbf{W}_{:,c} - \widehat{\mathbf{W}}^{(K,V)}_{:,c}\right\|_2^2}{\sum_c e_c \left\|\mathbf{W}_{:,c}\right\|_2^2}$$

While fitting uses tempered normalized weights $\omega_i$ to avoid extreme domination inside a subvector, scoring uses raw energies $e_c$ to preserve cross-subvector importance in approximating expected squared output error. Because all candidates share the exact same per-subvector payload, every matrix selects its split independently without altering the encoding budget, and the choice stays fixed during blockwise optimization.

**3. Self-Generated Multi-Domain Calibration & Blockwise Optimization: matching deployment activations and absorbing upstream error**

Both ESG and ABS rely on activation statistics that should match real post-trained generation rather than generic pretraining text. SAGE collects decontaminated prompts across six domains—code, mathematics, reasoning, instruction following, tool use, and general conversation (sampled from OpenCodeInstruct, GSM8K/MATH training splits, DeepMath-103K, OpenHermes-2.5, UltraChat, ShareGPT, and When2Call at a 13:13:13:10:9:6 ratio)—applies the target model's chat template, and generates full-precision greedy responses (retaining reasoning traces for thinking models). Prompt-response pairs are concatenated and packed into 1920 training and 128 validation sequences of 2048 tokens.

After initialization, SAGE optimizes Transformer blocks sequentially so each quantized block matches the full-precision block output while consuming activations from preceding quantized blocks. Permutations, signs, bit splits, and direction indices remain fixed; only continuous radii (parameterized via softplus with straight-through rounding) and hyperspherical codebook angles (mapped through sigmoid into $(0, \pi/2)$ to maintain non-negative unit codewords) are updated jointly.

**4. Fused CUDA Inference Kernels: eliminating permutation overhead and unifying adaptive bit splits**

Per-matrix input-channel permutations from ESG and heterogeneous `(K, V)` splits from ABS would add heavy gather overhead and branching if implemented naively.

For channel permutation, compiled decoding exposes the permutation to the graph compiler so it fuses with preceding normalization or activation ops instead of repeating gathers in every thread block; eager short-input decoding fuses gather into GEMV; and prefill reorders activations once per projection for reuse across output tiles. For matrix multiplication, all ABS splits share a compact 16-bit main word plus 2 auxiliary bits per subvector with compile-time bit-extraction specialization. Decode GEMV loads contiguous 8-element shared-memory codewords in a single 128-bit instruction for packed FP16 dot products and multiplies by the shared radius once afterward (replacing 8 multiplications with 1). Prefill GEMM splits each 128-channel group into two pipelined halves, decoding weights once into shared memory for Tensor Core reuse across 32 or 64 activation rows while splitting the reduction dimension on small grids for higher parallelism.

### Loss & Training
Sequential blockwise optimization minimizes the mean squared error between quantized and full-precision block outputs:

$$\mathcal{L}_{\mathrm{block}} = \mathbb{E}_{\mathcal{D}_{\mathrm{cal}}}\left[\left\|\widehat{F}_{\ell}(\mathbf{x}_{\ell}^{\mathrm{q}}) - F_{\ell}(\mathbf{x}_{\ell}^{\mathrm{fp}})\right\|_2^2\right]$$

Key hyperparameters: subvector dimension $v=8$; shared radius group size $G=128$ (FP16 grid parameters add 0.25 BPW, plus codebook and permutation metadata); codebook initialization via 20 iterations of weighted spherical k-means on 65,536 sampled subvectors; ESG exponent $\gamma = 0.75$; Adam optimizer for 20 epochs with batch size 16 and constant learning rate $10^{-3}$; all linear layers quantized except the LM head, embeddings, and LayerNorm.

## Key Experimental Results

### Main Results
Evaluated on five LLMs spanning dense, MoE, and hybrid linear/full attention architectures across instruct and thinking modes on six generative benchmarks (MMLU-Redux, GSM8K, MATH-500, IFEval, HumanEval+, BFCL-v3):

| Model | Method | BPW | MMLU-R | GSM8K | MATH-500 | IFEval | HumanE+ | BFCL-v3 | Average |
|-------|--------|-----|--------|-------|----------|--------|---------|---------|---------|
| Qwen3-4B-Instruct | BF16 | 16.00 | 81.28 | 94.01 | 93.80 | 84.66 | 82.32 | 59.94 | 82.67 |
| Qwen3-4B-Instruct | QTIP | 2.00 | 72.11 | 81.73 | 61.00 | 74.49 | 55.49 | 51.33 | 66.03 |
| Qwen3-4B-Instruct | SPHQuant | 2.25 | 66.93 | 81.35 | 66.40 | 80.04 | 57.32 | 39.48 | 65.25 |
| Qwen3-4B-Instruct | **SAGE** | **2.25** | **73.47** | **88.70** | **78.80** | **82.81** | **59.76** | **53.33** | **72.81** |
| Qwen3-30B-A3B | BF16 | 16.00 | 88.81 | 96.59 | 96.80 | 83.92 | 89.63 | 63.31 | 86.51 |
| Qwen3-30B-A3B | QTIP | 2.00 | **86.65** | 94.16 | 91.40 | 80.22 | 84.76 | **56.65** | 82.31 |
| Qwen3-30B-A3B | SPHQuant | 2.25 | 83.18 | 93.18 | 88.40 | 80.41 | 75.61 | 49.79 | 78.43 |
| Qwen3-30B-A3B | **SAGE** | **2.25** | 85.86 | **94.31** | **93.60** | **80.96** | **85.37** | 54.77 | **82.48** |
| Qwen3.5-4B-Thinking | BF16 | 16.00 | 89.19 | 96.89 | 93.20 | 87.62 | 83.54 | 64.19 | 85.77 |
| Qwen3.5-4B-Thinking | QTIP | 2.00 | 68.60 | 76.80 | 25.80 | 49.17 | 28.66 | 41.93 | 48.49 |
| Qwen3.5-4B-Thinking | SPHQuant | 2.25 | 68.04 | 70.66 | 32.40 | 59.89 | 39.02 | 38.60 | 51.44 |
| Qwen3.5-4B-Thinking | **SAGE** | **2.25** | **78.04** | **88.93** | **53.60** | **71.53** | **65.85** | **48.12** | **67.68** |
| Ministral-3-8B | BF16 | 16.00 | 82.14 | 94.47 | 87.40 | 62.29 | 76.22 | 51.97 | 75.75 |
| Ministral-3-8B | QTIP | 2.00 | **72.05** | 78.32 | 50.00 | 47.50 | 56.71 | 29.81 | 55.73 |
| Ministral-3-8B | SPHQuant | 2.25 | 63.65 | 67.55 | 44.80 | 48.43 | 50.00 | 35.01 | 51.57 |
| Ministral-3-8B | **SAGE** | **2.25** | **72.05** | **84.23** | **63.40** | **53.42** | **57.32** | **48.85** | **63.21** |
| Ministral-3-14B | BF16 | 16.00 | 84.82 | 95.75 | 90.20 | 64.88 | 81.10 | 56.50 | 78.88 |
| Ministral-3-14B | QuIP# | 2.00 | 73.65 | 85.97 | 55.60 | 52.68 | 57.32 | 39.00 | 60.70 |
| Ministral-3-14B | SPHQuant | 2.25 | 72.33 | 82.41 | 62.00 | **63.03** | 65.85 | 47.81 | 65.57 |
| Ministral-3-14B | **SAGE** | **2.25** | **78.81** | **90.14** | **77.40** | 62.48 | **68.90** | **54.03** | **71.96** |

### Ablation Study
Component ablation of ESG and ABS on Qwen3-4B-Instruct-2507:

| Config | MMLU-R | GSM8K | MATH-500 | IFEval | HumanE+ | BFCL-v3 | Average | Note |
|--------|--------|-------|----------|--------|---------|---------|---------|------|
| Baseline (SPHQuant) | 66.93 | 81.35 | 66.40 | 80.04 | 57.32 | 39.48 | 65.25 | no ESG, fixed `(64, 4)` |
| + ESG | 69.05 | 82.18 | 68.40 | 80.04 | 54.88 | 45.17 | 66.62 | ESG only, +1.37 pt |
| + ABS | 71.33 | 84.84 | 74.40 | 79.85 | 58.54 | 44.02 | 68.83 | ABS only, +3.58 pt |
| **Full SAGE (ESG + ABS)** | **73.47** | **88.70** | **78.80** | **82.81** | **59.76** | **53.33** | **72.81** | synergistic +7.56 pt (> 1.37 + 3.58) |

Non-streaming batch-1 inference efficiency on Qwen3-4B-Instruct-2507 (RTX 4090, P128/D128, on-demand weight reconstruction):

| Method | First Token TTFT (ms) | Next Token TPOT (ms) | Total (s) | Output (tokens/s) | Peak Memory (GiB) |
|--------|-----------------------|----------------------|-----------|-------------------|-------------------|
| FP16 | 14.28 | 9.869 | 1.268 | 101.0 | 7.665 |
| AWQ (W4G128) | 13.18 | 4.115 | 0.536 | 238.7 | 2.611 |
| QTIP | 48.35 | 5.638 | 0.765 | 167.3 | 1.898 |
| SPHQuant | 125.13 | 3.699 | 0.595 | 215.1 | 1.921 |
| **SAGE** | **17.14** | **3.661** | **0.483** | **265.2** | **1.857** |

### Key Findings
- **Strong positive synergy between ESG and ABS**: ESG alone adds +1.37 points and ABS alone adds +3.58 points, whereas combining them adds +7.56 points (+2.61 beyond additive). ESG alters subvector energy spread and error structure—which under a fixed `(64, 4)` split even dips HumanEval+ from 57.32 to 54.88—and ABS unlocks ESG's benefit by reallocating direction and radius bits per matrix, achieving the best score on all six benchmarks.
- **Sharp task-level disparity under 2-bit quantization**: On Qwen3-4B, SAGE trails BF16 by only 1.85 points on IFEval yet 22.56 points on HumanEval+; on Qwen3.5-4B-Thinking, the gap is 7.96 points on GSM8K versus 39.60 points on MATH-500. Average scores or perplexity alone obscure severe degradation on code generation and hard mathematical reasoning.
- **Robustness to hyperparameters and calibration scale**: Varying $\gamma \in [0.5, 1.0]$ keeps average scores within 71.03–72.81 (all well above the 65.25 baseline), peaking at $\gamma=0.75$. Scaling calibration data from 512 to 5376 sequences steadily raises the average score from 70.22 to 74.22 (+1.41 over the default 1920-sequence budget).
- **Practical end-to-end speed and memory savings**: On main workloads (P128/D1024 and P1024/D128), SAGE delivers a 2.31–2.55x end-to-end speedup over FP16 (2.63x on P128/D128) and cuts TTFT by 85.5–91.9% compared with SPHQuant. Peak memory drops 3.63x from 7.94 GiB (FP16) to 2.19 GiB, with packed model sizes of 1.79 GiB (4B) and 10.02 GiB (30B-A3B).

## Highlights & Insights
- **Counter-intuitive heterogeneous grouping for VQ**: Unlike scalar quantization (e.g., PT2-LLM), which groups similar-range channels to share a scale, SAGE recognizes that homogeneous energy inside a VQ subvector nullifies activation weighting and deliberately mixes channels across energy tiers. This cleanly exposes the structural difference between scalar and vector channel protection.
- **Zero-budget-overhead bit reallocation**: Under the tight 18-bit per 8-weight spherical budget, trading 1 radius bit doubles the direction codebook from 64 to 128 or 256, and packing all splits into a uniform 16+2 bit word lets per-matrix adaptation run with minimal kernel complexity.
- **End-to-end usability evaluation and kernel co-design**: Beyond replacing perplexity with six generative tasks, the paper validates graph-fused permutations, two-half shared-memory prefill pipelining, and end-to-end numerical consistency (0.62–1.09% relative L2 error vs. QDQ reference, well below QTIP/QuIP#/UniSVQ), offering a transferable blueprint for codebook-based low-bit inference.

## Limitations & Future Work
- **Remaining gap on hard reasoning and coding**: Even as the new 2-bit VQ SOTA, SAGE still trails BF16 markedly on Qwen3.5-4B-Thinking MATH-500 (53.60 vs. 93.20) and Qwen3-4B HumanEval+ (59.76 vs. 82.32), showing that 2-bit capacity remains tight for long-chain math and strict code syntax.
- **Actual storage exceeds nominal 2.25 BPW**: The 2.25 BPW figure covers only signs, direction indices, and radius codes; adding FP16 radius-grid parameters (+0.25 BPW at $G=128$), matrix-specific codebooks, and permutation tables makes packed models slightly larger than 2.00-BPW QuIP#/QTIP (10.02 GiB vs. 8.32 GiB on 30B-A3B).
- **Fixed discrete assignments and single-batch evaluation**: Blockwise optimization keeps ESG permutations, ABS splits, and direction indices frozen, and speed benchmarks currently cover only single-GPU RTX 4090 batch-1 non-streaming generation. Integrating discrete assignment refinement (e.g., PV-Tuning-style updates) and multi-batch/MoE-aware kernel scheduling are natural next steps.

## Related Work & Insights
- **vs SPHQuant**: Both use sign-separated spherical VQ at a 2.25-bit payload, but SPHQuant ignores channel importance and fixes `(64, 4)` globally. Adding ESG and ABS improves average scores by 4.05–16.24 points across five models at the same budget while the new kernels cut TTFT by over 85%.
- **vs QuIP# / QTIP**: QuIP# and QTIP rely on online Hadamard incoherence transforms and lattice/trellis decoding, incurring slower prefill reconstruction (48–52 ms TTFT without retaining FP16 copies, or 8.8 GiB peak memory with retention). SAGE avoids online orthogonal transforms and achieves higher accuracy, lower memory, and faster throughput at the cost of roughly 13–20% larger packed storage.
- **vs AWQ / PT2-LLM**: Scalar PTQ protects salient channels via scaling or homogeneous grouping but degrades sharply below 3 bits due to limited scalar grids. SAGE adapts activation-aware protection to VQ via heterogeneous energy-stratified grouping and even surpasses W4G128 AWQ in end-to-end throughput (265.2 vs. 238.7 tokens/s).

## Rating
- Novelty: ⭐⭐⭐⭐☆ Energy-stratified heterogeneous grouping and equal-budget per-matrix ABS neatly address two core bottlenecks of 2-bit spherical VQ.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers five models across dense, MoE, hybrid-attention, instruct, and thinking regimes, six generative benchmarks, thorough ablations, and RTX 4090 system profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, transparent math and algorithm details, and tight alignment between figures, method, and kernel design.
- Value: ⭐⭐⭐⭐⭐ Open-source algorithm and fused CUDA kernels retain 95.3% of BF16 capability on a 30B MoE at 2-bit scale with up to 2.55x speedup, making it highly practical.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] UniSVQ: 2-bit Unified Scalar-Vector Quantization](../../ICML2026/model_compression/unisvq_2-bit_unified_scalar-vector_quantization.md)
- [\[AAAI 2026\] QuantVSR: Low-Bit Post-Training Quantization for Real-World Video Super-Resolution](../../AAAI2026/model_compression/quantvsr_low-bit_post-training_quantization_for_real-world_video_super-resolutio.md)
- [\[ICLR 2027\] MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models](matgptq_efficient_and_accurate_inference_over_nested_quantized_models.md)
- [\[ICML 2026\] LC-QAT: Data-Efficient 2-Bit QAT for LLMs via Linear-Constrained Vector Quantization](../../ICML2026/model_compression/lc-qat_data-efficient_2-bit_qat_for_llms_via_linear-constrained_vector_quantizat.md)
- [\[ICML 2026\] LFQ: Logit-aware Final-block Quantization for Boosting the Generation Quality of Low-Bit Quantized LLMs](../../ICML2026/model_compression/lfq_logit-aware_final-block_quantization_for_boosting_the_generation_quality_of_.md)

</div>

<!-- RELATED:END -->
