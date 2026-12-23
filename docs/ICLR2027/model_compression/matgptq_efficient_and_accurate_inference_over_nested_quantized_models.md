---
title: >-
  [Paper Note] MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models
description: >-
  [ICLR 2027][Model Compression][Nested Quantization] MatGPTQ casts Matryoshka quantization as one-shot multi-precision GPTQ error compensation with exact r-bit prefix slicing and bit-plane CUDA kernels for vLLM, matching dedicated GPTQ accuracy in an 8 GB checkpoint with up to 3.5x end-to-end speedups.
tags:
  - ICLR 2027
  - Model Compression
  - Nested Quantization
  - Post-Training Quantization
  - CUDA Kernels
date: 2026-12-19
content_hash: 5c47a3db3cbd86ed
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/matgptq_efficient_and_accurate_inference_over_nested_quantized_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/matgptq_efficient_and_accurate_inference_over_nested_quantized_models/) for clean math rendering, diagrams, and cross-venue search.

# MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models

**Conference**: ICLR 2027  
**arXiv**: [2602.03537](https://arxiv.org/abs/2602.03537)  
**OpenReview**: [https://openreview.net/forum?id=Y6SR8urjb1](https://openreview.net/forum?id=Y6SR8urjb1)  
**Code**: [https://github.com/IST-DASLab/MatGPTQ](https://github.com/IST-DASLab/MatGPTQ)  
**Area**: Model Compression  
**Keywords**: nested quantization, post-training quantization, GPTQ, multi-precision inference, CUDA kernels  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/matgptq_efficient_and_accurate_inference_over_nested_quantized_models/](https://en.papernotes.org/ICLR2027/model_compression/matgptq_efficient_and_accurate_inference_over_nested_quantized_models/)  

## TL;DR
MatGPTQ is an end-to-end post-training Matryoshka quantization and serving framework that generalizes GPTQ to jointly optimize a single shared-scale parent checkpoint across multiple target bit-widths with exact $r$-bit prefix slicing and dedicated bit-plane CUDA kernels, matching independently quantized GPTQ accuracy in an 8 GB checkpoint while achieving up to 3.5× end-to-end speedups over BF16 in vLLM.

## Background & Motivation
Deploying large language models (LLMs) across heterogeneous memory and latency budgets typically requires storing and managing multiple separate quantized checkpoints. Nested multi-precision quantization—pioneered by Matryoshka Quantization (MatQuant), Any-Precision-LLM (AP), and AnyBCQ (AB)—promises to serve several bit-widths from a single integer checkpoint by reading fewer weight bits at runtime. In practice, however, existing methods face sharp trade-offs between quantization cost, storage format complexity, and execution efficiency. MatQuant relies on expensive quantization-aware training (QAT) or gradient-based OmniQuant (~7 hours on an A6000 for Llama-3.1-8B), was only evaluated on FFN-only PTQ, lacks open-source code and kernels, and requires reading the $(r+1)$-th bit for rounding plus clamping—preventing true $r$-bit memory loading.

Conversely, bottom-up progressive methods such as AP and AB enable exact $r$-bit loading but introduce substantial metadata and system overhead. AP stores non-uniform centroid lookup tables per layer and per supported bit-width (inflating a Llama-3.1-8B checkpoint to 10 GB), whereas AB adds an extra real-valued scale and offset for every binary basis (reaching 13 GB and ~18 hours of quantization time). Worse, AP's custom kernels only support small-batch decoding ($b \le 16$) and AB's SIMT kernels only cover batch-size-1 decoding; for prefill or larger batches, both fall back to full dequantization followed by cuBLAS. This leaves a gap between compactly storing nested precisions and executing them efficiently across realistic serving workloads.

This paper revisits MatQuant's compact shared-scale integer format from a systems deployment perspective, asking whether gradient-free, one-shot post-training quantization (PTQ) can preserve multi-precision accuracy while unlocking fast end-to-end execution. **Core idea: replace rounding-and-clamping with zero-point-recentered true-prefix slicing, adapt GPTQ into a one-shot cross-bit error compensation algorithm over all target precisions, and pair it with 5-buffer bit-plane packing and batch-adaptive CUDA kernels integrated into Transformers and vLLM.**

## Method

### Overall Architecture
MatGPTQ unifies one-shot nested quantization and hardware-efficient serving into a single pipeline. Offline, given full-precision linear weights $W_\ell$, calibration activations $X_\ell$, and a target bit-width set (e.g., $R = \{3, 4, 8\}$ with master bit-width $c = 8$), it defines exact $r$-bit prefix reconstructions, searches for shared group-wise scales and zero-points jointly across all precisions, and quantizes columns sequentially via cross-bit code selection and weighted Hessian error compensation across both Attention and FFN layers. Online, the 8-bit master codes are packed into bit-plane buffers permuted for tensor-core register layouts, allowing dual-path CUDA kernels to read strictly $r$ bits and execute on-the-fly dequantization and GEMM inside Hugging Face Transformers and vLLM.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Full-Precision W + Calibration X<br/>Target Bit-Widths R = {3, 4, 8}"] --> B["True-Prefix Recentered Slicing<br/>Pure MSB truncation + offset δr in zero-point"]
    B --> C["Joint Cross-Bit Parameter Search & Code Selection<br/>Grid search shared (s, z) + exhaustive master code q*"]
    C --> D["Cross-Bit OBS Error Compensation<br/>λ-weighted error update via layer Hessian"]
    D --> E["Bit-Plane Packing & Dual-Path CUDA Kernels<br/>5 bit-planes + direct-load (b≤4) / batched reuse"]
    E --> F["Single 8-bit Nested Checkpoint<br/>Multi-Precision Inference in vLLM / Transformers"]
```

### Key Designs

**1. True-Prefix Recentered Slicing: eliminate extra bit reads and clamping overhead**

In original MatQuant, slicing a $c$-bit master code $q$ to $r$ bits reads the $(r+1)$-th bit to round upward and applies `clamp` to avoid overflow, forcing systems to fetch $r+1$ bits per weight and adding extra arithmetic. MatGPTQ replaces this with pure MSB truncation that drops the lowest $d = c - r$ bits directly:

$$S^{\prime}(q, r) = \left\lfloor \frac{q}{2^{c-r}} \right\rfloor \cdot 2^{c-r}, \quad q \in \{0, \dots, 2^c - 1\}$$

Because raw truncation maps every code in a cell to its lower boundary and causes systematic underestimation, the method recenters each slice by adding $\delta_r = (2^{c-r} - 1)/2$. This places the reconstructed value at the exact midpoint of each nested cell, minimizing RMS reconstruction error for uniformly distributed codes and matching or beating MatQuant's rounding accuracy. Crucially, $\delta_r$ is folded directly into the shared zero-point at inference time, delivering exact $r$-bit memory loading with zero carry, clamp, or runtime arithmetic overhead.

**2. Joint Cross-Bit Parameter Search & Code Selection: optimize one master code for all precisions simultaneously**

Standard GPTQ fits scales and zero-points for a single precision and rounds weights to the nearest grid point, but the nearest $c$-bit code can yield poor 3-bit or 4-bit prefixes after truncation. MatGPTQ generalizes the layer-wise GPTQ objective to a $\lambda$-weighted sum of output reconstruction errors across all target bit-widths $r \in R$:

$$\arg\min_{Q_\ell^c,\, s_\ell,\, z_\ell} \sum_{r \in R} \lambda_r \bigl\|\widehat{W}_{\ell,r} X_\ell - W_\ell X_\ell\bigr\|_2^2, \quad \widehat{W}_{\ell,r} = s_\ell\bigl(S^{\prime}(Q_\ell^c, r) + \delta_r - z_\ell\bigr)$$

To solve this in one shot, MatGPTQ first fits the shared group-wise scale and zero-point via grid search (Algorithm 1), evaluating candidate shrunk scales and shifted zero-points with a round-to-nearest proxy under Hessian-diagonal-weighted MSE summed over every $r \in R$. Next, during column-wise quantization, each weight $w$ selects its master code $q^\star \in \{0, \dots, 2^c - 1\}$ by exhaustively minimizing the cross-bit weighted squared error across all prefixes (Algorithm 2). Although brute-force in form, column-wise execution makes it highly vectorizable with negligible peak overhead (~4 MB in FP32 for a $4096 \times 4096$ matrix: $256 \times 4096 \times 4$ bytes), and a complete layer pass is actually $1.06\times$ faster than running three separate 3-, 4-, and 8-bit GPTQ passes.

**3. Cross-Bit OBS Error Compensation: update remaining weights jointly via a single Hessian**

After quantizing a column, standard GPTQ uses the layer Hessian $H_\ell = 2 X_\ell X_\ell^\top$ to propagate the single-precision quantization error onto the remaining unquantized weights. Propagating only the 8-bit error leaves low-bit truncation errors uncompensated, while propagating only the 3-bit error degrades high-bit accuracy. MatGPTQ instead propagates the $\lambda$-weighted average of quantization errors across all $r \in R$. Because every slice shares the same remaining weights and the same Hessian, this update is the exact Optimal Brain Surgeon (OBS) step minimizing the joint multi-precision objective (for normalized $\lambda_r$), enabling full-model (Attention + FFN) calibration in a single gradient-free pass.

**4. Bit-Plane Packing & Dual-Path CUDA Kernels: enable fast prefill and multi-batch serving**

To serve $r \in \{2, 3, 4, 6, 8\}$ on Ampere, Ada, and Hopper GPUs with zero storage inflation, MatGPTQ splits the 8-bit master codes into five bit-plane buffers holding bits 1–2, 3, 4, 5–6, and 7–8 (from MSB) and permutes weights offline into the `mma.sync.m16n8k16` tensor-core register layout. Serving an $r$-bit model reads strictly $r$ bits per weight, supporting both minimal-memory loading of the first $r$ bits and dynamic bit-width switching during decoding from a resident 8-bit checkpoint. The kernel computes $\mathbf{Y} = (W_D^\top \mathbf{X}^\top)^\top$ with FP32 accumulation and batched 4-bit-group conversion to FP16/BF16, dispatching between two specialized paths: for memory-bound small batches ($b \le 4$), a **direct-load kernel** streams weights from global memory and reads activations from L2 without shared-memory staging or synchronization; for larger batches, a **batched kernel** reuses each dequantized weight fragment across $T \in \{8, 16, 32, 64\}$ tokens with double-buffered `cp.async` activation staging and CUDA occupancy-guided tiling and reduction splits.

### Loss & Training
MatGPTQ is a strictly gradient-free PTQ pipeline requiring no backpropagation. Calibration uses 1024 samples of sequence length 2048 (2,097,152 tokens) from Fineweb-Edu, group size 128, Hessian dampening 0.01, and asymmetric quantization for fair comparison against baselines. For $R = \{3, 4, 8\}$ and $c = 8$, the default weighting $(\lambda_3, \lambda_4, \lambda_8) = (1, 2, 4)$ balances recovery across all precisions; quantizing an entire Llama3.1-8B-Instruct model takes ~35 minutes on a single RTX A6000.

## Key Experimental Results

### Main Results
Evaluated on Llama3.1-8B-Instruct and Qwen3-8B with full Attention + FFN asymmetric quantization across CSR (average of ARC-c, ARC-e, HellaSwag, PIQA, WinoGrande), non-CoT GSM8K, MMLU, and IFEval (mean of prompt- and instance-level strict accuracy), averaged over 3 calibration seeds (Avg weights the four benchmark groups equally; 6-bit is interpolated without being in $R$):

| Bit-Width | Method | Llama3.1-8B Avg | Qwen3-8B Avg | 8B Checkpoint Size | A6000 Quant. Time |
|-----------|--------|-----------------|--------------|--------------------|-------------------|
| 16-bit | BF16 Baseline | 76.96 | 79.43 | ~16 GB | – |
| 8-bit | Dedicated GPTQ | 76.62 | 79.39 | Per-bit | ~12 min/bit |
| 8-bit | Any-Precision-LLM (AP) | 76.74 | 79.60 | 10 GB | ~35 min |
| 8-bit | AnyBCQ (AB) | 76.22 | 79.60 | 13 GB | ~18 h |
| 8-bit | MatQuant | 76.26 | 79.68 | 8 GB | ~7 h |
| 8-bit | **MatGPTQ** | **76.37** | **79.51** | **8 GB** | **~35 min** |
| 6-bit (interp.) | Dedicated GPTQ | 76.28 | 79.34 | Per-bit | – |
| 6-bit (interp.) | AP / AB | 76.48 / 76.23 | 79.59 / 79.37 | 10 / 13 GB | – |
| 6-bit (interp.) | MatQuant | 75.70 | 79.50 | 8 GB | – |
| 6-bit (interp.) | **MatGPTQ** | **76.30** | **79.29** | **8 GB** | – |
| 4-bit | Dedicated GPTQ | 75.09 | 78.98 | Per-bit | – |
| 4-bit | AP / AB | 74.64 / 74.59 | 78.76 / 78.86 | 10 / 13 GB | – |
| 4-bit | MatQuant | 73.46 | 78.50 | 8 GB | – |
| 4-bit | **MatGPTQ** | **75.37** | **79.04** | **8 GB** | – |
| 3-bit | Dedicated GPTQ | 69.02 | 74.99 | Per-bit | – |
| 3-bit | AP / AB | 64.07 / 68.83 | 74.42 / 73.14 | 10 / 13 GB | – |
| 3-bit | MatQuant | 49.65 | 72.26 | 8 GB | – |
| 3-bit | **MatGPTQ** | **68.83** | **74.35** | **8 GB** | – |

In isolated kernel benchmarks on an RTX A6000 (group size 128), MatGPTQ kernels achieve **2.0×–6.5×** speedups over FP16 `torch.matmul` (cuBLAS) in the memory-bound regime (peaking at 2-bit batch size 1), consistently outperform AnyBCQ across all shapes and bit-widths at batch size 1, avoid AnyBCQ's dequantization+cuBLAS fallback at larger batches, and remain competitive with dedicated vLLM-Marlin W4A16/W8A16 kernels up to batch size 16. End-to-end on Llama3.1-8B-Instruct (Prompt/Decode 32/128), MatGPTQ reaches **~2.8×–3.9×** speedups in Hugging Face Transformers (2–4 bits) and **1.7×–3.5×** in vLLM in the memory-bound regime, while preserving advantages on longer 256/1024 workloads.

### Ablation Study
Ablation on the necessity of the multi-precision objective (vs. directly slicing an independently quantized 8-bit GPTQ model, `GPTQ sliced`) and sensitivity to the loss weights $(\lambda_3, \lambda_4, \lambda_8)$ (four-group Avg):

| Config | Llama 8/6/4/3-bit Avg | Qwen 8/6/4/3-bit Avg | Note |
|--------|-----------------------|----------------------|------|
| `GPTQ sliced` (slice 8-bit GPTQ) | 76.62 / 76.48 / 74.10 / 51.16 | 79.39 / 79.55 / 78.41 / 56.27 | Holds at 6-bit, degrades at 4-bit, collapses at 3-bit (-17 to -18 pts) |
| MatGPTQ $\lambda=(8, 1, 1)$ | 73.32 / 73.43 / 72.11 / 69.65 | 78.45 / 78.12 / 77.46 / 76.05 | Low-bit heavy: boosts 3-bit but hurts 4/6/8-bit |
| MatGPTQ $\lambda=(1, 1, 1)$ | 75.68 / 75.45 / 74.55 / 70.58 | 79.08 / 78.90 / 78.63 / 75.95 | Uniform weights: stronger 3-bit, slightly lower high-bit accuracy |
| **MatGPTQ $\lambda=(1, 2, 4)$ (default)** | **76.37 / 76.30 / 75.37 / 68.83** | **79.51 / 79.29 / 79.04 / 74.35** | **Most balanced; worst-case gap to dedicated GPTQ on Llama is 0.25 pts** |
| MatGPTQ $\lambda=(1, 1, 8)$ | 76.96 / 76.10 / 74.90 / 68.47 | 79.57 / 79.73 / 78.85 / 73.44 | High-bit heavy: full 8-bit recovery, larger 3-bit drop |

### Key Findings
- **Joint multi-precision optimization is essential for low-bit slices**: Naive slicing of an 8-bit GPTQ checkpoint remains strong at 6 bits but collapses at 3 bits (51.16 on Llama3.1-8B, 56.27 on Qwen3-8B vs. MatGPTQ's 68.83 and 74.35), confirming that cross-bit code selection and weighted error compensation drive low-bit viability.
- **Strong zero-shot bit-width interpolation**: Although only $\{3, 4, 8\}$ are explicitly optimized, the interpolated 6-bit MatGPTQ slice stays within statistical variance of dedicated 6-bit GPTQ and achieves full-precision recovery on both models.
- **Gradient-based MatQuant struggles with full Attention+FFN low-bit PTQ**: Re-implemented OmniQuant-based MatQuant drops sharply to 49.65 at 3-bit on Llama3.1-8B when quantizing both attention and FFN layers, whereas one-shot MatGPTQ remains stable.
- **Memory-bound vs. compute-bound crossover**: Kernel speedups peak in the memory-bound regime ($b \le 16$) and taper as batches grow toward 32 and beyond, where specialized 4/8-bit kernels like Marlin or cuBLAS overtake on-the-fly multi-bit dequantization.

## Highlights & Insights
- **Zero-overhead recentered prefix slicing**: Folding the midpoint truncation offset $\delta_r = (2^{c-r}-1)/2$ into the shared zero-point eliminates MatQuant's extra $(r+1)$-th bit read and clamp while minimizing uniform-grid RMS error—a clean trick transferable to any prefix-truncatable integer format.
- **Exact multi-precision OBS generalization**: Because all bit-widths share the same remaining weights and layer Hessian, propagating the $\lambda$-weighted error yields the exact OBS update for the joint objective, replacing 7–18 hours of gradient calibration with a ~35-minute one-shot pass and ~4 MB column overhead.
- **5-buffer bit-plane layout for dual deployment modes**: Partitioning 8-bit codes into `{1–2, 3, 4, 5–6, 7–8}` bit-planes pre-permuted for tensor-core registers supports exact $r$-bit loading for 2/3/4/6/8 bits with zero storage overhead, unlocking both static memory-minimal serving and dynamic per-step or per-layer precision switching.

## Limitations & Future Work
- **Ultra-low-bit and floating-point gaps**: Achieving high accuracy at 2 bits with standard group size 128 remains challenging under GPTQ, and the additive zero-point recentering $\delta_r$ does not directly extend to floating-point formats where truncated mantissa/exponent bits act multiplicatively.
- **Evaluation scale and GPU generation scope**: Accuracy experiments are limited to two dense 8B models (Llama3.1-8B-Instruct and Qwen3-8B), leaving 70B+ models and MoE architectures untested; CUDA kernels currently target Ampere, Ada, and Hopper without Hopper-specific WGMMA/TMA or Blackwell support.
- **Future directions**: Combining the MatGPTQ objective with rotation-based outlier suppression (e.g., SpinQuant/QuaRot) for 2-bit accuracy, extending nested slicing to FP formats, and adopting Machete-style asynchronous tensor-core pipelines for Hopper/Blackwell.

## Related Work & Insights
- **vs MatQuant (ICML 2025)**: MatQuant introduced shared-scale nested integers but relies on QAT/OmniQuant (~7 h), reads $r+1$ bits with clamping, and provides no open-source code or kernels; MatGPTQ delivers gradient-free one-shot PTQ (~35 min), exact $r$-bit loading, much stronger 3-bit Attention+FFN accuracy, and full vLLM kernel support.
- **vs Any-Precision-LLM (ICML 2024)**: AP progressively upscales from a 3-bit centroid seed in ~35 min with exact $r$-bit loading, but requires per-layer, per-bit-width lookup tables (10 GB checkpoint) and only supports $b \le 16$ decoding kernels; MatGPTQ uses a simpler 8 GB format, achieves stronger 3/4-bit accuracy, and accelerates both prefill and larger batches.
- **vs AnyBCQ (ICLR 2026)**: AB stacks binary bases with per-bit-width scales/offsets, inflating the 8B checkpoint to 13 GB and quantization time to ~18 h while only providing batch-size-1 SIMT kernels; MatGPTQ matches or exceeds AB's accuracy at a fraction of the checkpoint size and quantization cost with faster multi-batch tensor-core kernels.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly reformulates Matryoshka quantization as exact multi-precision OBS error compensation paired with zero-overhead true-prefix recentering and bit-plane tensor-core kernels.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive multi-benchmark evaluation across 3 calibration seeds with Welch significance testing, $\lambda$ ablations, isolated kernel microbenchmarks, and Transformers/vLLM end-to-end throughput, though accuracy tests stay at 8B scale.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear comparative framing, crisp mathematical formulation, and thorough implementation details across both algorithm and CUDA kernel design.
- Value: ⭐⭐⭐⭐⭐ First open-source, vLLM-integrated Matryoshka PTQ system combining the smallest nested checkpoint with competitive accuracy and strong end-to-end speedups.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization](leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization.md)
- [\[AAAI 2026\] First-Order Error Matters: Accurate Compensation for Quantized Large Language Models](../../AAAI2026/model_compression/first-order_error_matters_accurate_compensation_for_quantized_large_language_mod.md)
- [\[ICLR 2027\] SAGE: Pushing 2-Bit Vector-Quantized LLMs toward Real-World Usability](sage_pushing_2-bit_vector-quantized_llms_toward_real-world_usability.md)
- [\[ICLR 2026\] SSDi8: Accurate and Efficient 8-bit Quantization for State Space Duality](../../ICLR2026/model_compression/ssdi8_accurate_and_efficient_8-bit_quantization_for_state_space_duality.md)
- [\[ICLR 2027\] WaterKron and FlipFlop Hessian: Information-Theoretically Grounded Quantization with Kronecker-Factored Hessians](waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w.md)

</div>

<!-- RELATED:END -->
