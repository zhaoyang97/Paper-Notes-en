---
title: >-
  [Paper Note] Delta-Matching: Closing the Final Gap of Native 8-bit Training for LLMs
description: >-
  [ICLR 2027][Pretraining][FP8 Training] Diagnoses stale-delta violations of the softmax backward zero-row-sum invariant in FP8 attention and introduces Delta-Matching to enable native 8-bit training across all seven attention-core matmuls matching BF16/FP32.
tags:
  - ICLR 2027
  - Pretraining
  - FP8 Training
  - Low-Precision Attention
  - Numerical Consistency
date: 2026-12-19
content_hash: dbdea56ced4ae709
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/delta-matching_closing_the_final_gap_of_native_8-bit_training_for_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/delta-matching_closing_the_final_gap_of_native_8-bit_training_for_llms/) for clean math rendering, diagrams, and cross-venue search.

# Delta-Matching: Closing the Final Gap of Native 8-bit Training for LLMs

**Conference**: ICLR 2027  
**arXiv**: [2609.37852](https://arxiv.org/abs/2609.37852)  
**OpenReview**: [https://openreview.net/forum?id=P5WG3ugXiS](https://openreview.net/forum?id=P5WG3ugXiS)  
**Area**: Pretraining  
**Keywords**: FP8 training, low-precision attention, softmax backward, numerical consistency, LLM pretraining  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/delta-matching_closing_the_final_gap_of_native_8-bit_training_for_llms/](https://en.papernotes.org/ICLR2027/llm_pretraining/delta-matching_closing_the_final_gap_of_native_8-bit_training_for_llms/)  

## TL;DR
This paper traces native FP8 attention training failures to FlashAttention's saved-output backward shortcut producing a "stale delta" that breaks the softmax score gradient's zero-row-sum invariant, and proposes Delta-Matching—recomputing the row correction directly from unquantized FP32 probabilities and FP32 products of FP8 backward operands—to match BF16/FP32 mixed-precision training across architectures, scales, and context extension while keeping all seven attention-core matmuls in native block-scaled FP8.

## Background & Motivation
On Hopper and Blackwell GPUs, FP8 Tensor Cores deliver roughly twice the peak throughput of BF16, making 8-bit training a primary lever for faster and more memory-efficient large language model (LLM) pretraining. Existing low-precision systems such as FP8-LM, COAT, DeepSeek-V3, and Ling-1T already quantize training-state storage or linear-layer projection and FFN GEMMs across both passes, yet they leave the $O(N^2)$ attention core in higher precision. While low-precision inference kernels (such as SageAttention and FlashAttention-3's forward kernel) are mature, native FP8 attention training kernels such as cuDNN/TE FP8 and SageBwd still suffer from loss inflation and downstream collapse at larger parameter counts, larger token batch sizes, or longer training horizons.

The core tension lies in FlashAttention's memory-saving backward shortcut: instead of storing the $O(N^2)$ probability matrix, it reuses the saved forward output $O$ to compute the row correction $\delta_i = \langle dO_i, O_i \rangle$. Under exact arithmetic this identity is exact, but under native FP8 training the forward and backward operands are rounded independently, breaking the algebraic equivalence. Prior studies such as SageBwd and BF16 FlashAttention analyses largely focused on sub-billion models or short runs, which conceal optimization errors that accumulate over updates and accelerate with scale. Architectural or recipe workarounds—such as QK normalization, removing positional encodings (NoPE), increasing head dimension, or adding an auxiliary forward output—either merely delay degradation without closing the gap, sacrifice FP8 acceleration on part of the attention core, or alter training dynamics.

This paper attacks the failure through the softmax backward pass's zero-row-sum invariant, showing that forward-backward quantization mismatch creates a stale delta whose residuals apply persistent directional pressure on selected channel RMSNorm gains, eventually causing attention saturation. **Core idea: discard the saved-output shortcut and compute a matched row correction (Delta-Matching) directly in the backward pass from unquantized FP32 reconstructed probabilities and FP32 products of the FP8 backward operands, restoring the zero-row-sum invariant while keeping all seven attention-core matmuls in native block-scaled FP8 without architectural changes or auxiliary forward outputs.**

## Method

### Overall Architecture
Delta-Matching targets native block-scaled E4M3 FP8 attention training across all seven attention-core matmuls (two forward: $QK^\top$ and $PV$; five backward: recomputed $QK^\top$, $dOV^\top$, $P^\top dO$, $dS^\top Q$, and $dSK$). The forward pass performs online blockwise FP8 softmax attention, quantizing queries, keys, and values per block and saving the BF16 output alongside FP32 log-sum-exp (LSE) statistics. In the backward pass, instead of consuming the saved forward output $O$ to form the row correction, the kernel reuses the FP8 input codes and scales, runs a dedicated Delta-Matching pass that combines unquantized FP32 probabilities with FP32-accumulated FP8 backward products to compute $\delta^{\mathrm{matched}}$, feeds this matched correction into score-gradient formation and blockwise FP8 $dS$ quantization, and completes $dV$, $dK$, and $dQ$ entirely with FP8 matmuls.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Inputs Q, K, V and Upstream Gradient dO<br/>Block-quantized to E4M3 FP8 + FP32 scales"] --> B["Online Blockwise FP8 Forward Attention<br/>Save FP32 LSE and BF16 output"]
    B --> C["Zero-Row-Sum Invariant Diagnosis<br/>Drop saved-output shortcut to eliminate prob & grad mismatch"]
    C --> D["Delta-Matching Backward Row Correction<br/>Compute matched δ from FP32 probs and FP8 backward products"]
    D --> E["Native FP8 Backward Gradient Kernels<br/>Block-quantize dS and compute dV, dK, dQ in FP8"]
    E --> F["Output BF16 Gradients dQ, dK, dV"]
```

### Key Designs

**1. Zero-Row-Sum Invariant Diagnosis: Exposing Dual Quantization Errors and Channel Gain Amplification**

In exact arithmetic, softmax back-propagation computes $dS = P \odot (dP - \delta)$ with $\delta_i = \sum_j P_{ij} dP_{ij}$. Because normalized probabilities satisfy $\sum_j P_{ij} = 1$, the score gradient obeys the zero-row-sum invariant $\sum_j dS_{ij} = 0$, which reflects softmax shift invariance and ensures that key gradients sum to zero across tokens in every channel. Naive FP8 attention keeps FlashAttention's shortcut $\delta_i^{\mathrm{stale}} = \langle dO_i, \widehat{O}_i \rangle$, where $\widehat{O} = \widehat{P}\widehat{V}$ uses forward-quantized probabilities $\widehat{P}$, whereas the backward pass computes $\widehat{dP} = \widehat{dO}\widehat{V}^\top$ with quantized $\widehat{dO}$ and multiplies by unquantized FP32 probabilities $P$. The authors derive the exact row-sum residual under ideal accumulation:

$$\sum_{j} dS_{ij}^{\mathrm{stale}} = \sum_{k} \widehat{dO}_{ik}\Big(\sum_{j}(P_{ij} - \widehat{P}_{ij})\widehat{V}_{jk}\Big) + \sum_{k}(\widehat{dO}_{ik} - dO_{ik})\Big(\sum_{j}\widehat{P}_{ij}\widehat{V}_{jk}\Big)$$

This decomposition isolates two independent error terms: a probability-quantization error from mismatching $P$ and $\widehat{P}$, and a gradient-quantization error from using BF16 $dO$ in the shortcut while $\widehat{dP}$ uses FP8 $\widehat{dO}$. Matching only the output-gradient precision (Consistent $dO$) removes the second term but leaves the probability-quantization error intact, which still degrades training. Crucially, a nonzero residual $\varepsilon_i = \sum_j dS_{ij}^{\mathrm{stale}}$ adds an extraneous term $\varepsilon_i P_{ij}$ to the true gradient, biasing logit updates toward sharpening when $\varepsilon_i < 0$ and flattening when $\varepsilon_i > 0$. Although residuals nearly cancel across rows, their channel-wise effects do not: channels favored by sharpened rows experience persistent upward pressure on key RMSNorm gains, compounding over steps until a few channels account for over 99% of $\sum_c (g_{q,c} g_{k,c})^2$ in affected layers and drive softmax saturation.

**2. Delta-Matching Backward Row Correction: Uniquely Restoring the Invariant Under Full FP8 Matmuls**

To eliminate stale delta without reverting any attention-core matmul to BF16 or adding an auxiliary forward output, Delta-Matching derives the correction directly from the operands actually used in the backward pass. For fixed normalized FP32 probabilities $P$ and FP32-accumulated backward products $\widehat{dP} = \widehat{dO}\widehat{V}^\top$, enforcing $\sum_j P_{ij}(\widehat{dP}_{ij} - c_i) = 0$ uniquely determines the matched correction:

$$\delta_i^{\mathrm{matched}} = \sum_j P_{ij} \widehat{dP}_{ij}$$

In implementation, a dedicated backward pass reconstructs unquantized FP32 probabilities $P$ from saved FP32 LSE and reused FP8 query/key codes and scales, recomputes $\widehat{dP}$ via FP8 Tensor Core products of $\widehat{dO}$ and $\widehat{V}$ with FP32 scaling, reduces $P \odot \widehat{dP}$ over 32-key groups in FP32, accumulates partial sums in FP64, and stores $\delta^{\mathrm{matched}}$ in FP32. Because it never touches the saved forward output $O$, it also eliminates BF16 output-storage rounding error. On checkpoint probes before $dS$ quantization, Delta-Matching lowers median normalized row-sum residuals from $1.1\times 10^{-2}$–$4.7\times 10^{-2}$ down to FP32 rounding noise ($1.4\times 10^{-7}$–$7.1\times 10^{-7}$); even after subsequent FP8 casting of $dS$, stale-delta residuals remain 5.3–6.3$\times$ larger across layers.

**3. Native Block-Scaled FP8 Backward Kernels with Periodic FP32 Promotion: Balancing 8-bit Speed and Stability**

To run all seven attention-core matmuls in E4M3 FP8 stably across long sequences, the kernel pairs Delta-Matching with careful block quantization and accumulation windows. Inputs are quantized per block using E4M3 codes and FP32 scales $\max|X|/448$, with queries prescaled by $D^{-1/2}$ and keys channel-mean-centered over sequence positions before quantization (using straight-through gradients). Because FP8 Tensor Core internal accumulation has limited precision over long reductions, partial sums are periodically promoted into separate FP32 accumulators at fixed windows (256/128 keys for forward $PV$, 512 query rows for $dV$, 64 query rows for $dK$, and 512 keys for $dQ$). Score gradients $dS$ are quantized into $64\times 128$ (head dim 128) or $64\times 64$ (head dim 256) E4M3 tiles with dynamically floored block scales $\psi$ for the subsequent FP8 $dK$ and $dQ$ passes. Although the separate row-correction pass adds roughly 21%–28% to stale-delta backward time, the combined forward-plus-backward throughput on H100 still surpasses Hopper-optimized BF16 FlashAttention-3 and reaches 1.05$\times$ cuDNN/TE FP8 at head dimension 128.

### Loss & Training
All models are pretrained with standard autoregressive cross-entropy loss. The default setup is a 1.67B GDN/GQA hybrid (18 Gated DeltaNet layers interleaved with 6 GQA layers; 16 query heads, 4 KV heads, head dimension 128; QK RMSNorm and 1/4-head RoPE) trained on 30B Nemotron-CC tokens at 8K context across two initialization seeds. The mixed-precision reference uses BF16/FP32 attention with FP8 FFNs, while the full FP8 recipe quantizes all seven attention-core matmuls, attention projections, and FFN GEMMs to FP8 while keeping RMSNorm, embeddings, activations, and optimizer states in higher precision. Beyond AdamW, the authors validate Delta-Matching with a Muon-based recipe (Muon on hidden matrices, AdamW on QK-norm gains and remaining parameters) and conduct 8K-to-64K context extension on ProLong-derived data for 28,000 steps at a lower peak learning rate ($8\times 10^{-4}$).

## Key Experimental Results

### Main Results
Main comparison on the 1.67B GDN/GQA hybrid across the default configuration and three attention variants (NoPE, No QK-norm, and Head Dim 256). Values report mean $\pm$ SE over two seeds; downstream metrics are percentages and CS9 is the unweighted mean of nine zero-shot commonsense benchmarks:

| Config | Method | Validation CE ↓ | RULER-4K ↑ | RULER-8K ↑ | Extraction ↑ | TriviaQA ↑ | MMLU ↑ | CS9 ↑ |
|--------|--------|-----------------|------------|------------|--------------|------------|--------|-------|
| Default | BF16/FP32 MP | 1.4178 ± 0.0004 | 61.5 ± 3.0 | 52.3 ± 2.3 | 65.7 ± 2.0 | 15.5 ± 0.2 | 35.4 ± 1.4 | 58.8 ± 0.2 |
| Default | cuDNN/TE FP8 | 1.6105 ± 0.0600 | 38.8 ± 3.9 | 31.0 ± 3.9 | 57.4 ± 1.9 | 7.0 ± 1.9 | 28.5 ± 1.0 | 53.2 ± 1.5 |
| Default | Naive FP8 (Stale Delta) | 1.8970 ± 0.0296 | 24.8 ± 0.3 | 19.8 ± 2.1 | 44.7 ± 2.8 | 2.7 ± 0.1 | 26.3 ± 0.1 | 47.0 ± 0.9 |
| Default | Naive FP8 (Consistent $dO$) | 1.4667 ± 0.0175 | 54.4 ± 3.0 | 43.2 ± 2.3 | 63.6 ± 2.1 | 12.9 ± 0.8 | 33.0 ± 0.5 | 57.3 ± 0.5 |
| Default | **Delta-Matching (ours)** | **1.4162 ± 0.0006** | **61.4 ± 1.2** | **47.8 ± 0.5** | **68.0 ± 0.5** | **15.6 ± 0.2** | **34.0 ± 0.7** | **59.0 ± 0.2** |
| NoPE | BF16/FP32 MP | 1.4210 ± 0.0000 | 58.0 ± 3.0 | 51.0 ± 2.6 | 65.4 ± 0.8 | 16.0 ± 0.4 | 35.2 ± 0.4 | 58.5 ± 0.1 |
| NoPE | Naive FP8 (Stale Delta) | 1.6572 ± 0.0973 | 38.2 ± 2.7 | 29.3 ± 2.7 | 53.3 ± 2.7 | 6.3 ± 1.8 | 28.9 ± 1.9 | 51.8 ± 2.7 |
| NoPE | **Delta-Matching (ours)** | **1.4216 ± 0.0021** | **58.6 ± 1.1** | **49.7 ± 1.4** | **64.7 ± 0.1** | **15.7 ± 0.1** | **32.7 ± 1.2** | **58.9 ± 0.2** |
| No QK-norm | BF16/FP32 MP | 1.4214 ± 0.0012 | 58.5 ± 1.9 | 46.5 ± 5.2 | 65.7 ± 0.0 | 16.1 ± 0.3 | 35.0 ± 0.7 | 59.1 ± 0.2 |
| No QK-norm | Naive FP8 (Stale Delta) | Training diverged | — | — | — | — | — | — |
| No QK-norm | **Delta-Matching (ours)** | **1.4208 ± 0.0014** | **60.5 ± 0.6** | **50.3 ± 0.4** | **64.7 ± 0.9** | **15.9 ± 0.0** | **34.5 ± 1.4** | **58.9 ± 0.5** |
| Head 256 | BF16/FP32 MP | 1.4135 ± 0.0003 | 62.9 ± 1.6 | 52.8 ± 2.1 | 66.2 ± 2.4 | 16.4 ± 0.2 | 36.0 ± 0.2 | 59.4 ± 0.8 |
| Head 256 | Naive FP8 (Stale Delta) | 2.0709 ± 0.0289 | 11.5 ± 0.2 | 7.7 ± 0.7 | 29.6 ± 3.4 | 1.4 ± 0.0 | 26.1 ± 0.2 | 44.0 ± 0.4 |
| Head 256 | **Delta-Matching (ours)** | **1.4146 ± 0.0014** | **62.3 ± 1.2** | **53.9 ± 2.9** | **66.9 ± 0.8** | **16.1 ± 0.2** | **34.9 ± 1.7** | **58.9 ± 0.2** |

### Ablation Study
Scaling across model sizes (0.569B vs. 5.289B GDN/GQA) and generalizing across hybrid architectures (1.67B GDN/MLA, KDA/GQA, and Mamba-2/GQA) highlight how stale-delta degradation intensifies with scale and how Delta-Matching stays aligned with BF16/FP32:

| Scale / Architecture | Method | Validation CE ↓ | RULER-8K ↑ | CS9 ↑ | Note |
|----------------------|--------|-----------------|------------|-------|------|
| 0.569B GDN/GQA | BF16/FP32 MP | 1.5233 ± 0.0005 | 37.8 ± 0.4 | 54.7 ± 0.1 | Sub-billion reference |
| 0.569B GDN/GQA | Naive FP8 (Stale Delta) | 1.5399 ± 0.0144 | 40.6 ± 1.1 | 53.8 ± 0.6 | Small +0.0166 CE gap conceals instability |
| 0.569B GDN/GQA | **Delta-Matching** | **1.5228 ± 0.0015** | **38.2 ± 0.8** | **54.6 ± 0.0** | Matches BF16/FP32 reference |
| 5.289B GDN/GQA | BF16/FP32 MP | 1.3349 ± 0.0011 | 53.5 ± 1.8 | 63.1 ± 0.1 | Larger-scale reference |
| 5.289B GDN/GQA | Naive FP8 (Stale Delta) | 1.9327 ± 0.0349 | 16.3 ± 5.8 | 45.4 ± 0.3 | Severe collapse (+0.5978 CE) |
| 5.289B GDN/GQA | **Delta-Matching** | **1.3374 ± 0.0005** | **58.6 ± 0.1** | **62.0 ± 0.4** | Within 0.0025 CE; exceeds reference on RULER |
| 1.67B GDN/MLA | BF16/FP32 MP | 1.4178 ± 0.0032 | 47.4 ± 0.1 | 59.2 ± 0.0 | MLA hybrid reference |
| 1.67B GDN/MLA | Naive FP8 (Stale Delta) | 1.9268 ± 0.0844 | 18.9 ± 5.3 | 46.0 ± 1.3 | +0.5090 CE degradation |
| 1.67B GDN/MLA | **Delta-Matching** | **1.4181 ± 0.0024** | **50.0 ± 1.7** | **59.2 ± 0.3** | Within 0.0003 CE of reference |
| 1.67B KDA/GQA | BF16/FP32 MP | 1.3994 ± 0.0004 | 50.0 ± 2.3 | 60.2 ± 0.3 | KDA hybrid reference |
| 1.67B KDA/GQA | Naive FP8 (Stale Delta) | 1.8224 ± 0.1100 | 22.9 ± 9.2 | 48.5 ± 2.2 | +0.4230 CE degradation |
| 1.67B KDA/GQA | **Delta-Matching** | **1.3988 ± 0.0001** | **50.7 ± 2.2** | **60.0 ± 0.1** | Matches BF16/FP32 reference |
| 1.67B Mamba-2/GQA | Naive FP8 (Stale Delta) | 1.4191 ± 0.0024 | 49.0 ± 1.3 | 58.2 ± 0.4 | Converges, but last-layer gain product hits 404.1 (ref 4.4) |
| 1.67B Mamba-2/GQA | **Delta-Matching** | **1.4152 ± 0.0004** | **48.0 ± 0.6** | **58.4 ± 0.6** | Restores normal gain product (4.2) |

During 8K-to-64K context extension (Table 4), RULER-64K scores are 46.0% for BF16/FP32, 38.5% for cuDNN/TE FP8 (whose original first seed diverged), 40.1% for Naive FP8, and **45.6%** for Delta-Matching; stale delta's training-loss gap crosses 0.01 only after roughly 19,000 steps (20B tokens), confirming that short runs and lower learning rates can mask accumulated error. In alternative-mitigation ablations (Appendix C.4), an auxiliary BF16 forward output still leaves a +0.0976 nat validation CE gap, while protecting $dP$ in BF16 (SageBwd-style) maintains low validation CE (1.4175) at the cost of one higher-precision matmul and severe key-gain imbalance (over half the channels exceeding $g_{k,c} > 4$, peaking at 27.1).

### Key Findings
- **Sub-billion models and short horizons systematically mask FP8 instability**: At 0.569B, stale delta adds only 0.0166 validation CE and causes minimal excess channel-gain growth, whereas at 1.67B and 5.29B channel gains blow up earlier and validation CE degrades by up to +0.5978 nats. Evaluating FP8 attention kernels only at sub-billion scale is therefore insufficient.
- **Near-reference loss can hide severe internal corruption**: In 1.67B Mamba-2/GQA and 2.58B pure GQA, stale delta stays within 0.0039 and 0.0064 validation CE of BF16/FP32, yet last-layer maximum QK gain products spike to 404.1 (ref 4.4) and 878.9 (ref 2.2), concentrating 87%–89% of squared gain energy in six channels. Layer-masking probes suggest other components compensate for the corrupted attention layers, while Delta-Matching keeps gains completely controlled.
- **Architectural and optimizer tweaks do not cure stale delta**: Dropping QK normalization causes stale delta to diverge outright, while QK normalization and NoPE only dampen or delay degradation. Switching from AdamW to Muon still leaves stale delta +0.4089 nats worse than the Muon BF16/FP32 reference, whereas Delta-Matching stays within $-0.00024$ nats.
- **Practical kernel throughput on H100**: Delta-Matching reaches 470.2 TFLOP/s forward-plus-backward at head dimension 128 (1.80$\times$ FA3 BF16 and 1.05$\times$ cuDNN/TE FP8) and 479.5 / 477.7 TFLOP/s at head dimension 256 with 8/16 query heads (1.07$\times$ and 1.03$\times$ FA3 BF16), with the separate correction pass adding 21%–28% to stale-delta backward latency.

## Highlights & Insights
- **Pinpointing the root cause through a single mathematical invariant**: Rather than attributing FP8 attention collapse to generic quantization noise, the paper derives explicit probability-quantization and gradient-quantization residual terms for the softmax zero-row-sum invariant and links them directly to directional channel-gain amplification and attention saturation.
- **Minimal algebraic fix unlocking full 7-GEMM native FP8**: Recomputing $\delta_i^{\mathrm{matched}} = \sum_j P_{ij} \widehat{dP}_{ij}$ from the actual backward operands eliminates the need for auxiliary forward passes, architectural changes, or mixed-precision exceptions across all seven attention-core matmuls.
- **Internal-dynamics probes as a diagnostic standard**: Demonstrating 400$\times$ gain distortion behind a seemingly healthy loss curve in Mamba-2/GQA and 2.58B pure GQA offers a concrete blueprint for auditing future FP8 and FP4 training kernels beyond loss and benchmark curves alone.

## Limitations & Future Work
- **Unfused kernel stack and quadratic intermediate storage**: The matched row correction currently runs as a separate pass, benchmark timings exclude input quantization and autograd wrapper overhead (and still trail cuDNN BF16 at head dim 128: 470.2 vs. 503.6 TFLOP/s), and storing FP8 $dS$ tiles between backward passes retains $O(N^2)$ intermediate memory. Fusing the correction pass and adjacent quantizers is a key systems next step.
- **Scaling and long-horizon extrapolation remain open**: Experiments stop at 5.29B parameters and 30B base pretraining tokens, leaving open when hidden gain compensation in Mamba-2/GQA or pure GQA might break down at tens or hundreds of billions of parameters, as well as a quantitative scaling law for onset timing.
- **Pre-cast guarantee and narrow optimizer/precision scope**: Delta-Matching guarantees the invariant before $dS$ quantization (casting $dS$ to FP8 still introduces small $2.7\times 10^{-3}$–$3.4\times 10^{-3}$ residuals), Muon is tested on only a single seed and configuration, and extending the principle to 4-bit (NVFP4/MXFP4) attention training remains future work.

## Related Work & Insights
- **vs FlashAttention-2/3 and cuDNN/TE FP8**: FlashAttention's saved-output shortcut saves a backward reduction in BF16/FP16, but inheriting it in native FP8 (as in cuDNN/TE FP8) introduces forward-backward mismatch and severe degradation; Delta-Matching trades modest recomputation overhead for strict backward consistency across all seven FP8 matmuls.
- **vs Qiu & Yao (2026) (BF16 FlashAttention analysis)**: Prior work identified saved-output rounding errors in sub-billion BF16/FP32 GPT-2 training and tested direct row correction; this paper generalizes the analysis to native block-scaled FP8 with dual quantization error decomposition, channel-gain amplification mechanics, and multi-billion, multi-architecture validation.
- **vs SageBwd / SageAttention3 and Attn-QAT**: SageBwd keeps the fragile $dP$ product in higher precision, while Attn-QAT uses forward fake quantization and an auxiliary output; this paper shows that protecting $dP$ still causes severe key-gain imbalance and sacrifices an FP8 matmul, and an auxiliary BF16 output fails to resolve backward operand mismatch, whereas Delta-Matching achieves full 8-bit stability without auxiliary outputs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints the hidden zero-row-sum invariant violation behind native FP8 attention failures and resolves it cleanly across all seven attention-core matmuls.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 569M–5.29B scales, diverse hybrid and pure attention architectures, attention variants, AdamW/Muon optimizers, and 8K-to-64K context extension with rigorous gain and residual probes.
- Writing Quality: ⭐⭐⭐⭐⭐ Tightly connects mathematical derivation, training-dynamics visualization, and controlled ablations while candidly documenting timing caveats and limitations.
- Value: ⭐⭐⭐⭐⭐ Removes a major remaining barrier to fully native 8-bit LLM pretraining and provides actionable numerical principles for next-generation FP8/FP4 attention kernels.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] UltraBERT: Beyond the Limit of BERT Pre-Training](ultrabert_beyond_the_limit_of_bert_pre-training.md)
- [\[NeurIPS 2025\] Final-Model-Only Data Attribution with a Unifying View of Gradient-Based Methods](../../NeurIPS2025/llm_pretraining/final-model-only_data_attribution_with_a_unifying_view_of_gradient-based_methods.md)
- [\[CVPR 2025\] Bridging the Vision-Brain Gap with an Uncertainty-Aware Blur Prior](../../CVPR2025/llm_pretraining/bridging_the_vision-brain_gap_with_an_uncertainty-aware_blur_prior.md)
- [\[ICLR 2027\] Broken Symmetry in BF16 Attention: Why FlashAttention Gradients Blow Up Late in Training](broken_symmetry_in_bf16_attention_why_flashattention_gradients_blow_up_late_in_t.md)
- [\[ICLR 2027\] Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](latent_taxonomies_how_property_induction_develops_in_language_model_pre-training.md)

</div>

<!-- RELATED:END -->
