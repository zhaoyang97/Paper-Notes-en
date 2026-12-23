---
title: >-
  [Paper Note] RaZeR: Pushing the Limits of NVFP4 Quantization with Redundant Zero Remapping
description: >-
  [NeurIPS 2026][Model Compression][NVFP4 Quantization] Explores redundant signs in block scales to repurpose redundant FP4 zeros as special values, cutting perplexity loss by over 31% with zero memory overhead.
tags:
  - NeurIPS 2026
  - Model Compression
  - NVFP4 Quantization
  - Redundant Zero Remapping
  - LLM Inference
date: 2026-10-25
content_hash: e56efcc6e1d20a98
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/razer_pushing_the_limits_of_nvfp4_quantization_with_redundant_zero_remapping/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/razer_pushing_the_limits_of_nvfp4_quantization_with_redundant_zero_remapping/) for clean math rendering, diagrams, and cross-venue search.

# RaZeR: Pushing the Limits of NVFP4 Quantization with Redundant Zero Remapping

**Conference**: NeurIPS 2026  
**arXiv**: [2501.04052](https://arxiv.org/abs/2501.04052)  
**Code**: [https://github.com/yc2367/NVFP4-RaZeR](https://github.com/yc2367/NVFP4-RaZeR)  
**Area**: Model Compression  
**Keywords**: NVFP4 Quantization, Redundant Zero Remapping, Low-Precision Arithmetic, Block-wise Scaling, LLM Compression  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/razer_pushing_the_limits_of_nvfp4_quantization_with_redundant_zero_remapping/](https://en.papernotes.org/NeurIPS2026/model_compression/razer_pushing_the_limits_of_nvfp4_quantization_with_redundant_zero_remapping/)  

## TL;DR
RaZeR uncovers unused sign and exponent bits within FP8 block scaling factors to repurpose the redundant FP4 negative zero into adaptive high-accuracy special quantization values, reducing perplexity degradation by 31%~35% under identical memory footprint and co-designing high-performance GPU kernels with lightweight Tensor Core microarchitecture.

## Background & Motivation
As the parameter scale of large language models (LLMs) continues to grow, inference throughput is severely constrained by memory capacity and memory bandwidth bottlenecks. Low-bitwidth 4-bit quantization has become a key enabler for high-throughput model serving. In the evolutionary shift from standard integer INT4 to floating-point formats, the NVFP4 format supported natively by NVIDIA Blackwell GPUs—combining FP4-E2M1 elements with fine-grained 16-element FP8-E4M3 block scaling and tensor-level FP32 scaling—has proven markedly superior to traditional INT4 and earlier MXFP4 schemes due to its natural alignment with heavy-tailed tensor distributions.

However, NVFP4 still encounters fundamental representational constraints stemming from two structural redundancies. First, the standard FP4-E2M1 sign-magnitude representation inherently yields both positive zero ($+0$) and negative zero ($-0$), meaning one entire zero codeword is completely redundant and wastes 1 of the 16 scarce quantization levels. Second, the FP8 block scaling factor applied to each 16-value group is derived from the quotient of non-negative maxima, rendering its numerical value strictly positive and leaving its sign bit permanently idle. Furthermore, LLM weight tensors exhibit a tightly bounded dynamic range, showing high tolerance to reduced exponent bitwidth in block scaling factors.

The central challenge lies in harvesting these discarded redundant bits without introducing costly lookup tables or compromising the energy efficiency of native low-precision multiply-accumulate (MAC) units. **The core idea is to extract redundant sign and exponent bits from the FP8 block scaling factors as a zero-memory metadata channel, adaptively remap the redundant FP4 zero to hardware-friendly symmetric special values that bridge near-maximum representation gaps, and co-design efficient inference kernels alongside a native Tensor Core decoder.**

## Method

### Overall Architecture
RaZeR (Redundant Zero Remapping) builds directly on top of the two-level NVFP4 scaling hierarchy. Its end-to-end execution flow encompasses block scale format trimming, construction of a hardware-friendly special value (SV) candidate set, block-level minimum mean-squared error (MSE) remapping, and runtime low-precision decoded arithmetic.

The workflow begins by partitioning tensors into 16-element blocks and computing two-level scales. Next, the redundant bits of the block scaling factors are harvested to provide zero-memory metadata capacity (2 bits for weights, 1 bit for activations). During quantization, the redundant FP4 zero codeword is repurposed as the optimal special value chosen adaptively per block, expanding the representational dictionary while preserving strict 4-bit alignment. Finally, optimized Blackwell GPU kernels or a modified Tensor Core decoder perform on-the-fly reconstruction and low-precision MAC operations.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Floating-Point Tensor<br/>(Weights / Activations)"] --> B["Block Scale Redundancy Extraction<br/>Always-Positive Sign + Exponent Trimming"]
    B --> C["Hardware-Friendly Special Value Candidates<br/>0.5 Step Granularity + Symmetric Pairs (±5 etc.)"]
    C --> D["Block-level Adaptive Remapping<br/>Redundant Zero Replacement + MSE Minimization"]
    D --> E["RaZeR Co-Designed Inference Engine<br/>Auto-Tuned GPU Kernel / Custom Tensor Core"]
```

### Key Designs

**1. Block Scale Redundancy Extraction and Bit Repurposing: Zero-Memory Metadata Channel**
Addressing the bit underutilization in standard NVFP4 block scaling factors, RaZeR performs rigorous numerical representation analysis. The baseline FP8-E4M3 format comprises 1 sign bit $S$, 4 exponent bits $E$, and 3 mantissa bits $M$. Because the block scale factor $\Delta^{\text{FP8}}_i$ is evaluated by dividing the block-wise absolute maximum by the global tensor maximum, both operands are non-negative, ensuring that the scale factor is strictly positive. Consequently, the sign bit is permanently redundant, yielding an effective bitwidth of 7 bits. Furthermore, systematic empirical evaluation reveals that LLM weights possess small dynamic ranges and can tolerate aggressive exponent truncation: switching the weight scale format from E4M3 to E3M3 (6 bits total) incurs zero perplexity degradation across Llama-3 and Qwen-3 models. As a result, weight block scales safely free up 2 idle bits (sign bit plus the most significant exponent bit), providing $2^2=4$ special value selections per block with zero additional memory overhead. Conversely, because activations exhibit sharp, extreme outliers and degrade significantly under reduced exponent bits, RaZeR preserves the E4M3 format for activations, utilizing only the 1 idle sign bit to encode $2^1=2$ candidate special values per block.

**2. Redundant Zero Adaptive Remapping and Hardware-Friendly Special Values: Bridging Quantization Discontinuities**
While the FP4-E2M1 format formally represents 16 states, the coexistence of positive and negative zeros collapses its effective capacity to 15 discrete levels ($\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$). Remapping this redundant zero to arbitrary high-precision values (e.g., FP16/BF16) would require high-precision MAC units, forfeiting the area and energy advantages of FP4 hardware. To avoid this pitfall, RaZeR enforces strict hardware-compatibility constraints: all special values are constrained to integer multiples of 0.5 (matching the native FP4 step size), and candidate values are organized into additive inverse pairs (sharing magnitude offsets to minimize hardware decoding overhead). Curvature analysis of quantization errors demonstrates that because the gap between the two largest FP4 values ($\pm 4$ and $\pm 6$) spans an interval of 2.0, introducing $\pm 5$ places a grid point precisely at the midpoint, effectively smoothing extreme quantization truncation. For each 16-element block $X^{\text{Scaled}}_i$, RaZeR solves the minimum MSE objective:
$$v_i = \arg\min_{v \in V} \left\| \left\lfloor X^{\text{Scaled}}_i, Q^{\text{FP4}} \cup \{v\} \right\rceil - X^{\text{Scaled}}_i \right\|_2^2$$
where $V$ denotes the allowed special value set. Weights are searched offline; during online activation quantization, evaluating two candidate values and selecting the one with lower MSE incurs less than 2% of the overall quantizer runtime.

**3. RaZeR Co-Designed Inference Engine: Blackwell GPU Kernels and Custom Tensor Core Decoder**
To translate theoretical algorithmic improvements into measurable hardware throughput, RaZeR implements dual-track optimizations for existing and future platforms. For existing NVIDIA Blackwell GPUs under weight-only quantization (W4A16), RaZeR develops high-performance GEMM and GEMV kernels inspired by Marlin. The kernel employs a block size of 128, embedding the 2-bit selection metadata into the sign and exponent bits of an FP16 scale factor. To mitigate the reduction overhead caused by partitioning workloads across the large number of Streaming Multiprocessors (e.g., 188 SMs on RTX Pro 6000), an auto-tuning strategy caps the number of active SMs for small batch sizes, boosting inference throughput by up to 9.87%. For future hardware accelerators, RaZeR proposes a custom Tensor Core operating on 16-element SIMD blocks. Its weight decoder utilizes two 4-bit offset registers (encoding signed fixed-point offsets in $[-3.5, 3.5]$ with a step of 0.5), reconstructing magnitudes by adding the selected offset to base 6.0 and appending the sign bit. Logic synthesis in TSMC 28nm demonstrates that this decoder adds merely 0.37% total chip area and 1.35% power overhead over baseline NVFP4 hardware.

### A Worked Example
Consider quantizing a 16-element scaled weight block $X^{\text{Scaled}}_i$ containing values clustered near 5.2 and -4.8. Under standard NVFP4, these elements must round to 4.0 or 6.0 (incurring large errors of 1.2 and 0.8). Under RaZeR, the candidate special value set contains $\{\pm 5, \pm 8\}$. The optimizer determines that introducing $+5.0$ minimizes the block MSE. Consequently, the encoder sets the 2-bit scale metadata to select $+5.0$, and assigns the redundant FP4 negative zero codeword to elements closest to 5.0. At inference time, the Tensor Core decoder reads the 2-bit metadata, retrieves the corresponding offset register, combines it with the base value 6.0 to produce 5.0, and instantly substitutes 5.0 whenever a negative zero match occurs, executing low-precision MAC operations with substantially reduced distortion.

### Loss & Training
RaZeR operates within the post-training quantization (PTQ) paradigm without requiring fine-tuning or gradient backpropagation. Weight special value sets are identified offline via grid search on calibration sets (e.g., Llama models consistently favor $\pm 5, \pm 8$, while Qwen-3-8B adopts $\pm 5, \pm 7$ and Qwen-3-32B adopts $\pm 5, \pm 9$). Activation special values are statically configured to $\pm 5$ based on Pile calibration data, and dynamically selected per block at runtime via greedy MSE comparison.

## Key Experimental Results

### Main Results
The authors evaluate RaZeR across Llama-2, Llama-3, and Qwen-3 model families (ranging from 3B to 32B parameters) for 4-bit weight-only (W4A16) and weight-activation (W4A4) quantization. The table below presents Wikitext-2 and C4 perplexity scores (lower is better):

| Precision (W-A) | Method | Llama-2-7B (Wiki/C4) | Llama-3.1-8B (Wiki/C4) | Qwen-3-8B (Wiki/C4) | Qwen-3-32B (Wiki/C4) | All-Model Avg PPL |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 16-16 | FP16 Baseline | 5.47 / 6.97 | 6.24 / 8.96 | 9.73 / 13.30 | 7.61 / 10.78 | 9.35 |
| 4-16 | MXFP4 | 5.91 / 7.40 | 7.04 / 10.05 | 10.53 / 14.22 | 7.93 / 11.23 | 10.10 |
| 4-16 | NVFP4 (Native) | 5.63 / 7.15 | 6.63 / 9.48 | 9.92 / 13.55 | 7.87 / 10.98 | 9.61 |
| 4-16 | AWQ | 5.60 / 7.11 | 6.62 / 9.45 | 9.96 / 13.60 | 7.78 / 10.97 | 9.70 |
| 4-16 | FourOverSix | 5.61 / 7.14 | 6.60 / 9.42 | 9.89 / 13.54 | 7.80 / 11.04 | 9.59 |
| 4-16 | **RaZeR (Ours)** | **5.57 / 7.09** | **6.50 / 9.29** | **9.75 / 13.46** | **7.74 / 10.89** | **9.52** |
| 4-4 | MXFP4 | 7.01 / 8.67 | 8.29 / 11.65 | 11.84 / 15.77 | 8.49 / 11.87 | 11.38 |
| 4-4 | NVFP4 (Native) | 5.77 / 7.29 | 6.95 / 9.94 | 10.05 / 13.75 | 7.99 / 11.14 | 9.83 |
| 4-4 | BlockDialect | 5.76 / 7.27 | 6.89 / 9.87 | 10.34 / 13.99 | 7.92 / 11.12 | 10.13 |
| 4-4 | MR-GPTQ | 5.74 / 7.25 | 6.89 / 9.92 | 10.26 / 13.85 | 7.87 / 11.09 | 9.88 |
| 4-4 | FourOverSix | 5.72 / 7.25 | 6.88 / 9.83 | 10.00 / 13.73 | 7.91 / 11.14 | 9.78 |
| 4-4 | **RaZeR (Ours)** | **5.66 / 7.19** | **6.74 / 9.63** | **9.83 / 13.60** | **7.84 / 11.02** | **9.68** |

### Ablation Study
To isolate the individual benefits of remapping weights and activations, the authors conduct step-by-step ablations on the Llama family (Table 6 in the paper):

| Weight - Activation Format | Llama-2-7B (Wiki/C4) | Llama-2-13B (Wiki/C4) | Llama-3.1-8B (Wiki/C4) | Llama-3.2-3B (Wiki/C4) | Configuration Analysis |
| :--- | :--- | :--- | :--- | :--- | :--- |
| NVFP4 - NVFP4 | 5.77 / 7.29 | 5.07 / 6.66 | 6.95 / 9.94 | 8.60 / 11.65 | Native baseline without remapping |
| 4over6 - 4over6 | 5.72 / 7.25 | 5.06 / 6.63 | 6.88 / 9.83 | 8.53 / 11.53 | Prior SOTA adaptive scaling |
| RaZeR - NVFP4 | 5.73 / 7.25 | 5.05 / 6.63 | 6.87 / 9.82 | 8.53 / 11.52 | Weight-only RaZeR (outperforms 4over6) |
| NVFP4 - RaZeR | 5.69 / 7.22 | 5.05 / 6.62 | 6.80 / 9.73 | 8.46 / 11.38 | Activation-only RaZeR (matches/exceeds 4over6) |
| **RaZeR - RaZeR** | **5.66 / 7.19** | **5.01 / 6.59** | **6.74 / 9.63** | **8.37 / 11.27** | Dual-sided integration (lowest PPL) |

Hardware cost synthesis under TSMC 28nm (Table 9) shows that the baseline NVFP4 Tensor Core requires $2.319 \times 10^5\,\mu\text{m}^2$ area and $41.4\,\text{mW}$ power, whereas the RaZeR Tensor Core consumes $2.405 \times 10^5\,\mu\text{m}^2$ area and $47.0\,\text{mW}$ power. The decoder adds merely $810\,\mu\text{m}^2$, translating to an estimated chip-level area overhead of just 0.37%.

### Key Findings
- **Substantial Reduction in Perplexity Loss**: Relative to native NVFP4, RaZeR reduces average perplexity degradation by 34.6% and 31.2% under W4A16 and W4A4, respectively; compared to FourOverSix, it cuts degradation by 29.2% and 23.3%.
- **Marked Gains on Complex Reasoning**: On GSM8K math reasoning with Llama-3.1-8B (Table 5), RaZeR achieves 82.64% under W4A4, significantly outperforming native NVFP4 (77.71%, +4.93%) and FourOverSix (78.17%, +4.47%), confirming that bridging near-maximum quantization gaps is essential for complex logic.
- **Robustness to Larger Block Sizes**: When scaling block size up to 32, 64, and 128 (Table 7), FourOverSix loses its advantage because scaling to $[-4, 4]$ discards two representable values, while RaZeR maintains consistent performance gains across all block sizes.

## Highlights & Insights
- **Ingenious Exploitation of Representation Slack**: Rather than inventing new bitwidths, the paper extracts zero-cost metadata by recognizing that scale factors are algebraically positive and weights tolerate exponent truncation, achieving a true "free lunch."
- **Strict Adherence to Hardware Granularity**: By restricting special values to multiples of 0.5 in symmetric pairs, RaZeR avoids expensive FP16/BF16 lookup table overhead, preserving low-precision MAC efficiency with minimal logic additions.
- **Orthogonal Synergy with Advanced Quantization**: RaZeR smoothly combines with AWQ channel protection and extends to joint 4-bit KV-cache quantization, demonstrating broad applicability across LLM compression pipelines.

## Limitations & Future Work
- **Lack of Native Silicon Execution on Current GPUs**: Because current Blackwell Tensor Cores hardwire the native NVFP4 specification, fully exploiting W4A4 MAC efficiency currently requires future microarchitecture updates, while today's GPUs rely on dequantized W4A16 execution or two-pass emulation.
- **Runtime Activation Selection Overhead**: Dynamic evaluation of two candidate special values incurs approximately 2% runtime in the quantizer, which may introduce minor latency overhead during ultra-low-latency prefill workloads.
- **Future Directions**: Exploring deeper combinations with orthogonal transformation techniques (e.g., Hadamard rotations, SpinQuant) to further tame activation outliers prior to remapping.

## Related Work & Insights
- **vs NVFP4 / MXFP4**: MXFP4 uses 32-element blocks with coarse E8M0 scaling; NVFP4 uses 16-element blocks with FP8 scaling but wastes the negative zero and scale sign bit. RaZeR maintains identical memory footprint while expanding valid states from 15 to 16, directly improving quantization resolution.
- **vs FourOverSix**: FourOverSix adaptively restricts the range between $[-6, 6]$ and $[-4, 4]$, which fails at larger block sizes; RaZeR inserts missing levels directly into the quantization grid, maintaining robustness regardless of block granularity.
- **vs NF4 / SqueezeLLM**: NF4 and SqueezeLLM require FP16/BF16 lookup tables or sparse outlier matrices that incur heavy arithmetic overhead; RaZeR adheres to fixed-point offset decoders, preserving the low silicon area and energy benefits of 4-bit hardware.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant identification of algebraic and format-level redundancies to unlock zero-overhead precision gains.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across 8 models, perplexity, zero-shot benchmarks, GSM8K reasoning, GPU kernel speedups, and 28nm ASIC synthesis.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive narrative, lucid motivation, and clear trade-off analyses between software algorithms and hardware overhead.
- Value: ⭐⭐⭐⭐⭐ Offers crucial guidance for next-generation low-precision numerical standards and AI accelerator architecture.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] The Unseen Frontier: Pushing the Limits of LLM Sparsity with Surrogate-Free ADMM](../../ICLR2026/model_compression/the_unseen_frontier_pushing_the_limits_of_llm_sparsity_with_surrogate-free_admm.md)
- [\[NeurIPS 2026\] Scalable Distributed Stochastic Optimization via Bidirectional Compression: Beyond Pessimistic Limits](https://en.papernotes.org/NeurIPS2026/model_compression/scalable_distributed_stochastic_optimization_via_bidirectional_compression_beyon/)
- [\[ICLR 2026\] LogART: Pushing the Limit of Efficient Logarithmic Post-Training Quantization](../../ICLR2026/model_compression/logart_pushing_the_limit_of_efficient_logarithmic_post-training_quantization.md)
- [\[NeurIPS 2026\] ReSET: Accurate Latency-Critical NVFP4 Reasoning via Step-Aware Temperature Scaling](https://en.papernotes.org/NeurIPS2026/model_compression/reset_accurate_latency-critical_nvfp4_reasoning_via_step-aware_temperature_scali/)
- [\[NeurIPS 2026\] POP: Online Structural Pruning Enables Efficient Inference of Large Foundation Models](https://en.papernotes.org/NeurIPS2026/model_compression/pop_online_structural_pruning_enables_efficient_inference_of_large_foundation_mo/)

</div>

<!-- RELATED:END -->
