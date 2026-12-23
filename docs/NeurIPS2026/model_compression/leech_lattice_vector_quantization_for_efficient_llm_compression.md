---
title: >-
  [Paper Note] Leech Lattice Vector Quantization for Efficient LLM Compression
description: >-
  [NeurIPS 2026][Model Compression][Lattice Vector Quantization] Presents LLVQ, a codebook-free 24-dimensional Leech lattice vector quantization framework with multi-shell angular search, invertible indexing, and Spherical GPTQ for ultra-low 2-bit LLM compression.
tags:
  - NeurIPS 2026
  - Model Compression
  - Vector Quantization
  - Leech Lattice
  - Post-Training Quantization
date: 2026-10-30
content_hash: 0219a469b6f92152
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/leech_lattice_vector_quantization_for_efficient_llm_compression/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/leech_lattice_vector_quantization_for_efficient_llm_compression/) for clean math rendering, diagrams, and cross-venue search.

# Leech Lattice Vector Quantization for Efficient LLM Compression

**Conference**: NeurIPS 2026  
**arXiv**: [2603.11021](https://arxiv.org/abs/2603.11021)  
**OpenReview**: [https://openreview.net/forum?id=tRi401SBRQ](https://openreview.net/forum?id=tRi401SBRQ)  
**Area**: Model Compression  
**Keywords**: LLM Quantization, Vector Quantization, Leech Lattice, Spherical Code, Post-Training Quantization  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/leech_lattice_vector_quantization_for_efficient_llm_compression/](https://en.papernotes.org/NeurIPS2026/model_compression/leech_lattice_vector_quantization_for_efficient_llm_compression/)  

## TL;DR
This paper introduces LLVQ, a codebook-free vector quantization framework using the 24-dimensional Leech lattice with multi-shell angular search, invertible Golay-based indexing, and norm-preserving Spherical GPTQ, establishing new SOTA at 2 bits per weight while enabling rotation-free PTQ.

## Background & Motivation
Aggressive post-training quantization (PTQ) to ultra-low bitrates like 2 bits per weight (BPW) is paramount for deploying large language models under stringent memory and memory-bandwidth constraints. Traditional scalar quantization maps each weight independently to discrete values; however, classical rate-distortion theory establishes that memoryless scalar mappings are fundamentally bounded and suboptimal compared to block coding. Even for independent and identically distributed Gaussian sources, joint block coding strictly dominates scalar quantization across rate-distortion frontiers. Consequently, scalar PTQ baselines inevitably suffer severe perplexity degradation and cognitive collapse when pushed down to 2-bit precision.

Vector quantization (VQ) circumvents these Shannon limits by grouping weights into multi-dimensional vectors and quantizing them jointly. Yet, naive unstructured VQ must store explicit codebooks whose memory footprint and nearest-neighbor search complexity scale exponentially with dimensionality, effectively restricting practical applications to low dimensions ($d \le 4$). Recent breakthroughs utilize structured lattices to avoid codebook storage, such as QuIP# operating on the 8-dimensional $E_8$ lattice. Nevertheless, mathematics tells us that the densest sphere packing and kissing number in Euclidean space known in dimensions up to 24 are realized by the remarkable 24-dimensional Leech lattice $\Lambda_{24}$. Classic lattice-search algorithms (e.g., Adoul & Barth) were strictly confined to single-shell geometries and lacked invertible integer indexing mechanisms, rendering them unsuitable for multi-shell shape-gain compression on modern LLM weight distributions.

This paper tackles this gap by turning the exceptional geometric packing and spherical uniformity of the Leech lattice into a practical compression engine. **The core idea is to construct an invertible algebraic indexing scheme over the extended binary Golay code hierarchy, extend nearest-neighbor search to multi-shell angular space for shape-gain quantization, and introduce Spherical GPTQ as a norm-preserving retraction onto hyperspheres to eliminate the necessity of online Hadamard rotation transforms.**

## Method

### Overall Architecture
LLVQ partitions the weight matrices of each transformer linear layer along the input channel dimension into 24-dimensional blocks. Each block is quantized against a dense spherical code formed by normalizing the cumulative union of Leech lattice shells. For shape-gain quantization, vector directions are mapped to the nearest Leech lattice point under maximum cosine similarity, while magnitudes are encoded via scalar gain quantization. Crucially, during greedy GPTQ block updates, the quantized block is retracted back onto the constant-norm hypersphere matching the unquantized block norm; the resulting angular error is propagated to unquantized columns via the Cholesky factor of the inverse Hessian matrix. Finally, coordinates are encoded into bitstrings via an invertible bijective indexer and reconstructed on the fly during inference through a fused CUDA kernel.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Weight Block W & Hessian H<br/>24-dimensional channel partitioning"] --> B["Multi-Shell Angular Search<br/>Union-of-shells spherical code matching"]
    B --> C["Algebraic Hierarchical Bijective Indexing<br/>Shell-Class-Local Golay coset mapping"]
    C --> D["Spherical GPTQ Curvature Feedback<br/>Constant-norm retraction error propagation"]
    D --> E["GPU Fused Dequantization Kernel<br/>Bitstring unflattening & fused matvec"]
```

### Key Designs

**1. Multi-Shell Angular Search: Scaling Beyond Single-Shell Bitrate Ceilings**
Prior exact nearest-neighbor search routines for the Leech lattice were restricted to a single shell where Euclidean distance and inner product rankings are identical due to fixed candidate norms. However, the first Leech shell only contains 196,560 points (0.75 bit/dim), which is insufficient for 2-bit quantization. LLVQ generalizes the search to cumulative unions of shells $\Lambda_{24}(M) = \bigcup_{m=2}^{M}\text{Shell}(m)$ up to squared norm $2M$. Across multiple shells with varying norms, Euclidean and angular rankings diverge; for directional shape-gain quantization, LLVQ normalizes both the target vector and lattice candidates $\hat{\mathbf{x}}=\mathbf{x}/\|\mathbf{x}\|_2, \hat{\mathbf{v}}=\mathbf{v}/\|\mathbf{v}\|_2$, and maximizes the inner product $\langle\hat{\mathbf{x}}, \hat{\mathbf{v}}\rangle$. Empirical evaluations verify that normalizing a cumulative union of shells yields substantially lower angular distortion per bit than relying on isolated single shells.

**2. Algebraic Hierarchical Bijective Indexing: Codebook-Free Reversible Compression**
To represent lattice vectors as compact bitstrings without materializing astronomical codebooks in memory, LLVQ introduces an invertible indexing mechanism aligned with the Leech lattice coset decomposition under the extended binary Golay code $\mathcal{G}_{24}$ (4,096 codewords). The global index is linearized across three structural tiers: first, the shell index is resolved via cumulative point count offsets; second, within each shell, classes defined by canonical leader multisets and parity conditions are indexed contiguously; third, intra-class degrees of freedom are unflattened via successive integer division and modulo operations:
$$r = I_{\text{class}} \bmod A, \quad I' = \lfloor I_{\text{class}} / A \rfloor, \quad s = I' \bmod 2^B, \quad I'' = \lfloor I' / 2^B \rfloor$$
Here, $r$ selects the Golay refinement codeword, $s$ indexes the admissible sign configuration satisfying the mod-8 sum constraint, and $I''$ encodes the permutation rank of the canonical leader coordinates, realizing exact bijection without table storage.

**3. Spherical GPTQ: Hyperspherical Retraction and Rotation-Free PTQ**
In shape-gain quantization, vector magnitude and direction are factored apart. When combining shape-gain quantization with second-order GPTQ error feedback, naive Euclidean GPTQ updates suffer from severe radial norm drift across greedy sequential steps, creating extreme vulnerability to activation outliers. LLVQ reinterprets the standard shape-gain norm-reset step geometrically as a retraction $\Pi_{\|\mathbf{w}\|}$ onto a product of constant-norm spheres:
$$\hat{\mathbf{w}} = \Pi_{\|\mathbf{w}\|}(\tilde{\mathbf{w}}) := \frac{\|\mathbf{w}\|_2}{\|\tilde{\mathbf{w}}\|_2}\tilde{\mathbf{w}}$$
By computing residual errors $\mathbf{E} = \mathbf{w} - \hat{\mathbf{w}}$ using retracted candidates and propagating them through the inverse Hessian Cholesky factor $\mathbf{U} = \text{chol}(\mathbf{H}^{-1})^\top$, GPTQ operates primarily in the tangent space of directions. Because the 24-dimensional Leech spherical code provides remarkably low angular distortion, radial error is eliminated at each step, allowing LLVQ to achieve competitive performance even without input/output randomized Hadamard rotations.

**4. GPU Fused Dequantization Kernel: Memory-Efficient Fast Inference**
To address the memory bandwidth bottleneck in LLM autoregressive token generation, LLVQ bypasses global memory materialization of FP16 weight matrices. The dequantization pipeline consists strictly of small static prefix-sum tables, integer division, modulo operations, and Golay bit-manipulations. LLVQ encapsulates these operations into a fused CUDA kernel where thread blocks decode 24-dimensional lattice coordinates directly inside GPU registers and immediately perform dot products with activation vectors, achieving a $1.36\times$ to $1.48\times$ speedup over standard FP16 matrix-vector baselines.

## Key Experimental Results

### Main Results
LLVQ is thoroughly benchmarked against scalar baselines (Quarot/GPTQ) and high-dimensional vector quantization schemes (QuIP#, QTIP) across multiple model families at 2 bits per weight:

| Dataset / Model | Metric | LLVQ (Shape-Gain) [Ours] | QuIP# / E8P12 [Prev. SOTA] | QTIP (3INST) | Gain / Advantage |
|---|---|---|---|---|---|
| Llama-2 7B (No FT, 2-bit) | Wiki-2 PPL ↓ | **6.83** | 7.96 | 7.28 | -1.13 PPL |
| Llama-2 7B (No FT, 2-bit) | MMLU ↑ | **34.9** | 30.5 | 34.2 | +4.4% |
| Llama-2 7B (No FT, 2-bit) | CSR ↑ | **64.6** | 61.4 | 63.0 | +3.2% |
| Llama-3 8B (No FT, 2-bit) | Wiki-2 PPL ↓ | **9.35** | 12.25 | 9.59 | -2.90 PPL |
| Llama-3 8B (No FT, 2-bit) | MMLU ↑ | **48.7** | 40.5 | 50.1 | +8.2% vs QuIP# |
| Llama-3 8B (No FT, 2-bit) | CSR ↑ | **66.4** | 62.0 | 66.4 | +4.4% vs QuIP# |
| Ministral-3 8B (No FT, 2-bit) | Wiki-2 PPL ↓ | **8.56** | 10.83 | 8.96 | -2.27 PPL |
| Ministral-3 8B (No FT, 2-bit) | MMLU ↑ | **56.6** | 49.6 | 55.0 | +7.0% |
| Qwen-3 8B (No FT, 2-bit) | Wiki-2 PPL ↓ | **10.82** | 12.80 | 11.17 | -1.98 PPL |
| Llama-2 7B (With FT, 2-bit) | Wiki-2 PPL ↓ | **5.48** | 5.73 | 5.50 | -0.25 PPL |

### Ablation Study

**1. Shannon Limit Retention on Gaussian Sources at 2 bits/dim**
Evaluating empirical distortion and information retention rate ($\text{Ret} = \widehat{\text{SQNR}} / \text{SQNR}^* \times 100\%$) against the theoretical Shannon bound on $\mathcal{N}(0, 1)$ data:

| Config | Dim | $\widehat{\text{MSE}}$ ↓ | $\widehat{\text{SQNR}}$ (bits) ↑ | Ret (%) ↑ | Note |
|---|---|---|---|---|---|
| Uniform Quantization | 1 | 0.150 | 1.37 | 69.0% | Severe scalar bound limitation |
| Lloyd-Max Quantizer | 1 | 0.120 | 1.53 | 77.0% | Optimal 1D scalar quantizer |
| E8 (cubic) Lattice | 8 | 0.103 | 1.64 | 82.0% | Foundation of QuIP# |
| LLVQ [Spherical Shaping] (Ours) | 24 | 0.084 | 1.79 | 89.4% | Multi-shell ball-cut lattice |
| LLVQ [Shape-Gain] (Ours) | 24 | **0.078** | **1.84** | **92.1%** | Approaching Shannon limit (2.0) |
| Theoretical Shannon Limit | - | 0.0625 | 2.00 | 100.0% | Upper bound |

**2. Hadamard Rotation Sensitivity & Rotation-Free PTQ (Llama-2 7B, 2-bit, No FT)**
Assessing robustness across varying Hadamard rotation regimes:

| Config | Hadamard Rotation | Correction Scheme | Wiki-2 PPL ↓ | MMLU ↑ | CSR ↑ | Note |
|---|---|---|---|---|---|---|
| Integer GPTQ (1D) | No Rotation | Standard GPTQ | 3411.6 | 26.6 | 39.7 | Catastrophic collapse |
| Integer Quarot (1D) | Input + Output | Standard GPTQ | 37.83 | 26.1 | 48.4 | Heavily rotation-dependent |
| E8P (QuIP#, 8D) | No Rotation | Standard GPTQ | 105.98 | 24.8 | 44.9 | Severe degradation without rotation |
| E8P (QuIP#, 8D) | Input + Output | Standard GPTQ | 7.96 | 30.5 | 61.4 | Baseline production setup |
| LLVQ [Shape-Gain] (Ours) | No Rotation | Spherical GPTQ | **7.27** | 29.8 | 61.5 | Strong rotation-free performance |
| LLVQ [Shape-Gain] (Ours) | Input Only | Spherical GPTQ | 6.90 | 36.0 | 63.6 | Offline-fused input transform |
| LLVQ [Shape-Gain] (Ours) | Input + Output | Spherical GPTQ | **6.83** | **34.9** | **64.6** | Overall best performance |

### Key Findings
- **Shape-Gain Superiority**: Allocating 1~2 bits to scalar gain quantization and the remaining budget to 24-dimensional Leech lattice spherical directions achieves 92.1% Shannon retention, outperforming purely Euclidean spherical cuts.
- **Hadamard-Free Feasibility**: While scalar and 8D lattice methods experience severe perplexity explosion without rotations (PPL 3411.6 and 105.98 respectively), LLVQ with Spherical GPTQ maintains a remarkable 7.27 PPL without any rotation transforms, paving the way for low-latency rotation-free deployment.
- **PTQ Competitiveness Without Tuning**: LLVQ without any fine-tuning outperforms previous methods even when those baselines were enhanced with end-to-end or layer-wise fine-tuning.

## Highlights & Insights
- **Harmonizing 24D Mathematics with Practical Compression**: By mapping the algebraic coset symmetries of the extended Golay code to hierarchical index arithmetic, the paper successfully harnesses the highest-dimensional optimal lattice known in mathematics without materializing codebooks.
- **Geometric Insight of Spherical GPTQ**: Demonstrating that resetting block scales under shape-gain quantization corresponds to a Riemannian retraction onto hyperspheres explains why error propagation no longer triggers radial runaway, providing a principled foundation for rotation-free PTQ.
- **Fused Kernel for Memory-Bound Inference**: The decoding scheme relies exclusively on integer arithmetic and small table scans, enabling registers-only execution on GPUs and achieving $1.36\times$ to $1.48\times$ wall-clock speedups over unquantized FP16 baselines.

## Limitations & Future Work
- **Dequantization Arithmetic Complexity**: While free of memory lookup overheads, the multi-stage integer division and modulo operations introduce non-trivial arithmetic instructions that require dedicated low-level assembly optimization on specialized hardware.
- **Local Layer-Decoupled Curvature Approximations**: The current Hessian formulation treats layers independently and omits cross-layer error cascade effects; extending Leech quantization with global Hessian curvature or joint optimization remains an open frontier.
- **Extension to Activation Quantization**: LLVQ is currently formulated for weight-only quantization. Adapting the 24-dimensional lattice structure to joint weight-activation (W2A4 / W4A4) settings presents significant opportunities and challenges.

## Related Work & Insights
- **vs QuIP# (Tseng et al., 2024a)**: QuIP# operates in 8 dimensions using the $E_8$ lattice and depends strictly on double-sided Hadamard rotations. LLVQ advances to 24 dimensions with higher packing density and uses Spherical GPTQ to achieve strong rotation-free PTQ.
- **vs QTIP (Tseng et al., 2024b)**: QTIP leverages trellis-based quantization. LLVQ utilizes the rigid, analytically structured Leech lattice, avoiding Viterbi-style sequential decoding and yielding superior rate-distortion performance.
- **vs GPTVQ (Van Baalen et al., 2024)**: GPTVQ uses unstructured VQ with explicit codebook tables, restricted to small vector dimensions ($d \le 4$). LLVQ eliminates explicit codebook storage via algebraic coset indexing, scaling seamlessly to 24 dimensions.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic integration of the 24-dimensional Leech lattice into LLM quantization, accompanied by an invertible indexer and Spherical GPTQ.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation spanning Shannon information retention, diverse LLM architectures, ablation of rotation dependencies, and fused CUDA benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically rigorous, clear geometric insights, and detailed algorithmic characterization.
- Value: ⭐⭐⭐⭐⭐ Provides an impactful theoretical and practical blueprint for ultra-low-bitrate (2-bit) LLM compression.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Block Sphere Vector Quantization](https://en.papernotes.org/NeurIPS2026/model_compression/block_sphere_vector_quantization/)
- [\[NeurIPS 2025\] Learning Grouped Lattice Vector Quantizers for Low-Bit LLM Compression](../../NeurIPS2025/model_compression/learning_grouped_lattice_vector_quantizers_for_low-bit_llm_compression.md)
- [\[NeurIPS 2026\] StableVQ: Practical Guidelines for Stable Vector-Quantized Tokenizer Training](https://en.papernotes.org/NeurIPS2026/model_compression/stablevq_practical_guidelines_for_stable_vector-quantized_tokenizer_training/)
- [\[ICML 2026\] UniSVQ: 2-bit Unified Scalar-Vector Quantization](../../ICML2026/model_compression/unisvq_2-bit_unified_scalar-vector_quantization.md)
- [\[NeurIPS 2026\] MoBiQuant: Mixture-of-Bits Quantization for Token-Adaptive Any-Precision LLM](https://en.papernotes.org/NeurIPS2026/model_compression/mobiquant_mixture-of-bits_quantization_for_token-adaptive_any-precision_llm/)

</div>

<!-- RELATED:END -->
