---
title: >-
  [Paper Note] PATCH: Learnable Tile-Level Hybrid Sparsity for LLMs
description: >-
  [NeurIPS 2026][Model Compression][2:4 Sparsity] PATCH introduces a learnable tile-level hybrid sparsity framework enabling continuous 0%–50% sparsity ratios with 1.18x–1.38x real GPU speedup.
tags:
  - NeurIPS 2026
  - Model Compression
  - LLM Pruning
  - Hybrid Sparsity
  - 2:4 Sparsity
date: 2026-10-26
content_hash: e8fe7a429c385b10
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/patch_learnable_tile-level_hybrid_sparsity_for_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/patch_learnable_tile-level_hybrid_sparsity_for_llms/) for clean math rendering, diagrams, and cross-venue search.

# PATCH: Learnable Tile-Level Hybrid Sparsity for LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2509.23410](https://arxiv.org/abs/2509.23410)  
**Code**: [https://github.com/Paramathic/patch](https://github.com/Paramathic/patch)  
**Area**: Model Compression  
**Keywords**: LLM Pruning, Hybrid Sparsity, Tile-Level Sparsity, 2:4 Semi-Structured Sparsity, Hardware-Accelerated Inference  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/patch_learnable_tile-level_hybrid_sparsity_for_llms/](https://en.papernotes.org/NeurIPS2026/model_compression/patch_learnable_tile-level_hybrid_sparsity_for_llms/)  

## TL;DR
PATCH introduces a learnable tile-level hybrid sparsity framework that partitions weight matrices into hardware-friendly tiles and learns to assign each tile as either dense or 2:4 sparse via Gumbel-Softmax optimization over frozen weights, enabling continuous 0%–50% global sparsity ratios and achieving 1.18×–1.38× measured end-to-end inference speedups.

## Background & Motivation
As large language models (LLMs) scale to billions or hundreds of billions of parameters, their prohibitive memory footprint and computational requirements pose severe bottlenecks during inference deployment. Model pruning stands as a primary pillar of model compression alongside quantization and low-rank approximation, yet existing pruning paradigms suffer from a persistent tension between accuracy retention and hardware acceleration. Unstructured sparsity allows nonzero weights to appear anywhere, preserving model accuracy via flexible budget allocation, but its irregular memory access patterns fail to deliver real-world wall-clock speedups on modern GPUs. In contrast, semi-structured 2:4 sparsity receives native acceleration on NVIDIA and AMD Tensor Cores, but rigidly enforces that two out of every four consecutive elements must be pruned—imposing an inflexible 50% sparsity budget that induces substantial accuracy degradation under one-shot pruning algorithms (e.g., Wanda, SparseGPT, Thanos, ProxSparse) and even learnable mask formulations like MaskLLM.

Crucially, modern transformer architectures exhibit highly non-uniform sensitivity across their depth and sub-modules. Theoretical and empirical studies show that allocating sparsity non-uniformly across layers is essential to preserving complex model reasoning. However, standard 2:4 semi-structured pruning enforces a uniform, rigid 50% reduction across all layers, preventing critical layers from retaining the necessary capacity. Existing non-uniform allocation frameworks almost exclusively target unstructured sparsity, failing to translate their accuracy gains into practical inference acceleration.

To bridge this fundamental divide, this work investigates whether one can reconcile hardware-accelerated structured sparsity with non-uniform, adaptive budget allocation. Rather than treating an entire weight matrix as uniformly 2:4 sparse, the matrix can be partitioned into hardware-friendly two-dimensional tiles, allowing each tile to decide whether to remain dense (0% sparsity) or follow the 2:4 pattern (50% sparsity). **Core idea: partition LLM weight matrices into hardware-friendly tiles, jointly optimize continuous tile-level dense/sparse assignments and fine-grained 2:4 patterns via end-to-end differentiable Gumbel-Softmax sampling over frozen weights, and compile the resulting hybrid masks using the STOICC compiler to realize continuous 0%–50% sparsity with practical end-to-end inference acceleration.**

## Method

### Overall Architecture
PATCH operates directly on pre-trained LLMs while keeping all underlying weight matrices completely frozen, learning only lightweight mask selection distribution parameters via backpropagation on a text corpus. The input comprises the model's prunable linear weights and a target global density $\rho$; the output is a binary tile-level hybrid mask alongside the pruned model. The pipeline consists of four coordinated components: tile-level differentiable state sampling, fine-grained 2:4 candidate pattern relaxation, hierarchical soft-mask interpolation, and target-sparsity-guided regularization. After convergence, the discrete hybrid masks are compiled into accelerated execution kernels via the STOICC compiler backend.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Pretrained Weights W<br/>Set Target Global Density ρ"] --> B["Tile-Level Differentiable State Sampling<br/>P_tile samples soft tile mask via Gumbel-Softmax"]
    A --> C["Fine-Grained 2:4 Candidate Pattern Generation<br/>P_2:4 interpolates soft 2:4 mask over 6 configurations"]
    B --> D["Hierarchical Dual-Mask Interpolation<br/>M_soft = M_tile + (1 - M_tile) ⊙ M_2:4"]
    C --> D
    D --> E["Target-Sparsity Guided Training<br/>LM Loss + Global Density Penalty + Weight Norm Regularization"]
    E --> F["Binarization & STOICC Compilation<br/>Deploy hardware-friendly hybrid Dense/2:4 kernels"]
```

### Key Designs

**1. Tile-Level Differentiable State Sampling: Continuous Optimization over Combinatorial Block Assignments**
To avoid combinatorial explosion when searching for optimal tile configurations across billions of parameters, PATCH partitions each weight matrix $\bm{W} \in \mathbb{R}^{d_1 \times d_2}$ into regular tiles of size $b_1 \times b_2$ (default $128 \times 128$). Each tile is associated with a single learnable scalar logit within $\bm{P}_{\text{tile}} \in \mathbb{R}^{\frac{d_1}{b_1} \times \frac{d_2}{b_2}}$, representing the unnormalized preference for keeping that block dense. To construct a differentiable two-way choice between dense and sparse states, a fixed zero logit is concatenated to form $[\bm{P}_{\text{tile}}, 0]$. Sampling is performed using the Gumbel-Softmax relaxation with temperature $\tau$ and scaling factor $\kappa$:

$$\tilde{\bm{M}}_{\text{tile}} = \mathrm{GS}([\bm{P}_{\text{tile}}, 0]; \tau, \kappa)_{:,:,0} \otimes \mathbf{1}_{b_1 \times b_2}$$

where $\mathbf{1}_{b_1 \times b_2}$ is an all-ones matrix and $\otimes$ denotes the Kronecker product. Broadcasting the dense probability across all elements within each tile ensures that every element within a tile receives an identical mask multiplier, seamlessly preserving block structure during training.

**2. Hierarchical Dual-Mask Interpolation: Unifying Macro Tile Decisions with Micro 2:4 Patterns**
To accommodate both dense computations and 2:4 semi-structured patterns within the same matrix, PATCH couples the tile-level mask with fine-grained 2:4 patterns. Following MaskLLM, each group of four consecutive weights is parameterized by a 6-dimensional categorical logit vector $\bm{P}_{\text{2:4}} \in \mathbb{R}^{\frac{d_1 d_2}{4} \times 6}$ over the six possible 2:4 binary configurations $\bm{S} \in \mathbb{R}^{6 \times 4}$, yielding the soft 2:4 mask $\tilde{\bm{M}}_{\text{2:4}}$. PATCH then performs an element-wise convex combination between the macro tile mask and micro 2:4 mask:

$$\tilde{\bm{M}} = \tilde{\bm{M}}_{\text{tile}} + (1 - \tilde{\bm{M}}_{\text{tile}}) \odot \tilde{\bm{M}}_{\text{2:4}}$$

This formulation guarantees smooth gradient propagation across both granularities: as $\tilde{\bm{M}}_{\text{tile}}$ approaches 1, the tile behaves as dense and bypasses the noise of 2:4 candidate selection; as $\tilde{\bm{M}}_{\text{tile}}$ approaches 0, the tile transitions cleanly into 2:4 semi-structured sparsity. For resource-constrained setups where memory cannot support joint parameter optimization (e.g., an 8B model on a single 80GB GPU), PATCH provides PATCHTile, which freezes $\tilde{\bm{M}}_{\text{2:4}}$ to a fixed binary mask from SparseGPT or MaskLLM and trains only the compact $\bm{P}_{\text{tile}}$ parameters.

**3. Target-Sparsity Guided Training: Adaptive Non-Uniform Allocation across Depth**
Standard regularization techniques like weight decay produce unpredictable, stochastic pruning ratios. PATCH introduces an explicit global sparsity penalty that enforces convergence toward a precise target global density $\rho$, formulating the complete training objective across all prunable layers $i$ as:

$$\mathcal{L} = \mathcal{L}_{LM}\left(x; \{\tilde{\bm{M}}_{i} \odot \bm{W}_{i}\}_{i}\right) + \lambda_{1} \left\lvert \frac{\sum_{i} \|\tilde{\bm{M}}_{i}\|_{1}}{\sum_{i} \|\bm{W}_{i}\|_{0}} - \rho \right\rvert - \lambda_{2} \frac{\sum_{i} \|\tilde{\bm{M}}_{i} \odot \bm{W}_{i}\|_{2}^{2}}{\sum_{i} \|\bm{W}_{i}\|_{2}^{2}}$$

The term weighted by $\lambda_1$ computes the discrepancy between total retained weights across all layers and the global density target $\rho$, naturally encouraging the model to prune redundant layers more aggressively while safeguarding sensitive layers with dense tiles. The third term weighted by $\lambda_2$ encourages larger retained weight magnitudes. Throughout training, temperature $\tau_t$ anneals downward while $\kappa_t$ scales upward, driving the soft probabilities toward crisp binary decisions.

**4. Co-Design with the STOICC Hybrid Sparse-Dense Compiler**
Standard vendor libraries cannot accelerate GEMM kernels containing heterogeneous mixtures of dense and 2:4 sparse tiles within a single matrix. PATCH overcomes this deployment bottleneck by pairing with the STOICC compiler, an extension of OpenAI Triton for hybrid tile-level sparsity. STOICC maps the $128 \times 128$ mask tiles to autotuned execution tiles (e.g., $128 \times 64$, $64 \times 128$, or $64 \times 64$). Because the decoding stage of autoregressive generation represents the primary latency bottleneck, STOICC first autotunes execution tile dimensions for single-token decoding, and then reuses those optimal block sizes during the prefill phase, unlocking practical end-to-end speedups across varied batch sizes and sequence lengths.

### A Worked Example
Consider an MLP projection matrix $\bm{W} \in \mathbb{R}^{4096 \times 4096}$ being compressed under a 35% global sparsity target (density $\rho = 0.65$):
1. **Grid Partitioning**: The matrix is divided into $(4096 / 128) \times (4096 / 128) = 32 \times 32 = 1024$ mask tiles of size $128 \times 128$. Exactly 1024 scalar logits in $\bm{P}_{\text{tile}}$ are initialized.
2. **Differentiable Sampling**: During training, a tile with a positive logit (e.g., $+1.8$) receives a dense probability of 0.98 after Gumbel-Softmax; conversely, a tile with a negative logit (e.g., $-2.1$) receives a dense probability of 0.05, routing its gradient into the underlying 2:4 pattern parameters.
3. **Global Budget Allocation**: If the aggregate model density reaches 0.72 (exceeding target 0.65), the absolute deviation regularizer drives the logits of redundant MLP layers toward negative values while preserving positive logits in critical attention layers.
4. **Binarization**: At inference, tiles with $\bm{P}_{\text{tile}} > 0$ remain dense and tiles with $\bm{P}_{\text{tile}} \le 0$ adopt their optimal 2:4 pattern. If 717 tiles become 2:4 sparse and 307 tiles remain dense, the layer achieves $(717 \times 0.5 + 307 \times 0) / 1024 \approx 35.0\%$ sparsity, seamlessly converted into compiled STOICC mixed-execution kernels.

### Loss & Training
- **Data & Schedule**: Masks are optimized for 2000 steps with an effective batch size of 256 on sequence length 4096 using the SlimPajama dataset.
- **Frozen Base Weights**: All underlying model weights $\bm{W}$ remain strictly frozen, preventing catastrophic forgetting and minimizing optimizer state overhead.
- **Annealing Schedule**: Temperature $\tau_t$ decays while scale $\kappa_t$ increases, driving the continuous relaxation to deterministic one-hot states by the end of training.

## Key Experimental Results

### Main Results
PATCH is evaluated across diverse model families including Qwen-2.5, Gemma-3, LLaMA-2, and LLaMA-3/3.1/3.2, spanning parameter scales from 0.5B to 13B. Evaluation measures average zero-shot accuracy across eight downstream benchmarks (MMLU, PIQA, ARC-Easy, ARC-Challenge, Winogrande, OpenBookQA, RACE, HellaSwag) and language modeling perplexity on WikiText2.

The table below summarizes performance on larger models (LLaMA-2 7B, LLaMA-2 13B, LLaMA-3.1 8B) across various sparsity budgets (matching Table 2 of the paper):

| Sparsity | Method | Pattern | LLaMA-2 7B Acc (%) | LLaMA-2 7B PPL | LLaMA-2 13B Acc (%) | LLaMA-2 13B PPL | LLaMA-3.1 8B Acc (%) | LLaMA-3.1 8B PPL |
|---|---|---|---|---|---|---|---|---|
| 0% | Dense Baseline | - | 54.61 | 5.12 | 58.38 | 4.89 | 60.31 | 5.84 |
| 50% | Magnitude | 2:4 | 43.44 | 54.39 | 45.94 | 8.89 | 35.93 | 765.92 |
| 50% | Wanda | 2:4 | 44.30 | 11.15 | 47.95 | 8.91 | 41.77 | 21.29 |
| 50% | SparseGPT | 2:4 | 45.09 | 10.12 | 49.67 | 8.86 | 45.53 | 15.11 |
| 50% | Thanos | 2:4 | 44.80 | 11.19 | 49.33 | 8.80 | 45.72 | 16.09 |
| 50% | ProxSparse | 2:4 | 45.92 | 9.18 | 50.80 | 7.11 | 45.14 | 15.17 |
| 50% | MaskLLM | 2:4 | 48.62 | 6.78 | N/A | N/A | 52.80 | 8.58 |
| **45%** | **PATCHTile** | **Dense/2:4** | **48.99** | **6.55** | **53.24** | **5.85** | **53.60** | **8.20** |
| **35%** | **PATCHTile** | **Dense/2:4** | **50.08** | **6.18** | **54.60** | **5.44** | **55.28** | **7.89** |
| **25%** | **PATCHTile** | **Dense/2:4** | **51.58** | **5.86** | **56.31** | **5.00** | **56.48** | **7.34** |

### Ablation Study & Hardware Acceleration Analysis
To dissect the impact of global versus layer-wise sparsity allocation, frozen mask initialization, and measured GPU efficiency, the tables below present ablations on Qwen-2.5 0.5B (Tables 4 and 5) and real-world throughput benchmarks on an NVIDIA A6000 GPU (Table 7):

**Table 1: Global vs. Layer-wise Allocation and Frozen Mask Source (Qwen-2.5 0.5B PPL)**

| Sparsity | Global Sparsity | Layer-wise Uniform | PATCHTile (MaskLLM freeze) | PATCHTile (SparseGPT freeze) | PATCHJoint (Joint Training) |
|---|---|---|---|---|---|
| 45% | **14.57** | 15.17 | 15.06 | 21.84 | **14.57** |
| 35% | **13.84** | 14.48 | 14.55 | 17.29 | **13.84** |
| 25% | **13.47** | 13.95 | 14.17 | 14.89 | **13.47** |

**Table 2: LLaMA-2 7B Inference Speedup and Peak Memory on A6000 (Batch Size 16, 128+128 Tokens)**

| Method & Setting | Sparsity | 8-Task Acc (%) | End-to-End Speedup | Relative Weight Memory | Measured Peak Memory (GB) |
|---|---|---|---|---|---|
| Dense Baseline | 0% | 54.61 | 1.00× | 1.00× | 16.721 |
| MaskLLM (STOICC / cuSPARSELt) | 50% (2:4) | 48.62 | 1.47× / 1.40× | 0.56× | - |
| **PATCH (45% Sparsity)** | 45% | **48.99** | **1.38×** | **0.59×** | **11.769** |
| **PATCH (35% Sparsity)** | 35% | **50.08** | **1.27×** | **0.68×** | **12.530** |
| **PATCH (25% Sparsity)** | 25% | **51.58** | **1.18×** | **0.76×** | **14.189** |

### Key Findings
- **Filling the Pareto Gap between Dense and 2:4**: On LLaMA-2 7B, relaxing sparsity from 50% to 45% allows PATCHTile to surpass MaskLLM in accuracy (48.99% vs. 48.62%) while maintaining a 1.38× end-to-end wall-clock speedup. At 25% sparsity, accuracy surges to 51.58% (+2.96% over MaskLLM) while retaining a 1.18× speedup.
- **Layer Depth & Submodule Sensitivity**: Deeper and initial transformer blocks retain the highest proportion of dense tiles to safeguard foundational semantic representations, while middle layers absorb the vast majority of sparsity. Within submodules, the attention block is treated as highly sensitive: Key and Value projection matrices are never pruned, Output matrices undergo minimal pruning, Query matrices absorb moderate pruning, and the MLP block (Up, Gate, Down projections) absorbs the bulk of pruned weights.
- **Robustness to Mask Tile Granularity**: Varying tile sizes from $4 \times 4$ to $128 \times 128$ yields negligible impact on perplexity (14.55 vs. 14.57 at 45% sparsity on Qwen-2.5 0.5B), confirming that selecting hardware-efficient $128 \times 128$ blocks does not compromise pruning fidelity.

## Highlights & Insights
- **Hardware-Realizable Continuous Sparsity**: PATCH represents the first pruning framework to establish a hardware-executable continuous sparsity space between 0% and 50%, unlocking fine-grained Pareto trade-offs for latency-critical production deployments.
- **Hierarchical Decoupled Optimization**: By decoupling macro tile selection from micro 2:4 pattern search, the framework accommodates both full joint training (PATCHJoint) and a memory-efficient frozen variant (PATCHTile), making billion-scale model pruning viable on single-GPU nodes.
- **End-to-End Compiler-Algorithm Co-Design**: Rather than reporting theoretical FLOP reductions, PATCH targets execution tile dimensions aligned with the STOICC compiler, ensuring that mixed-sparsity GEMM operations translate directly into wall-clock acceleration.

## Limitations & Future Work
- **Training Compute Overhead**: Optimizing mask logits via backpropagation requires 18 to 160 H100 GPU-hours depending on model scale, substantially exceeding the cost of one-shot calibration methods like SparseGPT.
- **50% Sparsity Ceiling**: Because the underlying sparse pattern is bounded by 2:4, PATCH cannot realize global sparsity ratios exceeding 50%; higher compression ratios will require integrating 1:4 patterns or aggressive non-uniform block skipping.
- **Hardware Backend Dependence**: Acceleration gains vary across GPU microarchitectures (e.g., 1.38× on A6000 vs. 1.16× on A100 at 45% sparsity due to kernel launch characteristics and memory bandwidth saturation), and long prompt contexts dilute GEMM gains as attention computation dominates.

## Related Work & Insights
- **vs MaskLLM**: MaskLLM pioneered learnable 2:4 semi-structured masks but remains confined to rigid, uniform 50% sparsity. PATCH extends learnable masking with tile-level macro decisions, enabling non-uniform allocation and continuous sparsity ratios.
- **vs Wanda / SparseGPT / Thanos**: One-shot methods execute layer-by-layer without backpropagation, but struggle to preserve cross-layer representations under rigid 2:4 constraints. PATCH narrows the gap to dense models via end-to-end global loss optimization.
- **vs OWL / AlphaPruning**: Non-uniform allocation methods like OWL demonstrate the value of layer-adaptive budgets but yield unstructured sparsity that modern GPUs cannot accelerate. PATCH successfully adapts non-uniform sparsity to hardware-accelerated tile-structured patterns.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an elegant, hardware-aligned tile-level continuous hybrid sparsity framework that breaks the rigid 50% 2:4 barrier.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates multiple model families from 0.5B to 13B, conducts thorough ablations, composes with quantization/LoRA, and validates wall-clock speedups on physical GPUs.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional clarity with disciplined mathematical formulations, clear pipeline illustrations, and thorough architectural insights.
- Value: ⭐⭐⭐⭐⭐ Delivers practical, production-ready acceleration for large language models on modern computing platforms.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Learnable Sparsity for Vision Generative Models](../../ICLR2026/model_compression/learnable_sparsity_for_vision_generative_models.md)
- [\[NeurIPS 2026\] dMoE: dLLMs with Learnable Block Experts](https://en.papernotes.org/NeurIPS2026/model_compression/dmoe_dllms_with_learnable_block_experts/)
- [\[NeurIPS 2026\] Hybrid-LoRA: Bridging Full Fine-Tuning and Low-Rank Adaptation for Post-Training](https://en.papernotes.org/NeurIPS2026/model_compression/hybrid_lora_bridging_full_fine_tuning_and_low_rank_adaptation_for_post_training/)
- [\[NeurIPS 2026\] ConQuR: Corner Aligned Activation Quantization via Optimized Rotations for LLMs](https://en.papernotes.org/NeurIPS2026/model_compression/conqur_corner_aligned_activation_quantization_via_optimized_rotations_for_llms/)
- [\[NeurIPS 2026\] D2Quant: Accurate Low-bit Post-Training Weight Quantization for LLMs](https://en.papernotes.org/NeurIPS2026/model_compression/d2quant_accurate_low_bit_post_training_weight_quantization_for_llms/)

</div>

<!-- RELATED:END -->
