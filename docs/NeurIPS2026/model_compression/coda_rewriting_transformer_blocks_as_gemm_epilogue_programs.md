---
title: >-
  [Paper Note] CODA: Rewriting Transformer Blocks as GEMM-Epilogue Programs
description: >-
  [NeurIPS 2026][Model Compression][GEMM-Epilogue] CODA introduces a GPU kernel abstraction for Transformers that reparameterizes non-attention memory-bound operations as composable epilogue programs attached to fixed high-performance GEMM mainloops, eliminating intermediate tensor materialization in global memory.
tags:
  - "NeurIPS 2026"
  - "Model Compression"
  - "GEMM-Epilogue"
  - "operator fusion"
  - "memory-bound bottlenecks"
  - "Transformer acceleration"
  - "CuTeDSL"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/coda_rewriting_transformer_blocks_as_gemm_epilogue_programs/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/coda_rewriting_transformer_blocks_as_gemm_epilogue_programs/) for clean math rendering, diagrams, and cross-venue search.

# CODA: Rewriting Transformer Blocks as GEMM-Epilogue Programs

**Conference**: NeurIPS 2026  
**arXiv**: [2605.19269](https://arxiv.org/abs/2605.19269)  
**Code**: [https://github.com/HanGuo97/coda-kernels](https://github.com/HanGuo97/coda-kernels)  
**Area**: Model Compression  
**Keywords**: GEMM-Epilogue, operator fusion, memory-bound bottlenecks, Transformer acceleration, CuTeDSL  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/coda_rewriting_transformer_blocks_as_gemm_epilogue_programs/](https://en.papernotes.org/NeurIPS2026/model_compression/coda_rewriting_transformer_blocks_as_gemm_epilogue_programs/)  

## TL;DR
CODA introduces a GPU kernel abstraction for Transformers that reparameterizes non-attention memory-bound operations as composable epilogue programs attached to fixed high-performance GEMM mainloops, eliminating intermediate tensor materialization in global memory.

## Background & Motivation
Modern large language model (LLM) training and inference systems are built around dense linear algebra. While compute-heavy primitives such as matrix multiplication (GEMM) and attention mechanisms have been extensively optimized for GPU Tensor Cores, modern Transformer architectures are still packed with memory-bandwidth-limited operations: LayerNorm/RMSNorm, SwiGLU activations, residual updates, rotary positional embeddings (RoPE), and cross-entropy reductions. These operations repeatedly transfer large intermediate activation tensors through global memory while executing negligible arithmetic computation. As hardware accelerators continue to double matrix math throughput via low-precision formats such as FP8 and FP4, the overhead of round-tripping intermediate tensors through global memory fails to scale at the same pace, turning non-GEMM memory traffic into a critical end-to-end execution bottleneck.

Existing programming abstractions struggle to resolve this tension without sacrificing either developer productivity or peak execution efficiency. High-level frameworks like PyTorch express Transformer layers as sequences of isolated operators coupled via autograd; however, framework operator boundaries inevitably turn into global memory materialization boundaries, cutting off cross-layer and forward-backward fusion opportunities. Conversely, production LLM systems often abandon high-level representations entirely, relying on hand-crafted backward passes and hardcoded custom kernels that are brittle, laborious to write, and hard to maintain across rapid hardware shifts. While modern GPU libraries like CUTLASS offer GEMM epilogue fusion, existing epilogues are conventionally treated as narrow post-processing hooks (e.g., bias addition or basic scalar scaling) rather than general interfaces for hosting full-fledged sublayer computations.

This paper is grounded in the foundational observation that many memory-bound Transformer operations appearing as discrete framework nodes can be algebraically reparameterized to execute entirely while a GEMM tile resides on-chip in registers and shared memory. **Core idea: by keeping the expert-optimized GEMM mainloop strictly fixed and exposing a minimal set of composable epilogue primitives, CODA algebraically rewrites virtually all non-attention memory-bound computation across both forward and backward Transformer passes into GEMM-epilogue programs paired with lightweight cross-tile partial reductions.**

## Method

### Overall Architecture
CODA establishes a three-tier execution hierarchy: fixed high-performance GEMM mainloops, programmable epilogue visitor trees, and lightweight auxiliary reductions. The GEMM mainloop runs on Tensor Cores to generate accumulator tiles at peak throughput. Before an output tile is committed to global memory, CODA epilogue primitives perform on-chip elementwise/pairwise transformations, vector/tile loads, and block-level partial reductions directly on registers and shared memory. For operations requiring global cross-tile statistics (such as RMSNorm scale factors or cross-entropy log-sum-exp), the epilogue emits low-dimensional partial statistics that are resolved by a minuscule auxiliary kernel, bypassing full-size activation round trips.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input activations & weights<br/>(x, W, residual z, weight gamma)"] --> MLoop["GEMM Mainloop<br/>Tensor Core tiled matrix multiply-accumulate"]
    MLoop --> E1["1. Reparameterized Epilogue<br/>Residual add + tile partial sum-sq + weight scale"]
    E1 --> AuxRed["Auxiliary Reduction Kernel<br/>Inter-tile reduction for inverse RMS factor (r)"]
    AuxRed --> E2["2. Adjacent GEMM Delayed Scaling<br/>Commute r to subsequent GEMM epilogue"]
    E2 --> E3["3. Register-level Pairwise Maps<br/>Adjacent feature pairing: SwiGLU / RoPE"]
    E3 --> Out["Transformed output activations / gradients to gmem"]
```

### Key Designs

**1. Algebraic Reparameterization and Delayed Cross-GEMM Scaling: Eliminating Standalone RMSNorm Memory Traffic**

Pre-normalized Transformers ubiquitously exhibit the recurring pattern of a projection GEMM, followed by residual addition, normalization, and a subsequent projection GEMM:
$$\mathbf{y} = \operatorname{RMSNorm}(\mathbf{x}\mathbf{W}_0 + \mathbf{z}, \bm{\gamma})\mathbf{W}_1 = \Bigl(r(\mathbf{x}\mathbf{W}_0 + \mathbf{z}) \odot \bm{\gamma}\Bigr)\mathbf{W}_1$$
where $r = 1 / \operatorname{rms}(\mathbf{x}\mathbf{W}_0 + \mathbf{z})$ represents the row-wise scalar inverse RMS factor. In standard execution, this forces materializing the full residual output to global memory and launching a standalone RMSNorm kernel to read it back and write the normalized tensor.

CODA observes that because the row-wise scaling factor $r$ is uniform along each row, it commutes with the linear projection $\mathbf{W}_1$:
$$\Bigl(r(\mathbf{x}\mathbf{W}_0 + \mathbf{z}) \odot \bm{\gamma}\Bigr)\mathbf{W}_1 = r\Bigl(\bigl(\mathbf{x}\mathbf{W}_0 + \mathbf{z}\bigr) \odot \bm{\gamma}\Bigr)\mathbf{W}_1$$
CODA leverages this commutativity to restructure the execution into two GEMM epilogues:
- In GEMM 1's epilogue, the tile accumulators absorb residual addition $\mathbf{h}_1 = \mathbf{h}_0 + \mathbf{z}$, scale by the RMSNorm weight $\mathbf{h}_2 = \mathbf{h}_1 \odot \bm{\gamma}$, and accumulate tile-local partial sum-of-squares $\widehat{\mathbf{r}} = \operatorname{reduceTile}_{\mathrm{cols}}(\mathbf{h}_1 \odot \mathbf{h}_1)$;
- A lightweight auxiliary kernel aggregates $\widehat{\mathbf{r}}$ across tiles to produce the final per-row scalar $r$;
- In GEMM 2, the unnormalized activation $\mathbf{h}_2$ is fed directly into the GEMM mainloop, while multiplying by $r$ is delayed and fused into GEMM 2's epilogue ($\mathbf{y}[i,j] = r[i]\cdot\mathbf{h}_3[i,j]$). This completely eliminates standalone RMSNorm kernels and full-tensor memory traffic.

**2. Register-Level Pairwise Feature Mappings: Intermediate-Free SwiGLU and RoPE Fusion**

Transformer operators such as SwiGLU and RoPE operate on pairs of adjacent feature channels without requiring global cross-channel communication. In naive implementations, the GEMM result must be materialized to global memory, split into halves or interleaved chunks, and transformed in an external kernel (which in SwiGLU temporarily expands the intermediate activation footprint).

CODA organizes paired features adjacent to each other along the output feature dimension, matching the register tile distribution of Hopper Tensor Core accumulators (where each thread holds small tuples of neighboring elements in registers). The epilogue executes pairwise mappings directly in registers:
- For RoPE, the thread applies 2D planar coordinate rotations using pre-broadcast sine and cosine values directly across register pairs;
- For SwiGLU, the epilogue computes $\operatorname{silu}(G) \odot U$ across adjacent even/odd lanes in registers and packs the compacted half-width result before shared memory staging;
- In the backward pass, incoming single-lane gradients are expanded into gradients for both inputs within registers, avoiding any global intermediate memory traffic.

**3. Dual Backward Epilogues and Cross-Layer Statistic Propagation: Exact Reverse-Mode Fusion**

For any forward tile-local epilogue $\mathbf{x}_{\ell}[i,j] = \mathbf{f}_{\ell}[i,j](\mathbf{h}_{\ell}[i,j])$, CODA establishes that reverse-mode differentiation preserves the exact same GEMM-epilogue structure. Forward epilogues fuse into the GEMM producing their input, whereas backward epilogues fuse into the GEMM producing the gradient with respect to their output, keeping the local backward mapping $\mathbf{g}_{\ell}$ strictly tile-local.

To resolve the challenge of RMSNorm backward, which demands the row-wise inner product statistic $\mathbf{s} = \frac{1}{d}\operatorname{sum}_{\mathrm{cols}}(\nabla_{\mathbf{h}_2}\mathcal{L} \odot \mathbf{h}_2)$, CODA derives a linear algebraic identity using $\nabla_{\mathbf{h}_2}\mathcal{L} = \nabla_{\mathbf{y}}\mathcal{L}\mathbf{W}_1^\top$ and $\mathbf{y} = \mathbf{h}_2\mathbf{W}_1$:
$$\mathbf{s} = \frac{1}{d}\operatorname{sum}_{\mathrm{cols}}\left((\nabla_{\mathbf{y}}\mathcal{L}\mathbf{W}_1^\top) \odot \mathbf{h}_2\right) = \frac{1}{d}\operatorname{diag}\left(\nabla_{\mathbf{y}}\mathcal{L}(\mathbf{h}_2\mathbf{W}_1)^\top\right) = \frac{1}{d}\operatorname{sum}_{\mathrm{output}}(\nabla_{\mathbf{y}}\mathcal{L} \odot \mathbf{y})$$
This identity proves that the inner product between activations and upstream gradients can be computed either before or after the linear projection. Consequently, in consecutive Transformer patterns, the GEMM epilogue computing the preceding pattern's input gradient can accumulate the required RMSNorm statistic on-the-fly: $\widehat{\mathbf{s}}_{\mathrm{prev}} = \operatorname{reduceTile}_{\mathrm{cols}}(\mathbf{x} \odot \nabla_{\mathbf{x}}\mathcal{L})$. This removes the need for standalone activation-sized RMSNorm backward kernels, handling all reductions through low-overhead tile partials.

**4. Composable Epilogue Primitives and LLM-Assisted Kernel Synthesis**

CODA structures epilogues around five orthogonal primitive classes: (1) elementwise and pairwise maps; (2) rank-1 vector loads/stores; (3) rank-2 tile loads/stores (interfaced via Hopper TMA asynchronous pipelines); (4) tile-wise partial reductions; and (5) stateful running accumulators (e.g., online log-sum-exp).

Built upon CuTeDSL, CODA exposes a restricted program space rather than forcing programmers or LLMs to synthesize unconstrained low-level CUDA or invent complex warp-level schedules. By supplying curated demonstrations of primitive compositions around fixed GEMM mainloops, LLMs (specifically Claude Code) can reliably assemble production-grade, highly performant kernels with minimal human supervision, combining hardware-level execution efficiency with framework-level productivity.

## Key Experimental Results

### Main Results
On a single NVIDIA H100 GPU, CODA kernels were benchmarked across standard Transformer problem dimensions ($M=N=K \in \{4096, 8192\}$, RoPE dimension $3N$ for QKV projections, vocabulary size $32768$) against PyTorch cuBLAS with `torch.compile`, Liger Kernel, and FlashInfer (speedup normalized to cuBLAS + torch.compile = 1.00×):

| Operator Type | Shape ($M \times N \times K$) | cuBLAS + compile | Liger / FlashInfer | CODA (Human) | CODA (LLM) |
|---|---|---|---|---|---|
| GEMM + RoPE | $4096 \times 4096 \times 4096$ ($3N$) | 1.00× | 1.10× | **1.22×** | **1.21×** |
| GEMM + RoPE | $8192 \times 8192 \times 8192$ ($3N$) | 1.00× | 1.12× | **1.28×** | **1.27×** |
| GEMM + SwiGLU | $4096 \times 4096 \times 4096$ | 1.00× | 1.14× | **1.26×** | **1.25×** |
| GEMM + SwiGLU | $8192 \times 8192 \times 8192$ | 1.00× | 1.16× | **1.32×** | **1.31×** |
| GEMM + Cross-Entropy | $4096 \times 32768 \times 4096$ | 1.00× | 1.25× | **1.45×** | **1.43×** |
| GEMM + Cross-Entropy | $8192 \times 32768 \times 8192$ | 1.00× | 1.28× | **1.51×** | **1.49×** |

### Ablation Study
To evaluate system-level performance, CODA was evaluated on complete Transformer blocks (two consecutive GEMM-Residual-RMSNorm-GEMM blocks covering RoPE and SwiGLU, including auxiliary reductions and glue logic) across 1B ($d=2048$), 7B ($d=4096$), and 70B ($d=8192$) model configurations with batch size 16K tokens:

| Model Scale / Evaluation Stage | Hidden Size $d$ | cuBLAS + compile Baseline | Isolated Fused Kernels (Liger) | CODA Block Speedup |
|---|---|---|---|---|
| 1B Scale - Forward Block | 2048 | 1.00× | 1.18× | **1.38×** |
| 7B Scale - Forward Block | 4096 | 1.00× | 1.15× | **1.31×** |
| 70B Scale - Forward Block | 8192 | 1.00× | 1.11× | **1.24×** |
| 1B Scale - Full Layer (Fwd+Bwd) | 2048 | 1.00× | 1.21× | **1.42×** |
| 7B Scale - Full Layer (Fwd+Bwd) | 4096 | 1.00× | 1.18× | **1.35×** |
| 70B Scale - Full Layer (Fwd+Bwd) | 8192 | 1.00× | 1.14× | **1.27×** |

### Key Findings
- **Smaller models experience higher memory-bound relief**: In smaller model scales (1B, $d=2048$), non-GEMM memory-bound operators consume a greater share of total wall-clock time; CODA achieves up to **1.42×** end-to-end layer speedups. Even for compute-heavy 70B scales ($d=8192$), CODA sustains solid **1.24×–1.27×** block speedups.
- **LLM-authored kernels match human expert performance**: Kernels generated via Claude Code within CODA's constrained primitive abstraction consistently deliver 98%–99.5% of the performance of hand-written human expert kernels, confirming the effectiveness of constrained DSLs for code generation.
- **Improved numerical fidelity**: In BF16 precision evaluated against an FP32 reference, delaying RMSNorm scalar division into the subsequent GEMM epilogue reduces intermediate rounding and truncation errors, achieving strictly lower relative numerical error than standard PyTorch operator sequences.

## Highlights & Insights
- **Commutativity as an optimization lever**: Exploiting the linear algebraic commutativity between row-wise normalization scale factors and dense weight projections decouples operator ordering, replacing global tensor materialization with two-level local partial reductions.
- **Pre-epilogue gradient statistic identity**: Deriving the identity that allows the RMSNorm backward inner product to be evaluated on subsequent activation-gradient pairs cleanly preserves the GEMM-epilogue pipeline structure through the entire backward pass.
- **Constrained abstractions empower code automation**: Instead of requiring LLMs to generate arbitrary CUDA code or discover register tiling schedules from scratch, fixing the expert GEMM mainloop and constraining the synthesis space to composable epilogues unlocks high-quality automated kernel generation.

## Limitations & Future Work
- **Architectural specificity**: The current reparameterizations specifically target standard Pre-LN Transformer topologies; extending the paradigm to Mixture-of-Experts (MoE) routing, State Space Models (Mamba), or gated linear attention variants remains future work.
- **Single-GPU focus**: The current implementation addresses single-GPU execution and does not directly incorporate distributed communication primitives (such as Tensor Parallelism All-Reduce or pipeline stages) into epilogue fusion.
- **Framework integration friction**: Cross-layer reparameterization blurs traditional module boundaries (e.g., merging the tail of attention into the head of FFN), increasing cognitive overhead for modular autograd integration and debugging.

## Related Work & Insights
- **vs CUTLASS / EVT (Epilogue Visitor Trees)**: While EVT provides a generic tree-based epilogue visitor infrastructure primarily geared towards elementwise post-processing, CODA specializes epilogue primitives for Transformer workflows and introduces mathematical reparameterizations spanning cross-GEMM and backward dependencies.
- **vs Liger Kernel / FlashInfer**: Liger and FlashInfer provide highly optimized Triton/CUDA kernels for standalone operators (RMSNorm, SwiGLU); CODA bypasses standalone kernels altogether by absorbing these computations directly into GEMM output tile lifetimes.
- **vs CUDA-LLM / KernelBench**: Prior LLM kernel synthesis efforts attempt to generate end-to-end CUDA or Triton kernels from scratch, which frequently suffers from synchronization and register allocation bugs; CODA demonstrates that decoupling the compute mainloop from epilogue programs yields production-grade code generation reliability.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant algebraic reparameterization of Transformer blocks coupled with dual forward/backward epilogue mapping.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive evaluation covering isolated kernels, full layers, and forward/backward passes on H100; evaluation on multi-GPU distributed clusters would be a valuable addition.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous mathematical derivations and clear explanations bridging system design and hardware microarchitecture.
- Value: ⭐⭐⭐⭐⭐ Highly actionable and practical system contribution that tackles the increasingly severe memory-bandwidth wall in low-precision LLM training and serving.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Cornerstones or Stumbling Blocks? Deciphering the Rock Tokens in On-Policy Distillation](cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil.md)
- [\[ICLR 2026\] No Outlier Channels but with Outlier Blocks](../../ICLR2026/model_compression/no_outlier_channels_but_with_outlier_blocks.md)
- [\[NeurIPS 2026\] GeoPair: Geometry-Preserving Cross-Layer Factorization for Training-Free Transformer Compression](https://en.papernotes.org/NeurIPS2026/model_compression/geopair_geometry_preserving_cross_layer_factorization_for_training_free_transfor/)
- [\[NeurIPS 2025\] CodeGEMM: A Codebook-Centric Approach to Efficient GEMM in Quantized LLMs](../../NeurIPS2025/model_compression/codegemm_a_codebook-centric_approach_to_efficient_gemm_in_quantized_llms.md)
- [\[NeurIPS 2026\] Mixture-of-Control: State-Aware Fine-Tuning for Transformer-based Models](https://en.papernotes.org/NeurIPS2026/model_compression/mixture_of_control_state_aware_fine_tuning_for_transformer_based_models/)

</div>

<!-- RELATED:END -->
