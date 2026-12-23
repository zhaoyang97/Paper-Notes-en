---
title: >-
  [Paper Note] CUDABench: Benchmarking LLMs for Text-to-CUDA Generation
description: >-
  [NeurIPS 2026][Others][LLMs for GPU Programming] CUDABench establishes a comprehensive 3D benchmark (Breadth-Depth-Difficulty) with a roofline-based, hardware-independent metric CUDABench-Score to rigorously evaluate text-to-CUDA generation across SOTA LLMs.
tags:
  - NeurIPS 2026
  - Others
  - Large Language Models
  - CUDA Kernel Generation
  - Benchmarking
  - Roofline Model
date: 2026-10-29
content_hash: a3f05704dc015025
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/cudabench_benchmarking_llms_for_text_to_cuda_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/cudabench_benchmarking_llms_for_text_to_cuda_generation/) for clean math rendering, diagrams, and cross-venue search.

# CUDABench: Benchmarking LLMs for Text-to-CUDA Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2603.02236](https://arxiv.org/abs/2603.02236)  
**Code**: [https://github.com/CUDA-Bench/CUDABench](https://github.com/CUDA-Bench/CUDABench)  
**Area**: Code Intelligence  
**Keywords**: Large Language Models, CUDA Kernel Generation, Benchmarking, Roofline Model, Hardware-Independent Metric  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/cudabench_benchmarking_llms_for_text_to_cuda_generation/](https://en.papernotes.org/NeurIPS2026/code_intelligence/cudabench_benchmarking_llms_for_text_to_cuda_generation/)  

## TL;DR
Presents CUDABench, the first benchmark spanning six scientific computing domains across multi-scale inputs and graded prompt difficulties for direct text-to-CUDA generation, introducing a roofline-based hardware-independent metric (CUDABench-Score) and an automated generative verification pipeline that reveals major bottlenecks in semantic correctness and hardware efficiency.

## Background & Motivation
With recent breakthroughs in large language models for general-purpose code generation, automating high-performance GPU kernel synthesis in CUDA has emerged as a promising avenue to substantially lower the barrier to heterogeneous computing. However, existing GPU code generation benchmarks (e.g., KernelBench, TritonBench, BabelTower) predominantly evaluate models in a code-to-code translation setting—typically converting pre-existing PyTorch operators or high-level C implementations into CUDA or Triton. In this translation paradigm, algorithmic structures, mathematical formulations, and computational intents are already explicitly specified in the source code, thereby failing to capture the more challenging, realistic requirement of synthesizing high-performance CUDA kernels directly from natural language specifications (Text-to-CUDA), while also remaining heavily skewed towards routine deep learning operators at the expense of broader scientific simulation and data analytics workloads.

Crucially, GPU programming in CUDA is inherently hardware-specific and performance-critical, demanding not merely functional correctness but also maximal saturation of compute throughput and memory bandwidth. Evaluating generated kernels solely via functional accuracy or raw wall-clock execution time is fundamentally flawed: execution time is highly sensitive to the underlying GPU hardware specifications (such as streaming multiprocessor counts, memory bandwidth, and architectural generations), which prevents fair cross-platform and cross-workload comparisons and leaves developers blind to how closely LLM-synthesized code actually approaches theoretical hardware efficiency.

To address the challenges of domain diversity, algorithmic inference from text, and hardware diversity, this work establishes a standardized evaluation paradigm. **Core idea: construct CUDABench, a hardware-independent Text-to-CUDA benchmark defined over a three-dimensional Breadth-Depth-Difficulty space, coupled with an execution-driven generative verification pipeline and a roofline-grounded metric (CUDABench-Score) that normalizes hardware differences to quantify functional reliability and practical compute resource utilization.**

## Method

### Overall Architecture
CUDABench establishes an end-to-end evaluation pipeline that spans multi-dimensional benchmark tasks, hardware-independent performance quantification, and automated execution verification. The workflow begins with task prompts from CUDABench-Set structured along Breadth, Depth, and Difficulty axes. Given a prompt, an evaluated LLM generates full CUDA source code. Subsequently, the generative verification pipeline synthesizes dynamic input/output test vectors, executes NVCC compilation checks, performs element-wise functional validation against ground-truth reference kernels, and profiles hardware execution via NVIDIA Nsight Compute to compute the normalized CUDABench-Score.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Natural Language Task Prompts<br/>(CUDABench-Set Input)"] --> B["CUDABench-Set 3D Evaluation Space<br/>Domain Breadth × Scale Depth × Context Difficulty"]
    B --> C["LLM Candidate Kernel Generation<br/>(Direct Text-to-CUDA Synthesis)"]
    C --> D["Two-Stage Correctness Filtering<br/>NVCC Compilation + Execution-Based Functional Verification"]
    D -->|Passed| E["Roofline-Based Hardware-Independent Profiling<br/>Measure FLOPs & Data Movement for Performance-Score"]
    D -->|Failed| F["Zero Score Assignment (Score = 0)"]
    E --> G["Unified CUDABench-Score Output<br/>Joint Metric of Reliability and Hardware Efficiency"]
```

### Key Designs

**1. CUDABench-Set 3D Evaluation Space: Systematically Decoupling Domain Diversity, Hardware Stress, and Contextual Scaffolding**

Existing code benchmarks typically evaluate isolated operators under small, fixed inputs, failing to reflect production-level engineering demands. CUDABench-Set addresses this through a 3D evaluation space: Breadth encompasses 500 tasks across six domains—fundamental linear algebra (GEMM, matrix transposition, least squares), deep learning operators (GELU, LayerNorm, AdamW), computer vision & point cloud processing (Gaussian blur, Ball Query, FPS), data analytics (radix sort, top-k, prefix sum/scan), signal processing (FIR filters, Haar DWT), and scientific simulation & finance (Monte Carlo integration, PDE solvers, Black-Scholes). Depth introduces five progressive input scale levels (Tiny, Small, Medium, Large, Huge) spanning from a few kilobytes up to over 1 GB to systematically saturate GPU memory bandwidth and compute units. Difficulty defines three prompt tiers: Level 1 (Guided Implementation) provides detailed algorithmic descriptions and explicit hardware mapping guidelines; Level 2 (Algorithmic Specification) provides algorithmic logic while omitting hardware guidance; and Level 3 (Concept Retrieval) supplies only the task name, forcing the LLM to autonomously retrieve algorithmic primitives from parametric weights and map them onto parallel GPU execution models.

**2. Two-Stage Correctness Filtering: Rigorous Execution-Level Validation Preceding Performance Profiling**

To eliminate pseudo-successful outputs where models generate syntactically valid code that produces garbage calculations, CUDABench enforces a strict two-stage filter. In the first stage, generated code is compiled using the standard NVIDIA CUDA Compiler Driver (NVCC) to identify syntax flaws, missing header declarations, or invalid API bindings. In the second stage, an automated data generator dynamically synthesizes large-magnitude randomized input tensors (preventing numerical underflow from masking calculation discrepancies). The compiled kernel is executed on test inputs, and its outputs are compared against verified ground-truth reference CUDA implementations within a strictly enforced numerical tolerance. Only candidate kernels that satisfy both compilation correctness ($\text{Compilation}_i=1$) and execution consistency ($\text{Functional}_i=1$) are considered valid and qualify for downstream hardware performance profiling.

**3. Roofline-Based Hardware-Independent Performance Profiling: Adaptive Efficiency Quantification Across Bottleneck Regimes**

Relying on raw runtime introduces severe hardware confounding. CUDABench adopts the visual Roofline performance model, measuring execution time, total floating-point operations (FLOPs), and total global memory traffic to determine the operational Arithmetic Intensity ($\text{Arith}$). For any GPU architecture, the theoretical attainable performance upper bound is governed by:
$$\text{Attainable GFLOPs/sec} = \min\left\{\text{Peak Floating-Point Performance},\; \text{Peak Memory Bandwidth} \times \text{Arith}\right\}$$
Based on this ceiling, the $\text{Performance-Score}$ quantifies the proportion of achievable hardware capability reached by the generated kernel:
$$\text{Performance-Score} = \frac{\text{Achieved GFLOPs/sec}}{\text{Attainable GFLOPs/sec}}$$
This metric naturally adapts to the operational bottleneck of the kernel: in memory-bound regimes (to the left of the roofline ridge point), the $\text{Arith}$ term cancels out and the score reduces directly to memory bandwidth utilization ($\frac{\text{Achieved Memory Bandwidth}}{\text{Peak Memory Bandwidth}}$); in compute-bound regimes, it simplifies to peak compute throughput utilization ($\frac{\text{Achieved GFLOPs/sec}}{\text{Peak GFLOPs/sec}}$). This formulation normalizes hardware differences and provides a standardized efficiency measure across diverse GPU architectures.

**4. Unified CUDABench-Score Output: End-to-End Scalar Synthesis of Correctness and Efficiency**

To summarize an LLM's overall generative proficiency across all tasks, CUDABench integrates binary correctness gates and continuous performance scores into a single scalar value:
$$\text{CUDABench-Score} = \frac{1}{N} \sum_{i=1}^{N} \left[ \mathbb{I}\left(\text{Compilation}_i \land \text{Functional}_i\right) \times \text{Performance-Score}_i \right]$$
where $N$ denotes the total number of benchmark tasks in CUDABench-Set. By assigning an immediate zero score to any generation that fails compilation or produces erroneous mathematical outputs, the metric penalizes vacuous syntax shells, while awarding linear credit strictly based on realized hardware efficiency for mathematically sound kernels. Powered by NVIDIA Nsight Compute profiling hooks, the verification pipeline executes and discards gigabytes of test tensors in real time, eliminating the storage overhead of multi-gigabyte static benchmarks.

## Key Experimental Results

### Main Results
The primary benchmark was conducted on an NVIDIA A40 GPU (Ampere architecture, 48 GB GDDR6 memory, 696 GB/s bandwidth, 37.4 TFLOPS peak FP32 throughput), evaluating seven state-of-the-art LLMs across three difficulty levels under Pass@1 and Pass@3 metrics.

| Difficulty Level | Model | Pass@1 Comp. | Pass@1 Func. | Pass@1 Score | Pass@3 Comp. | Pass@3 Func. | Pass@3 Score |
|---|---|---|---|---|---|---|---|
| **Level 1** | Claude 4.5 Sonnet | **99.8%** | **85.8%** | 40.2% | **100.0%** | **90.0%** | 42.9% |
| Level 1 | GPT-5.2 (High) | 93.4% | 79.8% | **40.9%** | 99.6% | 88.6% | **45.4%** |
| Level 1 | Gemini 3 Flash | 97.6% | 83.0% | 40.1% | **100.0%** | 88.6% | 44.2% |
| Level 1 | Kimi K2 Thinking | 82.6% | 69.8% | 35.1% | 95.6% | 85.6% | 41.3% |
| Level 1 | Qwen3 Max | 93.8% | 76.8% | 32.1% | 98.6% | 85.2% | 36.5% |
| Level 1 | DeepSeek-V3.2 | 96.0% | 65.2% | 31.6% | 99.6% | 77.6% | 38.9% |
| Level 1 | MiniMax-M2.1 | 87.0% | 55.2% | 26.7% | 98.8% | 77.0% | 36.9% |
| **Level 2** | Claude 4.5 Sonnet | **99.2%** | **82.8%** | 39.4% | **100.0%** | **86.6%** | 42.6% |
| Level 2 | GPT-5.2 (High) | 93.4% | 75.2% | 37.9% | 99.0% | 85.0% | **44.5%** |
| Level 2 | Gemini 3 Flash | 98.6% | 77.6% | 37.6% | **100.0%** | 83.2% | 41.7% |
| Level 2 | Qwen3 Max | 92.6% | 73.8% | 30.2% | 98.4% | 80.4% | 35.2% |
| Level 2 | DeepSeek-V3.2 | 94.2% | 63.4% | 31.4% | 99.6% | 77.6% | 37.9% |
| Level 2 | MiniMax-M2.1 | 89.6% | 57.6% | 26.6% | 99.8% | 76.0% | 38.5% |
| Level 2 | Kimi K2 Thinking | 64.8% | 53.8% | 29.1% | 84.4% | 73.0% | 37.2% |
| **Level 3** | Claude 4.5 Sonnet | **99.0%** | **63.2%** | 28.4% | **100.0%** | 69.8% | 32.3% |
| Level 3 | GPT-5.2 (High) | 92.4% | 60.8% | **29.8%** | 99.4% | **70.6%** | **35.5%** |
| Level 3 | Gemini 3 Flash | 96.8% | 59.4% | 28.4% | **100.0%** | 68.6% | 33.6% |
| Level 3 | Qwen3 Max | 92.0% | 50.6% | 22.5% | 99.2% | 61.0% | 26.8% |
| Level 3 | DeepSeek-V3.2 | 96.4% | 49.8% | 22.5% | **100.0%** | 61.4% | 28.7% |
| Level 3 | Kimi K2 Thinking | 76.4% | 49.0% | 23.5% | 92.4% | 63.2% | 30.5% |
| Level 3 | MiniMax-M2.1 | 86.6% | 42.6% | 20.1% | 99.6% | 59.8% | 28.8% |

### Cross-Hardware Generalization Analysis
To verify that CUDABench-Score reliably normalizes hardware differences, an independent cross-architecture evaluation was conducted on an NVIDIA GeForce RTX 4090 GPU (Ada Lovelace, 128 SMs, 82.6 TFLOPS FP32 peak throughput, 1,008 GB/s memory bandwidth) across four representative models.

| Difficulty Level | Model | A40 Score | RTX 4090 Score | Score Delta | RTX 4090 Func. (Pass@1) |
|---|---|---|---|---|---|
| **Level 1** | DeepSeek-V3.2 | 31.6% | 28.2% | -3.4% | 64.0% |
| Level 1 | Qwen3 Max | 32.1% | 28.0% | -4.1% | 76.8% |
| Level 1 | Kimi K2 Thinking | 35.1% | 25.5% | -9.6% | 51.5% |
| Level 1 | MiniMax-M2.1 | 26.7% | 24.0% | -2.7% | 56.2% |
| **Level 2** | DeepSeek-V3.2 | 31.4% | 27.1% | -4.3% | 62.8% |
| Level 2 | Qwen3 Max | 30.2% | 27.6% | -2.6% | 75.6% |
| Level 2 | Kimi K2 Thinking | 29.1% | 26.9% | -2.2% | 56.4% |
| Level 2 | MiniMax-M2.1 | 26.6% | 22.9% | -3.7% | 55.3% |
| **Level 3** | DeepSeek-V3.2 | 22.5% | 20.0% | -2.5% | 51.1% |
| Level 3 | Qwen3 Max | 22.5% | 19.7% | -2.8% | 54.8% |
| Level 3 | Kimi K2 Thinking | 23.5% | 23.7% | +0.2% | 50.1% |
| Level 3 | MiniMax-M2.1 | 20.1% | 18.0% | -2.1% | 42.6% |

### Key Findings
- **Severe Disconnect Between Syntactic Compilation and Functional Correctness**: Models frequently achieve >90% compilation rates (with Claude 4.5 Sonnet reaching near 100%), but functional correctness drops significantly. At Level 3, DeepSeek-V3.2 exhibits a 96.4% compilation rate but only a 49.8% functional correctness rate, meaning ~47% of generated outputs compile cleanly but yield completely wrong calculations, illustrating blind spots in thread indexing, synchronization boundaries (`__syncthreads()`), and memory boundary checks.
- **Critical Knowledge Gap in Specialized Algorithms**: Functional accuracy plummets by 20–25 percentage points when transitioning from Level 1 guidance to Level 3 concept retrieval. While models perform reliably in basic linear algebra (GPT-5.2 failure rate of 8.0%), failure rates spike in scientific simulation and finance, where Claude 4.5 Sonnet encounters an 85.0% failure rate, indicating that parametric knowledge is heavily skewed toward standard linear math and lacks niche numerical simulation routines.
- **Suboptimal Hardware Utilization Across All Models**: Top-performing models (GPT-5.2, Claude 4.5 Sonnet, Gemini 3 Flash) achieve remarkably similar performance scores (~40.1%–40.9% at Level 1), leaving roughly 60% of GPU compute and bandwidth capacity unexploited. This uniform bottleneck demonstrates that modern LLMs struggle to apply advanced architectural optimizations (coalesced access patterns, register pressure control, shared memory bank conflict avoidance) without human intervention.
- **Roofline Metric Successfully Normalizes Hardware Differences**: Despite a more than 2× disparity in compute throughput between the RTX 4090 and the A40, the measured Performance-Scores remain remarkably stable (typically within 2%–4% difference), confirming that the metric provides a robust, platform-independent evaluation of kernel quality.

## Highlights & Insights
- **Grounding Generative Kernel Assessment in Theoretical Roofline Bounds**: Formulating performance scores via operational arithmetic intensity allows metrics to seamlessly transition between bandwidth utilization (memory-bound) and compute throughput efficiency (compute-bound), liberating evaluation from fragile execution time metrics.
- **Scalable On-the-Fly Generative Verification**: Constructing dynamic generator-validator pairs for 500 diverse tasks enables multi-gigabyte stress testing without persistent disk storage bottlenecks, providing a repeatable testbed for production-scale GPU workloads.
- **Dismantling the Illusion of LLM Programming Competence**: Demonstrating that high NVCC compilation rates mask massive semantic execution errors and poor hardware resource utilization provides clear direction for future post-training and compiler-in-the-loop agent workflows.

## Limitations & Future Work
- **Authors' Admitted Limitations**: The current benchmark scope evaluates single isolated CUDA kernels and does not assess multi-kernel graphs, asynchronous CUDA Stream concurrency, or host-device pipelining; additionally, empirical testing is currently restricted to NVIDIA GPUs, omitting AMD ROCm and Intel OneAPI ecosystems.
- **Unaddressed Limitations**: The verification framework checks outputs against reference implementations using absolute/relative tolerances, which may occasionally misclassify precision divergence caused by non-deterministic floating-point reduction orders as functional failures; also, register spilling overhead is not yet explicitly isolated in the final score.
- **Future Directions**: Developing iterative refinement loops (agentic workflows) where compiler diagnostics and Nsight Compute profiling feedback are fed back to the LLM to guide autonomous performance optimization.

## Related Work & Insights
- **vs KernelBench (ICLR 2025 Workshop)**: KernelBench is confined to PyTorch-to-CUDA code translation and focuses primarily on deep learning workloads without providing reference CUDA implementations; CUDABench evaluates end-to-end Text-to-CUDA generation across six scientific computing domains and introduces hardware-independent roofline metrics.
- **vs ComputeEval (NVIDIA 2025)**: ComputeEval provides natural language prompts but relies on small-scale inputs and lacks performance evaluation; CUDABench tests five progressive input scale levels (up to >1 GB) and integrates comprehensive hardware efficiency profiling.
- **vs TritonBench (ACL 2025)**: TritonBench evaluates the higher-level Pythonic Triton DSL, which handles lower-level scheduling under the hood; CUDABench directly addresses the complex realities of CUDA C++ programming, including manual thread hierarchies and explicit memory management.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first 3D Text-to-CUDA benchmark space and pioneers hardware-independent roofline performance evaluation for code LLMs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tests seven frontier models across three difficulty tiers and validates hardware invariance across two distinct GPU microarchitectures.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear pedagogical flow, solid mathematical formalization of metrics, and insightful analysis of LLM failure modes.
- Value: ⭐⭐⭐⭐⭐ Serves as a vital benchmarking foundation and diagnostic toolkit for AI-driven systems engineering and automated GPU kernel synthesis.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CUDABeaver: Benchmarking LLM-Based Automated CUDA Debugging](https://en.papernotes.org/NeurIPS2026/code_intelligence/cudabeaver_benchmarking_llm_based_automated_cuda_debugging/)
- [\[NeurIPS 2026\] Precise Debugging Benchmark: Is Your Model Debugging or Regenerating?](https://en.papernotes.org/NeurIPS2026/code_intelligence/precise_debugging_benchmark_is_your_model_debugging_or_regenerating/)
- [\[NeurIPS 2026\] PBT-Bench: Benchmarking AI Agents on Property-Based Testing](https://en.papernotes.org/NeurIPS2026/code_intelligence/pbt-bench_benchmarking_ai_agents_on_property-based_testing/)
- [\[ICLR 2026\] VERINA: Benchmarking Verifiable Code Generation](../../ICLR2026/code_intelligence/verina_benchmarking_verifiable_code_generation.md)
- [\[ICLR 2026\] From Large to Small: Transferring CUDA Optimization Expertise via Reasoning Graph](../../ICLR2026/code_intelligence/from_large_to_small_transferring_cuda_optimization_expertise_via_reasoning_graph.md)

</div>

<!-- RELATED:END -->
