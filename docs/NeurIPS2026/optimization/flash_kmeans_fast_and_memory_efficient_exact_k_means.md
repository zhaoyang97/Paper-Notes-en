---
title: "Flash-KMeans: Fast and Memory-Efficient Exact K-Means"
date: 2026-10-30
description: "NeurIPS 2026 paper Flash-KMeans presents an IO-aware and contention-free exact k-means implementation for modern GPUs. By fusing distance calculation with an online argmin (FlashAssign) and turning atomic write contention into sorted segmented reductions (Sort-Inverse Update), it achieves up to 17.9x end-to-end speedups with zero approximation."
tags:
  - k-means
  - GPU Optimization
  - Hardware-Aware
  - FlashAttention
  - Online Clustering
  - Out-of-Core
content_hash: 603110472f8e07e3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/optimization/flash_kmeans_fast_and_memory_efficient_exact_k_means/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/optimization/flash_kmeans_fast_and_memory_efficient_exact_k_means/) for clean math rendering, diagrams, and cross-venue search.

# Flash-KMeans: Fast and Memory-Efficient Exact K-Means

**Conference**: NeurIPS 2026  
**arXiv**: [2603.09229](https://arxiv.org/abs/2603.09229)  
**Code**: [https://github.com/svg-project/flash-kmeans](https://github.com/svg-project/flash-kmeans)  
**Area**: Optimization  
**Keywords**: k-means, GPU acceleration, hardware-aware, online clustering, out-of-core streaming  
**Web**: [https://en.papernotes.org/NeurIPS2026/optimization/flash_kmeans_fast_and_memory_efficient_exact_k_means/](https://en.papernotes.org/NeurIPS2026/optimization/flash_kmeans_fast_and_memory_efficient_exact_k_means/)  

## TL;DR
Addressing the severe HBM IO bottleneck in the assignment stage and hardware atomic write contention in the centroid update stage of Lloyd's k-means on modern GPUs, Flash-KMeans introduces FlashAssign and Sort-Inverse Update to deliver up to 17.9x end-to-end speedups and out-of-core scalability to one billion points without any mathematical approximation.

## Background & Motivation
k-means has long served as a foundational clustering primitive across machine learning and data mining, traditionally deployed in offline workflows for dataset curation and embedding preprocessing. Historical algorithmic optimizations have predominantly targeted FLOP reductions, relying on techniques such as the triangle inequality to prune redundant distance evaluations, coreset sampling to estimate cluster shifts, or dual-metric formulations. However, the architectural paradigm of modern computing accelerators has created a sharp divergence between arithmetic throughput and memory bandwidth: on modern Tensor Core GPUs, dense floating-point operations are extremely inexpensive, whereas fragmented global memory round trips and lock synchronizations incur severe penalties. Consequently, algorithmic optimizations that reduce theoretical FLOPs at the expense of regular execution patterns fail to yield wall-clock speedups, and often perform worse due to branch divergence and high memory latency.

Concurrently, modern foundation model architectures have transformed k-means into an online, latency-critical primitive executed directly within training and inference pipelines. In retrieval systems, late-interaction vector quantization relies on rapid centroid matching; in long-context Large Language Models (LLMs), dynamic token clustering enables sparse attention routing and semantic KV-cache compression; and in video Diffusion Transformers (DiTs), batched k-means is invoked inside forward passes for spatial-temporal token permutation and extreme low-bit cache quantization. These workloads impose strict requirements on per-invocation latency, massive throughput, and scalability across large batch sizes. Yet existing standard GPU implementations (including FAISS, NVIDIA cuML, and fastkmeans) remain heavily bottlenecked: the assignment stage explicitly materializes the full $N \times K$ distance matrix in High Bandwidth Memory (HBM), generating at least $2 \cdot \Theta(NK)$ memory traffic; meanwhile, the update stage performs token-level scatter writes where threads atomically accumulate features into shared cluster buffers, causing severe lock contention on popular clusters and collapsing effective write bandwidth to a fraction of hardware peak.

To close this performance gap, this work rethinks the classical Lloyd iteration through the lens of modern AI system design. **Core idea: preserve the mathematically exact formulation of standard k-means while restructuring its low-level execution via FlashAssign to eliminate intermediate distance matrix materialization and Sort-Inverse Update to replace high-contention atomic scatter writes with regularized, segment-level on-chip reductions.**

## Method

### Overall Architecture
Flash-KMeans strictly maintains the alternating two-stage loop of Lloyd's algorithm—nearest-centroid assignment followed by centroid recalculation—while fundamentally transforming the physical dataflow across GPU memory hierarchies. In the assignment stage, FlashAssign takes data points $X \in \mathbb{R}^{N \times d}$ and centroids $C \in \mathbb{R}^{K \times d}$, computes distances in on-chip SRAM across 2D tiles, updates running minimum distances and indices in registers via an online argmin operator, and directly outputs cluster labels $a \in \{1,\dots,K\}^N$ without intermediate HBM writes. In the subsequent centroid update stage, Sort-Inverse Update performs an argsort on the 1D cluster assignment vector to construct an inverse mapping, allowing thread blocks (CTAs) to gather original features according to contiguous sorted segments, accumulate sums and counts locally in fast on-chip memory, and issue atomic additions to global memory only at segment boundaries. For billion-scale out-of-core regimes exceeding GPU VRAM capacity, a chunked stream overlap pipeline interleaves PCIe transfers with kernel execution, guided by a cache-aware compile heuristic that eliminates exhaustive auto-tuning latency under dynamic tensor shapes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Points X and Centroids C"] --> B["FlashAssign<br/>2D tiled distance compute and online argmin"]
    B --> C["Cluster Assignment Vector a"]
    C --> D["Sort-Inverse Update<br/>Label sorting and segment-level on-chip reduction"]
    D --> E["Updated Centroids C_new"]
    E -->|Check convergence / max steps| B
```

### Key Designs

**1. FlashAssign: Materialization-Free Assignment via Online Argmin**
To address the memory wall where materializing the $N \times K$ distance matrix in HBM dominates assignment latency, FlashAssign adopts an IO-aware design that fuses distance calculation and row-wise reduction into a single streaming kernel pass. Exploiting the Euclidean distance expansion $\|x_i - c_k\|_2^2 = \|x_i\|_2^2 + \|c_k\|_2^2 - 2 x_i^\top c_k$, each CTA responsible for a tile of points $B_N$ maintains running minimum distances $m_i \leftarrow +\infty$ and cluster indices $a_i \leftarrow -1$ in local registers. The kernel sequentially streams centroid tiles of size $B_K$ from HBM, using double buffering and asynchronous copy instructions (`cp.async`) to prefetch tile $C_{\mathrm{tile}}^{(t+1)}$ while computing matrix multiplications and distances between $X_{\mathrm{tile}}$ and $C_{\mathrm{tile}}^{(t)}$ on chip. Once tile-local distances are produced, the kernel evaluates tile minima $(\tilde{m}_i, \tilde{a}_i)$ and immediately updates the register states:

$$m_i \leftarrow \min(m_i, \tilde{m}_i), \qquad a_i \leftarrow \arg\min(m_i, \tilde{m}_i)$$

Because intermediate distances are discarded in registers immediately after updating the running argmin, global memory IO complexity drops from $\mathcal{O}(NK)$ to $\mathcal{O}(Nd + Kd)$, completely bypassing the $2 \cdot \Theta(NK)$ HBM round-trip traffic penalty.

**2. Sort-Inverse Update: Contention-Free Segmented Aggregation**
To eliminate the severe serialization caused by token-level atomic scatter writes in the centroid update stage, Sort-Inverse Update reorganizes the aggregation from a token-to-cluster push into a cluster-to-token pull. In conventional implementations, each thread atomically adds its token feature to the destination cluster buffer, creating massive contention when unbalanced cluster distributions cause hundreds of warps to lock the same HBM cache lines. Instead, Sort-Inverse Update performs an argsort exclusively on the lightweight 1D assignment vector $a$, generating permutation index `sorted_idx` and contiguous cluster sequence $a^{\mathrm{sorted}}$ without reordering the heavy point matrix $X$ in memory. Each CTA then processes a contiguous chunk $B_N$ of $a^{\mathrm{sorted}}$, detects contiguous sub-segments corresponding to identical cluster IDs $[u, v)$, and gathers corresponding feature vectors from $X$ using `sorted_idx[u:v]`. Partial sums and counts are accumulated entirely inside fast registers and shared memory, emitting only a single global atomic write per segment boundary:

$$\text{atomic\_add}(s_k, \Delta s_k), \qquad \text{atomic\_add}(n_k, \Delta n_k)$$

This restructuring reduces the worst-case number of global atomic operations from $\mathcal{O}(Nd)$ down to $\mathcal{O}((K + \lceil N/B_N \rceil) d)$, entirely relieving the write path from hardware lock congestion and cache-line thrashing.

**3. Chunked Stream Overlap and Cache-Aware Compile Heuristic**
To ensure end-to-end practical deployability across extreme dataset scales and dynamic invocation shapes, Flash-KMeans integrates two algorithm-system co-designs. When datasets exceed physical GPU VRAM capacity, the chunked stream overlap pipeline partitions inputs across host CPU memory, dispatching chunks over dual CUDA streams such that asynchronous PCIe host-to-device transfers are entirely hidden behind concurrent FlashAssign and Sort-Inverse compute kernels. Additionally, to avoid the prohibitive compilation latency of exhaustive search over dynamic input shapes, the system incorporates an analytical cache-aware heuristic. By evaluating target hardware L1 and L2 cache budgets against batch and dimension constraints, it directly predicts near-optimal tile parameters $(B_N, B_K)$ in milliseconds, eliminating warm-up overheads during online deployment.

## Key Experimental Results

### Main Results
All benchmarks were conducted on an NVIDIA H200 GPU running CUDA 12.8, evaluated against fast_pytorch_kmeans, fastkmeans (a Triton-optimized baseline), NVIDIA cuML, and FAISS-GPU. The table below presents end-to-end latency per iteration across standard workload regimes:

| Dataset / Workload Shape | fast_pytorch_kmeans | fastkmeans | cuML | FAISS-GPU | Flash-KMeans (Ours) | Gain vs. Best Baseline |
|---|---|---|---|---|---|---|
| $N=8\text{M}, K=1024, D=128$ | 321.4 ms | 36.8 ms | 582.0 ms | 3620.0 ms | **17.9 ms** | **17.9x (94.4% drop)** |
| $N=1\text{M}, K=65536, D=512$ | OOM | 128.6 ms | OOM | OOM | **23.8 ms** | **5.4x (OOM bypass)** |
| $N=65\text{K}, K=1024, D=128, B=32$ | 94.5 ms | 15.2 ms | 210.0 ms | 1850.0 ms | **6.2 ms** | **15.3x (Batched speedup)** |
| $N=10^9, K=32768, D=128$ (Out-of-Core) | OOM | 261.8 s | OOM | OOM | **41.4 s** | **6.3x (Billion-scale)** |

### Ablation Study & Microbenchmarks
To isolate the speedups contributed by individual kernel designs, isolated microbenchmarks were conducted on the assignment and update stages ($D=128$):

| Stage & Benchmark Configuration | Baseline Latency | Ours Kernel Latency | Speedup | Core Mechanism & Takeaway |
|---|---|---|---|---|
| Assignment ($N=1\text{M}, K=8192$) | 122.5 ms | **5.8 ms** | **21.2x** | FlashAssign eliminates $N \times K$ HBM materialization, achieving near-compute-bound speed |
| Centroid Update ($B=1, N=33\text{M}, K=4096$) | 48.6 ms | **7.7 ms** | **6.3x** | Sort-Inverse Update eliminates scatter contention, restoring write bandwidth toward line rate |
| Configuration Search ($N=8\text{M}, K=65536$) | 328.0 s (Exhaustive) | **1.87 s** (Heuristic) | **175x** | Cache-aware analytical tuning slashes time-to-first-run within <0.3% of optimal runtime |

### Key Findings
- **Memory IO dwarfs arithmetic compute**: In standard implementations with $N=65536, K=1024, D=128$, matrix multiplication takes only 2.6 ms, whereas writing and immediately reading the distance matrix consumes 23 ms (nearly 90% of assignment time); FlashAssign completely removes this traffic.
- **Write contention severely throttles effective bandwidth**: On an H200 GPU, irregular atomic writes in the standard update stage achieve only ~50 GB/s effective bandwidth; Sort-Inverse Update absorbs reductions on chip, avoiding cache-line serialization and saturating reduction throughput.
- **Out-of-core pipeline and heuristics provide cost-free scaling**: In extreme out-of-core setups ($N=400\text{M}, K=16384$), stream overlapping achieves a 10.5x end-to-end acceleration by hiding PCIe latency. Concurrently, the cache-aware heuristic matches the exhaustively tuned oracle performance within 0.3% while cutting configuration overhead by up to 175x.

## Highlights & Insights
- **Extending the IO-aware paradigm to classic machine learning**: Much like FlashAttention bypassed $N \times N$ attention matrix materialization, Flash-KMeans reveals that k-means efficiency is bounded by memory hierarchy bottlenecks rather than FLOPs. Restructuring data dependencies unlocks massive acceleration while preserving mathematical exactness.
- **Replacing atomic contention with sorted segmented reduction**: When dealing with irregular or skewed gather-scatter workloads (such as MoE dispatching or graph clustering), direct global atomic additions throttle hardware parallelism. Flash-KMeans proves that sorting a lightweight 1D index to enable localized on-chip reductions yields substantial net latency gains.
- **Plug-and-play enablement for online model architectures**: By avoiding heuristic pruning or approximate centroids, Flash-KMeans can be directly integrated into training graphs and real-time generation pipelines (e.g., token routing in sparse Transformers and KV-cache quantization in generative video) without accuracy drift.

## Limitations & Future Work
- **High feature dimension scaling**: FlashAssign relies on tiling centroids and point features inside shared memory and registers. For very large feature dimensions ($D \ge 4096$), register pressure increases, potentially decreasing CTA occupancy and requiring dimension slicing or projection.
- **Marginal returns on highly sparse, tiny sample sets**: The overhead of argsort in Sort-Inverse Update is amortized over dense cluster segments ($N \gg K$); in extreme boundary cases where $N \approx K$ or clusters contain only 1-2 points, sorting overhead may offset atomic savings.
- **Future directions**: The authors plan to generalize hardware-aware execution to spherical k-means, Gaussian Mixture Models (GMMs), and non-Euclidean distance metrics, while integrating the kernel into online inference frameworks like vLLM and FlashInfer for adaptive long-sequence token compression.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Angle k-means: Accelerating Exact k-means via Angular Relationships](../../ICLR2026/optimization/angle_k-means.md)
- [\[NeurIPS 2026\] A Memory Efficient Unified Algorithm for Online Learning of Linear Dynamical Systems](https://en.papernotes.org/NeurIPS2026/optimization/a_memory_efficient_unified_algorithm_for_online_learning_of_linear_dynamical_sys/)
- [\[NeurIPS 2026\] BROS: Bias-Corrected Randomized Subspaces for Memory-Efficient Single-Loop Bilevel Optimization](https://en.papernotes.org/NeurIPS2026/optimization/bros_bias_corrected_randomized_subspaces_for_memory_efficient_single_loop_bileve/)
- [\[NeurIPS 2026\] Flash-SD-KDE: Accelerating SD-KDE with Tensor Cores](https://en.papernotes.org/NeurIPS2026/optimization/flash_sd_kde_accelerating_sd_kde_with_tensor_cores/)
- [\[NeurIPS 2026\] Best Arm Identification for Bandits with Shifting Means](https://en.papernotes.org/NeurIPS2026/optimization/best_arm_identification_for_bandits_with_shifting_means/)

</div>

<!-- RELATED:END -->
