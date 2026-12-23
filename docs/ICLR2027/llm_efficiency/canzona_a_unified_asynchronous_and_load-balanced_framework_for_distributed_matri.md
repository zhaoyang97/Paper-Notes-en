---
title: >-
  [Paper Note] Canzona: A Unified, Asynchronous, and Load-Balanced Framework for Distributed Matrix-based Optimizers
description: >-
  [ICLR 2027][LLM Efficiency][Matrix-based Optimizers] Canzona decouples logical optimizer assignment from physical parameter placement via alpha-balanced DP static partitioning and TP micro-group All-to-All scheduling, achieving 1.57x end-to-end and 5.8x optimizer-step speedups on Qwen3-32B across 256 GPUs with zero fidelity loss.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Matrix-based Optimizers
  - Distributed Training
  - Load Balancing
date: 2026-12-19
content_hash: 513d738925ccabaf
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/canzona_a_unified_asynchronous_and_load-balanced_framework_for_distributed_matri/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/canzona_a_unified_asynchronous_and_load-balanced_framework_for_distributed_matri/) for clean math rendering, diagrams, and cross-venue search.

# Canzona: A Unified, Asynchronous, and Load-Balanced Framework for Distributed Matrix-based Optimizers

**Conference**: ICLR 2027  
**arXiv**: [2602.06079](https://arxiv.org/abs/2602.06079)  
**OpenReview**: [https://openreview.net/forum?id=Pi6m3hGMbz](https://openreview.net/forum?id=Pi6m3hGMbz)  
**Area**: LLM Efficiency  
**Keywords**: Matrix-based Optimizers, Distributed Training, Load Balancing, ZeRO-1, Tensor Parallelism  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/canzona_a_unified_asynchronous_and_load-balanced_framework_for_distributed_matri/](https://en.papernotes.org/ICLR2027/llm_efficiency/canzona_a_unified_asynchronous_and_load-balanced_framework_for_distributed_matri/)  

## TL;DR
Canzona decouples logical optimizer-task assignment from physical parameter distribution through $\alpha$-balanced static partitioning for Data Parallelism and asynchronous micro-group scheduling for Tensor Parallelism, reconciling matrix-based optimizer atomicity with Megatron parallelism to achieve a 1.57× end-to-end speedup and 5.8× lower optimizer-step latency on Qwen3-32B across 256 GPUs without altering optimizer mathematics.

## Background & Motivation
As large language models continue to scale, matrix-based optimizers such as Muon, Shampoo, and SOAP have demonstrated markedly better convergence efficiency than element-wise optimizers like AdamW and SGD by exploiting second-order curvature or matrix orthogonalization. Deploying them in modern large-scale training stacks such as Megatron, however, exposes a fundamental system-algorithm conflict: ZeRO-1 flattens parameters into contiguous `param_and_grad_buffer` buckets and slices them into uniform shards regardless of tensor boundaries, while Tensor Parallelism (TP) splits individual weight matrices across devices. This physical fragmentation directly violates the **Atomicity Constraint** of matrix-based optimizers, whose core operators (e.g., SVD or Newton-Schulz iterations) mathematically require holistic access to full 2D tensors.

Existing workarounds force painful trade-offs among compute efficiency, communication bandwidth, and algorithmic fidelity. Synchronous baselines (DDP replication or synchronous TP All-Gather) preserve atomicity at the cost of redundant matrix computation across every rank. Layer-wise partitioning schemes such as NVIDIA's `layerwise_optimizer` preserve exactness by assigning whole layers globally by load, but this scrambles the sequential physical order of parameters inside ZeRO-1 buckets; the resulting **Geometric Incompatibility** prevents bucket-coalesced Reduce-Scatter and forward-overlapped All-Gather, forcing a fallback to 2×-volume All-Reduce plus extra weight-synchronization collectives during the optimizer step. Conversely, algorithmic approximations—such as block-diagonal Shampoo, shard-local orthogonalization (MuonBP), or low-rank updates (Dion)—reduce communication by altering the update rule, sacrificing mathematical fidelity and optimizer generality.

Canzona approaches this bottleneck by strictly separating logical optimizer ownership from physical parameter placement, applying complementary zero-communication and bandwidth-saturating strategies across inter-node DP and intra-node TP while neutralizing non-linear workload stragglers offline. **Core idea: preserve exact matrix-based optimizer semantics by combining ZeRO-1-aligned $\alpha$-balanced static boundary-shifting for zero-communication DP updates with an offline-scheduled asynchronous micro-group All-to-All pipeline for TP.**

## Method

### Overall Architecture
Canzona operates as a unified, optimizer-agnostic execution layer within Megatron that performs millisecond-scale offline planning during initialization to produce a static distributed schedule. On the bandwidth-constrained inter-node DP plane, it shifts bucket partition boundaries strictly along parameter boundaries without reordering the contiguous buffer, enabling zero-communication local matrix updates while retaining bucket-coalesced forward/backward communication overlap. On the high-bandwidth intra-node TP plane (e.g., NVLink), it statically assigns each split tensor's update to a designated Host Rank and batches updates into capacity-bounded Micro Groups executed asynchronously via fused All-to-All collectives.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Input: Model Parameters &<br/>Megatron Topology (DP / TP)"] --> C["Optimizer-Agnostic Unified Cost Abstraction<br/>Generic task cost via numel"]
    C -->|DP Plane: Inter-node Zero-Comm| DP["Static Layout & α-Balanced DP Partitioning<br/>Boundary shifting + variable-size overlap"]
    C -->|TP Plane: Intra-node Fused Gather| TP["TP Asynchronous Micro-Group Scheduling with Greedy Rollback<br/>Static Host Ranks + fused All-to-All"]
    DP --> OUT["Output: Load-Balanced, Zero-Fidelity-Loss<br/>Distributed Matrix-Optimizer Updates"]
    TP --> OUT
```

### Key Designs

**1. Optimizer-Agnostic Unified Cost Abstraction: decoupling scheduling from optimizer mathematics**

Matrix-based optimizers exhibit diverse non-linear computational profiles—ranging from Newton-Schulz iterations in Muon to cubic-complexity SVD or eigendecomposition in Shampoo and SOAP—making optimizer-specific performance models brittle and hard to maintain. Canzona abstracts every tensor update as a generic atomic task parameterized only by a scalar cost metric $\mathcal{W}(p)$, leaving the optimizer's internal mathematics completely untouched so that Muon, Shampoo, SOAP, and future matrix-based optimizers run on the exact same scheduling engine.

Although the formulation accepts arbitrary non-linear cost functions, Canzona defaults to parameter count $\mathcal{W}(p)=\text{numel}(p)$ in practice. Because Transformer weights cluster into a small number of regular shape families, `numel` correlates strongly with actual matrix-op cost; controlled measurements on Qwen3-32B (DP=16, TP=8) show that scheduling with exact FLOPs versus `numel` produces nearly identical optimizer-step latencies (0.0717 s vs. 0.0718 s, a $10^{-4}$ s difference), securing universality without sacrificing balance.

**2. Static Layout & $\alpha$-Balanced DP Partitioning: satisfying atomicity, ZeRO-1 geometry, and load balance**

Standard ZeRO-1 equal-chunk slicing ($S=|B|/R$) splits individual tensors across ranks, whereas global layer-wise load balancing interleaves rank ownership within buckets and breaks bucket-coalesced Reduce-Scatter. Canzona enforces an atomic static ownership rule anchored to each parameter's starting offset in the flattened buffer: within each bucket $B_i$, it shifts the slicing vector $\mathbf{s}_i=[s_{i,0},\dots,s_{i,R}]$ strictly onto feasible parameter boundaries $\mathcal{U}_i$ without physically reordering parameters. Preserving this monotonic physical layout satisfies both the Atomicity Constraint and ZeRO-1 Geometric Constraints, allowing runtime execution to use variable-size Reduce-Scatter overlapped with backward passes, zero-communication local matrix updates during the optimizer step, and variable-size All-Gather overlapped with forward passes.

Because naive atomic partitioning creates severe computational stragglers and memory spikes, Canzona formulates boundary placement as a joint optimization over global DP load deviation $\mathcal{J}_{\text{DP}}$ and per-bucket communication uniformity $\mathcal{J}_{\text{Comm}}$:

$$\mathcal{J}_{\text{DP}} = \max_{r}\left|\sum_{i=1}^{N} L_{i,r} - \mu_{\text{load}}\right|, \qquad \mathcal{J}_{\text{Comm}} = \sum_{i=1}^{N}\sum_{r=1}^{R}\left|S_{i,r} - \frac{|B_i|}{R}\right|$$

The offline **$\alpha$-Balanced Greedy LPT** algorithm virtually sorts buckets in descending order of total load so heavy buckets are placed while load deficits remain flexible. For each bucket, it computes per-rank deficits $\mathbf{d}=[\max(0,\mu-L_r)]$ to form a compensatory basis $\mathbf{v}_{\text{fill}}=\mathbf{d}/\sum d$, blends it with the uniform ZeRO basis $\mathbf{v}_{\text{even}}=[1/R,\dots,1/R]$ via $\mathbf{v}^*=(1-\alpha)\mathbf{v}_{\text{even}}+\alpha\mathbf{v}_{\text{fill}}$, and discretizes the resulting cumulative targets onto the nearest valid parameter boundaries. Sweeping $\alpha\in[0,1]$ trades off bucket communication uniformity ($\alpha\to 0$) against optimizer compute balance ($\alpha\to 1$); because Megatron's forward/backward overlap masks minor shard-size non-uniformity, $\alpha=1.0$ achieves the fastest end-to-end step time.

**3. TP Asynchronous Micro-Group Scheduling with Greedy Rollback: hiding reconstruction overhead intra-node**

Under TP, every weight matrix is physically sharded across intra-node GPUs, and synchronous baselines (TP-SC) gather full tensors and redundantly execute identical matrix updates on all TP ranks. Canzona instead assigns each split parameter to a static Host Rank where its full optimizer states are initialized and kept permanently local, eliminating all parameter-weight and optimizer-state transfers.

To avoid small-kernel overhead from per-tensor collectives while preventing peak-memory blowups from global gradient fusion, Canzona partitions TP parameters into a sequence of capacity-bounded Micro Groups $\mathbb{M}=\{M_1,\dots,M_K\}$ capped by $C_{\max}$. At runtime, each Micro Group executes a four-stage asynchronous lifecycle: (1) a single fused All-to-All gathers only gradient shards onto their designated Host Ranks; (2) Host Ranks compute full matrix updates in parallel using local states ($\Delta W = \text{Muon}_{\text{step}}(G, \text{States}_{\text{local}})$); (3) Host Ranks slice $\Delta W$ and scatter update shards back via a fused All-to-All; and (4) each rank applies its received shard locally.

Offline group construction uses **Global LPT with Greedy Rollback** to optimize lexicographical objectives: first minimizing within-group load spread $\Phi_1(M_k)=\max_r(\mathcal{L}_{k,r})-\min_r(\mathcal{L}_{k,r})$, and second maximizing group saturation $\Phi_2(M_k)=\sum_r \mathcal{L}_{k,r}$ subject to $\max_r(\mathcal{L}_{k,r})\le C_{\max}$. Parameters are sorted globally by descending cost and tentatively appended to the active group; after each addition, a min-heap LPT simulator (`MinHeapSolver`) computes the exact makespan $L_{\max}$. Whenever $L_{\max}>C_{\max}$, the scheduler rolls back the overflowing tensor, finalizes the current group, and seeds the next group with that tensor. The entire offline pass runs in $O(N\log N)$ time—completing in milliseconds for Qwen3-32B.

## Key Experimental Results

### Main Results
Evaluated primarily on 256 GPUs (Qwen3-32B, Muon, DP=32, TP=8, sequence length 4096, batch size 1 per DP rank) against NVIDIA's `layerwise_optimizer` (`NV-layerwise`), Synchronous Compute (`SC`), and un-balanced Asynchronous Compute (`ASC`), alongside generalization tests on Qwen3-14B (PP=2, DP=32, TP=4) with Shampoo and SOAP:

| Setting & Metric | Baseline (NV-layerwise / SC / ASC) | Canzona (LB-ASC) | Gain / Effect |
|---|---|---|---|
| Qwen3-32B Total Iteration Time (vs. NV-layerwise, DP32-TP8) | 1.381 s | **0.877 s** | **1.57× speedup** |
| Qwen3-32B Optimizer Step Latency (vs. NV-layerwise, DP32-TP8) | 0.383 s | **0.066 s** | **5.8× speedup** |
| Qwen3-32B Fwd-Bwd Pass Time (vs. NV-layerwise, DP32-TP8) | 0.998 s | **0.811 s** | **1.23× speedup** |
| Qwen3-32B Optimizer Step Latency (vs. NV-layerwise, DP16-TP8) | — (see Fig. 6) | Substantially lower | **~8.3× speedup** |
| DP Load-Balance Ratio $R_{LB}$ (FLOPs / Memory, vs. ASC) | 3.24× / 2.46× | **1.43× / 1.11×** | Stragglers sharply reduced |
| TP Load-Balance Ratio $R_{LB}$ (FLOPs / Memory, vs. ASC) | 3.24× / — | **2.46× / 1.16×** | Variance flattened |
| Qwen3-14B Shampoo Optimizer Latency (vs. SC, 256 GPUs) | 3.313 s | **0.110 s** | **>30× speedup** |
| Qwen3-14B Shampoo/SOAP FLOPs $R_{LB}$ (vs. ASC) | >2.0 | **≈1.05** | Near-ideal balance |

Precision verification on Qwen3-1.7B trained over 400B tokens (DP=8, TP=4) confirms that training loss trajectories under LB-ASC for Muon, Shampoo, and SOAP are indistinguishable from the synchronous baseline, validating zero mathematical fidelity loss.

### Ablation Study

| Ablation Config | Key Metric | Note |
|---|---|---|
| DP Balance Factor $\alpha$ (128 GPUs, PP=8, DP=16, Qwen3-32B) | Muon latency decreases monotonically from $\alpha=0.0$ to $1.0$ | Fwd-Bwd stays stable as overlap hides bucket non-uniformity; $\alpha=1.0$ is optimal |
| TP Micro-Group Fusion: No-Fuse (128 GPUs, DP=16, TP=8) | Optimizer latency ≈0.11 s | Per-tensor collectives suffer high kernel launch overhead and low bandwidth utilization |
| TP Micro-Group Fusion: $C_{\max}=512\text{MB}$ / $\ge 1024\text{MB}$ | Drops to ≈0.073 s and plateaus | Fused All-to-All saturates intra-node bandwidth around 512–1024 MB |
| Cost Metric: Exact FLOPs vs. `numel` (Qwen3-32B, DP=16, TP=8) | 0.0717 s vs. 0.0718 s | Negligible $\approx 10^{-4}$ s gap confirms `numel` is an accurate universal proxy |
| Scaling (up to 512 GPUs; DP 16→128, TP 2→8, 1.7B→32B) | DP $R_{LB}\approx 1.0$ remains flat | ASC degrades linearly with scale, whereas LB-ASC stays balanced across topologies |

### Key Findings
- **Dual-source end-to-end speedup**: The 1.57× iteration speedup over `NV-layerwise` stems from both a 5.8× drop in optimizer-step latency (eliminating redundant compute and explicit weight broadcasts) and a 1.23× faster Fwd-Bwd pass (preserving ZeRO-1 geometry so Reduce-Scatter replaces 2×-volume All-Reduce, closely tracking the AdamW Reduce-Scatter lower bound).
- **Compute stragglers dominate over communication non-uniformity**: Both the $\alpha$-sweep and parallelism-scaling studies show that Megatron's pipelined communication overlap absorbs minor variable-size bucket imbalances, making aggressive compute load balancing ($\alpha=1.0$) strictly superior.
- **Widening gains at larger scale and heavier optimizers**: As model size scales from 1.7B to 32B or when switching from Muon to heavier cubic-cost optimizers like Shampoo and SOAP (>30× optimizer-step speedup), matrix operations dominate step latency and amplify Canzona's advantage.

## Highlights & Insights
- **Boundary-shifting without reordering**: Diagnosing Geometric Incompatibility as the root cause of `layerwise_optimizer`'s Fwd-Bwd slowdown leads to a clean fix—shifting bucket cut points along atomic parameter boundaries preserves monotonic ZeRO-1 geometry, keeping both zero-communication DP updates and overlapped Reduce-Scatter intact.
- **Topology-aware separation of DP and TP**: Keeping inter-node DP strictly communication-free during the optimizer step while confining tensor reconstruction to high-bandwidth intra-node TP via fused All-to-All aligns the algorithm directly with modern GPU cluster hierarchy.
- **Simple cost proxy for full optimizer generality**: Showing that `numel` matches exact FLOPs scheduling within $10^{-4}$ s unlocks a truly optimizer-agnostic scheduler; this offline static-planning pattern can transfer directly to PyTorch FSDP (especially ZeRO-2/3) and other tensor-level custom operators.

## Limitations & Future Work
- **Empirical evaluation limited to Megatron**: Although Appendix D.4 outlines how TP micro-group scheduling maps to PyTorch FSDP (ZeRO-1/2/3) and highlights the 2D communication-mesh complexity of combining TP with FSDP-ZeRO2/3, no empirical FSDP benchmarks are reported.
- **Assumptions on parameter-shape regularity**: Using `numel` as a universal proxy relies on the regular shape groupings of dense Transformer architectures (Qwen3); its accuracy on highly heterogeneous architectures—such as large sparse MoE models or multimodal encoders with skewed matrix aspect ratios—remains unverified.
- **Residual TP load imbalance**: Under DP=32 and TP=8, TP FLOPs $R_{LB}$ improves from 3.24× to 2.46× but still trails DP's 1.43× due to indivisible tensor granularity and the $C_{\max}$ cap; finer-grained cross-layer pipelining or adaptive group sizing could narrow this gap further.

## Related Work & Insights
- **vs NVIDIA `layerwise_optimizer`**: Both preserve exact optimizer mathematics, but `layerwise_optimizer` assigns whole layers by global load and breaks ZeRO-1 bucket geometry, forcing 2×-volume All-Reduce in backward passes plus explicit weight redistribution; Canzona preserves bucket-coalesced Reduce-Scatter and hides TP reconstruction, delivering 1.57× faster iterations.
- **vs Algorithmic approximations (Block-diagonal Shampoo, MuonBP, Dion)**: Approximation methods avoid full-tensor communication via block-diagonal preconditioners, shard-local orthogonalization, or low-rank subspaces, risking convergence drift and tying engineering to one algorithm; Canzona operates purely at the system level with zero fidelity loss across any matrix-based optimizer.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Decoupling logical optimizer ownership from physical layout to resolve ZeRO-1 geometric incompatibility is a sharp, well-grounded systems contribution.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong large-scale validation across Qwen3 1.7B–32B, up to 512 GPUs, three matrix-based optimizers, and 400B-token precision checks, missing only FSDP and MoE experiments.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formulation, intuitive visual comparisons, and thorough appendix analyses of geometric constraints and scheduling heuristics.
- Value: ⭐⭐⭐⭐⭐ Immediately practical for teams scaling LLM pretraining with Muon, Shampoo, SOAP, or emerging matrix-based optimizers on Megatron clusters.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] DualMap: Enabling Both Cache Affinity and Load Balancing for Distributed LLM Serving](../../ICLR2026/llm_efficiency/dualmap_enabling_both_cache_affinity_and_load_balancing_for_distributed_llm_serv.md)
- [\[NeurIPS 2025\] A Unified Framework for Establishing the Universal Approximation of Transformer-Type Architectures](../../NeurIPS2025/llm_efficiency/a_unified_framework_for_establishing_the_universal_approxima.md)
- [\[NeurIPS 2025\] FlowMoE: A Scalable Pipeline Scheduling Framework for Distributed MoE Training](../../NeurIPS2025/llm_efficiency/flowmoe_a_scalable_pipeline_scheduling_framework_for_distributed_mixture-of-expe.md)
- [\[ICLR 2026\] Long-Context Attention Benchmark: From Kernel Efficiency to Distributed Context Parallelism](../../ICLR2026/llm_efficiency/long-context_attention_benchmark_from_kernel_efficiency_to_distributed_context_p.md)
- [\[ICLR 2026\] Scaling Large Vision-Language Model RL Training via Efficient Load Balancing](../../ICLR2026/llm_efficiency/scaling_large_vision-language_model_rl_training_via_efficient_load_balancing.md)

</div>

<!-- RELATED:END -->
