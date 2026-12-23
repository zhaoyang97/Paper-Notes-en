---
title: >-
  [Paper Note] LunaTP: Enabling Efficient and Scalable Tensor Product for Equivariant MLIPs
description: >-
  [ICLR 2027][Physics & Scientific Computing][Equivariant MLIPs] LunaTP accelerates Clebsch-Gordan tensor product convolutions and up to third-order derivatives via node-centric on-chip reduction, budgeted path-group parallelism, and multi-level compile-time reuse, achieving up to 250.0x kernel speedup and 28.7x training throughput gain over e3nn on H100.
tags:
  - ICLR 2027
  - Physics & Scientific Computing
  - Equivariant MLIPs
  - Clebsch-Gordan Tensor Product
  - GPU Kernel Optimization
date: 2026-12-19
content_hash: e6eeafb9a94b01e1
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/physics/lunatp_enabling_efficient_and_scalable_tensor_product_for_equivariant_mlips/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/physics/lunatp_enabling_efficient_and_scalable_tensor_product_for_equivariant_mlips/) for clean math rendering, diagrams, and cross-venue search.

# LunaTP: Enabling Efficient and Scalable Tensor Product for Equivariant MLIPs

**Conference**: ICLR 2027  
**arXiv**: [2610.18393](https://arxiv.org/abs/2610.18393)  
**OpenReview**: [https://openreview.net/forum?id=mnSqH5lBww](https://openreview.net/forum?id=mnSqH5lBww)  
**Code**: [https://github.com/HPC-AI-Team/LunaEquivariance](https://github.com/HPC-AI-Team/LunaEquivariance)  
**Area**: Physics & Scientific Computing  
**Keywords**: equivariant MLIPs, Clebsch-Gordan tensor product, GPU kernel optimization, node-centric execution, higher-order differentiation  
**Web**: [https://en.papernotes.org/ICLR2027/physics/lunatp_enabling_efficient_and_scalable_tensor_product_for_equivariant_mlips/](https://en.papernotes.org/ICLR2027/physics/lunatp_enabling_efficient_and_scalable_tensor_product_for_equivariant_mlips/)  

## TL;DR
LunaTP accelerates Clebsch-Gordan tensor product (CGTP) convolutions—the core bottleneck of equivariant machine learning interatomic potentials (MLIPs)—through node-centric on-chip reduction, budgeted path-group parallelism, and multi-level compile-time reuse extended up to third-order derivatives, achieving up to 250.0x kernel speedup and 28.7x end-to-end training throughput gain over e3nn on an NVIDIA H100 without altering the mathematical formulation.

## Background & Motivation
Equivariant machine learning interatomic potentials (MLIPs)—such as NequIP, MACE, SevenNet, and Equiformer—enable atomistic simulations approaching quantum-mechanical accuracy, yet their core Clebsch-Gordan tensor product (CGTP) convolution scales as $\mathcal{O}(L_{\max}^6)$ with the maximum angular-momentum degree $L_{\max}$ and routinely accounts for over 70% of training time. Prior optimization efforts fall into two camps. Algorithm-level approaches (e.g., SO(2) convolutions, Fused Tensor Product, Gaunt Tensor Product) reformulate the tensor product or restrict its degrees of freedom, trading expressivity for efficiency. Operator-level approaches (e.g., e3nn, cuEquivariance, FlashTP, OpenEquivariance) preserve the full CGTP formulation and accelerate GPU execution via kernel fusion and sparsity exploitation.

Even among operator-level backends, however, substantial performance bottlenecks remain. Edge-parallel execution, adopted by FlashTP and OpenEquivariance, computes per-edge CGTPs independently and scatters messages to destination nodes; concurrent updates to the same node induce heavy global atomic write contention and hardware serialization—profiling on an NVIDIA H100 shows that aggregation alone can consume over 30% of runtime. Switching naively to node-centric reduction (one thread block per node) removes per-edge atomics but introduces two new tensions: skewed node-degree distributions in atomistic graphs and highly uneven nonzero CG counts across coupling paths create severe load imbalance, while fusing all paths that share inputs keeps too many output accumulators live in registers throughout neighbor traversal, triggering register spilling and hurting occupancy (full fusion runs more than 35.4% slower than bounded fusion).

This paper targets full-expressivity CGTP acceleration while simultaneously supporting the second- and third-order backward passes required by force- and Hessian-supervised conservative MLIPs. **Core idea: reorganize CGTP convolution around node-centric on-chip register reduction, use output-component-budgeted path-group parallelism with descending task ordering to jointly balance input reuse, register pressure, and load distribution, and layer compile-time sparse expansion, product reuse, and coefficient reuse across forward through third-order derivative passes.**

## Method

### Overall Architecture
LunaTP replaces the conventional three-step gather–TP–reduce sequence in equivariant MLIPs with a single fused GPU convolution operator while keeping an e3nn-compatible interface for irreps, instructions, and per-edge radial MLP weights. In the forward pass, the atomistic graph is stored in destination-node CSR format, and work is partitioned into `(destination node, path group, contiguous channel block)` tasks sorted in descending order of workload and mapped to GPU warps. Each warp assigns 32 consecutive channels across its 32 threads; every thread traverses all incoming edges of its destination node, evaluates compile-time sparse CG expressions with multi-level reuse directly into register accumulators, and writes back to global memory only once. First-, second-, and third-order backward passes reuse the exact same execution and reuse machinery by adapting CSR orientation to the reduction direction of each gradient target.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Inputs: node irreps, edge spherical harmonics<br/>radial MLP path weights & graph adjacency"] --> B["Node-Centric On-Chip Reduction<br/>Dest/src CSR traversal with register accumulation"]
    B --> C["Path-Group Parallelism & Task Ordering<br/>FFD grouping under output budget, warp mapping & descending sort"]
    C --> D["Sparse Expansion & Multi-Level Reuse<br/>Embedded nonzero CG terms, input, product & sign-shared coeff reuse"]
    D --> E["Higher-Order Differentiation & Low-Level Opts<br/>1st-3rd order backward by reduction target, branch fusion & multi-stream"]
    E --> F["Outputs: updated node irreps<br/>or 1st-3rd order derivative tensors"]
```

### Key Designs

**1. Node-Centric On-Chip Reduction: eliminating global atomic write contention**

Edge-parallel aggregation suffers from high-latency global atomic serialization whenever many neighbors update the same atom, whereas GPU registers offer orders-of-magnitude lower accumulation latency. LunaTP stores the adjacency list in CSR format indexed by destination node, parallelizing the outer loop over destination nodes, paths, and channels while letting each thread iterate sequentially over all incoming edges $j \in \mathcal{N}(i)$ of destination node $i$. At each edge, the thread loads source-node irreps, angular edge irreps, and the radial MLP path weight, forms the weighted edge feature $\widetilde{\mathbf{y}}_{ji}^{p,c} = w_{ji}^{p,c}\mathbf{y}_{ji}^{(l_2)}$, and accumulates only nonzero CG terms directly in registers:

$$\mathbf{A}_i^{p,c} = \sum_{j \in \mathcal{N}(i)} \left[\mathbf{x}_j^{(l_1,c)} \otimes \widetilde{\mathbf{y}}_{ji}^{p,c}\right]^{(l)}$$

Only after finishing the neighbor loop does each thread store its result once to global memory. This reduces global writes for a fixed path and channel from $\mathcal{O}(E)$ to $\mathcal{O}(N)$, eliminating cross-edge atomic contention while avoiding materialization of per-edge message tensors.

**2. Path-Group Parallelism & Task Ordering: balancing reuse, register pressure, and load balance**

Because register accumulators $\mathbf{A}_i^{p,c}$ must remain live across the entire inner edge loop, processing each path alone sacrifices input reuse, whereas fusing all paths sharing inputs overflows registers. LunaTP bounds the per-channel output components retained by any path group $G$ under a budget $\beta$ ($\beta = 16$ by default):

$$R_G = \sum_{p \in G}(2l_p + 1) \le \beta$$

Paths are packed into independent groups via First-Fit Decreasing (FFD) ordered by descending output dimension. Parallel work is partitioned into $(i, G, B)$ tasks, where a single warp processes destination node $i$, path group $G$, and a contiguous block $B$ of 32 channels—each thread handles one channel across all paths in $G$, reusing loaded features and completing the full edge reduction on chip without extra cross-warp fixup kernels. To mitigate tail latency caused by skewed atom degrees and uneven per-path CG counts within a thread block, LunaTP sorts path groups in descending order of total nonzero CG terms and sorts nodes within each group by descending degree, placing heavy tasks first and co-locating similar-cost warps in the same block.

**3. Sparse Expansion & Multi-Level Reuse: cutting memory traffic and arithmetic at code-generation time**

CG coefficient tensors are over 70% sparse and depend solely on the path definition rather than the graph or features. At operator construction time, LunaTP embeds normalized nonzero CG coefficients and component indices directly into generated CUDA kernels, removing runtime table lookups and zero checks. On top of sparsity, it exploits three levels of reuse: cross-path input reuse loads each shared source and edge component once per inner-loop iteration for all paths in the group; product reuse organizes CG contractions by input component pair $(m_1, m_2)$ so each product $q_{m_1 m_2} = x_{j,m_1}^{(l_1,c)}\widetilde{y}_{ji,m_2}^{p,c}$ is computed once and fanned out to every dependent output component; and coefficient reuse detects input pairs within a path whose coefficient vectors across all output components match up to a sign ($\mathbf{C}_{m'_1 m'_2}^p = \pm \mathbf{C}_{m_1 m_2}^p$), combining products before multiplying by the shared coefficients:

$$q_{m_1 m_2}\mathbf{C}_{m_1 m_2}^p + q_{m'_1 m'_2}\mathbf{C}_{m'_1 m'_2}^p = (q_{m_1 m_2} \pm q_{m'_1 m'_2})\mathbf{C}_{m_1 m_2}^p$$

Together, these three levels reduce global loads, input multiplications, and coefficient multiplications.

**4. Higher-Order Differentiation & Low-Level Optimizations: native support for force and Hessian supervision**

Conservative MLIPs require first derivatives of energy for forces (needing double-backward during EFS training) and second derivatives for phonon/Hessian supervision (needing triple-backward during EFSH training). LunaTP generalizes node-centric reduction and multi-level reuse across first-, second-, and third-order backward passes by matching CSR orientation to each derivative's reduction domain: gradients with respect to source-node features $\mathbf{x}_j$ traverse a source-indexed CSR and reduce outgoing edges on chip, gradients with respect to incoming upstream gradients $\mathbf{g}_i$ reduce at destination nodes just like forward, and edge-feature and path-weight gradients are computed per edge (with an additional channel reduction for edge features). In double- and triple-backward, derivative branches sharing per-edge inputs are fused to avoid redundant loads, while independent branches execute concurrently across separate CUDA streams. Low-level GPU tuning further uses `__ldg` for read-only loads, coalesces path-weight accesses across contiguous channels within a warp, and structures accumulations as multiply-add instructions to emit hardware FMAs.

## Key Experimental Results

### Main Results
Evaluations are conducted on NVIDIA H100-80GB SXM GPUs (FP32, PyTorch 2.11) against e3nn, FlashTP, OpenEquivariance (OpenEq), and cuEquivariance (cuEq). Kernel microbenchmarks span 10 representative MLIP irrep configurations ($L_{\max}=2$ to $6$; 768 atoms / 37,304 edges by default, or 448 atoms / 20,386 edges for C8 and C10 due to e3nn OOM). End-to-end training benchmarks cover eight SOTA MLIPs on OMat-1M (EFS) and MPTrj-PFT (EFSH).

| Benchmark | Stage / Metric | LunaTP (Ours) | vs. e3nn | vs. OpenEq | Note |
|-----------|----------------|---------------|----------|------------|------|
| Kernel microbenchmark (10-case mean) | Forward | 0.076–0.755 ms | 58.9x mean | 3.93x mean | Peak memory is 4.0%–16.2% of e3nn |
| Kernel microbenchmark (10-case mean) | Backward | 0.214–2.79 ms | 70.7x mean | 5.93x mean | Up to 87.4x vs. e3nn (C10) |
| Kernel microbenchmark (10-case mean) | Double-bwd | 0.403–4.04 ms | 151.8x mean | 4.78x mean | Up to 250.0x vs. e3nn (C9) |
| Kernel microbenchmark (10-case mean) | Triple-bwd | 0.683–11.4 ms | 103.6x mean | 13.31x mean | ~48% of OpenEq peak memory; up to 17.1x vs. OpenEq |
| End-to-end training (Matched) | EFS / EFSH throughput | Fastest on all 8 models | 2.10–19.24x / 1.81–11.6x | 1.06–1.72x (EFSH) | SevenNet-Omni EFS reaches 18,024.6 atoms/s |
| End-to-end training (MaxBS) | EFS / EFSH throughput | Fastest on all 8 models | 2.30–25.6x / 3.50–28.7x | 1.14–2.10x / 1.34–3.11x | SevenNet-Omni EFSH reaches 7,956.0 atoms/s (28.7x) |
| MD inference (Si lattice) | TACE-L / NequIP-XL | 4.63x / 5.04x max atoms | 8.70x / 15.27x | 1.8x / 2.1x | Faster at both e3nn max size and fused-backend max size |

### Ablation Study
Systematic ablations are performed on configuration C5 (NequIP-XL, $L_{\max}=4$, FP32 forward) covering output component budget $\beta$, cross-path input reuse, task ordering, and compile-time reuse switches:

| Factor | Config | Latency (ms) | vs. Default | Note |
|--------|--------|--------------|-------------|------|
| Fusion scope (output budget) | Default $\beta=16$ (17 groups, 0 B spill) | 0.3449 | — | 64 registers, zero spill, lowest latency |
| Fusion scope (output budget) | All compatible paths (5 groups, 2976 B spill) | 0.5393 | +56.3% | Only configuration with register spilling |
| Fusion scope (output budget) | $\beta=8$ / $\beta=4$ | 0.3851 / 0.4167 | +11.6% / +20.8% | Smaller groups force extra neighbor traversals |
| Cross-path input reuse | Grouped by edge irrep baseline (25 groups) | 0.3688 | +7.0% | Cross-path reuse reduces to 17 groups, 0.3446 ms (-6.6%) |
| Task ordering (CG terms / degree) | Descending / Descending (default) | 0.3446 | — | Fixed fusion scope and warp count |
| Task ordering (CG terms / degree) | Descending / Ascending | 0.3895 | +13.0% | Node-degree ordering has the larger tail-latency impact |
| Task ordering (CG terms / degree) | Ascending / Descending | 0.3645 | +5.8% | Path-cost ordering also matters |
| Task ordering (CG terms / degree) | Ascending / Ascending | 0.4036 | +17.1% | Worst latency when both axes are reversed |
| Compile-time reuse | Product + Coeff enabled (default) | 0.3449 | — | Fixed fusion scope and warp count |
| Compile-time reuse | Coeff disabled / Both disabled | 0.3578 / 0.3565 | +3.7% / +3.4% | Coeff reuse retains shared products, so switches interact |

### Key Findings
- **Bounded fusion scope is the dominant kernel lever**: tightening fusion from all compatible paths to an output budget of $\beta=16$ eliminates 2,976 B of reported register spill stores and cuts latency substantially (full fusion is 56.3% slower, and remains 44.3%–53.0% slower even at fixed 8 or 16 warps).
- **Gains compound in higher-order derivatives and large-batch workloads**: cross-branch input and computation sharing in double- and triple-backward yields 151.8x and 103.6x mean speedups over e3nn, and 13.31x over OpenEq in triple-backward with ~48% of its peak memory; under MaxBS EFSH training, end-to-end speedups over OpenEq expand from 1.06–1.72x (Matched) to 1.34–3.11x.
- **Strong scaling, numerical fidelity, and hardware portability**: across atom count, average in-degree, $L_{\max}$, and channel-width sweeps, LunaTP is 2.4–10.3x faster than the best baseline at the largest comparable points, with the widest margins at high $L_{\max}$ and wide channels. Against e3nn FP64, FP32 RMSE stays at $10^{-7}$–$10^{-6}$ and FP64 RMSE at $10^{-16}$–$10^{-14}$, while NequIP-XL validation MAEs on MPTrj-PFT (E/F/S/H) stay within 0.3% of e3nn. On A100 and RTX 3090, LunaTP consistently outperforms all baselines, achieving its largest speedups over e3nn on RTX 3090 (75.3x–203.5x mean across stages) due to its higher compute-to-bandwidth ratio.

## Highlights & Insights
- **Translating register pressure into an explicit output-component budget**: bounding $R_G = \sum_{p \in G}(2l_p+1) \le \beta$ with FFD bin packing turns an opaque GPU occupancy problem into a clean compile-time constraint that captures cross-path input reuse with zero register spilling—a pattern transferable to other multi-output fused graph kernels.
- **Pairing node-centric reduction with two-axis descending task ordering**: splitting work by `(node, path group, channel block)` exposes intra-node parallelism without atomic contention, and sorting by descending nonzero CG count and node degree cuts 17.1% off latency without altering a single arithmetic instruction.
- **Unified operator design through third-order differentiation**: as phonon and Hessian supervision (EFSH) becomes essential for physically faithful MLIPs, treating 1st–3rd order backward passes with direction-adaptive CSR reduction, cross-branch sharing, and multi-stream overlap unlocks dramatically larger single-GPU batch sizes (e.g., MACE-L EFSH expands from 800 to 6,200 atoms).

## Limitations & Future Work
- **End-to-end speedups hit Amdahl's law on non-CGTP operators**: once LunaTP shrinks CGTP convolution down to 1%–5% of runtime (e.g., MACE-L or BAM), radial MLPs, spherical harmonics, linear layers, and graph utilities dominate; the authors note extending similar optimizations to remaining MLIP operators as future work.
- **Ablations and budget choice are validated on a single configuration**: Appendix C evaluates $\beta=16$ and reuse switches only on C5 ($L_{\max}=4$, FP32 forward); whether $\beta$ should be auto-tuned for higher degrees ($L_{\max} \ge 6$), FP64 (double register footprint), or different GPU microarchitectures remains unexplored.
- **Single-GPU kernel focus excludes JIT, CSR construction, and multi-GPU communication**: microbenchmarks omit initial JIT compilation and CSR transpose overhead, and multi-GPU distributed MD scaling with dynamic neighbor-list rebuilds is not yet evaluated.

## Related Work & Insights
- **vs FlashTP**: FlashTP also exploits CG sparsity and aggregates paths sharing source features, but relies on edge-parallel execution with global atomic contention during node aggregation and lacks triple-backward (EFSH) support; LunaTP uses node-centric on-chip reduction, budgeted path grouping, and full third-order differentiation.
- **vs OpenEquivariance (OpenEq)**: OpenEq JIT-generates sparse CG kernels and supports fused convolutions and higher-order derivatives, using sorted-edge accumulation plus a cross-warp fixup kernel in its deterministic mode. LunaTP eliminates edge splitting and fixup via path-group parallelism and adds product/coefficient reuse and cross-branch merging, averaging 3.93x–13.31x faster in microbenchmarks with half the peak memory in triple-backward.
- **vs cuEquivariance (cuEq)**: cuEq is strong when channel counts are uniform across degrees, but falls back to a naive kernel on non-uniform irrep layouts typical of real MLIPs (e.g., NequIP-XL, SevenNet-Omni); LunaTP delivers consistently high speedups regardless of channel uniformity.
- **vs Algorithm-level methods (SO(2), Gaunt Tensor Product)**: algorithm-level approaches alter parameterization or move to Fourier bases to lower asymptotic complexity at the cost of expressivity trade-offs; LunaTP is orthogonal, raising the hardware efficiency ceiling of exact CGTP with zero expressivity loss.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Solid systems and kernel-level innovation combining node-centric reduction, budgeted path-group parallelism, multi-level compile-time reuse, and unified third-order differentiation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 10 microbenchmarks (FP32/FP64, forward through triple-backward), 8 SOTA MLIPs on EFS/EFSH, MD inference, four-axis scaling, three GPUs, numerical stability, convergence, and ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from profiling bottlenecks to kernel design, with thorough appendices documenting raw numbers and higher-order derivative pseudocode.
- Value: ⭐⭐⭐⭐⭐ Practical drop-in backend for e3nn that meaningfully lowers the compute barrier for high-degree equivariant MLIPs and Hessian-supervised training, backed by open-source code.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] AQER: A Scalable and Efficient Data Loader for Digital Quantum Computers](../../ICLR2026/physics/aqer_a_scalable_and_efficient_data_loader_for_digital_quantum_computers.md)
- [\[ICLR 2027\] Langevin Flow Maps: Efficient Molecular Dynamics and Transition Path Sampling](langevin_flow_maps_efficient_molecular_dynamics_and_transition_path_sampling.md)
- [\[ICLR 2027\] Scale-Split Neural Operator for Memory- and Data-Efficient 3D Turbulence Prediction](scale-split_neural_operator_for_memory-_and_data-efficient_3d_turbulence_predict.md)
- [\[NeurIPS 2026\] Structured Unitary Tensor Network Representations for Circuit-Efficient Quantum Data Encoding](../../NeurIPS2026/physics/structured_unitary_tensor_network_representations_for_circuit-efficient_quantum_.md)
- [\[ICML 2026\] Interpretable Equivariant Marks for Contrastive Cosmological Inference](../../ICML2026/physics/interpretable_neural_marked_statistics_for_cosmological_inference.md)

</div>

<!-- RELATED:END -->
