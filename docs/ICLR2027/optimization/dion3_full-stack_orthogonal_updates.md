---
title: >-
  [Paper Note] Dion3: Full-Stack Orthogonal Updates
description: >-
  [ICLR 2027][Optimization & Theory][Muon] Full-stack acceleration of Muon via Gram Newton-Schulz, CuteDSL symmetric GEMM kernels, fractional row subselection with error feedback, and megabatched FSDP communication, cutting optimizer step time by up to 6x while matching or improving LLM pretraining loss.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Muon
  - Gram Newton-Schulz
  - Distributed Training
date: 2026-12-19
content_hash: 66da528807e6839a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/dion3_full-stack_orthogonal_updates/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/dion3_full-stack_orthogonal_updates/) for clean math rendering, diagrams, and cross-venue search.

# Dion3: Full-Stack Orthogonal Updates

**Conference**: ICLR 2027  
**arXiv**: [2608.11612](https://arxiv.org/abs/2608.11612)  
**Code**: [https://github.com/microsoft/dion](https://github.com/microsoft/dion), [https://github.com/Dao-AILab/gram-newton-schulz](https://github.com/Dao-AILab/gram-newton-schulz)  
**Area**: Optimization & Theory  
**Keywords**: Orthogonal Optimizer, Muon, Gram Newton-Schulz, Symmetric GEMM Kernel, Distributed Training  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/dion3_full-stack_orthogonal_updates/](https://en.papernotes.org/ICLR2027/optimization/dion3_full-stack_orthogonal_updates/)  

## TL;DR
Dion3 accelerates Muon across every layer of the training stack—combining Gram Newton-Schulz, CuteDSL symmetric GEMM kernels, fractional row subselection with error feedback, and megabatched FSDP communication—to reduce optimizer step time by up to 6× while matching or outperforming well-tuned NorMuon on 1B–14B LLM pretraining.

## Background & Motivation
Muon and its row-normalized variant NorMuon have rapidly emerged as strong alternatives to AdamW for frontier LLM pretraining (e.g., Kimi K2 and GLM-5), reaching target losses in fewer steps by balancing the singular value spectrum of momentum updates via polar decomposition. However, each step relies on cubic-time Newton-Schulz iterations that grow rapidly with model width, and sharded setups such as FSDP must gather full weight matrices across devices before orthogonalizing, compounding compute overhead with all-to-all communication bottlenecks. Even sparse MoE architectures do not escape this cost because smaller forward/backward FLOPs inflate the relative share of the optimizer step, while small-batch dense regimes such as Llama3-70B SFT can lose up to 17% of total wall-clock time to standard Newton-Schulz.

Existing scaling workarounds are either brittle or incomplete. Moonshot AI's success with Muon on Kimi K2 hinged on a rare alignment of deprecated flat-buffer DP sharding, a nearly all-sparse fine-grained MoE design, and pipeline-plus-expert parallelism that hid most orthogonalization behind backward passes. Algorithmic compressors like Dion and Trion shrink the matrix fed to Newton-Schulz through low-rank power iteration or DCT subspace projection with error feedback, yet still incur nontrivial projection and distributed synchronization complexity. Meanwhile, standard Newton-Schulz itself wastes substantial compute in two structural ways: it executes 10 large rectangular GEMMs over $n \times m$ matrices across 5 iterations—penalizing wide Transformer MLPs and fine-grained MoE experts with high aspect ratios $\alpha = m/n$—and ignores the symmetry of intermediate products like $\bm{X}\bm{X}^\top$ and $\bm{A}^2$.

To make orthogonal optimizers a general-purpose, low-overhead replacement for AdamW across architectures and cluster topologies, the authors attack the bottleneck simultaneously at the numerical algorithm, GPU kernel, optimizer update rule, and distributed systems layers. **Core idea: reformulate Newton-Schulz to iterate on the small symmetric Gram matrix with restart stabilization and custom CuteDSL symmetric GEMM kernels, shrink both compute and communication further by orthogonalizing only a top-$\ell_1$ fraction of momentum rows with error feedback, and pack same-shape parameter shards into $O(1)$-round megabatched collectives.**

## Method

### Overall Architecture
For any 2D weight matrix $\bm{W} \in \mathbb{R}^{n \times m}$ (assuming $n \le m$ and aspect ratio $\alpha = m/n \ge 1$), Dion3 executes a four-layer co-designed update pipeline at each optimizer step. Locally on each FSDP rank, the update rule selects only a fraction $f$ of momentum rows with the largest $\ell_1$ norm, reducing both payload size and matrix height before any communication occurs. Same-shape shards across the model are then grouped into a single megabatch for one coalesced all-to-all gather, orthogonalized as a batch via stabilized Gram Newton-Schulz powered by CuteDSL symmetric GEMM kernels, and scattered back in one collective. Finally, the orthogonalized submatrix (optionally normalized via NorMuon's row-wise second moment) updates only the selected weight rows while error feedback decays only the selected momentum rows, with CUDA graph capture collapsing the entire step to a single host launch.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Local sharded momentum M + gradient G"] --> B["Fractional Subselection Update Rule with Error Feedback<br/>Select top-f rows by L1 norm"]
    B --> C["Megabatched Communication and CUDA Graph Capture<br/>Group same-shape shards into one all-to-all"]
    C --> D["Gram Newton-Schulz and Restart Stabilization<br/>Iterate on k×k symmetric Gram matrix; restart at t=3"]
    D --> E["CuteDSL Symmetric GEMM Kernels<br/>Triangular scheduler computes lower triangle + transposed write"]
    E --> F["Scatter back & update selected weight rows<br/>Decay only selected momentum rows"]
```

### Key Designs

**1. Gram Newton-Schulz and Restart Stabilization: Shifting Rectangular Iterations onto a Small Symmetric Gram Matrix**

Standard $T$-step Newton-Schulz repeatedly multiplies full $n \times m$ matrices, costing $T(3\alpha+1)n^3$ FLOPs even with symmetric kernels and scaling poorly when the aspect ratio $\alpha$ is large. Exploiting the identity $\operatorname{polar}(\bm{X}) = (\bm{X}\bm{X}^\top)^{-1/2}\bm{X}$ and factoring each odd polynomial as $p_t(x) = x h_t(x^2)$, the authors lift the scalar inverse-square-root recurrence onto the $n \times n$ symmetric Gram matrix $\bm{R}_0 = \bm{X}\bm{X}^\top$:

$$\bm{Z}_t = h_t(\bm{R}_{t-1}), \qquad \bm{Q}_t = \bm{Q}_{t-1}\bm{Z}_t, \qquad \bm{R}_t = \bm{Z}_t\bm{R}_{t-1}\bm{Z}_t$$

This reformulation is mathematically identical to standard Newton-Schulz in exact arithmetic, yet uses only two rectangular GEMMs ($\bm{X}\bm{X}^\top$ at entry and $\bm{Q}_T\bm{X}$ at exit), cutting total FLOPs to $(4T + 3\alpha - 3)n^3$—a 68% reduction over standard PyTorch Newton-Schulz (55% with symmetric kernels) at $T=5, \alpha=4$. In half precision, however, the naive form diverges: roundoff when forming $\bm{X}\bm{X}^\top$ creates spurious negative eigenvalues (around $-4 \times 10^{-4}$) near zero singular values, which the inverse-square-root loop amplifies exponentially alongside eigenvector drift. Dion3 eliminates this instability with a single restart after iteration 2—explicitly materializing $\bm{X} \leftarrow \bm{Q}_2\bm{X}$, recomputing $\bm{R}_2 = \bm{X}\bm{X}^\top$, and resetting $\bm{Q}_2 = \bm{I}$ at a cost of $3(\alpha-1)n^3$ FLOPs—combined with distributing the $a_t\bm{I}$ term into subsequent multiplications (keeping $a_t$ accumulation in `float32`) and switching from `bfloat16` to `float16` for higher mantissa precision. For square matrices ($\alpha=1$), the implementation falls back to kernelized standard Newton-Schulz.

**2. CuteDSL Symmetric GEMM Kernels: Halving Symmetric Multiplication Cost via Triangular Scheduling and Transposed Epilogues**

Because Gram Newton-Schulz performs up to four symmetric $n \times n$ multiplications per iteration (both $\bm{A}\bm{B}$ and $\alpha\bm{A}\bm{B}+\beta\bm{C}$), standard cuBLAS GEMMs leave roughly half of the achievable throughput on the table by redundantly computing the upper triangle. The authors build custom symmetric GEMM kernels in CuteDSL for Hopper and Blackwell GPUs using only ~160 lines of code wrapped around a standard GEMM-with-activation abstraction. A triangular tile scheduler assigns only lower-triangular and main-diagonal $256 \times 256$ cluster work tiles for balanced occupancy with zero wasted MMA work, while the epilogue treats the post-activation output as an in-place transpose of the pre-activation buffer—writing each computed lower tile simultaneously to its transposed upper-triangle location in HBM while guarding diagonal tiles against duplicate writes. Together with a Ping-Pong-scheduled fused `GEMM + Add` kernel on Hopper, the symmetric kernels deliver nearly $2\times$ speedups over cuBLAS at large $n$.

**3. Fractional Subselection Update Rule with Error Feedback: Compressing Compute and Communication Without Hurting Convergence**

Dion3 pushes the low-rank compression philosophy of Dion and Trion to its simplest extreme: at each step, select only $k = \lceil fn \rceil$ rows of $\bm{M}$ with the largest $\ell_1$ norm (per shard in distributed mode to avoid ragged all-to-all collectives, recommending $f = 1/4$ or $1/8$), orthogonalize that $k \times m$ submatrix, and update only the corresponding weight rows. Subselection cuts orthogonalization FLOPs by at least $1/f^2$ and communication volume by $1/f$, while simultaneously increasing the matrix aspect ratio by $1/f$—directly amplifying the advantage of Gram Newton-Schulz. To ensure consistently small-gradient rows still accumulate and participate over time, Dion3 adapts error feedback from Dion: after $\bm{M} \leftarrow \bm{M} + \bm{G}$, momentum decay $\bm{M}_{i,:} \leftarrow \mu \bm{M}_{i,:}$ is applied only to selected rows $i \in \mathcal{S}$, leaving unselected residuals intact until they grow large enough to be chosen. At $f=1$, the rule recovers Muon/NorMuon up to benign finite-precision details.

**4. Megabatched Communication and CUDA Graph Capture: Collapsing Collective Rounds and Host Launch Overhead**

Even when fractional subselection slashes communication bytes, standard FSDP implementations of Muon process `world_size` matrices at a time, incurring $O(N/\texttt{world\_size})$ all-to-all rounds per step. Microbenchmarks over NVLink reveal a $\sim 25\,\mu\text{s}$ per-round latency floor and severe underutilization below 16–32 MiB per link. Exploiting the fact that Transformers contain only a few distinct weight shapes, Dion3 groups all same-shape shards into a single megabatch—performing one coalesced all-to-all gather, batched orthogonalization, and one scatter per shape group—reducing communication rounds to $O(1)$ independent of depth without altering checkpoint layouts or math. Because row selection, error feedback, and Gram Newton-Schulz issue many fine-grained kernels, the entire optimizer step is captured and replayed as a CUDA graph, pinning CPU host overhead to a flat $\sim 0.1\text{ ms}$. In multi-pod DCN regimes, selecting $\mathcal{S}$ randomly further enables compressed data-parallel synchronization of only $\bm{M}[\mathcal{S},:]$.

### Loss & Training
Dion3 supports both Muon and NorMuon flavors (main pretraining comparisons use NorMuon). Because updating only a fraction $f$ of rows reduces the Frobenius norm of the orthogonalized step from $\eta\sqrt{n}$ to $\eta'\sqrt{fn}$, the authors derive a clean learning-rate transfer rule:

$$\eta' = \frac{\eta}{\sqrt{f}}$$

Empirically, sweeping $f \in \{1, 1/2, 1/4, 1/8, 1/16\}$ with fixed $\mu = 0.9$ confirms that optimal learning rates tightly track $\eta\sqrt{f} \approx 0.01$, eliminating expensive retuning. Two numerical implementation details proved critical for preserving quality: writing a custom Triton kernel to fuse weight decay with indexed row updates (preventing repeated `bfloat16`–`float32` round-trips when indexing breaks compiler fusion), and executing NorMuon's row-wise normalization in `float32`. The authors also split $\bm{W}_{\text{MLP,UP}}$ from $\bm{W}_{\text{MLP,GATE}}$ and separate $\bm{W}_Q, \bm{W}_K, \bm{W}_V$ before orthogonalization, improving perplexity (e.g., $\approx 0.2$ better on Llama-430M) while further boosting Gram Newton-Schulz efficiency.

## Key Experimental Results

### Main Results
Dense Transformers (3B–14B parameters, MXFP8 weights, 8×B200 FSDP) trained on 10B tokens of ClimbMix comparing tuned NorMuon ($\eta=0.01$) against Dion3 ($f=1/4, \eta=0.02$), evaluated on held-out validation cross-entropy and macro-average accuracy across 12 standard downstream benchmarks (ARC-E/C, BoolQ, COPA, HellaSwag, LAMBADA, MMLU, OpenBookQA, PIQA, RTE, TruthfulQA, WinoGrande):

| Model Size | Metric | NorMuon | Dion3 ($f=1/4$) | Gain ($\Delta$) |
|------------|--------|---------|-----------------|-----------------|
| 3B | Val Loss (CE ↓) | 2.269 | **2.257** | -0.012 |
| 3B | Downstream Acc (% ↑) | 53.9 | **54.9** | +1.0 |
| 4B | Val Loss (CE ↓) | 2.243 | **2.232** | -0.011 |
| 4B | Downstream Acc (% ↑) | **55.2** | 54.9 | -0.3 |
| 7B | Val Loss (CE ↓) | 2.220 | **2.206** | -0.014 |
| 7B | Downstream Acc (% ↑) | 56.0 | **56.1** | +0.1 |
| 14B | Val Loss (CE ↓) | 2.189 | **2.162** | -0.027 |
| 14B | Downstream Acc (% ↑) | 57.4 | **58.1** | +0.7 |

On longer 1B / 100B-token ClimbMix runs, Dion3 at $f=1/2, 1/8, 1/16$ consistently tracks below tuned NorMuon (2.194 CE), finishing roughly 0.01 CE lower with $f=1/8$ achieving the best loss; the uncompressed $f=1$ control matches NorMuon within 0.0005 CE (2.2141 vs. 2.2146).

### Ablation Study
Component-by-component breakdown of per-step GPU time, CPU host time, and per-GPU communication volume for a 14B model sharded over 8×B200s (all rows use megabatching and CUDA graphs):

| Config | Kernels | Algorithm | Fraction $f$ | Muon GPU (ms) | NorMuon GPU (ms) | CPU (ms) | Comm (MB) |
|--------|---------|-----------|--------------|---------------|------------------|----------|-----------|
| Standard Newton-Schulz | PyTorch | Standard | 1 | 153.8 | 174.1 | 0.1 | 5479 |
| + symmetric kernels | CuteDSL | Standard | 1 | 132.7 | 153.4 | 0.1 | 5479 |
| + Gram NS | PyTorch | Gram | 1 | 137.6 | 158.5 | 0.1 | 5479 |
| + kernels + Gram NS | CuteDSL | Gram | 1 | 106.8 | 127.0 | 0.1 | 5479 |
| + filtering ($f=1/2$) | CuteDSL | Gram | 1/2 | 66.4 | 73.8 | 0.1 | 2740 |
| + filtering ($f=1/4$) | CuteDSL | Gram | 1/4 | **34.8** | **38.1** | 0.1 | **1370** |

On 7B / 4×GH200, Muon step time drops from 360.6 ms to 59.6 ms (6.05× speedup), shrinking its cost relative to AdamW from $26\times$ to $4\times$. In a standalone megabatching ablation, grouping by shape cuts 1B / 8-shard Muon step time by 35% (80.7 ms to 52.1 ms).

### Key Findings
- **Exact-arithmetic acceleration is essentially free**: Gram Newton-Schulz paired with CuteDSL symmetric kernels yields 1.5× speedups on dense models and 2× speedups on high-aspect-ratio architectures (Gemma-1B with $\alpha=8$ and Kimi K2's exposed MoE/dense weights), while keeping validation perplexity within 0.01 of standard Newton-Schulz.
- **Fractional subselection delivers both the largest speedup and an unexpected loss improvement**: Setting $f=1/4$ adds another 3.1×–3.7× speedup (up to 6.5× overall on large models) and cuts communication 4×, while beating NorMuon on validation loss across all 3B–14B scales with the largest gain (-0.027 CE) at 14B.
- **Numerical hygiene is make-or-break**: Unrestarted Gram NS diverges to `Inf` in half precision due to spurious negative eigenvalues, and omitting either the fused Triton update kernel or `float32` NorMuon normalization degrades final loss below the baseline.
- **Megabatching impact depends on the compute-to-communication ratio**: It cuts step time by 35% in communication-bound 1B/8-shard runs where each rank holds many small matrices, versus 2%–6% in compute-bound 14B runs.

## Highlights & Insights
- **Genuine cross-stack synergy**: Fractional row subselection increases the aspect ratio $\alpha$ by $1/f$, pushing matrices directly into the regime where Gram Newton-Schulz excels; Gram Newton-Schulz in turn replaces rectangular GEMMs with symmetric square GEMMs, multiplying the payoff of the CuteDSL symmetric kernels.
- **160-line symmetric GEMM abstraction**: Framing the transposed upper-triangle store as the post-activation tensor of a GEMM-with-activation wrapper achieves ~2× cuBLAS speedups on both Hopper and Blackwell without rewriting core MMA loops—a clean systems pattern transferable to other structured linear algebra kernels.
- **Simpler sparse selection beats elaborate low-rank projections**: Dropping power iteration and DCT bases in favor of top-$\ell_1$ row selection plus error feedback—guided by the analytical $\eta' = \eta / \sqrt{f}$ rule—not only simplifies distributed execution but hints that masked orthogonal updates may act as a beneficial regularizer.

## Limitations & Future Work
- **Scope and mechanism of the quality gain remain open**: The authors note that outperforming NorMuon was an unexpected bonus; because the 3B–14B runs used only 10B tokens (well below Chinchilla-optimal budgets), verifying whether the gain holds at trillion-token horizons, on MoE architectures, and during post-training/RL is left for future work.
- **Unsuitable for high-precision polar decomposition**: Forming $\bm{X}\bm{X}^\top$ squares the condition number, making Gram Newton-Schulz appropriate for low-precision optimizer updates like Muon but unsuitable for scientific computing tasks requiring high accuracy.
- **Compressed cross-pod data parallelism is not yet benchmarked at scale**: While the paper outlines how random row selection enables compressed gradient synchronization across low-bandwidth DCN pods, all empirical benchmarks run on single-node or small high-bandwidth NVLink clusters.
- **Concrete next steps**: Exploring adaptive schedules for $f$ across training stages, or combining Gram Newton-Schulz with block-periodic orthogonalization (MuonBP) to further cap memory and compute at extreme hidden dimensions.

## Related Work & Insights
- **vs Dion [Ahn et al., 2025]**: Dion approximates $\operatorname{polar}(\bm{M})$ via warm-started power iteration and error feedback; Dion3 replaces power iteration with direct top-$\ell_1$ row subselection, simplifying distributed implementation while outperforming Dion in both speed and optimization quality via its full-stack backend.
- **vs Trion [Modoranu et al., 2026]**: Trion swaps Dion's power iteration for fixed DCT columns, showing error feedback tolerates coarse approximations; Dion3 removes even the orthogonal basis transform, operating directly on raw momentum rows with zero projection overhead.
- **vs Polar Express [Amsel et al., 2026]**: Polar Express optimizes Newton-Schulz polynomial coefficients and sketched an early Gram-matrix variant in its appendix; Dion3 contributes a more stable rearranged formulation, rigorous negative-eigenvalue and restart analysis, custom symmetric GPU kernels, and direct compatibility with Polar Express coefficients.
- **vs Kimi K2 Distributed Muon [Liu et al., 2025]**: Kimi scaled standard Muon through fine-grained MoE sparsity, flat buffers, and pipeline overlap; Dion3 removes these architectural constraints and still delivers a 2× speedup on Kimi K2's own exposed Newton-Schulz weights.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Rare full-stack co-design spanning numerical linear algebra, custom Hopper/Blackwell kernels, optimizer update rules, and distributed collectives with compounding synergies.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers 1B–14B pretraining, multiple GPU generations (H100/GH200/B200/B300), and detailed kernel/communication microbenchmarks, though 3B–14B runs stop at 10B tokens and omit multi-pod DCN experiments.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, candid, and deeply technical—especially the diagnostic analysis of spurious negative eigenvalues, eigenvector drift, and precision-fusion pitfalls.
- Value: ⭐⭐⭐⭐⭐ Ships two production-ready, pip-installable packages (`dion` and `gram-newton-schulz`) that make Muon/NorMuon immediately practical across diverse distributed setups.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] MT-DAO: Multi-Timescale Distributed Adaptive Optimizers with Local Updates](../../ICLR2026/optimization/mt-dao_multi-timescale_distributed_adaptive_optimizers_with_local_updates.md)
- [\[NeurIPS 2026\] Pion: A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation](../../NeurIPS2026/optimization/pion_a_spectrum-preserving_optimizer_via_orthogonal_equivalence_transformation.md)
- [\[ICLR 2027\] Muon is Not That Special: Random or Inverted Spectra Work Just as Well](muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well.md)
- [\[ICLR 2027\] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization](muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim.md)
- [\[ICLR 2026\] Learning to Recall with Transformers Beyond Orthogonal Embeddings](../../ICLR2026/optimization/learning_to_recall_with_transformers_beyond_orthogonal_embeddings.md)

</div>

<!-- RELATED:END -->
