---
title: >-
  [Paper Note] NuMuon: Nuclear-Norm-Constrained Muon for Compressible LLM Training
description: >-
  [NeurIPS 2026][Model Compression] Proposes NuMuon by augmenting Muon with a nuclear-norm constraint on the update direction via a closed-form top-k LMO solution, yielding compressible LLMs with up to 55.8% improved post-compression downstream performance.
tags:
  - NeurIPS 2026
  - Model Compression
  - LLM Optimizer
  - Low-Rank Approximation
  - Nuclear Norm
  - Muon
date: 2026-10-31
content_hash: 2613aa58c8e8bb36
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/numuon_nuclear_norm_constrained_muon_for_compressible_llm_training/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/numuon_nuclear_norm_constrained_muon_for_compressible_llm_training/) for clean math rendering, diagrams, and cross-venue search.

# NuMuon: Nuclear-Norm-Constrained Muon for Compressible LLM Training

**Conference**: NeurIPS 2026  
**arXiv**: [2603.03597](https://arxiv.org/abs/2603.03597)  
**Area**: Model Compression  
**Keywords**: LLM Optimizer, Model Compression, Low-Rank Approximation, Nuclear-Norm Constraint, Spectral Orthogonalization  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/numuon_nuclear_norm_constrained_muon_for_compressible_llm_training/](https://en.papernotes.org/NeurIPS2026/model_compression/numuon_nuclear_norm_constrained_muon_for_compressible_llm_training/)  

## TL;DR
Addressing the severe performance degradation of Muon-trained models under aggressive post-training compression, this work introduces NuMuon—an optimizer that augments Muon's spectral-norm LMO with a nuclear-norm constraint, yielding a closed-form top-$k$ singular update that retains pretraining convergence while improving post-compression quality by up to 55.8%.

## Background & Motivation
As large language models (LLMs) scale to billions or hundreds of billions of parameters, memory footprints and deployment costs increasingly bottleneck practical inference. To alleviate these overheads, post-training low-rank factorization methods (such as ASVD, SVD-LLM, and Dobi-SVD) have become prominent tools for compressing weight matrices into compact low-rank factors. The eventual fidelity of these compression pipelines fundamentally hinges on the spectral decay and effective rank of the learned weight matrices. While conventional optimizers like AdamW exhibit an implicit low-rank bias, the recently proposed Muon optimizer accelerates pretraining convergence by orthogonalizing momentum updates via polar factors, treating all singular directions uniformly. However, the geometric structure induced in the weight space by Muon and its downstream compressibility have remained unexplored.

Tracking the spectral geometry of Muon-trained models uncovers a surprising phenomenon: despite applying full-rank orthogonalized update directions with no explicit rank control, Muon-trained transformer weights naturally exhibit a pronounced low-rank structure across all layers (manifesting in a consistently low normalized stable rank). Nevertheless, this emergent low-rank structure proves brittle under aggressive compression. While moderate compression ratios (20%–40%) preserve performance, pushing to high compression regimes (60%–80%) causes validation perplexity to explode and downstream benchmark accuracy to collapse catastrophically. Mechanistically, Muon's updates remain decoupled from the evolving spectral subspaces of the weights, failing to actively suppress energy in the tail singular values.

This challenge can be addressed by examining Muon through the lens of projection-free Linear Minimization Oracles (LMOs). **Core idea: By augmenting Muon's spectral-norm ball with a nuclear-norm budget as a convex surrogate for rank within an LMO framework, NuMuon reduces update direction selection to a closed-form top-$k$ singular vector truncation paired with dynamic rank scheduling, inducing lower stable rank during training and delivering superior post-compression trade-offs.**

## Method

### Overall Architecture
NuMuon builds directly upon the Linear Minimization Oracle (LMO) interpretation of momentum updates. During pretraining, for any 2D weight matrix parameter (such as attention projections and feedforward layers in transformer blocks), the optimizer maintains an exponentially decaying momentum buffer $M_t$. While standard Muon minimizes a linear objective over a spectral-norm ball to produce full-rank polar factors, NuMuon restricts admissible update directions to the convex intersection of a spectral-norm ball and a nuclear-norm ball.

The end-to-end training pipeline follows a coherent execution flow: the optimizer computes mini-batch gradients and updates the momentum buffer; a layer-agnostic rank scheduler computes the fractional target rank $k_t$ for the current step; an efficient randomized block Krylov subspace iteration extracts the dominant singular vector pairs of the momentum matrix with minimal computational overhead; and finally, a top-$k$ truncated polar update direction is applied to advance the parameters. By restricting updates to low-rank extreme points, parameter trajectories are progressively drawn toward a low-dimensional feasible manifold under convex-combination dynamics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Mini-batch Gradient & Weight Matrix"] --> B["Momentum Buffer Update<br/>Compute First-Order EMA Matrix Mt"]
    B --> C["Nuclear-Norm Constrained LMO Formulation<br/>Convex Intersection of Spectral & Nuclear Norms"]
    C --> D["Top-k Subspace Approximation<br/>Randomized Block Krylov Orthogonal Iteration"]
    D --> E["Dynamic Fractional Rank Scheduling<br/>Cosine Annealing of Truncation Cutoff kt"]
    E --> F["Closed-Form Truncated Polar Parameter Update<br/>Rank-Controlled Orthogonal Direction Step"]
    F --> G["Highly Compressible Low Stable-Rank Model"]
```

### Key Designs

**1. Nuclear-Norm Constrained LMO Formulation: Reducing Direction Selection to a Capped-Simplex Linear Program**

Standard Muon solves the linear minimization problem $\min_{\Delta W \in \mathcal{W}} \langle M, \Delta W \rangle$ over the spectral-norm ball $\mathcal{W}=\{\Delta W: \|\Delta W\|_2 \le \rho\}$, admitting the closed-form polar solution $-\rho UV^\top$. NuMuon introduces explicit rank control by redefining the feasible set as the intersection of spectral and nuclear norm balls:
$$
\mathcal{W}_{*} := \bigl\{\Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}} \;\big|\; \|\Delta W\|_2 \le \rho,\; \|\Delta W\|_* \le \tau \bigr\}
$$
By unitary invariance and von Neumann's trace inequality, the optimal update $\Delta W^\star$ must share its left and right singular vectors with the momentum matrix $M$. Consequently, the matrix optimization reduces to an equivalent linear program (LP) over the singular values: maximizing $\sum_i \sigma_i s_i$ over the capped simplex defined by $0 \le s_i \le \rho$ and $\sum_i s_i \le \tau$. When the nuclear-norm budget is chosen as an integer multiple $\tau = k\rho$, a greedy exchange argument establishes a unique closed-form solution: maximum mass $\rho$ is assigned to the top-$k$ singular directions, while all remaining singular values are zeroed out:
$$
\Delta W^\star = -\rho \sum_{i=1}^k u_i v_i^\top = -\rho U_k V_k^\top
$$
This design smoothly interpolates between a rank-1 nuclear-norm update and full-rank Muon without requiring costly alternating projections or iterative semidefinite programming.

**2. Top-k Subspace Approximation: Randomized Block Krylov Subspace Iteration**

Computing exact, dense SVDs for wide momentum matrices across dozens of transformer layers at every training iteration is prohibitively expensive. NuMuon circumvents this bottleneck by employing the randomized block Krylov method proposed by Musco & Musco. Starting from a modest Gaussian random block $B_0 \in \mathbb{R}^{d_{\text{in}} \times b}$ (where block size $b = k + 8$ provides slight oversampling), the algorithm alternates multiplying by $A$ and $A^\top$ across just $L=2$ Krylov iterations paired with thin QR factorizations:
$$
T_i \leftarrow A B_{i-1}, \quad B_i \leftarrow \operatorname{qr}(A^\top T_i)
$$
This rapidly isolates the dominant singular subspace across existing spectral gaps. Projecting the momentum matrix onto the assembled orthonormal basis $Q$ yields a tiny intermediate matrix whose reduced SVD lifts directly back to recover approximate top-$k$ singular vector matrices $U_k$ and $V_k$. This randomized projection keeps per-step runtime overhead within ~18% of Muon while maintaining identical GPU memory allocation.

**3. Dynamic Fractional Rank Scheduling: Annealing Spectral Truncation with Training Dynamics**

Empirical observations reveal that transformer weights naturally exhibit high exploratory stable rank during early pretraining; enforcing aggressive low-rank constraints too early impedes optimization dynamics and harms final representation quality. To resolve this tension, NuMuon parametrizes rank truncation as a continuous, dimension-agnostic fractional schedule $r(t) \in (0, 1]$, defining the layerwise rank as $k_t = \lceil r(t) \cdot \min(d_{\text{in}}, d_{\text{out}}) \rceil$. Pretraining begins with an initial 10% warm-start period at full rank ($r_{\text{start}} = 1.0$), followed by smooth cosine decay toward a target floor ($r_{\text{end}} = 0.25$):
$$
r(t) = r_{\text{end}} + \frac{r_{\text{start}} - r_{\text{end}}}{2} \left(1 + \cos\left(\pi \frac{t - T_h}{T - T_h}\right)\right)
$$
This schedule permits unconstrained parameter exploration early in training while progressively concentrating update energy along dominant spectral pathways later on. As demonstrated by Grassmann distance measurements, this dynamic alignment progressively shrinks the subspace distance between updates and weight matrices, concentrating the learned spectrum into fewer effective dimensions.

### Loss & Training
NuMuon integrates seamlessly into modern heterogeneous LLM pretraining recipes: all 2D linear weight matrices within transformer hidden layers (attention query/key/value/output projections and feedforward projections) are updated via NuMuon with a learning rate of $1\times 10^{-2}$, weight decay of 0.1, and a WSD (Warmup-Stable-Decay) learning rate schedule. One-dimensional vectors and normalization parameters (RMSNorm/LayerNorm gains and biases) are updated via the Lion optimizer, while token embeddings and unembedding heads are optimized using AdamW. Gradient clipping at a maximum norm of 1.0 ensures optimization stability across all parameter blocks.

## Key Experimental Results

### Main Results
The authors pretrain Qwen3-0.6B, Olmo2-1.4B, and Llama3-1.8B architectures on FineWeb-EDU past Chinchilla optimality, comparing AdamW, Muon, and NuMuon across three state-of-the-art SVD compression pipelines (ASVD, SVD-LLM, and Dobi-SVD) at compression rates from 20% to 80%. On uncompressed base checkpoints, NuMuon closely tracks Muon in validation perplexity and outperforms AdamW. The table below details WikiText2 validation perplexity and average downstream task accuracy (across ARC-C, ARC-E, HellaSwag, LAMBADA, OpenbookQA, PIQA, and Winogrande) for Llama3-1.8B under 40% compression:

| Method (40% Compression) | Optimizer | Val. PPL ↓ | Downstream Avg (%) ↑ | Relative Change vs Muon |
| :--- | :--- | :--- | :--- | :--- |
| **ASVD** | AdamW | 718.71 | 32.40 | — |
| | Muon | 1443.55 | 32.40 | Baseline |
| | **NuMuon** | **20.56** | **50.48** | **PPL -98.6% / Task Avg +55.8%** |
| **SVD-LLM** | AdamW | 27.94 | 42.05 | — |
| | Muon | 26.39 | 39.50 | Baseline |
| | **NuMuon** | **19.18** | **48.91** | **PPL -27.3% / Task Avg +23.8%** |
| **Dobi-SVD** | AdamW | 28.83 | 43.79 | — |
| | Muon | 20.44 | 45.30 | Baseline |
| | **NuMuon** | **18.63** | **49.38** | **PPL -8.9% / Task Avg +9.0%** |

### Ablation Study
On the Qwen3-0.6B architecture compressed with Dobi-SVD, an extensive ablation analyzes the impact of rank schedulers and fixed rank budgets under aggressive 80% compression:

| Scheduler & Target Rank Fraction | Time/Step (s) | 0% Val. PPL ↓ | 80% Val. PPL ↓ | 0% Task Avg (%) ↑ | 80% Task Avg (%) ↑ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Piecewise (0.25)** | 9.94 | 20.01 | **33.39** | 45.87 | **37.92** |
| **Cosine (0.25)** | 10.49 | 20.20 | 36.10 | 45.69 | 35.89 |
| Fixed (0.05) | **8.96** | 29.13 | 31.93 | 39.64 | 38.74 |
| Fixed (0.25) | 9.81 | 21.85 | 44.69 | 44.30 | 34.36 |
| Fixed (0.50) | 11.33 | 20.27 | 46.66 | 45.17 | 34.38 |
| Fixed (0.80) | 11.49 | 19.31 | 43.70 | 46.33 | 34.42 |
| **Muon (Full Rank)** | 8.86 | **19.20** | 50.31 | **46.81** | 33.32 |

### Key Findings
- **Resilience Against High-Rate Collapse**: As compression increases from 40% to 60% and 80%, models trained with Muon and AdamW suffer severe perplexity degradation (often exploding into the thousands), whereas NuMuon degrades gracefully, retaining over 35%–38% downstream zero-shot accuracy even under extreme 80% compression.
- **Mechanistic Evidence from Subspace Alignment**: Grassmann distance tracking between updates and dominant left-singular weight spaces indicates that Muon maintains large, static misalignment throughout pretraining. In contrast, NuMuon steadily decreases Grassmann distance, demonstrating active subspace alignment that concentrates spectral energy into leading directions.
- **Crucial Role of Rank Annealing**: Fixed low-rank budgets (such as 0.05) yield high compression robustness but degrade the uncompressed base model (PPL 29.13 vs 19.20). Cosine and piecewise schedulers reconcile this trade-off by enabling full-rank exploration initially and transitioning to structured low-rank updates later in training.

## Highlights & Insights
- **From Heuristic Truncation to Principled Convex Optimization**: Rather than applying ad-hoc SVD truncation to parameter updates, NuMuon formalizes rank control through a dual-norm LMO framework, proving that top-$k$ truncation is the exact, closed-form optimum of a spectral and nuclear norm ball intersection.
- **Stationarity Guarantees Under Non-Convexity**: The paper extends convergence analysis for non-convex objectives from Muon to NuMuon under Ky Fan $k$-norms, supported by empirical verification that neural network gradients have negligible residual tail energy beyond their leading singular components.
- **Holistic Pretraining-to-Deployment Co-design**: Rather than treating model compression as an isolated post-training stage, NuMuon demonstrates that embedding geometric regularities directly into pretraining optimizers yields massive inference throughput improvements at deployment time.

## Limitations & Future Work
- **Runtime Overhead of Block SVD**: Although randomized block Krylov iterations are substantially faster than full SVD, NuMuon remains 15%–20% slower per step than Muon's polynomial Newton-Schulz iterations, warranting further kernel-level optimization for large-scale GPU clusters.
- **Uniform Layerwise Rank Allocations**: Current schedules apply a uniform relative rank fraction across all layers, overlooking architectural sensitivity disparities between attention projections and feedforward layers. Incorporating automatic layer-sensitivity budgets could yield further gains.
- **Synergy with Bandwidth-Constrained Distributed Training**: The factored outer-product format $U_k V_k^\top$ naturally facilitates gradient compression in decentralized or cross-datacenter distributed training frameworks (e.g., DiLoCo or DION), representing a promising direction for future systems research.

## Related Work & Insights
- **vs Muon (Jordan et al., 2024)**: Muon computes full-rank polar factor updates that treat all singular directions equally; NuMuon augments this with a nuclear-norm constraint, proving closed-form top-$k$ truncation that remedies Muon's vulnerability to post-training compression.
- **vs Scion / Gluon (Pethick et al., 2025; Riabinin et al., 2025)**: These works establish the foundational norm-constrained LMO perspective for neural network training; NuMuon extends this framework to multi-norm intersections ($\|\cdot\|_2 \le \rho \cap \|\cdot\|_* \le \tau$) specifically to govern spectral compressibility.
- **vs SVD-LLM / Dobi-SVD (Wang et al., 2025a, 2025b)**: These methods represent post-training low-rank factorization algorithms; NuMuon functions upstream during pretraining to produce weight matrices inherently suited for these compression pipelines.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates update rank control as a principled dual-norm LMO and establishes a closed-form top-$k$ solution for LLM pretraining.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thoroughly evaluates three model families (0.6B–1.8B) across multiple SVD pipelines, compression rates (20%–80%), and rank scheduling variants.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivations, coherent motivation, and meticulous alignment between theory, empirical dynamics, and downstream performance.
- Value: ⭐⭐⭐⭐⭐ Bridges the critical gap between efficient pretraining optimizers and cost-sensitive inference deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Study of Training Dynamics for Memory-Constrained Fine-Tuning (TraDy)](../../ICLR2026/model_compression/study_of_training_dynamics_for_memory-constrained_fine-tuning.md)
- [\[ACL 2025\] Compact and Compressible Representations for LLMs Using Structured Sparse Decomposition](../../ACL2025/model_compression/compact_and_compressible_representations_for_llms_using_structured_sparse_decom.md)
- [\[NeurIPS 2026\] BLADE: Scalable Bi-Level Adaptive Data Selection for LLM Training](https://en.papernotes.org/NeurIPS2026/model_compression/blade_scalable_bi_level_adaptive_data_selection_for_llm_training/)
- [\[ICLR 2026\] Achieving low-bit Muon through subspace preservation and grid quantization](../../ICLR2026/model_compression/achieving_low-bit_muon_through_subspace_preservation_and_grid_quantization.md)
- [\[NeurIPS 2026\] Distilling LLM Feedback for Lean Theorem Proving](https://en.papernotes.org/NeurIPS2026/model_compression/distilling_llm_feedback_for_lean_theorem_proving/)

</div>

<!-- RELATED:END -->
