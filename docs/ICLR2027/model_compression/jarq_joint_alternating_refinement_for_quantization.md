---
title: >-
  [Paper Note] JARQ: Joint Alternating Refinement for Quantization
description: >-
  [ICLR 2027][Model Compression][Post-Training Quantization] Backpropagation-free plug-in refinement that alternates joint least-squares scale fitting and bounded Babai block code updates, lowering perplexity in 90/96 LLM comparisons.
tags:
  - ICLR 2027
  - Model Compression
  - Post-Training Quantization
  - Group-wise Quantization
  - Mixed-Integer Least Squares
  - Large Language Models
date: 2026-12-19
content_hash: fca12366d949bc92
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/jarq_joint_alternating_refinement_for_quantization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/jarq_joint_alternating_refinement_for_quantization/) for clean math rendering, diagrams, and cross-venue search.

# JARQ: Joint Alternating Refinement for Quantization

**Conference**: ICLR 2027  
**arXiv**: [2609.38599](https://arxiv.org/abs/2609.38599)  
**Code**: [https://github.com/Euphoria040201/JARQ](https://github.com/Euphoria040201/JARQ)  
**Area**: Model Compression  
**Keywords**: Post-Training Quantization, Group-wise Quantization, Mixed-Integer Least Squares, Alternating Optimization, Large Language Models  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/jarq_joint_alternating_refinement_for_quantization/](https://en.papernotes.org/ICLR2027/model_compression/jarq_joint_alternating_refinement_for_quantization/)  

## TL;DR
JARQ is a backpropagation-free plug-in refiner for any group-wise uniform LLM quantizer that preserves bit width, grouping, zero points, and inference cost while alternating joint least-squares scale fitting with bounded Babai block code updates, lowering perplexity in 90 of 96 comparisons and cutting 3-bit RTN perplexity by up to 36.2%.

## Background & Motivation
Group-wise post-training quantization (PTQ) is a standard way to compress large language models to 3- or 4-bit weights using per-group scales and integer codes. Widely adopted quantizers such as RTN, GPTQ (sequential error compensation on a fixed grid), AWQ (activation-aware scaling before rounding), and OmniQuant (gradient-learned clipping followed by rounding) all share a structural blind spot: once integer codes are produced, the quantization grid is never refit to those codes, and the codes are never revisited on an updated grid.

Keeping the grid frozen leaves accuracy on the table through three coupled effects. First, **grid staleness**: the optimal scale depends on the discrete codes, so once codes shift, a different grid fits the layer output better and in turn makes other codes optimal. Second, **cross-group coupling**: weights from different groups in the same output channel multiply correlated input activations, mixing their output errors so that independent per-group scale fitting misses cross-group interaction terms. Third, **single-code stationarity**: correlated inputs within a group create improvements that require moving multiple integer codes simultaneously, stalling single-coordinate search at suboptimal points. Even lattice-decoding methods like OJBKQ only search multi-code moves on a fixed, precomputed grid.

**Core idea**: Formulate group-wise quantization refinement as a bilinear box-constrained mixed-integer least-squares (BBMILS) problem and alternate a joint least-squares refit of all group scales per channel with bounded Babai nearest-plane proposals that update an entire group's codes together on the moving grid.

## Method

### Overall Architecture
JARQ acts as a layer-wise plug-in refiner on top of any group-wise uniform host quantizer. Given the host's initial scales, integer codes, and zero points along with calibration activations propagated from the quantized preceding layers, JARQ refines the scales and codes while keeping the bit width, group partition, and integer zero points untouched. It first compresses the regularized layer reconstruction objective via thin QR factorization and caches per-group QR factors, then iterates up to $K$ alternating rounds independently per output channel: each round jointly solves for all $G$ group scales, sweeps through groups with bounded Babai proposals accepted only upon strict error reduction, and stops early when the objective decrease falls below a tolerance before installing the refined weights and propagating their outputs to the next layer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Host Quantized Layer (S0, Q0, Z)<br/>and Quantized-Prefix Inputs"] --> B["BBMILS Formulation & QR Reduction<br/>Augmented QR Compression & Group Cache"]
    B --> C["Joint Cross-Group Scale Fitting<br/>Cholesky Solve for All G Group Scales"]
    C --> D["Bounded Babai Block Code Updates<br/>Per-Group Back-Substitution & Strict Accept"]
    D --> E["Alternating Refinement & Early Stopping<br/>Stop if Drop ≤ 1e-5 or K Rounds Reached"]
    E -->|Not Converged & Under Budget| C
    E -->|Converged or Budget Reached| F["Install Refined Weights & Propagate Outputs"]
```

### Key Designs

**1. BBMILS Formulation & QR Reduction: Compactly coupling continuous grids and discrete codes**

Prior layer-wise PTQ solvers typically fix either the scales or the discrete codes, leaving their bilinear interaction unexploited. JARQ formulates layer refinement directly around preserving the original weight matrix $\mathbf{W}$'s response to the actual quantized-prefix calibration inputs $\widetilde{\mathbf{X}}$ (requiring no stored full-precision activations), augmented with a weight-deviation penalty to stabilize directions weakly constrained by the calibration set:

$$\min_{\mathbf{S}\in\mathbb{R}^{G\times d_{\mathrm{out}}},\ \mathbf{Q}\in\mathbb{B}^{d_{\mathrm{in}}\times d_{\mathrm{out}}}} \mathcal{F}(\mathbf{S},\mathbf{Q}) = \|\widetilde{\mathbf{X}}\widehat{\mathbf{W}} - \widetilde{\mathbf{X}}\mathbf{W}\|_F^2 + \nu^2\|\widehat{\mathbf{W}} - \mathbf{W}\|_F^2$$

Here each quantized weight column $\widehat{\mathbf{w}}_j = \mathbf{D}_{\mathbf{s}_j}(\mathbf{q}_j - \mathbf{z}_j)$ multiplies real group scales $\mathbf{s}_j$ by bounded integer codes $\mathbf{q}_j \in \{0,\dots,2^b-1\}^{d_{\mathrm{in}}}$, yielding a column-separable bilinear box-constrained mixed-integer least-squares (BBMILS) problem. To avoid repeatedly operating on the tall $(n + d_{\mathrm{in}}) \times d_{\mathrm{in}}$ augmented design matrix $\mathbf{A} = [\widetilde{\mathbf{X}}^\mathsf{T}, \nu\mathbf{I}]^\mathsf{T}$, JARQ computes a shared thin QR factorization $\mathbf{A} = \mathbf{U}\mathbf{R}$ and projects the target to $\overline{\mathbf{Y}} = \mathbf{U}^\mathsf{T}\mathbf{Y}$ (short-cutting to $\overline{\mathbf{Y}} = \mathbf{R}\mathbf{W}$ for the main target), followed by cached per-group thin QR factorizations $\mathbf{A}_i = \mathbf{U}_i\mathbf{R}_i$. Because $\nu > 0$ ensures full column rank, every upper-triangular $\mathbf{R}_i$ is nonsingular and reused across all output channels and iterations.

**2. Joint Cross-Group Scale Fitting: Eliminating cross-group coupling via normal equations**

Although group scales are stored independently, correlated input activations couple the output errors of all groups within a channel. Fitting each group's scale separately ignores the off-diagonal Gram terms and leaves an error gap proportional to the squared coherence between group column spaces (empirically 21%–25% of the starting objective).

At iteration $k$, holding the previous codes fixed lets JARQ rewrite the channel response as $\mathbf{A}\widehat{\mathbf{w}}_j = \mathbf{B}_j^{(k-1)}\mathbf{s}_j$, where column $i$ of $\mathbf{B}_j^{(k-1)}$ is the mapped zero-shifted integer code vector of group $i$. Finding the jointly optimal scales across all $G$ groups reduces to a small real least-squares solve via Cholesky factorization of the $G \times G$ normal equations:

$$(\mathbf{B}_j^{(k-1)})^\mathsf{T}\mathbf{B}_j^{(k-1)}\mathbf{s}_j^{(k)} = (\mathbf{B}_j^{(k-1)})^\mathsf{T}\mathbf{y}_j$$

For a typical 4,096-wide linear layer with group size 128, $G = 32$, so solving the $32 \times 32$ system is much cheaper than forming $\mathbf{B}_j$. A small ridge term $\lambda_j = 10^{-4}$ is added only when the Gram matrix is nearly singular or fails Cholesky factorization; otherwise $\lambda_j = 0$ preserves an exact least-squares solve.

**3. Bounded Babai Block Code Updates: Escaping single-code stationarity on the moved grid**

Once the scales move the grid, prior integer codes often become suboptimal, yet single-coordinate updates frequently stall when within-group inputs are correlated (Proposition 3.2 constructs a case where every single-code neighbor worsens the error even after optimal scale refitting, whereas a coordinated multi-code move strictly improves it).

Holding the newly fitted scales fixed, JARQ sweeps over groups $i = 1,\dots,G$. For group $i$, it forms the conditional target $\mathbf{y}_j^{(i,k)}$ by subtracting the latest contributions of all other groups (updated codes for $g < i$, previous codes for $g > i$), projects onto the cached group basis via $\mathbf{v} = \mathbf{U}_i^\mathsf{T}\mathbf{y}_j^{(i,k)} / s_{i,j}^{(k)}$, and computes a bounded Babai nearest-plane proposal in one backward pass ($\ell = d_i, \dots, 1$):

$$q_\ell^{\mathrm{cand}} = \operatorname{clip}_{\mathbb{B}}\!\left(\operatorname{round}\!\left[z_{i,j} + \frac{v_\ell - \sum_{h=\ell+1}^{d_i} (\mathbf{R}_i)_{\ell h}(q_h^{\mathrm{cand}} - z_{i,j})}{(\mathbf{R}_i)_{\ell\ell}}\right]\right)$$

Each step compensates for the rounding errors of already selected higher-index codes before rounding and clipping lower-index entries, moving many codes collectively in a single triangular solve. Unlike GPTQ's unconditional single-pass rounding, JARQ checks the exact conditional residual and accepts the proposal only if it is finite and strictly lowers the group error.

**4. Alternating Refinement & Early Stopping: Monotone descent with a no-worse-than-host guarantee**

Refitting scales alone cannot explore better discrete assignments on the shifted grid, while updating codes on a frozen host grid delivers smaller gains and can even degrade perplexity on strong hosts. JARQ alternates the two steps for up to $K$ iterations ($K = 3$ in all main experiments) and monitors the full channel objective $L_j^{(k)}$ after each scale fit, stopping a channel early from $k \ge 2$ whenever the relative or absolute reduction does not exceed $\tau = 10^{-5}$.

Under exact least-squares scale solves ($\lambda_j = 0$) in exact arithmetic, Theorem 1 and Corollary 1 establish that neither half-step increases the layer objective, every iteration that changes a code strictly decreases the profiled objective, and an unbounded run terminates in finitely many iterations at a scale-optimal, Babai-stable fixed point—guaranteeing an objective no worse than the host for any budget $K$. Scales remain unconstrained in sign during optimization; for deployment formats requiring positive scales, any negative $s_{i,j}$ converts losslessly post-refinement via $s'_{i,j} = -s_{i,j}$, $\mathbf{q}'_{i,j} = q_{\max}\mathbf{1} - \mathbf{q}_{i,j}$, and $z'_{i,j} = q_{\max} - z_{i,j}$.

### A Worked Example
Consider the two-weight correlated group from Figure 1 and Appendix G.3 (2-bit codes $\mathbb{B}=\{0,1,2,3\}$, zero point $z=0$, input correlation $\rho = 0.72$, reference weights $\mathbf{w}=(0.42, 1.55)^\mathsf{T}$):

1. **Host state**: The host initializes $s_0 = 1.2$ and $\mathbf{q}_0 = (1, 1)^\mathsf{T}$ with reconstruction error $0.338$. Exhaustively evaluating all 16 code pairs on grid $s_0$ confirms $(1, 1)^\mathsf{T}$ is already the global optimum on the host grid (the runner-up $(0, 2)^\mathsf{T}$ has error $0.385$), so no fixed-grid search can improve it.
2. **Round 1 scale refit**: Solving least squares with $\mathbf{q}_0 = (1, 1)^\mathsf{T}$ fixed shifts the scale to $s_1 = 0.985$, shrinking the grid and cutting the error from $0.338$ to $0.179$.
3. **Round 1 Babai block update**: Back-substitution on the new grid $s_1$ rounds $w_2/s_1 \approx 1.574$ to $q_2^+ = 2$, propagates its rounding error via $\rho$ to yield $0.119 \to q_1^+ = 0$, and proposes $\mathbf{q}^+ = (0, 2)^\mathsf{T}$. Both codes move simultaneously, lowering the error to $0.099 < 0.179$, so the proposal is accepted.
4. **Round 2 convergence**: Refitting the scale for $(0, 2)^\mathsf{T}$ yields $s_2 = 0.9262$ with error $0.085$ (a 75% reduction from the host). Running Babai at $s_2$ returns $(0, 2)^\mathsf{T}$ unchanged, reaching a scale-optimal, Babai-stable fixed point.

### Loss & Training
JARQ is completely backpropagation-free and uses uniform hyperparameters across all main experiments: regularization strength $\nu = 0.6$ (weight-penalty factor $\nu^2 = 0.36$), iteration budget $K = 3$, and early-stopping threshold $\tau = 10^{-5}$. Normal equations are solved in FP32 via Cholesky factorization, triggering $\lambda_j = 10^{-4}$ only if the smallest eigenvalue falls below $r_{\mathrm{cond}} = 10^{-10}$ times the largest eigenvalue or factorization fails; groups with $|s_{i,j}| \le \epsilon_{\mathrm{fp}}$ skip code proposals. Replacing the target with $\mathbf{Y}^\star(\mu) = (1-\mu)\mathbf{X}\mathbf{W} + \mu\widetilde{\mathbf{X}}\mathbf{W}$ ($\mu \in [0, 1]$) recovers QEP's propagation-corrected target with all theoretical guarantees preserved, while all experiments set $\mu = 1$ to isolate the net effect of joint refinement.

## Key Experimental Results

### Main Results
Across six models (Llama-2-7B/13B, Llama-3-8B, Qwen2.5-7B, Qwen3-4B/8B), four hosts (RTN, GPTQ, OmniQuant weight-clipping only, AWQ), and two bit widths (W3A16 and W4A16, $g=128$, 128 WikiText-2 calibration sequences of 2,048 tokens), JARQ lowers perplexity in 90 of 96 comparisons (46/48 on WT2, 44/48 on C4). Representative W3A16 results (Base → +JARQ, lower is better):

| Model | Host | WT2 (Base → +JARQ) | WT2 Gain | C4 (Base → +JARQ) | C4 Gain |
|-------|------|--------------------|----------|-------------------|---------|
| Llama-2-7B (FP16: 5.47 / 6.97) | RTN | 6.663 → **6.204** | -6.88% | 8.405 → **8.217** | -2.24% |
| Llama-2-7B | GPTQ | 6.083 → **6.014** | -1.13% | 7.990 → **7.979** | -0.14% |
| Llama-2-7B | AWQ | 6.152 → **5.924** | -3.70% | 7.771 → **7.741** | -0.38% |
| Llama-3-8B (FP16: 6.14 / 8.88) | RTN | 12.048 → **8.219** | -31.8% | 16.444 → **12.667** | -23.0% |
| Llama-3-8B | OmniQuant | 8.768 → **7.662** | -12.6% | 12.476 → **11.989** | -3.91% |
| Llama-3-8B | AWQ | 8.039 → **7.491** | -6.82% | 11.539 → 11.591 | +0.45% |
| Qwen2.5-7B (FP16: 6.85 / 10.44) | RTN | 11.954 → **7.625** | -36.2% | 16.054 → **11.916** | -25.8% |
| Qwen2.5-7B | GPTQ | 7.665 → **7.524** | -1.85% | 11.677 → **11.670** | -0.05% |
| Qwen3-8B (FP16: 9.72 / 13.29) | RTN | 13.456 → **10.712** | -20.4% | 17.582 → **15.103** | -14.1% |
| Qwen3-8B | OmniQuant | 11.465 → **10.546** | -8.02% | 15.454 → **14.963** | -3.18% |

On five multiple-choice benchmarks (ARC-E, ARC-C, MMLU, WinoGrande, BoolQ), JARQ improves mean accuracy in 23 of 24 configurations (averaging +1.95 pts at W3A16 and +0.52 pts at W4A16) and raises GSM8K accuracy in 14 of 17 pairs (up to +8.56 pts). It also reduces perplexity in 11 of 12 comparisons on 32B models (Qwen2.5-32B, Qwen3-32B) and consistently improves outputs when plugged after QEP, QuaRot, and OJBKQ:

| Benchmark / Compatible Host | Model & Bit Width | Base | +JARQ | Change |
|-----------------------------|-------------------|------|-------|--------|
| 5-Task MC Avg. (%) | Llama-3-8B / RTN W3A16 | 57.07 | **62.41** | +5.34 |
| 5-Task MC Avg. (%) | Qwen3-8B / RTN W3A16 | 64.60 | **70.17** | +5.57 |
| 5-Task MC Avg. (%) | Qwen3-8B / GPTQ W3A16 | 67.83 | **69.99** | +2.16 |
| GSM8K Exact Match (%) | Qwen2.5-7B / OmniQuant W3A16 | 60.05 | **68.61** | +8.56 |
| QEP+GPTQ (WT2 PPL) | Qwen3-8B / W3A16 | 11.00 | **10.52** | -4.36% |
| QuaRot+GPTQ (WT2 / C4 PPL) | Llama-2-7B / W3A16 | 6.38 / 8.59 | **6.34 / 8.46** | -0.63% / -1.51% |
| OJBKQ (WT2 PPL) | Llama-3-8B / W3A16 | 7.96 | **7.65** | -3.89% |

### Ablation Study
Full-model component ablation (WT2 / C4 perplexity, lower is better) comparing the untouched host, code updates alone on the host grid (Codes only), a single joint scale refit (Scales only), and full alternating refinement (Full JARQ):

| Model / Host / W-A | Host | Codes only | Scales only | Full JARQ |
|--------------------|------|------------|-------------|-----------|
| Llama-3-8B / RTN / W3A16 | 12.05 / 16.44 | 8.69 / 14.17 | 8.58 / 13.31 | **8.22 / 12.67** |
| Llama-3-8B / GPTQ / W3A16 | **7.62** / 13.24 | 7.71 / 12.32 | 7.78 / 12.63 | 7.65 / **12.01** |
| Qwen3-4B / RTN / W3A16 | 22.45 / 27.01 | 21.20 / 27.08 | 17.97 / 22.32 | **16.19 / 21.62** |
| Qwen3-4B / GPTQ / W3A16 | 15.15 / **18.62** | 15.90 / 18.95 | 15.09 / 18.86 | **15.09** / 18.79 |
| Qwen3-4B / GPTQ / W4A16 | 13.68 / 16.98 | 13.66 / 16.93 | 13.57 / 16.92 | **13.55 / 16.92** |

### Key Findings
- **All three mechanisms are empirically necessary**: Layer-level medians over 16 layers show that independent per-group scale fits leave a 20.98% (RTN) and 25.29% (GPTQ) error gap relative to joint fitting; after single-code search stalls, one Babai proposal still lowers error in 40.14% (RTN, median 30 codes moved) and 13.53% (GPTQ, median 6 codes moved) of groups; at equal solver time, moving the grid beats fixed-grid code search on 16/16 layers (12.32% and 5.47% extra held-out reduction).
- **Code updates alone can hurt, whereas alternation reliably wins**: On full models, Full JARQ outperforms Scales only in all 16 comparisons, while Codes only on the frozen host grid raises perplexity in 5 of 16 settings (notably on GPTQ hosts whose codes already lie near a related lattice).
- **Coarser grids benefit more and beat finer unrefined baselines**: For W3A16 RTN, as group size grows from 64 to 128 to 256, WT2 perplexity reductions expand from 6.0% → 6.9% → 11.4% on Llama-2-7B and 15.8% → 20.4% → 29.5% on Qwen3-8B; refined $g=256$ even beats unrefined $g=64$ on WT2 while storing one-quarter as many scales.
- **Modest, host-independent overhead and strong held-out generalization**: With $K=3$, refinement adds 53–57 s per Llama-2-7B block and 36–38 s per Qwen3-4B block (~32 min for full Llama-2-7B RTN) at ~2.5 GiB GPU memory. Held-out local linear error drops in 92.9% (7,072/7,616) of module comparisons, and every $\nu \in \{0, 0.2, \dots, 1.0\}$ improves over RTN.

## Highlights & Insights
- **Sharp diagnosis of the grid–code bottleneck**: Rather than applying heuristic post-processing, the paper isolates grid staleness, cross-group coupling, and single-code stationarity, backing each with constructive counterexamples (Propositions 3.1–3.2) and direct layer-level measurements.
- **Clean marriage of numerical linear algebra and lattice decoding**: Compressing the calibration system via thin QR, solving $G \times G$ joint scale normal equations with Cholesky, and reusing cached group QR factors for bounded Babai back-substitution yields a fast, low-memory, backpropagation-free solver with formal monotone descent and finite-termination guarantees.
- **Universal plug-in compatibility at zero inference cost**: Because JARQ only requires a host's `(S, Q, Z)` representation and leaves bit width, grouping, and zero points intact, it stacks cleanly on top of rounding, clipping, rotation (QuaRot), error-propagation correction (QEP), and Babai–Klein decoding (OJBKQ), and translates naturally to group-wise weight quantization in vision Transformers or diffusion models.

## Limitations & Future Work
- **Per-layer guarantee does not prevent cross-layer error amplification**: Theorem 1 holds per layer on calibration inputs $\widetilde{\mathbf{X}}$, not end-to-end. Layer-wise profiling (Appendix D) shows that for OmniQuant—which already optimizes block outputs—layer-wise refinement can partially undo block-level compensation (improving final-block NMSE in only 2/8 cases), and specific early `down_proj` layers (block 2 of Llama-2-7B, block 7 of Qwen3-8B) can amplify tiny upstream input drifts.
- **Diminishing returns on strong 4-bit hosts**: At W4A16 with GPTQ or AWQ, perplexity and downstream gains narrow to ~0.1%–1%, with isolated mild regressions (e.g., Llama-3-8B GPTQ W3A16 WT2, Qwen3-8B OmniQuant W3A16 ARC-E).
- **Fixed zero points and uncorrected default target**: Integer zero points $\mathbf{Z}$ remain frozen to preserve standard group-wise storage formats, and main experiments use $\mu = 1$ without upstream drift correction. Integrating QEP-style propagation-corrected targets ($\mu < 1$) directly inside JARQ iterations and exploring integer-constrained zero-point refitting are natural next steps.

## Related Work & Insights
- **vs GPTQ / OJBKQ**: GPTQ corresponds to a single unconditional pass of Babai's nearest-plane algorithm on a fixed grid, and OJBKQ applies Babai–Klein multi-code decoding on precomputed fixed scales. JARQ refits all group scales jointly every round to move the grid and enforces strict residual acceptance, allowing it to further improve even OJBKQ's outputs.
- **vs QuantEase / ADMM-Q**: QuantEase performs coordinate descent over codes on a fixed grid, making it vulnerable to single-code stationarity and grid staleness; ADMM-Q allows only a single grid refresh. JARQ refreshes all group scales jointly every iteration and updates codes block-wise via Babai proposals.
- **vs QEP / QuaRot / OmniQuant**: These methods focus on correcting layer targets (QEP), rotating representations to suppress outliers (QuaRot), or learning clipping ranges via gradients (OmniQuant). JARQ is orthogonal and complementary, polishing the final group scales and integer codes produced by any of them.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Formulates group-wise PTQ refinement cleanly as BBMILS and resolves grid staleness, cross-group coupling, and single-code stationarity in one unified alternating solver.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers six LLMs plus 32B scaling, four base hosts, three modern compatible methods, multiple-choice and math generation benchmarks, component ablations, and 7,616 layer-wise error profiles.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing where geometric intuition, theoretical proofs, complexity analysis, and empirical diagnostics reinforce one another seamlessly.
- Value: ⭐⭐⭐⭐⭐ Backpropagation-free, zero inference overhead, and directly pluggable into nearly any group-wise quantizer—especially impactful at 3-bit and coarse group sizes.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization](leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization.md)
- [\[ICLR 2027\] Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization](understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q.md)
- [\[ICLR 2027\] WaterKron and FlipFlop Hessian: Information-Theoretically Grounded Quantization with Kronecker-Factored Hessians](waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w.md)
- [\[ICLR 2026\] Optimal Brain Restoration for Joint Quantization and Sparsification of LLMs](../../ICLR2026/model_compression/optimal_brain_restoration_for_joint_quantization_and_sparsification_of_llms.md)
- [\[ICLR 2027\] Disaggregated Quantization: Specializing LLM Prefill and Decode](disaggregated_quantization_specializing_llm_prefill_and_decode.md)

</div>

<!-- RELATED:END -->
