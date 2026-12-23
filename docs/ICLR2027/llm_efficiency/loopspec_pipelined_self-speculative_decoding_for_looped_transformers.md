---
title: >-
  [Paper Note] LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers
description: >-
  [ICLR 2027][LLM Efficiency][Self-Speculative Decoding] LoopSpec is a training-free pipelined self-speculative decoding framework for Looped Transformers that combines early drafting, a gated residual second proposal, lossless cascade verification, and closed-form depth selection for up to 6.83x lossless speedup.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Self-Speculative Decoding
  - Looped Transformers
  - Inference Acceleration
date: 2026-12-19
content_hash: 1e629db76d01f293
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/loopspec_pipelined_self-speculative_decoding_for_looped_transformers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/loopspec_pipelined_self-speculative_decoding_for_looped_transformers/) for clean math rendering, diagrams, and cross-venue search.

# LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers

**Conference**: ICLR 2027  
**arXiv**: [2609.17184](https://arxiv.org/abs/2609.17184)  
**OpenReview**: [https://openreview.net/forum?id=4skcCpqFmE](https://openreview.net/forum?id=4skcCpqFmE)  
**Code**: [https://github.com/kaist-flexml-lab/loopspec](https://github.com/kaist-flexml-lab/loopspec)  
**Area**: LLM Efficiency  
**Keywords**: Self-Speculative Decoding, Looped Transformers, Pipelined Decoding, Inference Acceleration, Residual Sampling  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/loopspec_pipelined_self-speculative_decoding_for_looped_transformers/](https://en.papernotes.org/ICLR2027/llm_efficiency/loopspec_pipelined_self-speculative_decoding_for_looped_transformers/)  

## TL;DR
LoopSpec is a training-free pipelined self-speculative decoding framework for Looped Transformers that drafts future tokens from early recurrent states, adds a gated residual second proposal from deeper states with lossless cascade verification and closed-form optimal depth selection, and achieves up to 6.83× lossless decoding speedup across diverse Looped Transformers.

## Background & Motivation
Looped Transformers (such as the Ouro and Raven families) repeatedly apply a shared stack of Transformer blocks across $R$ recurrent depths, achieving deep effective computation with a compact parameter footprint that matches or surpasses standard Transformers of comparable size on reasoning tasks. Yet this weight sharing creates a severe autoregressive decoding bottleneck: generating each token requires fetching the exact same block parameters from GPU memory $R$ times, leaving inference heavily memory-bandwidth bound and substantially slower than standard models of similar parameter count.

Speculative decoding accelerates inference without altering the target distribution, but external drafters (e.g., EAGLE-3, DFlash) incur additional training cost, extra memory overhead, and potential draft-target distribution mismatch. Existing acceleration methods tailored to Looped Transformers typically require architectural changes, dynamic routing heads, or custom training (e.g., LT2, Think-at-Hard, and SPEED, which is also limited to greedy decoding). Meanwhile, Looped Transformers possess an inherent structural advantage: passing intermediate recurrent states through the shared output head already produces increasingly accurate approximations of the final target distribution. On `Raven-Llama-3.2` ($R=32$), depth-1 greedy top-1 agreement already exceeds 86% on GSM8K and surpasses 99% by depth 8, while the total variation (TV) distance to the target distribution exhibits a sharp power-law decay with depth.

Because decoding is memory-bandwidth bound and all recurrent steps share the same block weights, multiple token positions at different recurrent depths can be batched into a single forward pass with negligible latency overhead, converting recurrent depth into token-position parallelism. **Core idea: without modifying model weights or training any auxiliary drafter, draft the next token from an early recurrent state to launch a pipelined child branch immediately, selectively spawn a gated residual fallback branch at a deeper recurrent state, verify both losslessly via cascade rejection sampling at depth $R$, and choose proposal depths in closed form from the power-law TV decay envelope.**

## Method

### Overall Architecture
Any Looped Transformer forward pass can be decomposed into pre-layers $\mathcal{P}$ (token embeddings and optional front blocks), shared recurrent blocks $\mathcal{B}$ executed $R$ times, and post-layers $\mathcal{C}$ (optional rear blocks, LM head, and sampling normalization), enabling an intermediate readout $p_r(\cdot \mid X) = \mathcal{C}(H_X^{(r)})$ at any depth $r$. After prompt prefilling and committing the first token, LoopSpec maintains a set of active branches at distinct recurrent depths. At every step, a single batched call to $\mathcal{B}$ advances all active branches by one depth; branches reaching shallow depth $d_1$ draft a primary candidate and spawn a child branch, branches reaching deeper depth $d_2$ conditionally spawn a residual fallback child via gating, and branches reaching final depth $R$ run lossless cascade verification while pruning unused subtrees to keep the pipeline saturated.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prefix & Initial Branch<br/>(Prefill & Commit First Token)"] --> B["Pipelined Single-Proposal Decoding<br/>Batched B Step; Draft Primary Child at d1"]
    B --> C["Gated Residual Second Proposal<br/>Check Confidence Drop at d2; Sample Fallback from q2"]
    C --> D["Lossless Cascade Verification & Pruning<br/>Verify Primary/Fallback at R, Else Resample"]
    D -->|Accept Primary/Fallback: Keep Subtree<br/>Both Rejected: Prune & Restart at Depth 0| E["Commit Verified Token & Reroot"]
    E -->|Continue Next Token| B
    F["Closed-Form Depth Selection & Systems Opt.<br/>Power-Law TV Fit for (d1,d2) + Branch KV / CUDA Graphs"] -.->|Provides Depths & Execution Engine| B
```

### Key Designs

**1. Pipelined Single-Proposal Decoding: Turning Recurrent Depth into Token-Position Parallelism**

Standard Looped Transformer decoding must complete all $R$ recurrent steps for the current token before starting the next one, repeatedly loading shared weights for a single token position. LoopSpec treats the recurrent trajectory for each candidate prefix as a branch and advances all active branches simultaneously in one batched call to $\mathcal{B}$—even though they sit at different recurrent depths—amortizing weight traffic across token positions.

When a branch reaches the shallow proposal depth $d_1$ ($d_1 < R$), LoopSpec reads out the first proposal distribution $q_1 = p_{d_1}$, samples a primary draft token, and immediately spawns a child branch at depth $0$ on the extended prefix while the parent continues toward depth $R$. Once the parent verifies and accepts the draft at depth $R$, the child has already completed $R - d_1$ recurrent steps and needs only $d_1$ additional steps to verify the subsequent token. Under sustained acceptance, LoopSpec commits a token every $d_1$ steps instead of every $R$ steps.

**2. Gated Residual Second Proposal: Recovering from Early Rejections Without Branch Explosion**

A single-proposal pipeline stalls severely upon rejection: discarding the speculative subtree forces a full $R$-step restart from depth $0$. Drafting an alternative candidate at a deeper intermediate depth $d_2$ ($d_1 < d_2 < R$) mitigates stalls, but naive fallback drafting suffers from two issues. First, spawning a fallback at every branch causes the active branch count to grow exponentially via the delayed recurrence $s_k = s_{k-1} + s_{k-d_2/d_1}$ (reaching up to $B=249$ branches for $R=32, d_1=2, d_2=8$). Second, sampling directly from the deeper distribution $\widetilde{q}_2 = p_{d_2}$ does not match the post-rejection residual target $p_R \ominus q_1$.

LoopSpec resolves both issues jointly at depth $d_2$. Using the residual distribution operator $(\mu \ominus \nu)(v) \coloneqq \frac{\max(\mu(v)-\nu(v), 0)}{\sum_u \max(\mu(u)-\nu(u), 0)}$, it forms the second proposal distribution $q_2 = \widetilde{q}_2 \ominus q_1$, treating $\widetilde{q}_2$ as an estimator of $p_R$ to approximate the true residual target $p_R \ominus q_1$. To curb branch growth, LoopSpec opens the gate and spawns the fallback child only when the deeper state lowers confidence in the primary draft:

$$\widetilde{q}_2\!\left(\widetilde{x}_b^{(1)}\right) < q_1\!\left(\widetilde{x}_b^{(1)}\right)$$

Under greedy decoding, this gate reduces cleanly to $\arg\max \widetilde{q}_2 \neq \widetilde{x}_b^{(1)}$. Moreover, whenever the gate opens, $q_2$ automatically assigns zero probability to the primary candidate, guaranteeing a distinct fallback without extra masking or renormalization while focusing speculative compute strictly on uncertain positions.

**3. Lossless Cascade Verification & Pruning: Preserving Exact Target Distributions Across Regimes**

To guarantee exact equivalence to the target distribution $p_R$ under both greedy and stochastic sampling, LoopSpec runs a three-stage cascade verification when a branch reaches depth $R$. First, it tests the primary draft against $p_R$ via standard rejection sampling with acceptance probability $\min\{1, p_R(\widetilde{x}_b^{(1)}) / q_1(\widetilde{x}_b^{(1)})\}$; if accepted, LoopSpec commits it, keeps its descendants, and prunes any fallback subtree. Second, if the primary draft is rejected and a fallback branch exists, LoopSpec verifies the fallback candidate against the exact residual target $\rho_1 = p_R \ominus q_1$ with probability $\min\{1, \rho_1(\widetilde{x}_b^{(2)}) / q_2(\widetilde{x}_b^{(2)})\}$; upon acceptance, the fallback branch has already completed $R - d_2$ steps, requiring only $d_2$ more steps rather than a full $R$-step stall. Third, if both proposals fail (or the gate stayed closed), LoopSpec resamples from $\rho_1 \ominus q_2$ (or $\rho_1$), commits the token, prunes all descendants, and restarts a fresh branch at depth $0$.

Theorem 1 proves that under the residual second proposal and cascade verification, the probability of a full pipeline restart at any position is bounded above by $\varepsilon_2 = \mathrm{TV}(p_{d_2}, p_R)$, **completely independent of $d_1$**; with gating enabled, the bound increases only by a constant factor to $2\varepsilon_2$. This decoupling allows pushing $d_1$ very shallow for high peak throughput while relying on $d_2$ to cap restarts.

**4. Closed-Form Depth Selection & Systems Optimization: Analytical Tuning and SGLang Execution**

Selecting $(d_1, d_2)$ balances shallow drafting throughput against deeper restart penalties. Modeling the empirical power-law decay of intermediate-to-target TV distance as $\mathbb{E}_X[\mathrm{TV}(p_r(\cdot \mid X), p_R(\cdot \mid X))] \le \beta r^{-\alpha}$, the authors bound the expected recurrent steps per committed token by $\mathbb{E}[C] \le d_1 + \beta d_1^{-\alpha} d_2 + 2\beta d_2^{-\alpha} R$. Solving the stationary conditions and verifying a positive-definite Hessian (Theorem 2) yields closed-form global optima:

$$d_1^\star = (\alpha\beta)^{\frac{\alpha+1}{\alpha^2+\alpha+1}}(2\alpha R)^{\frac{1}{\alpha^2+\alpha+1}}, \qquad d_2^\star = (\alpha\beta)^{\frac{\alpha}{\alpha^2+\alpha+1}}(2\alpha R)^{\frac{\alpha+1}{\alpha^2+\alpha+1}}$$

Plugging in the fitted envelopes for `Raven-Llama-3.2` ($R=32, \alpha=1.03, \beta=0.175$) and `Raven-OLMo-2-0425` ($\alpha=1.08, \beta=0.207$) predicts $(1.26, 8.85)$ and $(1.41, 9.17)$, closely matching the empirically best integer configuration $(2, 8)$. On the systems side, LoopSpec extends SGLang with three key optimizations: constraining $d_2$ and $R$ to multiples of $d_1$ so $\mathcal{P}$ and $\mathcal{C}$ invocations align across branches for batching; maintaining separate per-depth KV caches per branch where child branches copy only parent KV indices rather than tensor states and pruning safely reclaims unreferenced slots; and pre-capturing CUDA Graphs across supported batch sizes separately for $\mathcal{P}$, $\mathcal{B}$, and $\mathcal{C}$ with in-graph KV slot allocation and index updates to eliminate kernel-launch overhead.

### A Worked Example
Following Figure 1(c) with $R=4, d_1=1, d_2=2$:
1. At timestep 1, the parent branch reaches $d_1=1$, drafts `"France"`, and launches a `"France"` child branch at depth $0$ on timestep 2.
2. At timestep 2, the parent reaches $d_2=2$; the deeper state favors `"Paris"` over `"France"`, opening the gate to sample `"Paris"` from $q_2$ and launch a fallback child at timestep 3 while the `"France"` branch continues advancing in parallel.
3. At timestep 4, the parent reaches $R=4$, rejects `"France"`, and accepts `"Paris"`. LoopSpec prunes `"France"` and its entire subtree while retaining the `"Paris"` branch, which has already completed $R - d_2 = 2$ steps and thus commits its next token in 2 more steps rather than 4.
4. Later, when the `"and"` branch reaches $d_2=2$, the deeper state agrees with the primary draft so the gate stays closed; when the `"it"` branch is verified at $R=4$, the primary draft `"it"` is accepted and its fallback `"the"` subtree is pruned immediately, keeping the effective batch size small.

## Key Experimental Results

All experiments run on a single NVIDIA RTX PRO 6000 Blackwell GPU in BF16 using SGLang (Triton attention + FlashInfer TinyGEMM, batch size 1, `lm-evaluation-harness`), covering 7 checkpoints across two Looped Transformer families: `Ouro` ($R=4$, Base and Thinking) and `Raven` ($R=32$). Alongside decoding-phase wall-clock speedup, the authors define mean accepted length $\gamma$ as the average number of committed tokens per full $R$-step execution (upper-bounded by $R/d_1$):

$$\gamma := \frac{N_{\text{decode}} \cdot R}{N_{\text{accept},1}\cdot d_1 + N_{\text{accept},2}\cdot d_2 + (N_{\text{decode}} - N_{\text{accept},1} - N_{\text{accept},2})\cdot R}$$

### Main Results

**Table 1: Base model decoding speedup and mean accepted length $\gamma$ (Greedy, $T=0.0$)**

| Model (Depth $R$) | Proposal Depths $(d_1, d_2)$ | GSM8K Speedup / $\gamma$ | MATH-500 Speedup / $\gamma$ | BBH Speedup / $\gamma$ | HumanEval+ Speedup / $\gamma$ | MBPP+ Speedup / $\gamma$ |
|---|---|---|---|---|---|---|
| `Ouro-1.4B` ($R=4$) | 1 | 2.64× / 3.13 | 2.64× / 3.25 | 2.66× / 3.30 | **3.17×** / 3.73 | 2.79× / 3.36 |
| `Ouro-1.4B` ($R=4$) | 1, 2 | **2.85×** / **3.50** | **2.78×** / **3.55** | **2.79×** / **3.59** | 3.16× / **3.86** | **2.92×** / **3.64** |
| `Ouro-2.6B` ($R=4$) | 1 | 3.03× / 3.43 | 2.93× / 3.50 | 2.89× / 3.49 | **3.36×** / 3.78 | 3.00× / 3.44 |
| `Ouro-2.6B` ($R=4$) | 1, 2 | **3.12×** / **3.68** | **2.99×** / **3.72** | **2.98×** / **3.72** | 3.33× / **3.89** | **3.09×** / **3.69** |
| `Raven-Llama-3.2` ($R=32$) | 2 | 3.04× / 7.62 | 4.77× / 11.56 | 4.19× / 10.35 | 4.93× / 11.73 | 3.96× / 9.70 |
| `Raven-Llama-3.2` ($R=32$) | 4, 8 | 4.33× / 7.51 | 4.90× / 7.83 | 4.76× / 7.74 | 5.01× / 7.84 | 4.72× / 7.70 |
| `Raven-Llama-3.2` ($R=32$) | 2, 8 | **4.49×** / **12.50** | **5.82×** / **14.60** | **5.39×** / **13.98** | **5.88×** / **14.55** | **5.14×** / **13.44** |
| `Raven-OLMo-2-0425` ($R=32$) | 2, 8 | **5.20×** / **13.35** | **4.29×** / **13.11** | **4.66×** / **13.60** | **5.86×** / **14.74** | **5.97×** / **14.86** |
| `Raven-TinyLlama-3T` ($R=32$) | 2, 10 | 5.38× / 12.43 | — (ctx limit) | — (ctx limit) | **6.83×** / 14.49 | **5.96×** / 13.37 |
| `Raven-TinyLlama-3T` ($R=32$) | 2, 8 | **5.53×** / **12.89** | — (ctx limit) | — (ctx limit) | 6.81× / **14.70** | 5.76× / **13.55** |

**Table 2: Reasoning models (thinking mode enabled) under greedy and stochastic sampling**

| Model & Sampling Setting | Proposal Depths | GSM8K Speedup / $\gamma$ | MATH-500 Speedup / $\gamma$ | AIME 2024 Speedup / $\gamma$ | AIME 2025 Speedup / $\gamma$ |
|---|---|---|---|---|---|
| `Ouro-1.4B-Thinking` ($T=0.0$) | 1, 2 | **2.70×** / **3.36** | **2.65×** / **3.50** | 2.52× / **3.54** | **2.59×** / **3.55** |
| `Ouro-2.6B-Thinking` ($T=0.0$) | 1, 2 | **2.95×** / **3.55** | **2.78×** / **3.64** | **2.58×** / **3.63** | **2.66×** / **3.64** |
| `Ouro-1.4B-Thinking` ($T=1.0, p=0.7$) | 1 | 2.11× / 2.64 | 2.17× / 2.88 | 2.07× / 2.77 | 2.05× / 2.76 |
| `Ouro-1.4B-Thinking` ($T=1.0, p=0.7$) | 1, 2 | **2.42×** / **3.21** | **2.41×** / **3.35** | **2.34×** / **3.31** | **2.27×** / **3.28** |
| `Ouro-2.6B-Thinking` ($T=1.0, p=0.7$) | 1 | 2.62× / 3.11 | 2.52× / 3.21 | 2.37× / 3.14 | 2.39× / 3.10 |
| `Ouro-2.6B-Thinking` ($T=1.0, p=0.7$) | 1, 2 | **2.83×** / **3.54** | **2.70×** / **3.61** | **2.51×** / **3.54** | **2.65×** / **3.53** |

Furthermore, when benchmarked against training-based 5-layer DFlash drafters (block size 16, trained on OpenR1-Math-220k for 10,000 steps) on `Ouro-1.4B-Thinking` and `Ouro-2.6B-Thinking` under identical SGLang settings, training-free LoopSpec consistently outperforms DFlash by up to **1.7×** across both greedy and stochastic sampling.

### Ablation Study

**Table 3: Ablation of second-proposal formulation and gating (`Raven-Llama-3.2`, sampling $T=1.0, \text{top-}p=0.7$, $d_1=2, d_2=8$)**

| Config | GSM8K | MATH-500 | HumanEval+ | MBPP+ | Note |
|---|---|---|---|---|---|
| Standard Autoregressive Decoding | 1.00× | 1.00× | 1.00× | 1.00× | Baseline autoregressive decoding |
| + First & Non-residual Second Proposal | 3.24× | 4.49× | 4.59× | 4.07× | Sample fallback from $\widetilde{q}_2$ (masking primary token) |
| + Residual Second Proposal | 3.52× | 4.73× | 4.76× | 4.57× | Switch to residual $q_2 = \widetilde{q}_2 \ominus q_1$; consistent gain |
| + Gating Mechanism (full model) | **3.74×** | **4.85×** | **5.00×** | **4.71×** | Selectively spawn fallbacks; highest speedup |

### Key Findings
- **Strong complementarity between primary and fallback proposals**: Appendix E shows that under greedy decoding, first proposals account for 91.59%–96.31% (`Raven-Llama-3.2`) and 86.57%–95.35% (`Ouro-1.4B`) of committed tokens, while second proposals recover another 3.50%–7.93% and 3.74%–10.48%, shrinking full pipeline restarts to just 0.19%–0.48% and 0.90%–2.95%.
- **Residual second proposals shine under stochastic sampling**: On `Ouro-2.6B-Thinking` (GSM8K, $T=1.0, p=0.7$), adding the second proposal lifts $\gamma$ from 3.11 to 3.54, and the `Raven-Llama-3.2` ablation confirms steady wall-clock gains from both residual drafting and gating.
- **Gating substantially lowers effective batch size**: Under sampling, the gate opens on only 18.75%–27.10% of evaluations for `Raven-Llama-3.2` (20.11%–40.40% for `Raven-OLMo-2-0425`), cutting the mean effective batch size on GSM8K from 43.75 to 34.06 (peak 239 → 176) and directly improving wall-clock latency.
- **Higher $\gamma$ does not always yield faster wall-clock time**: Because $\gamma$ ignores pre-layer $\mathcal{P}$ and post-layer $\mathcal{C}$ overhead, heavy $\mathcal{P}/\mathcal{C}$ stacks in `Raven` models penalize overly frequent drafting—explaining why $(2, 10)$ slightly trails $(2, 8)$ in $\gamma$ yet achieves higher wall-clock speedup on `Raven-TinyLlama-3T` (6.83× vs. 6.81× on HumanEval+).

## Highlights & Insights
- **Exploiting cross-depth batching enabled by shared weights**: Unlike standard Transformers whose distinct per-layer weights prevent batching tokens at different layers, Looped Transformers share $\mathcal{B}$ across all depths, allowing concurrent branches at arbitrary depths to share a single weight fetch and directly attack the memory-bandwidth bottleneck.
- **Tight synergy between residual drafting and gating**: Defining $q_2 = \widetilde{q}_2 \ominus q_1$ both decouples the theoretical restart bound from $d_1$ (Theorem 1) and aligns naturally with the gate $\widetilde{q}_2(\widetilde{x}^{(1)}) < q_1(\widetilde{x}^{(1)})$—when open, $q_2(\widetilde{x}^{(1)}) = 0$ holds automatically, eliminating masking overhead while pruning unnecessary fallback trees.
- **Analytical depth selection via power-law TV decay**: Abstracting intermediate readout convergence as $\phi(r) = \beta r^{-\alpha}$ yields closed-form optimal depths $(d_1^\star, d_2^\star)$ that closely match empirical optima across distinct `Raven` backbones; this formulation can transfer directly to other iterative refinement or multi-exit architectures (e.g., diffusion LMs or latent reasoning models).

## Limitations & Future Work
- **Evaluated only at batch size 1**: All benchmarks target single-request decoding; under high-concurrency serving where inference shifts from memory-bandwidth bound to compute bound, the expanded effective batch size (peaks of 176–191) could saturate compute and narrow speedups.
- **Analytical objective omits $\mathcal{P}/\mathcal{C}$ and KV memory costs**: Theorem 2 minimizes expected recurrent block steps without modeling the runtime cost of heavy pre-/post-layers (as in `Raven`) or per-depth KV cache memory overhead; incorporating these terms could yield tighter wall-clock optima.
- **Divisibility constraint and fixed two-stage hierarchy**: The current SGLang engine requires $d_2$ and $R$ to be multiples of $d_1$ for batched scheduling and supports two proposals; relaxing synchronization, supporting three-stage cascades for deeper recurrences ($R \ge 64$), or adapting $(d_1, d_2)$ dynamically per prompt are promising extensions.

## Related Work & Insights
- **vs DFlash / EAGLE-3**: External drafters require separate training data, thousands of training steps (e.g., 5-layer DFlash trained on OpenR1-Math-220k), and extra memory; LoopSpec is completely training-free with zero distribution mismatch and beats DFlash by up to 1.7× on Looped Transformers, though it is specific to weight-tied recurrent architectures.
- **vs SPEED**: SPEED pioneered speculative pipelining over cyclically shared decoder groups, but requires custom training and supports only greedy decoding; LoopSpec is training-free and guarantees lossless decoding under both greedy and stochastic sampling via residual proposals and cascade rejection sampling.
- **vs LayerSkip / Draft & Verify**: Both accelerate standard non-looped LLMs via early exit or layer skipping, typically alternating between serial multi-token drafting and bulk verification; LoopSpec leverages weight sharing to overlap drafting and verification within every batched forward step.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly aligns Looped Transformer weight sharing with pipelined self-speculative decoding, gated residual proposals, and closed-form depth theory.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across 7 checkpoints from Ouro and Raven, greedy and sampling regimes, ablations, and DFlash comparison; multi-batch throughput and memory footprint benchmarks would further strengthen it.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, intuitive pipeline figures, rigorous proofs, and thorough SGLang implementation details.
- Value: ⭐⭐⭐⭐⭐ Training-free, strictly lossless, and deployable in SGLang, providing a practical inference blueprint for Looped Transformers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)
- [\[ICLR 2027\] LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding](lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d.md)
- [\[AAAI 2027\] RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding](../../AAAI2027/llm_efficiency/rivet_router-informed_verifier-guided_expert_tailoring_for_moe_self-speculative_.md)
- [\[ICLR 2027\] DEdit: Iterative Draft Editing for Speculative Decoding](dedit_iterative_draft_editing_for_speculative_decoding.md)
- [\[ICLR 2027\] Early-Bird Decoding: Accelerating Diffusion LLMs with Learnable Block Sizes and Parallel Sampling](early-bird_decoding_accelerating_diffusion_llms_with_learnable_block_sizes_and_p.md)

</div>

<!-- RELATED:END -->
