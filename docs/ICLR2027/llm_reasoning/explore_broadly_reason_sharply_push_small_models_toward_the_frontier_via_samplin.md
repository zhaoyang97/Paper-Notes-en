---
title: >-
  [Paper Note] Explore Broadly, Reason Sharply: Push Small Models Toward the Frontier via Sampling
description: >-
  [ICLR 2027][LLM Reasoning][Parallel Power Tempering] Parallel Power Tempering couples multiple power-sharpened LLM replicas over a fixed horizon with zero-forward-pass cached swaps, outperforming GRPO without training and pushing Qwen3.5-9B toward frontier-model accuracy.
tags:
  - ICLR 2027
  - LLM Reasoning
  - Power-Sharpened Sampling
  - Parallel Tempering
  - Test-Time Compute
date: 2026-12-19
content_hash: 7a95cd734cc678fa
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/explore_broadly_reason_sharply_push_small_models_toward_the_frontier_via_samplin/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/explore_broadly_reason_sharply_push_small_models_toward_the_frontier_via_samplin/) for clean math rendering, diagrams, and cross-venue search.

# Explore Broadly, Reason Sharply: Push Small Models Toward the Frontier via Sampling

**Conference**: ICLR 2027  
**arXiv**: [2609.38104](https://arxiv.org/abs/2609.38104)  
**OpenReview**: [https://openreview.net/forum?id=SkFyGhpyIr](https://openreview.net/forum?id=SkFyGhpyIr)  
**Area**: Reasoning  
**Keywords**: Power-Sharpened Sampling, Parallel Tempering, Test-Time Compute, Inference-Time Reasoning, Markov Chain Monte Carlo  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/explore_broadly_reason_sharply_push_small_models_toward_the_frontier_via_samplin/](https://en.papernotes.org/ICLR2027/llm_reasoning/explore_broadly_reason_sharply_push_small_models_toward_the_frontier_via_samplin/)  

## TL;DR
This paper introduces Parallel Power Tempering (PPT), a training-free inference-time sampler that runs interacting replicas across a ladder of sequence-level power-sharpened targets over a fixed horizon and couples them via cached-likelihood swaps, enabling frozen small models to surpass GRPO without rewards and pushing Qwen3.5-9B to frontier-comparable reasoning accuracy.

## Background & Motivation
Reinforcement learning (RL) post-training with verifiable rewards, such as GRPO, has become the standard recipe for boosting reasoning in large language models (LLMs), especially in math and coding where automated graders exist. Yet RL post-training requires expensive gradient updates and reliable verifiers or reward models, which are often unavailable in open-ended scientific inquiry or long-horizon deliberation; even when rewards are available, optimizing for narrow rewarded tasks can erode general capabilities and produce jagged generalization. To bypass training cost and external rewards, recent work such as Power Sampling and PowerSMC samples directly at inference time from a sequence-level power-sharpened distribution $\pi_\alpha(\mathbf{x}) \propto p_0(\mathbf{x})^\alpha$ ($\alpha > 1$), amplifying latent reasoning trajectories already present in the base model.

Although sequence-level sharpening avoids the myopia of tokenwise temperature scaling, it introduces a fundamental exploration-exploitation trade-off. Setting $\alpha$ high concentrates probability mass on coherent high-likelihood completions, but traps single-chain Metropolis-Hastings (MH) samplers in locally plausible yet incorrect reasoning paths separated by steep probability barriers. Lowering $\alpha$ flattens the landscape for broader exploration, but leaves the final answer distribution diffuse and noisy. Worse still, prior early-stopped power samplers regenerate and score suffixes only up to the current realized sequence length, making shortenings irreversible and introducing a structural one-way truncation bias that breaks invariance to the true sharpened target.

This paper resolves the tension by bringing classical parallel tempering (replica exchange) from multimodal MCMC into sequence-level power-sharpened LLM decoding, separating exploration and exploitation across interacting chains rather than forcing one exponent to do both. **Core idea: run multiple fixed-horizon replicas in parallel along an equi-accepting ladder of sharpening powers, alternating reversible suffix MH refinement with zero-forward-pass ordered adjacent swaps so diverse trajectories discovered by flatter chains are transported directly into the sharpest output chain.**

## Method

### Overall Architecture
PPT partitions the maximum completion horizon $T$ into $M = \lceil T/B \rceil$ progressive stages with horizon $T_m = \min\{mB, T\}$, maintaining $K$ interacting replicas at sharpening powers $1 \le \alpha_1 < \dots < \alpha_K$ under the factorized joint target $\Pi_m(\mathbf{X}) = \prod_{k=1}^{K} \pi_{\alpha_k, T_m}(\mathbf{x}^{(k)})$. At each stage, open replicas first undergo a block extension of up to $B$ tokens, followed by alternating rounds of fixed-horizon local MH refinement and ordered adjacent replica swaps; after stage $M$, the sampler returns the completion from the predesignated sharpest output rung $k^\star$ (typically $K$) as its single output.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt and<br/>Equi-Accepting Power Ladder"] --> B["Progressive Block Extension<br/>Extend open replicas to T_m at temp 1/α_k"]
    B --> C["Fixed-Horizon Local Refinement<br/>Deterministic post-EOS padding ⊥<br/>Uniform restart and MH acceptance"]
    C --> D["Ordered Adjacent Replica Swaps<br/>Sweep k=1..K-1 using cached log p_0<br/>Zero extra model evaluations"]
    D -->|More rounds in stage m| C
    D -->|Advance to stage m+1| B
    D -->|Finished stage M| E["Return completion from sharpest rung k*"]
```

### Key Designs

**1. Fixed-Horizon Local Refinement: Eliminating One-Way Truncation Bias and Preserving Exploration Bandwidth**

Earlier early-stopped implementations of Power Sampling regenerate and score each suffix proposal only through the sequence's current realized length. Once an accepted proposal emits an earlier EOS, subsequent restarts cannot lengthen the completion back past that endpoint: a shortening move has positive forward probability but zero reverse probability. The authors prove that under a uniform accepted-shortening condition, this unbalanced transition violates detailed balance and induces an irreducible asymptotic total-variation error floor—a structural flaw that parallel tempering cannot fix, since swapping a truncated record into a lower-power chain would permanently cap its exploration budget.

PPT eliminates this bias by embedding every replica at stage $m$ into a common fixed-horizon state space $\mathcal{S}_{T_m}$ via deterministic post-terminal padding $\bot$: after the first EOS token, all remaining positions up to $T_m$ take $\bot$ with probability 1, contributing unit likelihood factors. During local refinement, the restart index $r$ is drawn uniformly from the entire horizon $\{1, \dots, T_m\}$ independent of the current state. Whenever $r$ precedes EOS, the suffix is regenerated up to EOS or $T_m$ using the tokenwise-powered proposal $g_{\alpha_k}$ (temperature $1/\alpha_k$), allowing refinement to revise or remove an early EOS as freely as it can shorten a right-censored trace. Because shared prefixes and powered base-model terms cancel in the MH ratio, acceptance depends solely on the cached tokenwise normalizer differences after $r$:

$$\log R_{m,k,r}^{\mathrm{loc}}(\mathbf{x}, \mathbf{y}) = \sum_{t=r}^{T_m} \left[\log z_{\alpha_k, t}(\mathbf{x}_0, \mathbf{y}_{<t}) - \log z_{\alpha_k, t}(\mathbf{x}_0, \mathbf{x}_{<t})\right]$$

This restores exact invariance to the true sequence-level target $\pi_{\alpha_k, T_m}$ while giving every rung identical exploration bandwidth.

**2. Ordered Adjacent Replica Swaps: Zero-Forward-Pass Trajectory Transport Across Temperatures**

A single high-power chain struggles to escape misleading reasoning modes because local suffix resampling must traverse low-probability valleys to switch solution strategies. After each synchronized round of local updates, PPT sweeps through adjacent rungs $(k, k+1)$ and proposes swapping their complete records, letting low-power replicas explore broadly and teleporting high-likelihood discoveries up the ladder to sharper chains. Because all replicas share horizon $T_m$ and target powers of the same base model $\pi_k \propto p_0^{\alpha_k}$, all normalizing constants cancel and the MH swap probability reduces to the difference in base-model sequence log-probabilities:

$$A^{\mathrm{swap}} = \min\!\left\{1, \exp\!\left[(\alpha_{k+1} - \alpha_k)\left(\log p_0(\mathbf{x}^{(k)}) - \log p_0(\mathbf{x}^{(k+1)})\right)\right]\right\}$$

Since per-token base log-probabilities $\log p_0(x_t \mid \mathbf{x}_0, \mathbf{x}_{<t})$ are already cached during generation, each swap requires zero additional model forward passes—only exchanging sequence records and KV-cache handles, accounting for just 0.1% of total runtime. For communication scheduling, PPT uses an ordered adjacent sweep (ADJ) that commits each accepted exchange immediately for $k = 1, \dots, K-1$, rather than the deterministic even-odd (DEO) matching favored in large-$K$ statistical physics. Under constant acceptance rate $\bar{\mathcal{A}}$, ADJ halves the expected round-trip iteration count relative to DEO and allows a promising trace to cross multiple rungs in a single sweep, which is decisively faster in the small-$K$ LLM regime ($K \in [3, 6]$) where local refinement dominates wall-clock time.

**3. Equi-Accepting Power Ladder and Batched Execution: Balancing Mixing Efficiency and Throughput**

Parallel tempering mixes efficiently only when neighboring rungs overlap well: spacing powers too far apart starves swap acceptance and fractures the ladder, whereas placing them too close wastes replicas on redundant temperatures. PPT follows the equi-accepting principle $\mathcal{A}_1 = \mathcal{A}_2 = \dots = \mathcal{A}_{K-1}$ to maximize the weakest communication link. When the spread of $\log p_0$ scales approximately as $1/\alpha$, this condition yields a geometric ladder $\alpha_k = \alpha_1 (\alpha_K / \alpha_1)^{(k-1)/(K-1)}$, which the authors use as initialization before empirically tuning intermediate rungs to equalize measured acceptance rates.

To prevent $K$ replicas from incurring a $K$-fold latency penalty, PPT executes block extensions and variable-length suffix proposals for all replicas jointly on a paged-attention engine (vLLM) with continuous batching and prefix KV-cache reuse, while preserving each replica's proposal temperature $\tau_k = 1/\alpha_k$. This keeps multi-replica local-update wall-clock time at just $1.03\times$ single-chain latency on Qwen3-8B ($K=4$) and $1.72\times$ on Qwen3.5-9B ($K=3$), trading peak KV-cache memory for near-constant latency without altering the exact MCMC kernels.

### A Worked Example
Consider Qwen3-8B solving an AIME 24&25 problem with horizon $T = 32768$, block width $B = 8192$ ($M = 4$ stages), $K = 4$ replicas at powers $\{1.8, 1.95, 2.15, 2.4\}$, and $N_{\mathrm{MCMC}} = 10$ local updates per block. In stage 1 ($T_1 = 8192$), all four chains generate initial drafts in parallel: the flattest chain ($\alpha_1 = 1.8$) explores an unconventional algebraic reformulation, while the sharpest chain ($\alpha_4 = 2.4$) locks onto a fluent but subtly flawed standard derivation. During local refinement and the ordered adjacent sweep, the alternative trajectory discovered by rung 1 achieves higher base log-likelihood and is sequentially accepted across $(1,2) \to (2,3) \to (3,4)$ within a single sweep, jumping straight to the sharpest output rung. In subsequent stages, rung 4 refines this trajectory sharply—and if an intermediate proposal triggers a premature EOS, the fixed-horizon kernel can still restart before EOS and extend the reasoning to $T_m$—yielding the correct integer answer without any verifier or reranking.

### Loss & Training
PPT is a purely training-free inference-time sampling method with no parameter updates, training loss, or external reward model. Key inference hyperparameters are replica count $K$ (typically 3–4, and 6 on GSM8K), the equi-accepting power ladder $\{\alpha_k\}$, block size $B$, and local MH steps per block $N_{\mathrm{MCMC}}$ (typically 5–10, and 20 on HumanEval), with top-$p = 1$, top-$k$ disabled, min-$p = 0$, and one ordered adjacent sweep after every synchronized local refinement round.

## Key Experimental Results

### Main Results
Evaluated under strict single-output Pass@1 (%) with identical prompts and completion caps across MATH500, GPQA-Diamond, HumanEval, GSM8K, AIME 24&25, and LiveCodeBench (LCB) v5, PPT achieves the best or tied-best accuracy in all 15 main model-benchmark settings (and remains the strongest overall method across four additional model families in the appendix):

| Model / Method | MATH500 | GPQA | HumanEval | GSM8K | AIME 24&25 | LCB v5 |
|---|---|---|---|---|---|---|
| **Qwen3-4B** — Standard | 83.3 | 51.0 | 85.4 | 94.6 | 70.7 | 45.6 |
| Qwen3-4B — Lower Temperature | 85.1 | 48.5 | 86.6 | 94.5 | 72.0 | 44.8 |
| Qwen3-4B — Power Sampling | 83.5 | 51.0 | 90.2 | 94.2 | 73.3 | 55.1 |
| Qwen3-4B — PowerSMC | 83.2 | 47.5 | 87.9 | 94.3 | 61.7 | 52.3 |
| Qwen3-4B — GRPO | 85.6 | 50.0 | 91.6 | 94.6 | 73.3 | 52.7 |
| **Qwen3-4B — PPT (Ours)** | **86.0** | **53.6** | **93.9** | **94.8** | **78.3** | **57.9** |
| **Qwen3-8B** — Standard | 83.9 | 55.8 | 84.9 | 94.6 | 72.7 | 48.1 |
| Qwen3-8B — Lower Temperature | 84.6 | 54.5 | 87.2 | 95.0 | 73.0 | 48.4 |
| Qwen3-8B — Power Sampling | 82.2 | 57.6 | 90.7 | 95.2 | 73.3 | 53.5 |
| Qwen3-8B — PowerSMC | 84.1 | 58.0 | 90.2 | **95.5** | 65.0 | 53.6 |
| Qwen3-8B — GRPO | 86.4 | 53.0 | 93.3 | 94.6 | 74.0 | 54.1 |
| **Qwen3-8B — PPT (Ours)** | **88.0** | **60.1** | **94.9** | **95.5** | **78.3** | **58.4** |

On the stronger **Qwen3.5-9B**, single-chain Power Sampling degrades below standard decoding on GPQA and AIME 24&25, whereas PPT delivers large gains and matches or approaches reported frontier-model scores:

| Model / Method | GPQA-Diamond | AIME 24&25 | LCB v5 |
|---|---|---|---|
| Qwen3.5-9B — Standard | 82.4 | 82.3 | 81.9 |
| Qwen3.5-9B — Lower Temperature | 81.8 | 84.3 | 82.4 |
| Qwen3.5-9B — Power Sampling | 77.6 | 78.7 | 82.0 |
| **Qwen3.5-9B — PPT (Ours)** | **85.9** | **93.3** | **84.9** |
| GPT-5 (reported) | 85.4 | 95.0 | 84.6 |
| Opus 4.5 (reported) | 86.6 | 93.3 | 87.1 |
| GLM 4.7 (reported) | 85.9 | 95.0 | 89.4 |

### Ablation Study
Compute-matched controls and component ablations on Qwen3-8B isolate the distinct contributions of fixed-horizon refinement, replica exchange, and swap scheduling:

| Config (Qwen3-8B) | MATH500 | GPQA | AIME 24&25 | LCB v5 | Note |
|---|---|---|---|---|---|
| Truncating, $K=1$ (Power Sampling) | 82.2 | — | — | — | 12.2% hit-capacity; one-way truncation |
| Fixed-horizon, $K=1$ (same steps) | 85.3 | — | — | — | 9.5% hit-capacity; +3.1 from reversible horizon |
| Extended Single-chain ($K=1$, matched tokens) | 85.6 | 59.1 | 75.3 | 54.9 | Extra single-chain MCMC cannot close the gap |
| Uncoupled ladder (no swaps, Pass@1 / Vote) | 86.0 / 87.4 | 57.6 / 58.9 | 76.7 / 80.0 | — | Disabling swaps hurts both Pass@1 and Vote |
| Best-of-$N$ (matched tokens, Pass@1 / Vote) | 84.6 / 90.3 | 56.5 / 60.1 | 72.8 / 78.6 | — | Trails PPT on Pass@1 across all tasks and on AIME Vote |
| PPT with DEO (even-odd swaps) | 85.9 | 57.1 | 75.7 | 55.3 | Slower finite-budget transport than ADJ |
| **PPT with ADJ (full model, Pass@1 / Vote)** | **88.0** / 90.0 | **60.1** / **61.6** | **78.3** / **81.7** | **58.4** | Best Pass@1 everywhere; swaps take 0.1% runtime |

### Key Findings
- **Fixed horizon and replica swaps contribute via distinct mechanisms**: On MATH500 with Qwen3-8B, replacing the truncating kernel with the fixed-horizon kernel at $K=1$ raises accuracy from 82.2% to 85.3% while cutting hit-capacity rate from 12.2% to 9.5%; adding swaps ($K>1$) leaves hit-capacity unchanged (9.6%) while lifting accuracy further to 88.0%, confirming that fixed-horizon restores termination reversibility whereas swaps drive cross-mode transport.
- **Gains come from exchange rather than extra compute**: At matched decode-token budgets, PPT beats extended single-chain refinement, uncoupled multi-chain ladders, and Best-of-$N$ on Pass@1 across every benchmark; on AIME 24&25 (Qwen3-8B), PPT outperforms the extended single chain by 3.0 points while using fewer tokens (151k vs 215k).
- **Sensitivity to replica count, ladder spacing, and schedule**: Accuracy improves sharply up to $K=4\text{--}5$ (+2.7 / +3.2 on MATH500 and +3.9 / +4.5 on HumanEval over $K=1$) and plateaus thereafter. Equi-accepting ladders consistently beat geometric, arithmetic, and random spacing (random spacing even hurts HumanEval), and ADJ outperforms DEO by 2.1–4.7 points on Qwen3-8B across all benchmarks.
- **Strongest gains on capable models and hard tasks, with favorable latency scaling**: On Qwen3.5-9B, single-chain Power Sampling drops below standard decoding while PPT gains +3.5 on GPQA and +11.0 on AIME 24&25. With vLLM continuous batching, Qwen3-8B ($K=4$) local-update time rises only from 36.1s to 37.2s ($1.03\times$), at the cost of $3.73\times$ peak KV-cache memory (3.21 GiB).

## Highlights & Insights
- **Exact diagnosis and clean fix of truncation bias**: Identifying that early-stopped suffix resampling induces an asymptotic TV error floor—and fixing both target invariance and cross-chain horizon alignment via deterministic $\bot$ padding—turns a subtle implementation bug into a clean theoretical contribution.
- **Free cross-temperature exploration via cached sequence likelihoods**: Aligning all replicas on a shared stage horizon $T_m$ lets whole-record swaps reuse already-computed $\log p_0$ sums with zero extra model forward passes, keeping communication overhead at 0.1%.
- **Re-evaluating ADJ vs DEO in the small-$K$ LLM regime**: While classical large-scale parallel tempering favors parallelizable DEO sweeps, the authors show analytically and empirically that sequential ADJ sweeps halve expected round-trip time and deliver consistent accuracy gains when $K$ is small and local refinement dominates cost.
- **Transferable inference-time MCMC blueprint**: The combination of fixed-horizon $\bot$ padding, batched suffix MH proposals, and cached-energy swaps extends directly beyond pure power sharpening to constrained decoding, safety-steered generation, or verifier-free energy-based reasoning by replacing $\alpha_k \log p_0$ with tempered target energies.

## Limitations & Future Work
- **Linear peak KV-cache memory growth**: Keeping all $K$ replicas resident for batched execution increases peak KV-cache memory by $3.73\times$ on Qwen3-8B ($K=4$) and $2.47\times$ on Qwen3.5-9B ($K=3$), which constrains deployment on larger models or ultra-long contexts (128k+); prefix-sharing tree caches or replica offloading could mitigate this bottleneck.
- **Manual ladder tuning and lower swap acceptance on stronger models**: Because sequence log-likelihood variance varies across models and tasks (Qwen3 swap acceptance sits at 0.19–0.37 vs 0.35–0.58 for Qwen2.5), intermediate powers still require empirical tuning; online adaptive temperature ladders would make PPT more plug-and-play.
- **High absolute per-problem latency and narrow task evaluation**: Even with batching, per-problem inference takes ~37s on Qwen3-8B and ~75s on Qwen3.5-9B, which is steep for interactive use. Moreover, experiments focus on verifiable math, science, and code benchmarks (and show mixed gains on older models such as Qwen2.5 on LCB v5), leaving open-ended deliberation and long-horizon planning largely untested.

## Related Work & Insights
- **vs Power Sampling (Karan & Du, 2026)**: Power Sampling introduced progressive blockwise single-chain MH for $\pi_\alpha \propto p_0^\alpha$, but suffers from local-mode trapping at high $\alpha$ and one-way truncation bias from early stopping; PPT fixes the bias with a fixed-horizon kernel and adds parallel tempering swaps for substantially stronger mixing on hard reasoning tasks.
- **vs PowerSMC (Azizi et al., 2026)**: PowerSMC uses sequential Monte Carlo particles with ESS-triggered resampling for lower latency, but suffers particle degeneracy on long-horizon reasoning (dropping sharply below standard decoding on AIME 24&25); PPT preserves backward-looking suffix revision and cross-temperature exchange at the cost of higher memory and latency.
- **vs Prefix-Length Replica Exchange (He et al., 2026)**: Rather than coupling replicas across different prefix lengths at a fixed temperature (which requires extending/truncating chunks during swaps), PPT couples replicas across different sharpening powers at a shared stage horizon, enabling whole-record swaps with zero extra forward passes.
- **vs GRPO (Shao et al., 2024)**: GRPO updates model weights using verifiable rewards, giving fast test-time decoding at the expense of costly post-training and potential jagged generalization; PPT keeps weights frozen and needs no rewards while outperforming GRPO on Qwen3-4B/8B, and could naturally complement RL-tuned checkpoints.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly adapts parallel tempering to sequence-level power sharpening and provides a sharp theoretical diagnosis and fix for early-stopping truncation bias.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 7 models and 6 reasoning benchmarks with rigorous compute-matched controls (extended single chain, uncoupled ladder, Best-of-N), kernel/schedule/ladder ablations, and latency/memory profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, tight alignment between theory, algorithm, and system implementation, and informative visualizations of cross-rung trajectory transport.
- Value: ⭐⭐⭐⭐☆ Demonstrates that reward-free, training-free MCMC sampling can push 9B-class models toward frontier reasoning accuracy, though KV-cache memory and per-example latency remain practical hurdles.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Learning to Reason from Reference Samples Alone: Reinforced Adversarial Learning for Modern LLM Post-Training](learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_.md)
- [\[AAAI 2027\] Test-Time Calibration for Parallel Sampling in LLM Reasoning](../../AAAI2027/llm_reasoning/test-time_calibration_for_parallel_sampling_in_llm_reasoning.md)
- [\[ICLR 2026\] FATE: A Formal Benchmark Series for Frontier Algebra of Multiple Difficulty Levels](../../ICLR2026/llm_reasoning/fate_a_formal_benchmark_series_for_frontier_algebra_of_multiple_difficulty_level.md)
- [\[ICLR 2026\] Native Reasoning Models: Training Language Models to Reason on Unverifiable Data](../../ICLR2026/llm_reasoning/native_reasoning_models_training_language_models_to_reason_on_unverifiable_data.md)
- [\[ICLR 2026\] SLM-MUX: Orchestrating Small Language Models for Reasoning](../../ICLR2026/llm_reasoning/slm-mux_orchestrating_small_language_models_for_reasoning.md)

</div>

<!-- RELATED:END -->
