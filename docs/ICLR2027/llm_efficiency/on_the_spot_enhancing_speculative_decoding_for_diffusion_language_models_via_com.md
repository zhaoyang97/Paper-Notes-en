---
title: >-
  [Paper Note] On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction
description: >-
  [ICLR 2027][LLM Efficiency][Speculative Decoding] SPOT trains a 0.62M commit-order drafter with shared-Gumbel coupled-noise verification and extends to SPOT-Sets for dynamic threshold decoding, cutting SDAR-8B forwards by up to 6.8x and reaching up to 3.4x (7.9x with threshold decoding) throughput losslessly.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Diffusion Language Models
  - Speculative Decoding
  - Commit-Order Prediction
date: 2026-12-19
content_hash: 2b1dae2b7259a24d
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/on_the_spot_enhancing_speculative_decoding_for_diffusion_language_models_via_com/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/on_the_spot_enhancing_speculative_decoding_for_diffusion_language_models_via_com/) for clean math rendering, diagrams, and cross-venue search.

# On the SPOT: Enhancing Speculative Decoding for Diffusion Language Models via Commit-Order Prediction

**Conference**: ICLR 2027  
**arXiv**: [2610.22543](https://arxiv.org/abs/2610.22543)  
**OpenReview**: [https://openreview.net/forum?id=3iP01ustNZ](https://openreview.net/forum?id=3iP01ustNZ)  
**Code**: [https://github.com/Eliezer318/SPOT-dLLM](https://github.com/Eliezer318/SPOT-dLLM)  
**Area**: LLM Efficiency  
**Keywords**: diffusion language models, speculative decoding, commit-order prediction, coupled-noise verification, dynamic threshold decoding  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/on_the_spot_enhancing_speculative_decoding_for_diffusion_language_models_via_com/](https://en.papernotes.org/ICLR2027/llm_efficiency/on_the_spot_enhancing_speculative_decoding_for_diffusion_language_models_via_com/)  

## TL;DR
This paper introduces SPOT, a 0.62M-parameter commit-order drafter paired with shared-Gumbel coupled-noise verification, and SPOT-Sets for dynamic threshold decoding, reducing SDAR-8B target forwards by up to 6.8× and reaching up to 3.4× standard decoding throughput (7.9× on average atop dynamic threshold decoding) while transferring zero-shot across six diffusion language models.

## Background & Motivation
Diffusion language models (DLMs), especially block-causal architectures that pair bidirectional denoising within a block with causal generation across blocks (such as SDAR and LLaDA2.0), promise parallel text generation and iterative refinement, yet still face a sharp speed–quality trade-off in practice. Exact decoding commits only the single most confident masked position per model pass, requiring hundreds of forwards, whereas faster multi-token unmasking rules based on confidence thresholds or top-k selection alter the denoising trajectory and degrade output quality.

Speculative decoding offers lossless acceleration for autoregressive language models, but does not transfer directly to DLMs for two fundamental reasons. First, because attention inside a block is bidirectional, committing one position shifts the representations and output distributions of all remaining masked positions; the target must decide both what token to write and where to write next. Existing DLM speculative decoders (such as SSD, Spiffy, and BlockSpec) rely on static confidence ordering or offline-calibrated draft graphs, which struggle to anticipate multi-step state transitions. Second, under sampling at temperature $T > 0$, independent draws cause state-equality verification to reject valid proposals even when distributions match, while falling back to greedy matching introduces distribution drift.

Live oracle diagnostics on SDAR-8B pinpoint the real bottleneck: over the speculative horizons that matter for speedup, the target's stale distributions from the previous pass already supply the eventually committed token at 92%–100% of positions, yet stale-confidence ordering predicts the next committed position with only 22% accuracy (falling to 3% by block 9). In other words, the missing signal is not token identity, but commit order. **Core idea: reuse the target's stale output distributions for token hypotheses, train a 0.62M-parameter prefix-conditional commit-order predictor (SPOT) that reads only probability features to grow a tree of candidate block states, and verify the entire tree exactly at any temperature via coupled-noise state equality with shared Gumbel randomness; further extend this paradigm to SPOT-Sets to jointly draft commit sets and tokens for dynamic threshold decoding.**

## Method

### Overall Architecture
In block-diffusion decoding with block width $L$ (default $L=32$), each speculative round starts from the active block state and the stale output distributions from the last target pass. A lightweight order predictor recursively expands hypothetical multi-step commitments and selects a tree of up to $D$ high-probability candidate block states by prefix mass. The target then evaluates the root and all $D$ drafted block copies in one batched forward appended behind the cached prefix, and the verifier accepts the longest path matching the target's true transitions by state equality. For sampling ($T>0$), drafter and verifier share a table of Gumbel noise indexed by absolute output position so that transitions remain deterministic given the shared noise; for dynamic threshold decoding, SPOT-Sets generalizes tree nodes from single positions to whole commit sets with cross-block drafting.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Active Block State + Stale Distributions"] --> B["Prefix-Conditional Commit-Order Predictor<br/>0.62M encoder scores next position"]
    B --> C["DDTree Prefix-Mass Tree Construction<br/>Level-batched Top-D search + mass floor"]
    C -->|Single Batched Forward| D["Coupled-Noise State-Equality Verification<br/>Shared Gumbel noise accepts longest path"]
    D --> E["Committed Block State + Fresh Distributions"]
    A -.->|Dynamic Threshold Branch| F["SPOT-Sets Commit-Set Drafting<br/>Jointly drafts sets, tokens, and next block"]
    F -.->|Single Batched Forward| D
```

### Key Designs

**1. Prefix-Conditional Commit-Order Predictor: strip away text and hidden states to learn only where to commit next**

Because stale distributions already nail token identity across multi-step horizons, the drafter does not need to remodel the vocabulary and can dedicate its capacity to predicting conditional commit order. SPOT uses a 3-layer Transformer encoder ($d_{\text{model}}=128$, 8 heads, 0.62M parameters) over the masked positions of a hypothetical block state. Each masked position is encoded solely by its stale top-32 probabilities (raw and log), 8 summary statistics, and 2 path features (the set of positions already committed along the hypothetical prefix and the prefix depth), outputting a distribution $q_\phi(s \mid y)$ over the remaining masked positions.

This design brings two immediate advantages: drafting overhead is negligible relative to a target pass, and because the model reads no target hidden states, token embeddings, or raw text, a single checkpoint transfers zero-shot across model families and tokenizers. At $T=0$, each drafted position takes its stale top-1 token, adding the runner-up as a low-cost token hedge only when the stale top-1 probability falls below 0.6.

**2. DDTree Prefix-Mass Tree Construction: prioritize branching over depth and prune low-mass tails**

Verifying a draft in a DLM costs an entire block of $L$ positions rather than a single token, so draft budgets $D$ are tight and naive chain extensions or uniform trees waste verification compute and hurt wall-clock throughput. SPOT recursively assigns each candidate child state $z = y \oplus (s, v)$ a prefix mass:

$$m(z) = m(y)\, q_\phi(s \mid y)\, \widehat{p}_{t,s}(v), \qquad m(x_t) = 1$$

Since every factor lies in $[0, 1]$, a child's mass never exceeds its parent's, enabling DDTree—a level-batched best-first search—to expand high-mass branches in parallel and recover the exact top-$D$ fixpoint of sequential best-first search.

To prevent low-probability tail drafts from slowing down large-budget forwards (e.g., $D=20$), SPOT-$\gamma$ introduces an adaptive prefix-mass floor $\gamma$ without batch padding: any candidate with $m(z) < \gamma$ is discarded. The realized verification width thus expands when the drafter is confident and shrinks otherwise; a single per-target calibration ($\gamma=0.02$ on SDAR-8B) keeps throughput nearly flat across budgets.

**3. Coupled-Noise State-Equality Verification: exact tree verification at any temperature via shared Gumbel noise**

At sampling temperature $T > 0$, independent sampling causes drafter and target to disagree even on identical distributions, greedy matching biases the output distribution proportionally to acceptance rate, and classical per-link rejection sampling requires a sequential proposal interface incompatible with batched state trees.

SPOT brings communication-free coupling to diffusion block verification by sharing an i.i.d. $\mathrm{Gumbel}(0,1)$ noise table $G$ indexed by absolute output position $a$ and vocabulary item $v$. At block position $s$, the drafter perturbs its stale conditional with the shared row:

$$\widetilde{v}_G(s) = \arg\max_{v \in \mathcal{V}} \left[ \frac{1}{T} \log \widehat{p}_{t,s}(v) + G_{a(s),v} \right]$$

The target applies the exact same noise row $G_{a(s),v}$ to its fresh conditional during verification. Conditioned on $G$, the target transition is deterministic again, so verifying the entire tree reduces to simple state equality, while marginalizing over $G$ strictly recovers the target's sampling distribution by the Gumbel-argmax identity (Proposition 2). Per-position agreement is lower-bounded by $(1-\delta_T)/(1+\delta_T)$ where $\delta_T$ is the total variation distance between stale and fresh temperature-scaled conditionals, keeping acceptance alive even at elevated temperatures.

**4. SPOT-Sets Commit-Set Drafting: multi-position tree drafting and cross-block pipelining for threshold decoding**

Under dynamic threshold decoding (committing every masked position whose confidence clears $\tau$), multiple positions are revealed simultaneously and stale argmax accuracy drops from 83% one step ahead to 44% three steps ahead, so predicting positions alone is no longer enough. SPOT-Sets scales the drafter to a 5.1M-parameter 6-layer Transformer ($d_{\text{model}}=256$) that additionally reads PCA-projected target last hidden states and embeddings of the top-16 stale candidate tokens, with three heads predicting per-position threshold-clearing probabilities $q_s$, candidate token indices, and a fallback position when no position clears $\tau$.

Each tree node now represents a full target step (commit set), with exact enumeration of the top-8 sets under $\prod_{s \in S} q_s \prod_{s \notin S} (1 - q_s)$ plus a sibling swapping the least certain token of the best set. Because threshold decoding finishes a block every few forwards, SPOT-Sets adds two block-boundary optimizations: cross-block drafting (attaching an all-masked next block to drafts that complete the current block so the verifying pass returns the next block's first step) and draft refresh (verifying newly drafted states during the next block's KV cache-refresh forward). Alongside exact state-equality acceptance, the authors introduce max-commit relaxations (such as the product rule requiring geometric-mean confidence $\ge \tau$) that follow the accepted path with the most commits.

### A Worked Example
Consider one speculative round on SDAR-8B with block width $L=32$ and budget $D=8$. Starting from a partially filled block and its stale distributions $\widehat{p}_t$, SPOT encodes each masked position's top-32 probabilities and path features through the 0.62M order encoder to obtain next-position probabilities $q_\phi(s \mid x_t)$ and pairs them with stale top-1 tokens (plus runner-ups where top-1 probability $<0.6$). DDTree expands the highest-mass prefixes level by level, pruning branches with $m(z) < 0.02$ to form a tree of up to 8 candidate block states. The target appends the root and all 8 drafted block copies behind the cached prefix and runs a single batched forward over $(1+8)\times 32 = 288$ positions with block-isolated attention masks. Comparing each drafted child against the target's actual transition (under shared Gumbel noise when $T>0$), the verifier walks down the matching path—for instance accepting 3–4 consecutive commits in one pass—and updates the block state and fresh distributions for the next round.

### Loss & Training
- **SPOT (single-commit)**: Trained purely offline on draft-free $T=0$ target trajectories. For each round $t$ and prefix depth $d$, the stale distributions $\widehat{p}_t$ are held fixed while the first $d$ true commits form hypothetical state $y_{t,d}$ supervised by the next true commit $s^\star_{t+d}$ via cross-entropy $\mathcal{L}_{\text{order}}(\phi) = -\mathbb{E}[\log q_\phi(s^\star \mid y)]$. Optimized with Adam (lr $3\times 10^{-4}$, 10 epochs, under 2 GPU-hours on one card). Notably, the SDAR-8B and LLaDA2.0-mini checkpoints are trained solely on CodeAlpaca (~21k and ~14k trajectories), making GSM8K and MATH500 out-of-domain evaluations.
- **SPOT-Sets (dynamic threshold)**: Trained on ~11M prefix-conditional examples from $\tau=0.9, T=0$ threshold-decoded trajectories generated from general chat prompts only (first user turns of ShareGPT and UltraChat-200K, 13-gram checked against all test sets). Jointly optimizes binary cross-entropy on the commit set, fallback-position cross-entropy (weight 0.3), and candidate-token cross-entropy (weight 0.5) using Adam (lr $5\times 10^{-4}$, 12 epochs, ~30 minutes on one card), with temperature calibration 1.12 on $q$. Cross-model transfer refits only the input layers on 99 calibration prompts.

## Key Experimental Results

### Main Results
Main benchmark results on SDAR-8B ($L=32$, generation length 256; $n=350$ for GSM8K/MBPP/MATH500, $n=164$ for HumanEval; mean of seeds 0–2). Cells report **NFE↓ (throughput ratio over draft-free standard decoding↑)**:

| Setting / Method | GSM8K (D8 / D20) | MBPP (D8 / D20) | HumanEval (D8 / D20) | MATH500 (D8 / D20) |
|---|---|---|---|---|
| **No draft ($T=0$)** | 270.8 (1.00×) | 269.2 (1.00×) | 271.4 (1.00×) | 271.8 (1.00×) |
| BlockSpec tree ($T=0$) | 136.5 (1.64×) / 114.6 (1.10×) | 135.1 (1.46×) / 111.5 (0.86×) | 136.0 (1.65×) / 112.7 (1.10×) | 136.8 (1.64×) / 116.3 (1.09×) |
| SSD free chain ($T=0$) | 92.4 (2.44×) / 84.7 (1.60×) | 84.5 (2.39×) / 75.8 (1.41×) | 87.0 (2.63×) / 80.0 (1.69×) | 100.6 (2.28×) / 94.0 (1.41×) |
| Spiffy graph ($T=0$) | 92.5 (2.48×) / 71.6 (2.12×) | 83.6 (2.40×) / 61.2 (1.97×) | 87.6 (2.64×) / 65.5 (2.28×) | 100.6 (2.29×) / 82.5 (1.80×) |
| **SPOT (Ours, $T=0$)** | **70.1** (2.95×) / **52.4** (2.37×) | **56.7** (3.38×) / **39.5** (2.49×) | **62.5** (3.35×) / **44.8** (2.74×) | **84.6** (2.50×) / **66.0** (1.86×) |
| **SPOT-$\gamma$ (Ours, $T=0$)** | 70.1 (**3.03×**) / 54.7 (**2.88×**) | 56.9 (**3.48×**) / 41.8 (**3.36×**) | 62.6 (**3.42×**) / 46.7 (**3.36×**) | 84.7 (**2.53×**) / 69.1 (**2.26×**) |
| Spiffy graph ($T=1$) | 95.3 (2.42×) / 75.4 (1.97×) | 86.5 (2.28×) / 64.9 (1.87×) | 89.9 (2.59×) / 68.7 (2.23×) | 104.5 (2.21×) / 87.5 (1.69×) |
| **SPOT-$\gamma$ (Ours, $T=1$)** | 73.0 (**2.93×**) / 57.6 (**2.77×**) | 61.0 (**3.27×**) / 45.8 (**3.21×**) | 65.7 (**3.24×**) / 49.5 (**3.23×**) | 88.3 (**2.42×**) / 72.6 (**2.20×**) |
| **Threshold no draft ($\tau=0.9, T=0$)** | 58.8 (4.51×) | 44.0 (5.89×) | 43.4 (6.13×) | 80.1 (3.34×) |
| Threshold + Spiffy graph ($T=0$) | 38.6 (6.06×) / 37.5 (5.53×) | 26.6 (7.97×) / 26.3 (6.85×) | 29.0 (8.12×) / 28.6 (7.37×) | 52.3 (4.47×) / 51.5 (4.04×) |
| **SPOT-Sets-$\gamma$ exact ($T=0$)** | 32.5 (6.93×) / 32.2 (6.86×) | 23.8 (8.97×) / 23.4 (8.72×) | 24.0 (9.35×) / 23.7 (9.22×) | 45.1 (4.96×) / 44.5 (4.92×) |
| **SPOT-Sets-$\gamma$ ($T=0$)** | **30.6** (**7.30×**) / **30.2** (7.26×) | **22.8** (**9.28×**) / **22.4** (9.15×) | **22.7** (**9.85×**) / **22.6** (9.62×) | **42.3** (**5.24×**) / **41.8** (5.22×) |

### Ablation Study
Component ablations for SPOT (SDAR-8B MBPP, $T=0$, first machine) and cumulative additions for SPOT-Sets (SDAR-8B 4-task mean, $\tau=0.9, T=0, D=8$):

| Config (SPOT, MBPP) | D8 NFE (tok/s ratio) | D20 NFE (tok/s ratio) | Note |
|---|---|---|---|
| Full SPOT ($\gamma=0$, unpadded) | 56.7 (3.65×) | 39.5 (3.19×) | tree + 0.6 hedge + unpadded |
| w/o token hedge | 56.9 (3.72×) | 40.3 (3.19×) | <1 NFE difference; modest effect |
| Chain instead of tree | 63.7 (3.34×) | 51.2 (3.09×) | +7.0 / +11.7 NFE; branching drives gains |
| SPOT-$\gamma$ ($\gamma=0.02$, unpadded) | 56.9 (3.72×) | 41.8 (**4.13×**) | trades +2.3 NFE for +0.94× speed at D20 |
| Padded + $\gamma=0.02$ | 56.9 (3.79×) | 41.7 (3.32×) | padding negates adaptive pruning speedup |

| Config (SPOT-Sets, 4-task mean) | Mean tok/s ratio↑ | Incremental Gain | Note |
|---|---|---|---|
| Set drafter + set tree | 6.72× | — | already well above threshold alone (5.0×) |
| + adaptive floor $\gamma$ | 6.85× | +0.13× | prunes low-mass set branches |
| + cross-block drafting | 7.28× | +0.43× | largest single boost from block-end overlap |
| + draft refresh (exact mode) | 7.54× | +0.26× | reuses cache-refresh pass for verification |
| + max-commit product rule | **7.90×** | +0.36× | relaxed acceptance; accuracy within 0.04 |

### Key Findings
- **Tree branching beats long chains, and unpadded mass-floor pruning removes budget collapse**: Replacing the tree with a chain increases D20 NFE by 11.7. While all baselines lose throughput from D8 to D20 (BlockSpec drops to 0.86× on MBPP), unpadded SPOT-$\gamma$ maintains 3.36×–4.13× throughput at D20.
- **Coupled-noise verification preserves acceptance at high temperatures**: At $T=1.5$, uncoupled verification costs 11%–18% more NFE for SPOT and Spiffy; at $T=2.0$, uncoupled accepts almost nothing (257.5 NFE vs. 267.1 draft-free), whereas coupled verification still drafts effectively (187.2 NFE) without the distribution drift seen in greedy matching.
- **Strong zero-shot transfer across model families and tokenizers**: Pointing the code-trained SDAR-8B SPOT checkpoint directly at the MoE model LLaDA2.0-mini (different tokenizer) or full-sequence models LLaDA-8B and Dream-7B costs only 3%–11% NFE and still beats baselines calibrated specifically on the target; SPOT-Sets transfers within 8% of native throughput after refitting input layers on 99 prompts.
- **General-chat training generalizes to math and code**: The main SPOT-Sets drafter trained solely on ShareGPT and UltraChat achieves 7.9× average throughput across four math and code benchmarks, staying within 3% of a task-trained drafter on unseen HumanEval.

## Highlights & Insights
- **Sharp bottleneck isolation (order over tokens)**: Live oracle ceilings cleanly separate position knowledge from token knowledge, refuting the assumption that a drafter must remodel tokens and unlocking a 0.62M tokenizer-agnostic order predictor.
- **Shared Gumbel noise unlocks lossless batched tree verification**: Importing communication-free coupling into diffusion blocks sidesteps the sequential proposal interface required by rejection sampling, turning exact arbitrary-temperature tree verification into simple state equality.
- **Block-boundary pipelining for multi-token threshold decoding**: Recognizing that threshold decoding finishes blocks every few forwards, cross-block drafting and draft refresh turn mandatory block transitions into productive speculative verification, lifting end-to-end throughput to 7.9× (peaking at 9.85× on HumanEval).

## Limitations & Future Work
- **Exact tree packing under bidirectional attention remains open**: Because a block copy's logits depend on its complete mask layout, drafts cannot be packed into a single tree-masked sequence as in autoregressive models; verifying $D$ drafts costs $(1+D)L$ positions, making verification the bottleneck at wider blocks.
- **Narrower gains at extreme temperatures and low-acceptance tasks**: At $T \ge 2$, the $T=0$-trained order model is outperformed by noise-aware ranking, and speedups are smaller on harder low-acceptance benchmarks like MATH500.
- **SPOT-Sets requires light calibration on new targets**: Reading target hidden states and token embeddings prevents zero-shot transfer across models, and its 5.1M drafter (~5.8% of round wall time on SDAR-8B) carries higher relative overhead on smaller targets.
- **Future directions**: Designing approximate or hierarchical tree-packing attention layouts for bidirectional blocks to reduce $(1+D)L$ verification cost, and training order predictors on multi-temperature trajectories.

## Related Work & Insights
- **vs Spiffy (Agrawal et al., 2026)**: Spiffy calibrates an offline static draft graph and is greedy-only; SPOT dynamically builds prefix-conditional trees with a 0.62M model and supports exact sampling at any temperature, cutting NFE by 16%–36% and reaching up to 1.4× Spiffy's throughput (1.7× with adaptive floor).
- **vs SSD (Gao et al., 2025) & BlockSpec (Pan et al., 2025)**: Both are training-free methods using stale-confidence chains or trees; because stale confidence order drifts across steps, their throughput collapses at larger budgets, whereas SPOT's learned order sustains high acceptance.
- **vs MRP (Xu et al., 2026)**: MRP trains a 3-layer residual head to extrapolate logits up to 3 steps ahead under greedy argmax equality, reporting 1.17×–1.40× speedups; SPOT reaches 2.5×–3.8× on the same targets with distribution-preserving sampling.
- **vs SimSD (Cui et al., 2026)**: SimSD uses a sibling model with approximate attention masks, trading exactness for speed; SPOT and exact SPOT-Sets strictly preserve the underlying target distribution.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints commit-order prediction as the true bottleneck of DLM speculative decoding and elegantly resolves arbitrary-temperature tree verification via shared Gumbel noise.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates six DLMs, four math/code benchmarks, temperature and budget sweeps, cross-family transfer, and thorough ablations while cleanly separating general-chat from task-matched training data.
- Writing Quality: ⭐⭐⭐⭐⭐ Tightly structured progression from diagnostic analysis to theory and system optimizations, with transparent disclosure of confounds and limitations.
- Value: ⭐⭐⭐⭐⭐ Delivers a lightweight, practical lossless acceleration paradigm for block-diffusion LLMs across both exact single-commit and dynamic threshold decoding.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] DEdit: Iterative Draft Editing for Speculative Decoding](dedit_iterative_draft_editing_for_speculative_decoding.md)
- [\[ICLR 2027\] D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](d-cut_adaptive_verification_depth_pruning_for_batched_speculative_decoding.md)
- [\[ICLR 2027\] Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding](draft_in_parallel_condition_through_depth_adjacent_causal_injection_for_speculat.md)
- [\[ICLR 2027\] LiLiCorr: Lightweight Likelihood Correlation of Parallel Drafts for Speculative Decoding](lilicorr_lightweight_likelihood_correlation_of_parallel_drafts_for_speculative_d.md)
- [\[ICLR 2026\] Diffusion Language Models Know the Answer Before Decoding](../../ICLR2026/llm_efficiency/diffusion_language_model_knows_the_answer_before_it_decodes.md)

</div>

<!-- RELATED:END -->
