---
title: >-
  [Paper Note] LT2: Linear-Time Looped Transformers
description: >-
  [ICLR 2027][LLM Efficiency][Looped Transformer] Replaces quadratic softmax attention in Looped Transformers with linear, sparse, and hybrid subquadratic mixers plus SDPA output gating and 3-stage distillation, matching or beating full-attention loops at 3x-5.7x higher long-context decode throughput.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Looped Transformer
  - Linear Attention
  - Hybrid Architecture
date: 2026-12-19
content_hash: d1ee3bc55b3a64be
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/lt2_linear-time_looped_transformers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/lt2_linear-time_looped_transformers/) for clean math rendering, diagrams, and cross-venue search.

# LT2: Linear-Time Looped Transformers

**Conference**: ICLR 2027  
**arXiv**: [2605.20670](https://arxiv.org/abs/2605.20670)  
**Code**: [https://github.com/chili-lab/LT2](https://github.com/chili-lab/LT2)  
**Area**: LLM Efficiency  
**Keywords**: Looped Transformer, Linear Attention, Sparse Attention, Hybrid Architecture, Long-Context Inference  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/lt2_linear-time_looped_transformers/](https://en.papernotes.org/ICLR2027/llm_efficiency/lt2_linear-time_looped_transformers/)  

## TL;DR
LT2 replaces quadratic softmax attention in Looped Transformers with linear, sparse, and depth-interleaved hybrid subquadratic mixers paired with per-loop residual gating, SDPA output gating, and a three-stage post-hoc distillation recipe, matching or surpassing full-attention Looped Transformers at 1.3B scale while delivering 3x-5.7x higher long-context decode throughput.

## Background & Motivation
Beyond scaling unique parameter counts, weight-shared depth recurrence has become a compelling axis for parameter-efficient reasoning. Looped Transformers (LTs), exemplified by Universal Transformers and Ouro, iterate the same stack of $N$ physical layers $T$ times before decoding, turning repeated computation into $T \cdot N$ effective depth at fixed parameter cost. Yet existing LTs remain tied to quadratic full softmax attention: every loop iteration re-runs dense attention over the full sequence and accumulates its own length-proportional KV cache. As sequence length and batch size grow, both training attention FLOPs and inference KV-cache memory compound across loop iterations, creating a severe decode throughput cliff and early out-of-memory failures at long contexts.

The underlying tension is stark. Looping aims to maximize capability per parameter, but quadratic attention multiplies its cost by $T$ across iterations; conversely, single-pass subquadratic primitives such as diagonal-plus-low-rank (DPLR) linear attention (e.g., Gated DeltaNet, KDA) or sparse attention (e.g., sliding window, DSA) offer linear-time complexity and constant or bounded cache footprints, yet suffer from rank-1 per-step state updates or narrow receptive fields that lag dense attention on exact recall and state tracking. Moreover, naively placing subquadratic or softmax blocks inside weight-shared loops introduces distinct optimization hazards, including divergent ungated recurrences and attention sinks that compound from one loop pass to the next.

This paper reframes looping and subquadratic token mixing as synergistic rather than merely a speed-accuracy compromise: iterating a DPLR linear-attention block upgrades its rank-1 memory update to an effective rank-$T$ transition, while iterating a sparse block converts compute into broader contextual reach. **Core idea: build Linear-Time Looped Transformers (LT2) around subquadratic mixers, depth-level hybridization (GDN+DSA and Full+GDN), per-loop residual gating, and head-specific SDPA output gating, while also providing a ~1B-token three-stage distillation pipeline to convert existing full-attention LTs into linear-time hybrids.**

## Method

### Overall Architecture
LT2 preserves the weight-sharing loop structure and $T \cdot N$ effective depth of a standard Looped Transformer, while replacing the multi-head full attention sub-layer inside each shared block with a subquadratic token mixer (linear, sparse, or depth-interleaved hybrid) and adding a zero-initialized per-channel residual gate across loop iterations. For variants that retain softmax attention, a head-specific sigmoid gate is applied after Scaled Dot-Product Attention (SDPA) to suppress across-loop attention sink compounding. Alongside from-scratch pretraining, LT2 introduces a three-stage post-hoc distillation pipeline that converts a pretrained full-attention Looped Transformer (Ouro-1.4B) into a linear-time hybrid model using only ~1B tokens.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Token Embeddings"] --> B["Subquadratic Looped Blocks & Per-Loop Residual Gate<br/>replace MHA with linear or sparse mixers"]
    B --> C["Depth-Level Hybridization & SDPA Output Gate<br/>1:4 interleave + head-wise sigmoid sink suppression"]
    C -->|"Repeat T loops: Theoretical Synergy of Looping & Subquadratic Mixers"| B
    C -->|"After loop T"| D["Output Decoding Head"]
    E["Pretrained Looped Model e.g. Ouro-1.4B"] --> F["Three-Stage Post-Hoc Distillation<br/>MSE pre-align -> per-loop KL -> 32k continuation"]
    F -.->|"Convert to hybrid weights"| C
```

### Key Designs

**1. Subquadratic Looped Blocks & Per-Loop Residual Gate: Eliminate quadratic loop bottlenecks and stabilize cross-loop flow**

A standard Looped Transformer pays $\mathcal{O}(L^2 d)$ training FLOPs and $\mathcal{O}(Ld)$ inference KV-cache memory per layer on every loop iteration. LT2 substitutes each block's multi-head self-attention with a linear-attention mixer (GLA, Mamba2, DeltaNet, GDN, KDA) or a sparse-attention mixer (Sliding Window, NSA, DSA), lowering per-layer training cost to $\mathcal{O}(L d_k d_v)$ or $\mathcal{O}(L w d)$ and shrinking linear-branch inference state to length-independent $\mathcal{O}(d_k d_v)$. Following Ouro, LT2 fixes the loop count $T$ during pretraining (default $T=4$) rather than using Adaptive Computation Time (ACT), avoiding non-differentiable halting instabilities, brittle pondering-weight sensitivity, and ragged-batch throughput degradation.

To keep deep unrolled optimization well-behaved without sacrificing iterative refinement, LT2 introduces a second level of residual connection across loop iterations on top of standard per-block residuals. At iteration $\tau$, the block stack output is combined with the previous iteration's hidden state via a zero-initialized, per-channel learned gate $\boldsymbol{\rho}_\tau$: $\mathbf{h}^{(\tau)} = \widetilde{\mathbf{h}}^{(\tau)} + \boldsymbol{\rho}_\tau \odot \mathbf{h}^{(\tau-1)}$. Starting from zero ensures clean sequential looping at initialization while letting the network gradually learn channel-specific skip paths across iterations.

**2. Depth-Level Hybridization & SDPA Output Gate: Pair global compression with exact recall while preventing sink compounding**

Pure linear loops maximize throughput but trail full attention on exact long-range retrieval, whereas pure sparse loops train smoothly but converge to slightly higher perplexity. LT2 resolves this by interleaving mixers along depth at a 1:4 ratio (four linear GDN layers per one full-attention or sparse DSA layer), yielding two frontier models: `LT2-hybrid (GDN+DSA)` eliminates quadratic attention altogether by pairing linear global compression with top-$w$ sparse KV selection, while `LT2-hybrid (Full+GDN)` retains 20% full-attention layers to surpass the standard Looped Transformer in both quality and speed. Ablations confirm that spreading attention layers evenly or at both ends (bookend) clearly beats front- or back-loading them, and that fixed depth-level mixing outperforms loop-level coarse-to-fine or fine-to-coarse window schedules.

Unrolling diagnostics further uncover a pathology specific to weight-shared loops: attention sinks and massive activations compound across iterations because the same softmax block repeatedly acts on a residual stream that already carries the previous loop's first-token sink, creating a rising sawtooth in first-token attention mass and driving residual-stream RMS norm up by ~20x by loop 4. Inserting a shared, head-specific sigmoid gate after SDPA (with FFN width adjusted to match parameters) flattens both first-token attention mass and peak residual activations, delivering consistent perplexity and zero-shot accuracy gains across all three softmax-containing LT2 variants.

**3. Theoretical Synergy of Looping & Subquadratic Mixers: Rank-$T$ memory transitions and receptive-field expansion**

The authors formalize why looping amplifies subquadratic mixers beyond raw speedups. In DPLR linear-attention blocks such as GDN and KDA, a single pass updates the recurrent state $\mathbf{S}_{t-1}$ via a diagonal decay times a rank-1 generalized Householder perturbation, which in finite precision cannot solve the $S_n$ word problem for $n \ge 3$. Unrolling the shared block for $T$ loops produces a cumulative per-token state-transition operator:

$$\mathbf{A}_t^{\mathrm{eff}} = \prod_{\tau=1}^{T} \mathrm{Diag}\!\bigl(\boldsymbol{\alpha}_t^{(\tau)}\bigr)\!\left(\mathbf{I} - \beta_t^{(\tau)} \mathbf{k}_t^{(\tau)} \mathbf{k}_t^{(\tau)\top}\right)$$

Because learned high-dimensional keys across iterations are approximately linearly independent, this product lifts the single rank-1 erasure direction to an effective rank-$T$ subspace while keeping the spectral norm bounded by 1. By the Cartan-Dieudonne theorem, $T \ge d_k$ steps can represent any orthogonal transformation in $\mathrm{O}(d_k)$, and $T \ge n-1$ steps suffice for $S_n$ prefix-product state tracking in a single looped layer. For sliding-window sparse attention of width $w$, $T$ loops expand the combinatorial receptive field linearly to $\mathcal{O}(Tw)$ with $T\times$ fewer parameters than $T$ stacked layers; however, Appendix B.2.2 also proves that residual short-circuits cause exponential attenuation, collapsing the *effective* receptive field of plain sliding windows to a $T$-independent constant horizon, explaining why dynamic block-sparse DSA or GDN hybridization is necessary for true long-context recall.

**4. Three-Stage Post-Hoc Distillation: Convert pretrained full-attention LTs into LT2-hybrid cheaply**

To avoid pretraining from scratch, LT2 adapts RADLADS-style hybrid distillation to the looped regime, converting Ouro-1.4B into `Ouro-Hybrid-1.4B` with 25% retained full-attention layers. The student inherits the teacher's embeddings, FFNs, and norms while replacing most attention layers with GDN across three stages totaling ~1B (specifically 1.3B) tokens: Stage 1 pre-aligns all GDN blocks to teacher attention outputs via residual-stream MSE loss (100M general tokens at length 512); Stage 2 restores the top 6 full-attention layers chosen by a KL-guided selector and distills per-loop teacher logits (600M general tokens at length 4096); Stage 3 continues distillation on 35K OpenThoughts-v3 reasoning examples at 32k context (600M tokens) to preserve long-context retrieval and close the mathematical reasoning gap.

### Loss & Training
From-scratch pretraining uses 100B tokens from FineWeb-Edu (sequence length 4096, Llama tiktoken vocabulary of 128,256) at 0.6B (width 1024, 25 physical layers) and 1.3B (width 2048, 16-25 physical layers) scales, with $T=4$ loops for all looped variants. Models train for 255,000 steps using AdamW ($\beta_1=0.9, \beta_2=0.95$, weight decay 0.1, gradient clipping 1.0, bf16) with peak learning rates of $3\times 10^{-4}$ (1.3B) and $1.5\times 10^{-4}$ (0.6B), linear warmup, and cosine decay to $10^{-6}\times$ peak LR.

Stages 2 and 3 of post-hoc distillation optimize a loop-aware top-$k$ KL objective:

$$\mathcal{L}_{\mathrm{KD}} = \sum_{\tau=1}^{T} w_t^{(\tau)} \, \mathrm{KL}\!\left(\sigma_{\mathrm{top}\text{-}k}\!\bigl(z_{\mathcal{T}}^{(\tau)} / T_{\mathrm{kd}}\bigr) \,\Big\|\, \sigma_{\mathrm{top}\text{-}k}\!\bigl(z_{\mathcal{S}}^{(\tau)} / T_{\mathrm{kd}}\bigr)\right)$$

where $z_{\mathcal{T}}^{(\tau)}$ and $z_{\mathcal{S}}^{(\tau)}$ denote teacher and student logits at loop $\tau$, and $\sigma_{\mathrm{top}\text{-}k}$ renormalizes softmax over the teacher's top-$k$ tokens. The per-loop weight schedule $\mathbf{w}_t$ warms up progressively, supervises all loops uniformly for the first half of training to stabilize gradients, and then transitions to final-loop supervision only.

## Key Experimental Results

### Main Results
Pretraining results on FineWeb-Edu (100B tokens, $T=4$, 8-task zero-shot average across ARC-E/C, HellaSwag, PIQA, WinoGrande, OBQA, SciQ, BoolQ) from Table 2 are summarized below (note: the paper's prose and Tables 3/4 cite slightly different 1.3B baseline figures of `9.31/61.39` for `Full+GDN` and `9.72/59.23` for `GDN+DSA`, though the relative ranking is identical across all tables):

| Scale | Model | PPL (↓) | ARC-E | ARC-C | HellaS. | PIQA | WG | Avg. (↑) |
|-------|-------|---------|-------|-------|---------|------|----|----------|
| 0.6B | Transformer | 13.14 | 63.09 | 30.72 | 47.43 | 69.53 | 56.24 | 51.34 |
| 0.6B | Looped Transformer (ref) | 11.92 | 67.13 | 34.67 | 53.29 | 70.58 | 62.83 | 56.42 |
| 0.6B | Looped GDN (LT2-LA) | 12.06 | 66.43 | 33.89 | 52.62 | 70.27 | 61.48 | 55.74 |
| 0.6B | Looped DSA (LT2-SA) | 12.08 | 66.37 | 33.82 | 52.53 | 70.23 | 61.42 | 55.67 |
| 0.6B | Looped Hybrid (GDN+DSA) | 11.85 | 67.43 | 34.53 | 53.42 | 70.63 | 62.92 | 56.53 |
| 0.6B | Looped Hybrid (Full+GDN) | **11.43** | **69.82** | **37.34** | **55.83** | **72.62** | **64.61** | **58.65** |
| 1.3B | Transformer | 10.65 | 67.52 | 33.84 | 52.47 | 71.03 | 61.48 | 56.04 |
| 1.3B | Looped Transformer (ref) | 9.87 | 70.83 | 37.54 | 57.06 | 72.43 | 65.83 | 59.27 |
| 1.3B | Looped GDN (LT2-LA) | 9.75 | 71.28 | 38.33 | 57.73 | 73.37 | 66.26 | 59.92 |
| 1.3B | Looped KDA (LT2-LA) | 9.68 | 71.57 | 38.62 | 57.99 | 73.53 | 66.42 | 60.14 |
| 1.3B | Looped DSA (LT2-SA) | 9.97 | 69.93 | 36.93 | 56.38 | 71.94 | 64.87 | 58.54 |
| 1.3B | Looped Hybrid (GDN+DSA) | 9.50 | 72.44 | 39.33 | 58.84 | 73.98 | 67.13 | 60.73 |
| 1.3B | Looped Hybrid (Full+GDN) | **9.12** | **74.82** | **41.63** | **61.04** | **75.93** | **69.52** | **62.89** |

On realistic long-context recall and length extrapolation (Table 5, models pretrained at 2048 context and tested on NIAH-Single-1/2/3 up to 4096), looping consistently adds 2-4 points over non-looped backbones while hybrid LT2 variants avoid the complete 4k extrapolation collapse of dense attention:

| Model (1.3B) | SWDE | SQuAD | FDA | NQ | DROP | NIAH-S1 (4k) | NIAH-S2 (4k) | NIAH-S3 (4k) |
|--------------|------|-------|-----|----|------|--------------|--------------|--------------|
| Transformer | 48.9 | 46.6 | 58.4 | 31.7 | 26.4 | 0.0 | 0.0 | 0.0 |
| Looped Transformer | 52.8 | **49.4** | 61.7 | 33.6 | 28.1 | 0.0 | 0.0 | 0.0 |
| Looped GDN | 34.9 | 41.8 | 30.6 | 27.0 | 25.9 | **99.8** | 53.2 | 35.8 |
| Looped Hybrid (GDN+DSA) | 51.6 | 48.0 | 60.4 | 33.0 | 28.4 | 91.4 | 77.6 | 60.3 |
| Looped Hybrid (Full+GDN) | **53.1** | 48.9 | **62.0** | **34.0** | **30.2** | 93.5 | **81.0** | **63.7** |

On a single H100 (80GB, $T=4$), `LT2-hybrid (GDN+DSA)` achieves ~5.7x higher decode throughput than the standard Looped Transformer at 8k context with batch size 8 (125 vs. 22 tokens/s), while `LT2-hybrid (Full+GDN)` achieves ~5x. At 32k context, the standard Looped Transformer hits OOM near 16k (bs=4) and 8k (bs=8), whereas `Looped GDN` and `Hybrid (Full+GDN)` run to 32k across all batch sizes 1-8 with flat decode throughput (~3x faster at bs=1, 32k). Post-hoc distillation yields `Ouro-Hybrid-1.4B` with ~1B tokens, preserving teacher quality while outperforming industry 1B baselines and approaching 3B-4B models.

### Ablation Study
Ablations at 1.3B / $T=4$ / 100B tokens covering hybrid ratio, depth pattern, hybridization level (Table 3), and SDPA output gating (Table 4):

| Ablation Axis | Config | PPL (↓) | Avg. (↑) | Note |
|---------------|--------|---------|----------|------|
| Hybrid ratio (Full:GDN) | 1:0 (Looped Transformer) | 9.87 | 59.27 | all full-attention reference |
| Hybrid ratio (Full:GDN) | 1:1 interleave | 9.41 | 60.92 | excess full attention weakens recurrent regularization |
| Hybrid ratio (Full:GDN) | 1:4 interleave (default) | **9.31** | **61.39** | clean inverse-U optimum |
| Hybrid ratio (Full:GDN) | 1:6 / 1:12 interleave | 9.36 / 9.74 | 61.07 / 59.51 | too little attention hurts exact retrieval |
| Hybrid ratio (Full:GDN) | 0:1 (Looped GDN) | 10.02 | 58.42 | pure linear without full attention |
| Depth pattern (1:4) | Bookend (Full at top & bottom) | **9.27** | **61.52** | slightly edges out uniform interleave |
| Depth pattern (1:4) | Front-loaded / Back-loaded | 9.45 / 9.53 | 60.61 / 60.43 | concentrating attention loses >0.7 pts |
| Hybridization level | Loop-level coarse->fine / fine->coarse | 9.36 / 9.42 | 60.71 / 61.10 | both trail depth-level interleave (61.39) |
| Hybridization level | Random sample + majority vote (K=5) | 9.26 | 61.55 | requires 5x inference compute |
| SDPA output gate | Looped Transformer (off -> on) | 9.87 -> 9.39 | 59.27 -> 60.70 | +1.43 gain, largest benefit |
| SDPA output gate | Full+GDN (off -> on) | 9.31 -> 9.03 | 61.39 -> 62.33 | +0.94 gain, new best |
| SDPA output gate | GDN+DSA (off -> on) | 9.72 -> 9.53 | 59.23 -> 59.96 | +0.73 gain, consistent improvement |

### Key Findings
- **Data-dependent gating and the delta rule are both essential for linear loop stability**: `Looped RetNet` (lacking both) diverges during pretraining; `Looped Mamba2` and `Looped DeltaNet` (each having only one) converge but exhibit gradient spikes; `Looped GDN` (combining both) maintains lower gradient norms and smoother loss curves than even the full-attention Looped Transformer.
- **Looping benefits subquadratic mixers far more than full attention on joint state-tracking + recall**: On the synthetic bit-array swap-and-recall curriculum ($n=m$), standard Looped Transformer and `Full+Window` plateau at stage 4 ($n_{\max}=64$) for all $T$, whereas purely subquadratic `Looped NSA`, `Looped GDN+Window`, and `Looped GDN+NSA` reach stage 5 ($n_{\max}=128$), doubling solvable length at matched parameter count.
- **1:4 depth interleaving and SDPA output gating drive the largest architectural gains**: The Full:GDN ratio forms a clear inverse-U peaking at 1:4, while head-specific SDPA gating yields +0.73 to +1.43 average gains across all softmax-containing variants, with larger gains whenever more full-attention layers amplify cross-loop sinks.
- **Distillation quality depends jointly on data composition and loop-level supervision**: General corpora (DCLM) secure commonsense accuracy in Stages 1-2, adding 32k OpenThoughts-v3 reasoning data in Stage 3 narrows the math gap, and per-loop KL supervision with progressive length extension is critical for RULER multi-key retrieval.

## Highlights & Insights
- **Elevating looped subquadratic models from a speed hack to a principled synergy**: The paper backs its empirical gains with both a DPLR rank-$T$ expressivity proof (via Cartan-Dieudonne) and a realistic residual-attenuation analysis explaining why naive sliding windows hit a constant effective horizon under looping.
- **Identifying and fixing across-loop attention sink compounding**: Showing that weight-shared loops re-inject prior sinks and blow up residual RMS norm by ~20x, and demonstrating that a single shared head-wise sigmoid SDPA gate suppresses this pathology for ~1-point gains, offers a directly reusable trick for any recurrent-depth or latent-reasoning Transformer.
- **Actionable Pareto frontier across both pretraining and distillation**: `GDN+DSA` sets a zero-quadratic-attention frontier, `Full+GDN` surpasses full-attention loops at ~5x higher throughput, and the ~1B-token distillation recipe plus open-sourced `Ouro-hybrid-1.4B` weights make adoption practical without from-scratch pretraining.

## Limitations & Future Work
- **Two open architectural gaps noted by the authors**: The paper focuses on depth-level hybridization and simple sliding-window loop schedules without exploring full loop-level hybridization across distinct attention families; it also leaves linear recurrent states independent across loop iterations rather than designing explicit cross-loop state-carry mechanisms.
- **Fixed pretraining loop depth and minor table inconsistencies**: Due to ACT instability and ragged-batch overhead, all pretraining runs fix $T=4$ rather than validating adaptive halting with linear mixers; additionally, the arXiv v2 draft contains minor reporting discrepancies between Table 2 (e.g., 1.3B Full+GDN at 9.12/62.89) and prose/Tables 3-4 (9.31/61.39), and pretraining stops at 1.3B / 100B tokens, leaving larger-scale behavior untested.
- **Concrete next steps**: Introduce gated cross-loop recurrent state carry for GDN layers, explore hardware-friendly block- or sequence-level adaptive loop routing, and test `Full+GDN` with SDPA gating at 7B+ scale combined with reasoning-focused post-training.

## Related Work & Insights
- **vs Universal Transformer / Ouro**: Classic Looped Transformers trade compute for effective depth via weight sharing but inherit quadratic attention FLOPs and compounding KV caches; LT2 removes this long-context scaling barrier with subquadratic hybrid mixers and SDPA gating, and directly distills Ouro into a linear-time hybrid.
- **vs Jamba / Kimi Linear / Olmo Hybrid**: Non-looped hybrid models interleave linear and full attention along depth to balance efficiency and recall, but lack parameter reuse across depth; LT2 brings hybridization into the looped regime, where looping turns rank-1 DPLR updates into higher-rank transitions and pushes the quality-throughput frontier higher at fixed parameters.
- **vs RADLADS / KL-guided Hybrid Distillation**: Prior distillation pipelines convert standard Transformers into linear-attention hybrids; LT2 extends this paradigm to looped architectures by introducing per-loop top-$k$ KL supervision with uniform-to-final weight annealing and 32k reasoning continuation, stabilizing gradients and preserving multi-key retrieval.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Systematically unites subquadratic mixers with Looped Transformers, combining DPLR rank-$T$ theory, residual receptive-field analysis, and a clean fix for cross-loop attention sink compounding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 0.6B/1.3B pretraining, 32k throughput and OOM frontiers, synthetic state-tracking + recall, realistic NIAH extrapolation, comprehensive ablations, and Ouro-1.4B post-hoc distillation.
- Writing Quality: ⭐⭐⭐⭐☆ Clear narrative, informative diagnostics, and candid theoretical caveats, slightly marred by minor 1.3B baseline number discrepancies between Table 2 and Tables 3/4 in arXiv v2.
- Value: ⭐⭐⭐⭐⭐ Directly resolves the primary long-context scaling bottleneck of Looped Transformers and releases both code and 1.4B distilled checkpoints for efficient small-model research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers](loopspec_pipelined_self-speculative_decoding_for_looped_transformers.md)
- [\[ICLR 2027\] Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration](integral_deltanet_improved_linear_attention_with_adaptive_memory_integration.md)
- [\[ICLR 2027\] History Replays Itself: Unleashing Long-Context Capability in Linear Attention](history_replays_itself_unleashing_long-context_capability_in_linear_attention.md)
- [\[ICLR 2026\] LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation](../../ICLR2026/llm_efficiency/loopformer_elastic-depth_looped_transformers_for_latent_reasoning_via_shortcut_m.md)
- [\[ICLR 2027\] Variable-Width Transformers](variable-width_transformers.md)

</div>

<!-- RELATED:END -->
