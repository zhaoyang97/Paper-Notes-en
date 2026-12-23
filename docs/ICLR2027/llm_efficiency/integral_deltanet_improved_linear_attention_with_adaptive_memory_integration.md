---
title: >-
  [Paper Note] Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration
description: >-
  [ICLR 2027][LLM Efficiency][Linear Attention] Integral DeltaNet pairs a fast delta state with a channel-wise integral state and adaptive readout, improving KDA and GDN-2 across language modeling, retrieval, and length extrapolation with chunkwise parallel training.
tags:
  - ICLR 2027
  - LLM Efficiency
  - Linear Attention
  - DeltaNet
  - Long-Context Modeling
date: 2026-12-19
content_hash: 1179653c5d4cc6b2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_efficiency/integral_deltanet_improved_linear_attention_with_adaptive_memory_integration/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_efficiency/integral_deltanet_improved_linear_attention_with_adaptive_memory_integration/) for clean math rendering, diagrams, and cross-venue search.

# Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration

**Conference**: ICLR 2027  
**arXiv**: [2611.32063](https://arxiv.org/abs/2611.32063)  
**OpenReview**: [https://openreview.net/forum?id=2RuXSrvuem](https://openreview.net/forum?id=2RuXSrvuem)  
**Code**: [https://github.com/junsoo424/Integral-DeltaNet](https://github.com/junsoo424/Integral-DeltaNet)  
**Area**: LLM Efficiency  
**Keywords**: Linear Attention, DeltaNet, Dual-Timescale Memory, Adaptive Readout, Long-Context Modeling  
**Web**: [https://en.papernotes.org/ICLR2027/llm_efficiency/integral_deltanet_improved_linear_attention_with_adaptive_memory_integration/](https://en.papernotes.org/ICLR2027/llm_efficiency/integral_deltanet_improved_linear_attention_with_adaptive_memory_integration/)  

## TL;DR
Integral DeltaNet augments fast-updating delta-rule linear attention with a slower integral state that maintains a channel-wise weighted history of past delta states and combines both through an input-dependent readout, delivering consistent gains over KDA and GDN-2 in language modeling, long-context retrieval, and length extrapolation at 340M and 1.3B scales while retaining hardware-efficient chunkwise parallel training.

## Background & Motivation
Softmax attention in Transformers incurs quadratic compute in sequence length and a linearly growing KV cache during decoding, motivating linear attention as a linear-time, constant-memory alternative that has begun entering frontier architectures such as Qwen3-Next and Kimi K3. Compressing an entire context into a fixed-size recurrent state, however, inevitably creates memory collisions whenever stored keys are non-orthogonal. Recent architectures mitigate interference either through data-dependent decay—as in RetNet, Mamba-2, and Gated Linear Attention (GLA)—or through targeted delta-rule overwriting—as in DeltaNet, Gated DeltaNet (GDN), Kimi Delta Attention (KDA), and Gated DeltaNet-2 (GDN-2).

Yet mitigating collisions and preserving distant memory stand in direct tension inside any single-state recurrence. Suppressing earlier interference requires decaying or overwriting existing associations in the sole state matrix, which permanently erases information that may become necessary much later in the sequence. The authors formalize this bottleneck with a three-step, two-dimensional key construction (Proposition 1): because linearly dependent keys force a linear relation across readouts from any single state, even optimally gated Mamba-2, DeltaNet, and GDN cannot simultaneously recover both early and late associations, leaving an irreducible retrieval risk of $1/3$.

Rather than further complicating single-state write rules, this work decouples fast interference suppression from slow historical retention across two complementary states and lets the query arbitrate between them. **Core idea: preserve the fast delta-state update unchanged, add a slow integral state that tracks a channel-wise exponential moving average of past delta states, and fuse both states via an input-dependent channel-wise readout gate while preserving chunkwise parallel training.**

## Method

### Overall Architecture
Integral DeltaNet serves as a drop-in sequence-mixing upgrade for expressive delta-rule backbones such as KDA and GDN-2. At each step, the incoming token first updates the fast delta state according to the backbone rule to resolve local collisions and track current key-value bindings; the slow integral state then blends the updated delta state with its prior accumulated state via a channel-wise integration rate, preserving older snapshots before subsequent writes erode them. At readout, an input-dependent channel-wise gate splits the query across both states to blend short- and long-timescale memory, while training unrolls the coupled recurrence into a chunkwise parallel matrix formulation compatible with FlashLinearAttention.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Hidden State & q, k, v"] --> B["Dual-Timescale Memory States<br/>Fast delta update + slow integral EMA"]
    B --> C["Input-Dependent Channel-Wise Readout<br/>Adaptive fusion of fast & slow states"]
    B -.->|Chunkwise unrolling in training| D["Hardware-Efficient Chunkwise Parallelism<br/>Intra-chunk operators & inter-chunk recurrence"]
    D --> C
    C --> E["Sequence Output o_t"]
```

### Key Designs

**1. Dual-Timescale Memory States: decoupling collision suppression from long-horizon retention**

Single-state linear attention suffers from an unavoidable trade-off because current overwriting and historical preservation compete for the same matrix entries. Integral DeltaNet keeps the backbone's fast delta state $\boldsymbol{S}_t$ (using KDA or GDN-2 updates) dedicated to accurate local updates and interference removal, and introduces a matched-size integral state $\boldsymbol{X}_t$ that accumulates a channel-wise exponential moving average of $\boldsymbol{S}_t$ governed by an integration rate $\boldsymbol{\lambda}_t \in [0, 1]^{d_k}$:

$$\boldsymbol{X}_t = \boldsymbol{S}_t \mathrm{Diag}(\boldsymbol{\lambda}_t) + \boldsymbol{X}_{t-1} \mathrm{Diag}(\boldsymbol{1} - \boldsymbol{\lambda}_t)$$

with $\boldsymbol{X}_0 = \boldsymbol{0}$. Crucially, the integral state never feeds back into the delta-state recurrence, leaving the backbone's targeted erase-and-write dynamics intact. Channels with smaller integration rates retain older delta snapshots over longer horizons, whereas channels with larger rates track the latest delta state closely. Compared with merely doubling state dimensions or running two independent KDA states in parallel, this fast-to-slow cascade creates an explicit hierarchy of memory timescales that keeps overwritten associations accessible.

**2. Input-Dependent Channel-Wise Readout: routing queries dynamically across timescales**

Retaining historical states is insufficient if readout weights remain static, since mixing fast and slow memories uniformly would reintroduce interference. Integral DeltaNet computes an input-dependent channel-wise readout gate $\boldsymbol{\gamma}_t \in [0, 1]^{d_k}$ that partitions each query vector across the two states:

$$\boldsymbol{o}_t = \boldsymbol{S}_t(\boldsymbol{\gamma}_t \odot \boldsymbol{q}_t) + \boldsymbol{X}_t((\boldsymbol{1} - \boldsymbol{\gamma}_t) \odot \boldsymbol{q}_t)$$

Queries requiring fresh, collision-free associations weight the delta state heavily, whereas queries recalling older facts weakened by later updates shift weight toward the integral state. Following KDA's low-rank parameterization, both gates are projected from the normalized hidden state through rank-128 bottlenecks as $\boldsymbol{\gamma}_t = \exp[-\mathrm{softplus}(\boldsymbol{W}_\gamma^\uparrow \boldsymbol{W}_\gamma^\downarrow \boldsymbol{h}_t + \boldsymbol{b}_\gamma)]$ and $\boldsymbol{\lambda}_t = \boldsymbol{1} - \exp[-\mathrm{softplus}(\boldsymbol{W}_\lambda^\uparrow \boldsymbol{W}_\lambda^\downarrow \boldsymbol{h}_t + \boldsymbol{b}_\lambda)]$. Assigning independent rates and readout weights to every key channel lets a single head attend simultaneously to multiple timescales rather than committing to one scalar decay constant.

**3. Hardware-Efficient Chunkwise Parallelism: scaling dual-state recurrences on GPUs**

While the coupled recurrence naturally offers linear-time, constant-memory decoding, sequential token-by-token evaluation during training would forfeit GPU matrix-multiplication throughput. Partitioning a sequence of length $L$ into chunks of size $C$, the authors exploit the linear RNN structure of the delta state to decompose any intra-chunk state $\boldsymbol{S}_{[t]}^r$ into an incoming-state propagation operator $\boldsymbol{P}_{[t]}^r$ and an intra-chunk write accumulator $\boldsymbol{H}_{[t]}^r$. Defining within-chunk retention weights $\boldsymbol{\omega}_{[t]}^{0\to r} = \prod_{s=1}^r (\boldsymbol{1}-\boldsymbol{\lambda}_{[t]}^s)$ and $\boldsymbol{\omega}_{[t]}^{i\to r} = \boldsymbol{\lambda}_{[t]}^i \odot \prod_{s=i+1}^r (\boldsymbol{1}-\boldsymbol{\lambda}_{[t]}^s)$ yields retention-weighted operators $\bar{\boldsymbol{P}}_{[t]}^r$ and $\bar{\boldsymbol{H}}_{[t]}^r$, collapsing both inter-chunk state transitions and chunk outputs into standard matrix products:

$$\boldsymbol{O}_{[t]} = \widetilde{\boldsymbol{Q}}_{\mathrm{S},[t]} \boldsymbol{S}_{[t]}^\top + \widetilde{\boldsymbol{Q}}_{\mathrm{X},[t]} \boldsymbol{X}_{[t]}^\top + \boldsymbol{Z}_{[t]}$$

Because the effective queries $\widetilde{\boldsymbol{Q}}_{\mathrm{S},[t]}$, $\widetilde{\boldsymbol{Q}}_{\mathrm{X},[t]}$ and intra-chunk output $\boldsymbol{Z}_{[t]}$ depend only on local chunk inputs, they can be fused with WY representations and UT transforms inside FlashLinearAttention without materializing full prefix matrices, cutting sequential depth from $L$ to $L/C$.

### A Worked Example
The analytical example in Sections 2.2 and 3.1 illustrates how dual-state readout breaks the single-state ceiling. Consider writing three sequential pairs $(\boldsymbol{k}_1, \boldsymbol{v}_{\mathrm{N}})$, $(\boldsymbol{k}_2, \boldsymbol{v}_{\mathrm{Y}})$, and $(\boldsymbol{k}_3, \boldsymbol{v}_{\mathrm{Y}})$ with unit keys in $\mathbb{R}^2$ satisfying $\boldsymbol{k}_1 = \boldsymbol{k}_2 + \boldsymbol{k}_3$, orthogonal answer vectors $\boldsymbol{v}_{\mathrm{Y}} \perp \boldsymbol{v}_{\mathrm{N}}$, and squared norms $\|\boldsymbol{v}_{\mathrm{Y}}\|_2^2 = 1$, $\|\boldsymbol{v}_{\mathrm{N}}\|_2^2 = 2$. At readout, a query is drawn uniformly from $\{\boldsymbol{k}_1, \boldsymbol{k}_2, \boldsymbol{k}_3\}$ with ground-truth labels No, Yes, and Yes.

Standard linear attention lets the larger-norm initial No association dominate all three readouts, yielding a retrieval risk of $2/3$. Mamba-2, DeltaNet, and GDN can suppress the initial interference to answer $\boldsymbol{k}_2$ and $\boldsymbol{k}_3$ correctly, yet because $\boldsymbol{k}_1 = \boldsymbol{k}_2 + \boldsymbol{k}_3$ enforces $\boldsymbol{S}_3\boldsymbol{k}_1 = \boldsymbol{S}_3\boldsymbol{k}_2 + \boldsymbol{S}_3\boldsymbol{k}_3$, any single state favoring Yes on the last two keys must also predict Yes on $\boldsymbol{k}_1$, locking minimum risk at $1/3$. With Integral DeltaNet using $\beta_t = 1$, $(\alpha_1, \alpha_2, \alpha_3) = (1, 1/4, 1)$, and $\lambda_t = 1/8$, the final delta state $\boldsymbol{S}_3$ yields positive Yes-No margins $1/16$ and $1$ for $\boldsymbol{k}_2$ and $\boldsymbol{k}_3$ (losing $\boldsymbol{k}_1$ at $+17/16$), whereas the integral state $\boldsymbol{X}_3 = \frac{1}{8}(\frac{49}{64}\boldsymbol{S}_1 + \frac{7}{8}\boldsymbol{S}_2 + \boldsymbol{S}_3)$ preserves enough of $\boldsymbol{S}_1$ to give $\boldsymbol{k}_1$ a negative margin of $-23/512$. Reading $\boldsymbol{X}_3$ for $\boldsymbol{k}_1$ and $\boldsymbol{S}_3$ for $\boldsymbol{k}_2, \boldsymbol{k}_3$ achieves zero retrieval risk.

### Loss & Training
All models are pretrained from scratch with standard autoregressive language modeling loss on FineWeb-Edu using the Llama-2 tokenizer and 4K context windows, across 340M (15B tokens, 0.5B warmup) and 1.3B (100B tokens, 1B warmup) non-embedding parameter scales. Optimization uses AdamW ($\beta_1 = 0.9$, $\beta_2 = 0.95$, $\epsilon = 10^{-8}$, weight decay 0.1, gradient clipping 1.0), 0.5M-token global batches, and cosine learning-rate decay from $4\times 10^{-4}$ to $4\times 10^{-5}$.

Gate initialization plays a stabilizing role: rank-128 projections are initialized so that $\lambda_{t,j} \approx 1 - \gamma_{t,j} \approx 1/1024$ per key channel, placing nearly all initial readout weight on the delta state while allowing the integral state to accumulate a smooth history before gradients tune channel timescales. On the systems side, the authors provide two FLA implementations: a throughput-first kernel that caches intermediates to stay close to backbone training speed, and a memory-first kernel that recomputes the full mixer during backpropagation to use less activation memory than the baseline backbones.

## Key Experimental Results

### Main Results
The table below summarizes 1.3B models (100B tokens) across language modeling, 9 zero-shot commonsense reasoning tasks, 6 real-world document retrieval benchmarks, LongBench (16K context), and 64K decoding efficiency measured on a B300 GPU (batch size 8):

| Model | WikiText-2 ppl ↓ | LAMBADA ppl ↓ | Commonsense Avg. ↑ | Real-World Retrieval Avg. ↑ | LongBench Avg. ↑ | 64K Decode Mem (GiB) | 64K Latency (ms) |
|-------|------------------|---------------|--------------------|-----------------------------|------------------|----------------------|------------------|
| Transformer++ | 15.90 | 11.04 | 54.7 | 45.6 | 5.6 | 83.70 | 42.59 |
| Mamba-2 | 16.55 | 12.22 | 54.1 | 28.6 | 12.1 | 2.85 | 2.15 |
| DeltaNet | 15.73 | 11.51 | 54.3 | 32.8 | 13.3 | 2.87 | 2.60 |
| GDN | 16.08 | 10.98 | 54.7 | 34.7 | 13.0 | 2.94 | 2.50 |
| KDA | 15.33 | 9.63 | 54.6 | 35.4 | 13.9 | 2.85 | 3.34 |
| **Integral KDA** | **15.00** | **9.16** | **56.1** | **37.3** | **15.0** | 2.99 | 4.63 |
| GDN-2 | 16.34 | 10.56 | 54.2 | 32.3 | 14.6 | 2.85 | 3.19 |
| **Integral GDN-2** | **15.92** | **10.31** | **54.6** | **34.5** | **14.8** | 2.99 | 4.79 |

On RULER synthetic Needle-in-a-Haystack (NIAH) retrieval at 1.3B scale, both Integral variants deliver large gains on the harder long-range and multi-key settings:

| Model | S-NIAH-1 (8K) | S-NIAH-2 (4K) | S-NIAH-2 (8K) | S-NIAH-3 (4K) | MK-NIAH-1 (1K) | MK-NIAH-1 (2K) | MK-NIAH-1 (4K) |
|-------|---------------|---------------|---------------|---------------|----------------|----------------|----------------|
| Transformer++ | 0.0 | 86.2 | 0.0 | 69.8 | 98.4 | 94.4 | 77.0 |
| KDA | 78.4 | 70.0 | 32.8 | 24.8 | 47.2 | 37.0 | 20.8 |
| **Integral KDA** | **92.4** | **99.6** | **49.2** | **41.6** | **54.0** | **50.4** | **35.6** |
| GDN-2 | 97.8 | 74.2 | 30.8 | 30.0 | 45.2 | 32.8 | 23.8 |
| **Integral GDN-2** | 85.8 | 65.2 | 29.4 | **34.6** | **76.4** | **67.2** | **39.8** |

Consistent improvements also hold at the 340M / 15B-token scale: Integral KDA raises commonsense accuracy from 46.1 to 46.5 and real-world retrieval from 21.1 to 23.3, while Integral GDN-2 improves commonsense from 44.6 to 45.0 and retrieval from 19.8 to 21.3. On length extrapolation up to 20K tokens across six datasets (GovReport, QMSum, NarrativeQA, Qasper, CodeParrot, PG19), both Integral variants outperform their respective backbones at every length beyond 4K and together attain the lowest perplexity across all six benchmarks.

### Ablation Study
At 340M parameters (15B tokens) on top of KDA, the authors isolate the effects of integral timescales vs. raw state capacity, input-dependent vs. static readout, and scalar (S) vs. channel-wise (C) gates while adjusting FFN width to match total parameter count:

| Config | WikiText-2 ppl ↓ | LAMBADA ppl ↓ | Commonsense Avg. ↑ | Real-World Retrieval Avg. ↑ | Note |
|--------|------------------|---------------|--------------------|-----------------------------|------|
| KDA (baseline) | 24.89 | 26.16 | 46.1 | 21.1 | Single-state baseline |
| KDA $d_k \times 2$ | 25.87 | 25.88 | 46.1 | 21.1 | Doubled key dimension; no gain |
| KDA $d_v \times 2$ | 24.95 | 24.40 | 45.6 | 22.2 | Doubled value dimension; lower reasoning |
| Two KDA states | 25.10 | 25.40 | 46.2 | 22.0 | Two independent KDA states; trails Integral KDA |
| Constant readout gate | 25.26 | 25.04 | 45.9 | 21.8 | Static channel-wise $\bar{\boldsymbol{\gamma}}$; loses adaptivity |
| Scalar $\gamma$ / Scalar $\lambda$ (S/S) | 25.18 | 28.31 | 45.1 | 22.2 | Severe degradation (+3.32 LAMBADA ppl) |
| Channel $\gamma$ / Scalar $\lambda$ (C/S) | 25.08 | 25.30 | 46.0 | 23.0 | Channel-wise readout only |
| Scalar $\gamma$ / Channel $\lambda$ (S/C) | 25.07 | 26.06 | 45.8 | 23.8 | Channel-wise integration only; weaker LM |
| **Integral KDA (C/C, full model)** | **24.97** | **24.99** | **46.5** | **23.3** | Best overall balance across LM, reasoning, retrieval |

### Key Findings
- **Gains stem from multi-timescale integration rather than larger state size**: Parameter-matched baselines that double key or value dimensions ($d_k \times 2$, $d_v \times 2$) or maintain two independent KDA states fall short of Integral KDA on both retrieval (21.1 / 22.2 / 22.0 vs. 23.3) and commonsense reasoning (46.1 / 45.6 / 46.2 vs. 46.5), confirming that smoothing the delta trajectory itself provides the key inductive bias.
- **Both input-dependent readout and channel-wise granularity matter**: Replacing $\boldsymbol{\gamma}_t$ with a token-invariant learned vector drops retrieval from 23.3 to 21.8 and commonsense from 46.5 to 45.9, while collapsing both gates to scalars degrades LAMBADA perplexity by more than 3 points.
- **Learned layers specialize for distant retrieval**: Analyzing readout-norm ratios in the 1.3B Integral KDA model on S-NIAH-2 (4K) reveals that layers 15 and 16 allocate markedly higher integral-state weight to distant needles (3,122–3,922 tokens prior) than to recent needles (44–132 tokens prior), directly validating the intended long-range mechanism.
- **Constant-memory scaling is preserved with modest decoding overhead**: At 64K context, Integral KDA adds only 0.14 GiB of decoding memory over KDA (2.99 vs. 2.85 GiB, compared to 83.70 GiB for Transformer++) and increases per-token latency from 3.34 ms to 4.63 ms (still far below Transformer++'s 42.59 ms).

## Highlights & Insights
- **An iterate-averaging lens on recurrent memory**: Porting exponential moving averaging from optimization (SWA, Lookahead, Schedule-Free) into online-learning linear attention cleanly separates collision-free fast updates from long-horizon memory retention without destabilizing the delta rule, backed by a crisp theoretical counterexample (Propositions 1 and 2).
- **Backbone-agnostic design with a complete systems stack**: The mechanism transfers smoothly across distinct expressive backbones (KDA and GDN-2), and the authors close the gap between theory and practice by deriving exact retention-weighted chunkwise operators plus throughput-first and memory-first FLA kernels.
- **Transferable dual-state pattern**: Any fixed-capacity recurrent or test-time-training memory module that relies on aggressive erasure or decay can adopt a decoupled slow shadow state paired with query-conditioned arbitration to extend its effective recall horizon at minimal memory cost.

## Limitations & Future Work
- **No feedback from the integral state to delta updates**: The two states interact only at readout, so the smoothed integral history cannot guide or regularize fast delta writes; the authors note that schedule-free-style interpolation during state updates is a natural next step.
- **Decoding latency overhead and task-level trade-offs**: Maintaining and reading two states raises 1.3B per-token decoding latency by roughly 39%–50% relative to the base backbones (3.34→4.63 ms for KDA; 3.19→4.79 ms for GDN-2), while Integral GDN-2 slightly trails GDN-2 on simpler single-needle S-NIAH-1/2 settings and both Integral variants lag their backbones on LongBench code completion.
- **Remaining gap to softmax attention on exact extraction**: Although Integral KDA lifts 1.3B real-world retrieval to 37.3 and leads all pure recurrent models, it still trails Transformer++ (45.6) on exact extraction benchmarks (e.g., FDA, SWDE) and short-context multi-key retrieval, motivating future evaluation inside hybrid linear-plus-softmax architectures.

## Related Work & Insights
- **vs Gated DeltaNet / KDA / GDN-2**: These architectures progressively refine scalar or channel-wise decay and decoupled erase/write gates within a single recurrent state to reduce collisions; Integral DeltaNet treats them as its fast backbone and orthogonally layers a slow integral state plus adaptive readout on top to recover forgotten long-range associations.
- **vs Titans / ATLAS (Neural Memory)**: Neural-memory models replace linear matrix states with MLP weights updated via test-time gradient descent for higher expressivity, but pay higher compute, memory I/O, and parallelization penalties; Integral DeltaNet stays strictly within linear recurrences so exact chunkwise matrix parallelism remains feasible at scale.
- **vs MoM (Mixture-of-Memories)**: Multi-memory routing approaches distribute tokens across independent recurrent slots to increase capacity; the paper's Two-KDA-States ablation shows that cascading a slow moving average over a single delta trajectory outperforms independent parallel states on retrieval and reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly adapts iterate averaging into a dual-timescale linear-attention state with channel-wise adaptive readout, supported by an exact analytical separation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Pretrains both 340M and 1.3B models from scratch across six benchmark suites (including 20K extrapolation), parameter-matched ablations, layer-wise diagnostics, and B300 throughput/latency measurements.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear progression from motivation and formal counterexample to chunkwise parallel derivation, with restrained, well-motivated notation.
- Value: ⭐⭐⭐⭐⭐ Drop-in upgrade for frontier linear-attention backbones (KDA, GDN-2) with open-source FLA kernels, directly relevant to efficient long-context LLM architecture design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] History Replays Itself: Unleashing Long-Context Capability in Linear Attention](history_replays_itself_unleashing_long-context_capability_in_linear_attention.md)
- [\[ICLR 2027\] LT2: Linear-Time Looped Transformers](lt2_linear-time_looped_transformers.md)
- [\[ICLR 2027\] Kalman Delta Networks: Uncertainty-aware Associative Memory](kalman_delta_networks_uncertainty-aware_associative_memory.md)
- [\[ICLR 2027\] MSA: Memory Sparse Attention for Efficient End-to-End Memory Model Scaling to 100M Tokens](msa_memory_sparse_attention_for_efficient_end-to-end_memory_model_scaling_to_100.md)
- [\[NeurIPS 2026\] Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention](../../NeurIPS2026/llm_efficiency/gated_deltanet_2_decoupling_erase_and_write_in_linear_attention.md)

</div>

<!-- RELATED:END -->
