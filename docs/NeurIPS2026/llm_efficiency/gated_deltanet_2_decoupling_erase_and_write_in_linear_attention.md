---
title: '[Paper Note] Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention'
description: '[NeurIPS 2026][Others][Linear Attention & Recurrent Memory] Addressing the bottleneck of tied scalar erase and write updates in delta-rule linear attention, Gated DeltaNet-2 decouples key-side erasing and value-side writing via channel-wise gates, combining channel-wise decay and chunkwise WY parallel training to achieve state-of-the-art long-context retrieval.'
tags:
- NeurIPS 2026
- Others
- Linear Attention
- Recurrent Neural Networks
- Delta Rule
- Long-Context Retrieval
- Fast Weights
date: 2026-10-30
content_hash: e501e7ce8cafd332
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_efficiency/gated_deltanet_2_decoupling_erase_and_write_in_linear_attention/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_efficiency/gated_deltanet_2_decoupling_erase_and_write_in_linear_attention/) for clean math rendering, diagrams, and cross-venue search.

# Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention

**Conference**: NeurIPS 2026  
**arXiv**: [2605.22791](https://arxiv.org/abs/2605.22791)  
**Code**: [https://github.com/NVlabs/GatedDeltaNet-2](https://github.com/NVlabs/GatedDeltaNet-2)  
**Area**: LLM Efficiency  
**Keywords**: Linear Attention, Delta Rule, Fast-Weight Memory, Decoupled Channel Gating, Chunkwise Parallel Algorithm  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_efficiency/gated_deltanet_2_decoupling_erase_and_write_in_linear_attention/](https://en.papernotes.org/NeurIPS2026/llm_efficiency/gated_deltanet_2_decoupling_erase_and_write_in_linear_attention/)  

## TL;DR
Addressing the architectural constraint of tied scalar gates for key-side erasing and value-side writing in delta-rule recurrent attention, Gated DeltaNet-2 introduces channel-wise erase gates $\bm{b}_t$ and write gates $\mathbf{w}_t$ along with a decay-absorbing chunkwise WY parallel training formulation, outperforming Mamba-2, KDA, and Mamba-3 across language modeling and long-context multi-key retrieval.

## Background & Motivation
Standard Transformer architectures dominate large language models because self-attention provides direct, unconstrained access to historical tokens and maps naturally onto accelerator hardware. However, self-attention incurs quadratic computational and memory costs with respect to sequence length, creating a fundamental barrier for long-context pretraining and high-throughput autoregressive inference. Linear recurrent attention addresses this challenge by compressing sequence history into a fixed-size recurrent matrix state, enabling linear time complexity and constant per-step decoding memory. Nonetheless, because a finite matrix memory must compress unbounded sequence context, multiple key-value associations inevitably contend for the same state space, leading to severe memory superposition, catastrophic interference, and degraded retrieval accuracy.

Recent advances have focused on equipping recurrent states with finer retention dynamics. Mamba-2 introduces data-dependent scalar decay to regulate memory lifespan; DeltaNet employs a fast-weight delta rule that reads and subtracts the existing association along the current key before writing the new value; Gated DeltaNet integrates scalar decay with delta-rule updates; and Kimi Delta Attention (KDA) refines the decay path by introducing channel-wise forgetting over key dimensions. Despite these improvements, existing delta-rule models retain a critical limitation: the active memory edit is governed by a single scalar gate $\beta_t$ that simultaneously dictates how much old content to erase on the key side and how much new content to commit on the value side.

This tied scalar gate imposes a severe structural bottleneck because erasing and writing operate on fundamentally different feature axes. Erasing is a key-side operation that selects which coordinates of the read-out memory should be subtracted, whereas writing is a value-side operation that determines which feature coordinates of the candidate value vector should be stored into memory. Forcing these orthogonal decisions into a shared scalar severely limits the model's capacity to resolve competing associations. **Core idea: decouple active memory editing by introducing independent channel-wise erase gates $\bm{b}_t$ on the key axis and channel-wise write gates $\mathbf{w}_t$ on the value axis, combined with an asymmetric chunkwise WY parallel formulation that absorbs cumulative channel decay to preserve accelerator-level training throughput.**

## Method

### Overall Architecture
At the core of Gated DeltaNet-2 is the Gated Delta Rule-2 operator, which decouples memory erasing from writing. The architecture can be stacked as a pure recurrent language model or deployed within a hybrid design alternating Gated DeltaNet-2 layers with Sliding-Window Attention (SWA) and feed-forward networks: Gated DeltaNet-2 compresses distant context into a constant-size associative memory, while SWA handles dense local evidence comparison and short-range retrieval. Each recurrent mixer takes token representations, applies short causal convolutions, and branches into independent projections for queries, keys, values, and three distinct gating vectors.

The forward flow comprises input projection and gating generation, channel decay and decoupled asymmetric editing, chunkwise WY parallel transformation, and gated output mapping:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input sequence features x_t"] --> B["Input projections & short causal conv<br/>Produce q_t, k_t, v_t and gate projections"]
    B --> C["Decoupled channel-gate projections<br/>Generate channel decay α_t, erase gate b_t, write gate w_t"]
    C --> D["Gated Delta Rule-2 state update<br/>Decay historical state and decouple Key-side erase & Value-side write"]
    D --> E["Chunkwise WY parallel solve<br/>Absorb channel decay into asymmetric erase factors & solve triangular system"]
    E --> F["RMSNorm & SiLU output gating<br/>Map recurrent state to output representation o_t"]
```

### Key Designs

**1. Gated Delta Rule-2: Decoupling Erase and Write with Channel-Wise Gates**

To overcome the modeling restriction of a shared scalar $\beta_t$, Gated Delta Rule-2 assigns dedicated channel-wise gating vectors to the key and value axes: an erase gate $\bm{b}_t \in [0, 1]^{d_k}$ and a write gate $\mathbf{w}_t \in [0, 1]^{d_v}$. Defining the effective read/erase vector $\bm{e}_t = \bm{b}_t \odot \bm{k}_t$ and the gated write target $\bm{z}_t = \mathbf{w}_t \odot \bm{v}_t$, the update first applies channel decay via $\mathbf{D}_t = \operatorname{Diag}(\bm{\alpha}_t)$ to obtain $\bar{\mathbf{S}}_t = \mathbf{D}_t \mathbf{S}_{t-1}$, reads the stale memory $\bm{r}_t = \bar{\mathbf{S}}_t^\top \bm{e}_t$, and commits a rank-one correction along key $\bm{k}_t$:

$$\mathbf{S}_t = \bigl(\mathbf{I} - \bm{k}_t (\bm{b}_t \odot \bm{k}_t)^\top\bigr) \mathbf{D}_t \mathbf{S}_{t-1} + \bm{k}_t (\mathbf{w}_t \odot \bm{v}_t)^\top$$

From a fast-weight perspective, this update represents the exact minimizer of an online objective balancing state proximity and gated residual matching: $\bm{L}_t(\mathbf{S}) = \|\mathbf{S} - \bar{\mathbf{S}}_t\|_F^2 - 2 \langle \mathbf{S}^\top \bm{k}_t, \bm{z}_t - \bar{\mathbf{S}}_t^\top \bm{e}_t \rangle$. Setting $\nabla_\mathbf{S} \bm{L}_t(\mathbf{S}) = 0$ yields Eq. 10. When $\bm{b}_t = \beta_t \mathbf{1}$ and $\mathbf{w}_t = \beta_t \mathbf{1}$, the rule collapses exactly to KDA; further restricting $\bm{\alpha}_t = \alpha_t \mathbf{1}$ recovers Gated DeltaNet. Consequently, Gated DeltaNet-2 generalizes prior scalar models while learning expressive, channel-selective memory revision patterns outside their restricted parameter subspaces.

**2. Chunkwise WY Parallel Algorithm Absorbing Channel-Wise Decay**

Direct token-by-token recurrence is unsuited for parallel accelerator hardware. To preserve high training throughput, the model adopts a chunkwise schedule of chunk size $C=64$. By defining the cumulative decay vector within each chunk as $\bm{\gamma}_r = \exp(\sum_{i=1}^r \bm{g}_i)$ and introducing the normalized state $\mathbf{S}_r = \operatorname{Diag}(\bm{\gamma}_r) \widehat{\mathbf{S}}_r$, the channel-wise decay is absorbed directly into the left and right factors of each rank-one update:

$$\widehat{\mathbf{S}}_r = (\mathbf{I} - \bar{\bm{k}}_r \bar{\bm{e}}_r^\top) \widehat{\mathbf{S}}_{r-1} + \bar{\bm{k}}_r \bm{z}_r^\top, \quad \bar{\bm{k}}_r = \bm{\gamma}_r^{-1} \odot \bm{k}_r, \quad \bar{\bm{e}}_r = \bm{\gamma}_r \odot (\bm{b}_r \odot \bm{k}_r)$$

Defining the strictly lower-triangular matrix $\mathbf{T} = \operatorname{tril}(\bar{\mathbf{E}} \bar{\mathbf{K}}^\top, -1)$ and $\mathbf{A} = (\mathbf{I} + \mathbf{T})^{-1}$, intra-chunk dependencies reduce to forward substitution. The erase auxiliary $\mathbf{Y} = \mathbf{A} \bar{\mathbf{E}}$ and write auxiliary $\mathbf{U} = \mathbf{A} \mathbf{Z}$ share the same triangular inverse $\mathbf{A}$, allowing inter-chunk state propagation and output computation to proceed entirely via dense tensor products:

$$\mathbf{S}_{[n+1]} = \operatorname{Diag}(\bm{\gamma}_C) \mathbf{S}_{[n]} + \mathbf{K}_{\text{tail}}^\top (\mathbf{U} - \mathbf{Y} \mathbf{S}_{[n]})$$

$$\mathbf{O}_{[n]} = \mathbf{Q}_\gamma \mathbf{S}_{[n]} + \mathbf{A}_{qk} (\mathbf{U} - \mathbf{Y} \mathbf{S}_{[n]})$$

This formulation preserves the $O(C)$ triangular solve and matrix multiplication structure of KDA, ensuring that the introduction of decoupled channel gates incurs zero asymptotic overhead.

**3. Gate-Aware Backward Formulation with Exact Gradient Accumulation**

In scalar-gated delta rules, the scalar factor $\beta_r$ can be pulled outside intermediate dot products, permitting post-scaling of gradient matrices. In Gated Delta Rule-2, because the write matrix $\mathbf{Z} = \mathbf{W} \odot \mathbf{V}$ and the erase matrix $\bar{\mathbf{E}} = \bm{\gamma} \odot (\mathbf{B} \odot \mathbf{K})$ feature independent, row-varying diagonal gating operators, scalar factoring is mathematically invalid. Gradients must explicitly account for the gates at the accumulation sites of $\mathrm{d}\mathbf{A}$:

$$\mathrm{d}\mathbf{A} \mathrel{+}= \mathrm{d}\mathbf{U} \, \mathbf{Z}^\top, \quad \mathrm{d}\mathbf{A} \mathrel{+}= \mathrm{d}\mathbf{Y} \, \bar{\mathbf{E}}^\top$$

Coupled with the triangular adjoint relation $\mathrm{d}\mathbf{T} = -\operatorname{tril}(\mathbf{A}^\top \mathrm{d}\mathbf{A} \mathbf{A}^\top, -1)$, the backward pass computes exact vector-Jacobian products through $\mathbf{B}$, $\mathbf{W}$, $\mathbf{K}$, $\mathbf{V}$, and cumulative log-decay $\bm{g}$ without loss of precision, ensuring numerically sound and fully parallel distributed training.

### Loss & Training
The model is pretrained using standard autoregressive next-token cross-entropy loss. All models are trained at the 1.3B parameter scale over 100B tokens from FineWeb-Edu using AdamW (peak learning rate $4 \times 10^{-4}$, weight decay 0.1, gradient clipping 1.0, cosine learning rate decay with a 1B-token warmup). Global batch size is set to 0.5M tokens with a 4K sequence training length (hybrid variants employ a 2K sliding-window attention span). To avoid numerical precision drift across long cumulative products, the log-decay tensor $\bm{g}_t$ is computed in fp32 prior to kernel entry, while queries and keys undergo per-head $L_2$ normalization to stabilize tensor norms across recurrent iterations.

## Key Experimental Results

### Main Results
Gated DeltaNet-2 is systematically evaluated against Mamba-2, Gated DeltaNet, KDA, and Mamba-3 (SISO and MIMO with rank $R=4$) across language modeling, zero-shot commonsense reasoning, and synthetic long-context retrieval benchmarks.

Language modeling perplexity (WikiText, LAMBADA) and zero-shot commonsense reasoning accuracy are summarized below:

| Architecture | Model Type | Wiki. ppl $\downarrow$ | LMB. ppl $\downarrow$ | PIQA acc $\uparrow$ | Hella. acc $\uparrow$ | Wino. acc $\uparrow$ | ARC-e acc $\uparrow$ | ARC-c acc $\uparrow$ | Avg. acc $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Mamba-2 | Recurrent | 16.79 | 12.38 | 72.58 | 55.51 | 55.33 | 70.68 | 35.26 | 51.82 |
| Gated DeltaNet | Recurrent | 16.40 | 11.89 | 72.31 | 56.50 | 56.75 | 68.81 | 35.15 | 52.07 |
| KDA | Recurrent | 16.81 | 11.68 | 72.09 | 55.75 | 55.72 | 70.83 | 35.92 | 52.28 |
| Mamba-3 (SISO) | Recurrent | 16.30 | 12.99 | 72.31 | 55.58 | 56.20 | 70.45 | 34.56 | 51.42 |
| Mamba-3 (MIMO) | Recurrent | 16.45 | 11.66 | 72.36 | 56.49 | 55.78 | 72.38 | 38.07 | 52.39 |
| **Gated DeltaNet-2** | Recurrent | **15.90** | **11.41** | **72.80** | **56.84** | **57.85** | **72.43** | **38.23** | **53.11** |
| Transformer | Attention | 19.22 | 13.72 | 70.21 | 56.12 | 55.85 | 69.23 | 33.84 | 50.86 |
| Mamba-2 | Hybrid (SWA) | 17.46 | 11.29 | 71.47 | 57.52 | 56.17 | 70.50 | 34.73 | 51.99 |
| Gated DeltaNet | Hybrid (SWA) | 16.00 | 10.82 | 70.06 | 57.50 | 56.83 | 70.41 | 35.15 | 52.25 |
| KDA | Hybrid (SWA) | 16.01 | 10.66 | 71.06 | 56.89 | 57.77 | 71.59 | 35.07 | 52.68 |
| Mamba-3 (MIMO) | Hybrid (SWA) | 15.81 | 10.92 | 71.98 | 58.19 | 57.06 | 70.54 | 38.48 | 52.72 |
| **Gated DeltaNet-2** | Hybrid (SWA) | **15.62** | **10.43** | **72.20** | **58.46** | **58.56** | **71.89** | 36.69 | **53.97** |

On synthetic needle-in-a-haystack retrieval (RULER), Gated DeltaNet-2 delivers substantial gains on multi-key interference (MK-NIAH-1) and hard numerical needles (S-NIAH-2):

| Architecture | Model Family | S-NIAH-2 (4K) | S-NIAH-2 (8K) | S-NIAH-3 (2K) | MK-NIAH-1 (1K) | MK-NIAH-1 (2K) | MK-NIAH-1 (4K) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Mamba-2 | Recurrent | 62.6 | 21.0 | 38.6 | 29.0 | 21.2 | 21.4 |
| Gated DeltaNet | Recurrent | 87.2 | 32.0 | 54.2 | 58.0 | 37.0 | 27.8 |
| KDA | Recurrent | 89.0 | 30.6 | 63.2 | 54.0 | 44.2 | 28.0 |
| Mamba-3 (MIMO) | Recurrent | 64.2 | 27.2 | 72.4 | 49.4 | 19.2 | 18.0 |
| **Gated DeltaNet-2** | Recurrent | **93.0** | **39.2** | **89.8** | **72.6** | **51.4** | **37.8** |
| Transformer | Attention | 44.2 | 0.0 | 94.8 | 75.6 | 66.6 | 38.2 |
| KDA | Hybrid (SWA) | 56.0 | 23.0 | 93.4 | 91.4 | 84.0 | 40.4 |
| Mamba-3 (MIMO) | Hybrid (SWA) | 53.0 | 27.8 | 98.4 | 82.4 | 79.0 | 46.6 |
| **Gated DeltaNet-2** | Hybrid (SWA) | **57.9** | **29.2** | **99.0** | **93.0** | **84.6** | **48.0** |

### Ablation Study
Ablations on gate channel dimensionality and erase range in the recurrent-only setting demonstrate the distinct roles of the erase and write gates:

| Configuration | Wiki. ppl $\downarrow$ | LMB. ppl $\downarrow$ | Common. avg $\uparrow$ | S-NIAH-2@4K | S-NIAH-3@2K | MK-NIAH-1@4K | Real-world avg $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gated DeltaNet-2 (full model)** | **15.90** | **11.41** | **53.11** | **93.0** | **89.8** | **37.8** | **29.88** |
| Write-only (scalar $\bm{b}_t$, channel $\mathbf{w}_t$) | 16.55 | 11.62 | 52.45 | 90.6 | 71.4 | 30.6 | 28.92 |
| Erase-only (channel $\bm{b}_t$, scalar $\mathbf{w}_t$) | 16.12 | 11.50 | 52.79 | 92.1 | 84.6 | 35.2 | 29.51 |
| Expanded erase range $\bm{b}_t \in [0, 2]^{d_k}$ | 15.95 | 11.44 | 53.04 | 93.1 | 89.4 | 37.6 | 29.81 |

### Key Findings
- **Channel-wise erase dominates retrieval performance**: Preserving channel degrees of freedom in erase gate $\bm{b}_t$ alone recovers the vast majority of retrieval gains (MK-NIAH-1@4K reaches 35.2% vs. 30.6% for write-only). This confirms that selective removal of stale associations on the key axis is the primary bottleneck in fixed-size associative memory.
- **Superior multi-key discrimination under long context**: On RULER MK-NIAH-1 at 4K context, Gated DeltaNet-2 achieves 37.8% accuracy—more than double Mamba-3 MIMO (18.0%) and markedly superior to KDA (28.0%)—demonstrating exceptional resilience against key-value crosstalk.
- **Flat scaling and minimal throughput overhead**: Single H100 benchmarks show training throughput declining minimally from 38.0 to 36.1 Kt/s as sequence length grows, preserving linear complexity with minimal constant-factor cost relative to scalar-gated baselines.

## Highlights & Insights
- **Orthogonal Erase and Write Decomposition**: Delta-rule updates previously conflated memory erasure with content insertion; by recognizing that erasing lives on the key axis and writing lives on the value axis, channel-wise decoupling unlocks expressive editing without expanding memory size.
- **Decay-Absorbing Algebraic Reduction**: Decomposing cumulative decay $\bm{\gamma}_r$ into asymmetric rank-one factors preserves the canonical lower-triangular WY inverse $\mathbf{A} = (\mathbf{I} + \mathbf{T})^{-1}$, bypassing potential algorithmic conflicts between channel-wise decay and block parallelism.
- **Unified Fast-Weight Formulation**: Interpreting Gated Delta Rule-2 through local online quadratic optimization provides a unified theoretical bridge linking Mamba-2, DeltaNet, KDA, and Mamba-3.

## Limitations & Future Work
- **Live Accumulator Pressure in Backward Kernels**: Channel-wise gates prevent pulling scalar multipliers out of dot products, necessitating additional live gradient registers and restricting Hopper GPU warp schedules to 2 or 4 warps.
- **Sub-saturated Erase Range Expansion**: Scaling the erase gate range to $[0, 2]^{d_k}$ (admitting negative eigenvalues) yielded marginal benefits at 1.3B scale, suggesting that spectral radius extension requires investigation under larger parameter scales.
- **Recurrent Bottleneck on Dense Local Extraction**: On tasks demanding dense local token aggregation (such as NQ and DROP), pure recurrent models still trail full self-attention, highlighting the necessity of hybrid architectures pairing Gated DeltaNet-2 with sliding-window attention.

## Related Work & Insights
- **vs KDA (Kimi Delta Attention)**: KDA introduced channel-wise decay along the key dimension but retained a shared scalar $\beta_t$; Gated DeltaNet-2 generalizes KDA by providing independent channel-wise erase and write vectors, drastically cutting retrieval error under multi-key distraction.
- **vs Mamba-3**: Mamba-3 employs exponential-trapezoidal discretization and state rotations but lacks explicit subtraction of prior memory readouts; Gated DeltaNet-2 demonstrates that delta-rule residual updates offer superior associative editing for complex context.
- **vs Gated DeltaNet**: Gated DeltaNet established the combination of scalar decay and scalar delta overwrite; Gated DeltaNet-2 extends this concept to high-dimensional channel selectivity while providing Triton chunkwise parallel kernels.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decouples delta-rule active editing into channel-wise key erasing and value writing with rigorous fast-weight regression derivation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 1.3B/100B-token pretraining, language modeling, commonsense suites, synthetic long-context retrieval, and real-world RAG benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Elegant mathematical derivations, transparent algorithmic reductions, and clear empirical ablation analysis.
- Value: ⭐⭐⭐⭐⭐ Delivers an efficient, mathematically grounded recurrent attention operator that sets a new frontier for sub-quadratic sequence modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Learnable Low-Rank Polynomial Sketch for Effective Linear Attention](https://en.papernotes.org/NeurIPS2026/llm_efficiency/learnable_low_rank_polynomial_sketch_for_effective_linear_attention/)
- [\[NeurIPS 2026\] Positional LSH: Binary Block Matrix Approximation for Attention with Linear Biases](https://en.papernotes.org/NeurIPS2026/llm_efficiency/positional_lsh_binary_block_matrix_approximation_for_attention_with_linear_biase/)
- [\[ICML 2026\] Dynamic Linear Attention](../../ICML2026/llm_efficiency/dynamic_linear_attention.md)
- [\[ICLR 2026\] Log-Linear Attention](../../ICLR2026/llm_efficiency/log-linear_attention.md)
- [\[ICLR 2026\] PrefixMemory-Tuning: Modernizing Prefix-Tuning by Decoupling the Prefix from Attention](../../ICLR2026/llm_efficiency/prefixmemory-tuning_modernizing_prefix-tuning_by_decoupling_the_prefix_from_atte.md)

</div>

<!-- RELATED:END -->
