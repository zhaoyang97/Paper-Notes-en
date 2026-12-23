---
title: >-
  [Paper Note] On State Reduction in Linear Attention
description: >-
  [ICLR 2027][Model Compression][Linear Attention] Theoretical analysis of low-rank recurrent states and an axis-aligned structured pruning framework (DRRQR) that halves linear attention state size with minimal perplexity loss and up to 1.47x decode speedup.
tags:
  - ICLR 2027
  - Model Compression
  - Linear Attention
  - Structured Pruning
  - State Reduction
date: 2026-12-19
content_hash: 32ea2aa4c1aa4d2b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/on_state_reduction_in_linear_attention/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/on_state_reduction_in_linear_attention/) for clean math rendering, diagrams, and cross-venue search.

# On State Reduction in Linear Attention

**Conference**: ICLR 2027  
**arXiv**: [2602.04852](https://arxiv.org/abs/2602.04852)  
**Code**: [https://github.com/camail-official/LinearAttentionPruning](https://github.com/camail-official/LinearAttentionPruning)  
**Area**: Model Compression  
**Keywords**: linear attention, state reduction, structured pruning, rank-revealing QR, inference acceleration  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/on_state_reduction_in_linear_attention/](https://en.papernotes.org/ICLR2027/model_compression/on_state_reduction_in_linear_attention/)  

## TL;DR
This paper analyzes why pretrained linear attention models exhibit low-rank recurrent states and introduces an axis-aligned structured pruning framework with Deep Rank Revealing QR (DRRQR) channel selection that halves recurrent state size across DeltaNet, Gated DeltaNet, Mamba-2, and Qwen3.5 9B with modest perplexity degradation and up to 1.47× end-to-end decode speedup without modifying fast kernels.

## Background & Motivation
Linear attention architectures—including DeltaNet, Gated DeltaNet, and Mamba-2—compress sequence history into a fixed-size matrix hidden state, enabling linear-time chunkwise parallel training and constant-memory inference. This efficiency has made linear attention a mainstay in both purely recurrent language models and large hybrid architectures such as Qwen3.5. Yet recent empirical studies show that the hidden states of pretrained linear attention models are effectively low-rank, concentrating most energy in a few leading singular values. Viewed as a linear associative memory, low effective rank indicates that these models underutilize their nominal capacity, wasting memory bandwidth during decoding and potentially hurting numerical conditioning.

Directly applying conventional LLM pruning techniques to shrink this recurrent state runs into two structural obstacles. Unstructured and semi-structured pruning methods such as SparseGPT or Wanda sparsify weight matrices without shrinking the key dimension, leaving the physical state matrix size unchanged and delivering no real kernel speedup. Conversely, dense orthogonal rotations such as PCA could theoretically compress the state space, but they conflict with the depthwise causal convolutions (`Conv1D`) applied per channel in modern linear attention layers: rotating channels mixes them across distinct per-channel filters, forcing lightweight diagonal convolutions into expensive dense matrices.

To resolve this tension, the authors first establish a theoretical link between key conditioning, state rank utilization, and readout noise amplification, and then leverage the orthogonal invariance of the sequence mixer under the axis-aligned constraint imposed by depthwise convolutions. **Core idea: formulate post-training linear attention state reduction as convolution-compatible axis-aligned structured pruning over coupled key-query channels, and select a provably well-conditioned channel subset via Strong Rank-Revealing QR (DRRQR) so the recurrent state shrinks directly while remaining drop-in compatible with existing fast kernels.**

## Method

### Overall Architecture
The proposed post-training compression pipeline operates on pretrained linear attention models (DeltaNet, Gated DeltaNet, Mamba-2, and the linear layers of hybrid models) using a small calibration set. Guided by a theoretical analysis connecting key conditioning to state rank utilization and readout sensitivity, the framework restricts state reduction to axis-aligned channel selection shared by keys and queries, selects $d_k' < d_k$ channels per head via DRRQR (or adapted $L^1$, S-Wanda, and Grad baselines), slices the projection weights and depthwise `Conv1D` filters accordingly, and optionally applies lightweight recovery fine-tuning (RFT) to restore downstream accuracy.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Pretrained Linear Attention Model<br/>+ Calibration Set"] --> B["Rank Utilization & Readout Sensitivity Analysis<br/>Link key conditioning to low-rank noise amplification"]
    B --> C["Axis-Aligned Structured Pruning Framework<br/>Preserve orthogonal invariance & depthwise Conv1D"]
    C --> D["Joint Channel Selection via DRRQR<br/>Strong RRQR on [K; Q] to select d_k' channels"]
    D --> E["Slice W_Q, W_K, and Conv1D Filters<br/>Compress hidden state to d_v × d_k'"]
    E --> F["Recovery Fine-Tuning (LoRA + KD)<br/>Drop-in speedup on unmodified FLA kernels"]
```

### Key Designs

**1. Rank Utilization & Readout Sensitivity Analysis: explaining why low-rank states waste capacity and amplify error**

In a DeltaNet-style recurrence $\mathbf{S}_t = \mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$, the row and column spaces of the associative memory $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ lie within the spans of past keys and values, bounding its algebraic rank by $\min(\operatorname{rank}(\mathbf{K}_t), \operatorname{rank}(\mathbf{V}_t))$. Because algebraic rank is brittle on noisy activations, the authors adopt the continuous effective (stable) rank $\operatorname{er}(\mathbf{S}) = \|\mathbf{S}\|_F^2 / \|\mathbf{S}\|_2^2$ and define rank utilization as $u(\mathbf{S}) = \operatorname{er}(\mathbf{S}) / d$ where $d = \min(d_k, d_v)$. By decomposing values relative to the key row space (and reparameterizing DeltaNet via pseudo-values $\mathbf{u}_t = \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)$), they prove that state rank utilization is lower-bounded inversely by the squared condition number of the keys:

$$\frac{\nu(\mathbf{V}_t)}{d\,\kappa^2(\mathbf{K}_t)} \le u(\mathbf{S}_t)$$

Furthermore, during memory readout $\mathbf{o} = \mathbf{S}\tilde{\mathbf{q}}$ with a perturbed query $\tilde{\mathbf{q}} = \mathbf{q}^* + \bm{\varepsilon}$, the worst-case relative error amplification $R(\mathbf{q}^*, \bm{\varepsilon})$ equals the state condition number $\kappa(\mathbf{S})$ and satisfies:

$$\max_{\|\mathbf{q}^*\|_2=1}\max_{\bm{\varepsilon}\neq\mathbf{0}} R(\mathbf{q}^*, \bm{\varepsilon}) = \kappa(\mathbf{S}) \ge \frac{1}{\sqrt{u(\mathbf{S})}}$$

When $u(\mathbf{S}) \ll 1$, a skewed singular spectrum allows small perturbations aligned with strong singular directions to overwhelm queries aligned with weak directions (and analogously ill-conditions the backward map for query weight gradients). Pruning redundant tail dimensions while keeping the retained key-query subspace well-conditioned therefore improves both memory utilization and numerical stability.

**2. Axis-Aligned Structured Pruning Framework: shrinking the state while preserving recurrence and depthwise convolutions**

Expanding $\mathbf{S}_t$ row-wise reveals $d_v$ parallel linear time-varying (LTV) dynamical systems sharing transition matrix $\mathbf{A}_t = \mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$. While an arbitrary invertible basis change breaks the symmetric delta-rule structure, the authors prove that any orthogonal transformation applied jointly as $(\mathbf{k}_t, \mathbf{q}_t) \mapsto (\mathbf{T}\mathbf{k}_t, \mathbf{T}\mathbf{q}_t)$ with $\mathbf{T} \in O(d_k)$ leaves the (Gated) DeltaNet sequence mixer strictly invariant. However, absorbing a dense semi-orthogonal projection (such as PCA) into $\mathbf{W}_{\mathbf{Q}}$ and $\mathbf{W}_{\mathbf{K}}$ mixes channels prior to the per-channel depthwise causal `Conv1D` and SiLU layers, breaking filter alignment; even the Frobenius-optimal diagonal filter approximation $(\mathbf{T}\odot\mathbf{T})\mathbf{W}$ collapses to >$3.2 \times 10^5$ perplexity on standard non-shared convolutions.

To achieve genuine wall-clock speedups without altering fast kernels, the framework restricts $\mathbf{T}$ to axis-aligned semi-orthogonal projections $\mathbf{P}_{\mathcal{I}} = [\mathbf{e}_{i_1}, \dots, \mathbf{e}_{i_{d_k'}}]^\top \in \mathbb{R}^{d_k' \times d_k}$ indexed by a per-head subset $\mathcal{I}$ of size $d_k' < d_k$. Applying $\mathbf{P}_{\mathcal{I}}$ simply slices the corresponding columns of $\mathbf{W}_{\mathbf{Q}}$ and $\mathbf{W}_{\mathbf{K}}$ together with the matching `Conv1D` channels, strictly reducing the recurrent state to $\mathbb{R}^{d_v \times d_k'}$ while remaining directly compatible with unmodified `flash-linear-attention` (FLA) Triton kernels.

**3. Joint Channel Selection via DRRQR: deterministic conditioning bounds for coupled key-query subspaces**

Because orthogonal invariance couples keys and queries, every selection rule must score channels jointly across both projections. Alongside three adapted baselines—weight magnitude $L^1$ ($s_j = \|\mathbf{W}_{\mathbf{Q},:j}\|_1 + \|\mathbf{W}_{\mathbf{K},:j}\|_1$), activation-weighted structured Wanda (S-Wanda), and first-order Taylor gradient saliency (Grad, the only task-aware cross-layer baseline)—the authors introduce **Deep Rank Revealing QR (DRRQR)** grounded in their conditioning bound.

For each head, DRRQR stacks calibration key and query activations into $\mathbf{M} = [\mathbf{K}; \mathbf{Q}] \in \mathbb{R}^{2N \times d_k}$ and runs Gu & Eisenstat's Strong Rank-Revealing QR factorization. Starting from QR with column pivoting (QRCP) to form a leading basis block $\mathbf{A}_{d_k'}$ and residual block $\mathbf{C}_{d_k'}$, the algorithm evaluates the swap gain $\rho_{ij} = \sqrt{|U_{ij}|^2 + (\gamma_j(\mathbf{C}_{d_k'})/\omega_i(\mathbf{A}_{d_k'}))^2}$ (with $\mathbf{U} = \mathbf{A}_{d_k'}^{-1}\mathbf{B}_{d_k'}$) and iteratively swaps basis and candidate columns with retriangularization until $\rho_{ij} \le f$ for tolerance $f \ge 1$. At termination, the retained channels satisfy a deterministic condition-number guarantee:

$$\kappa(\mathbf{A}_{d_k'}) \le \sqrt{1 + f^2 d_k'(d_k - d_k')}\,\frac{\sigma_1(\mathbf{M})}{\sigma_{d_k'}(\mathbf{M})}$$

Unlike $L^1$ and S-Wanda, which can inadvertently discard high-energy directions and destabilize when keys and queries have mismatched magnitudes, DRRQR preserves the dominant singular energy while sharply raising $\sigma_{\min}$. Compared to Grad, DRRQR requires no backpropagation and remains virtually invariant to calibration corpus shifts.

### Loss & Training
Calibration uses 128 sequences of length 2048 from FineWeb by default, with DRRQR subsampling 2.5k keys and 2.5k queries per head. Recovery fine-tuning (RFT) is performed with `flame` using LoRA ($r=32$, $\alpha=64$) on 32k FineWeb sequences (batch size 16, sequence length 2048), decaying the learning rate from $10^{-4}$ to $10^{-5}$ after a 5% warmup. Causal convolutions and all normalization layers are unfrozen during RFT, and knowledge distillation is applied using the original uncompressed model as teacher. For the hybrid Qwen3.5 9B model, only the Gated DeltaNet layers are pruned and fine-tuned while all softmax attention layers remain frozen.

## Key Experimental Results

### Main Results
The framework is evaluated on DeltaNet (370M / 1.3B), Gated DeltaNet (370M / 1.3B), Mamba-Codestral-7B (Mamba-2, pruning $\mathbf{B}$ and $\mathbf{C}$), and the hybrid Qwen3.5 9B across WikiText-2 and LAMBADA perplexity, six zero-shot commonsense benchmarks (`lm-eval-harness`), RULER / NIAH long-context recall, and H100-SXM end-to-end throughput.

| Model & Setting | Compr. | Method | WikiText-2 ↓ | LAMBADA ↓ | Zero-Shot Avg ↑ |
|---|---|---|---|---|---|
| Gated DeltaNet 1.3B (post-RFT) | 0% | Baseline | 16.8 | 9.7 | 59.4 |
| Gated DeltaNet 1.3B (post-RFT) | 30% | DRRQR / Grad | **15.9** / **15.9** | 10.7 / **9.9** | 58.8 / **59.0** |
| Gated DeltaNet 1.3B (post-RFT) | 50% | DRRQR / Grad | **16.3** / 16.4 | 12.0 / **10.5** | 58.0 / **58.3** |
| Gated DeltaNet 1.3B (post-RFT) | 50% | S-Wanda / L1 | 16.6 / 16.8 | 11.7 / 13.0 | 57.8 / 57.2 |
| Gated DeltaNet 1.3B (post-RFT) | 75% | DRRQR / Grad | 17.9 / **17.8** | 14.7 / **12.5** | 56.2 / **56.8** |
| Gated DeltaNet 1.3B (post-RFT) | 75% | S-Wanda / L1 | 18.2 / 18.6 | 15.1 / 16.8 | 55.4 / 55.3 |
| Mamba-Codestral-7B (pre-RFT) | 0% | Baseline | 14.5 | 6.7 | 64.4 |
| Mamba-Codestral-7B (pre-RFT) | 50% | Grad / DRRQR | **16.7** / 17.6 | **12.7** / 28.7 | **59.9** / 57.1 |
| Mamba-Codestral-7B (pre-RFT) | 50% | L1 | 25.7 | 73.7 | 48.8 |
| Qwen3.5 9B (pre-RFT) | 0% | Baseline | 9.0 | 3.8 | 73.3 |
| Qwen3.5 9B (pre-RFT) | 50% | DRRQR / L1 | **11.6** / 38.0 | **5.7** / 33.4 | **71.4** / 50.9 |

Long-context recall (50% reduction, post-RFT) and H100-SXM inference efficiency highlight both real hardware gains and a sharp contrast between purely recurrent and hybrid models:

| Model / Benchmark | Metric | Baseline (0%) | DRRQR (50%) | DRRQR (75%) |
|---|---|---|---|---|
| Gated DeltaNet 1.3B (long context) | RULER 4K / NIAH 4K ↑ | 38.8 / 81.3 | 27.5 / 61.9 | — |
| Qwen3.5 9B (long context, linear layers only) | RULER 4K / NIAH 4K ↑ | 93.9 / 100.0 | **93.6 / 100.0** | — |
| Gated DeltaNet 1.3B (H100 decode, $B=64$) | End-to-end speedup ↑ | 1.00× (11.61 ms/tok) | **1.47×** | **1.94×** |
| Gated DeltaNet 1.3B (H100 prefill, $B\ge 4$) | End-to-end speedup ↑ | 1.00× | **1.14–1.16×** | **1.21–1.24×** |
| Gated DeltaNet 1.3B (mixer only, $B=32$) | Prefill speedup / peak VRAM | 1.00× / 1.00× | 1.28× / 0.72× | 1.51× / 0.59× |

### Ablation Study
Ablations examine calibration size and corpus sensitivity (DeltaNet 370M, 75% reduction, pre-RFT) and coupled $(\mathbf{K}, \mathbf{Q})$ versus key-only ($\mathbf{K}$) or query-only ($\mathbf{Q}$) channel selection (DeltaNet 1.3B and Gated DeltaNet 1.3B, 50% reduction, pre-RFT; all entries are WikiText-2 perplexity ↓):

| Ablation Axis | Config | DRRQR | Grad | L1 | S-Wanda |
|---|---|---|---|---|---|
| Calibration size & corpus (DN 370M, 75%) | FineWeb ($n=8$) | **41.7** | 44.9 | — | — |
| Calibration size & corpus (DN 370M, 75%) | FineWeb ($n=128$) | **41.6** | 44.9 | — | — |
| Calibration size & corpus (DN 370M, 75%) | PG19 ($n=128$) | **41.5** | 53.8 | — | — |
| Calibration size & corpus (DN 370M, 75%) | Pile ($n=128$) | **41.7** | 51.0 | — | — |
| Selection target (DN 1.3B, 50%, Base 16.7) | Joint $(\mathbf{K}, \mathbf{Q})$ | **20.5** | **18.3** | 66.1 | 60.0 |
| Selection target (DN 1.3B, 50%, Base 16.7) | $\mathbf{K}$ only / $\mathbf{Q}$ only | 566.9 / 22.9 | 20.3 / 19.5 | 1596.3 / 34.9 | 1604.4 / 29.1 |
| Selection target (GDN 1.3B, 50%, Base 16.8) | Joint $(\mathbf{K}, \mathbf{Q})$ | **17.3** | **17.4** | 26.5 | 21.9 |
| Selection target (GDN 1.3B, 50%, Base 16.8) | $\mathbf{K}$ only / $\mathbf{Q}$ only | 21.9 / 22.0 | 18.3 / 17.7 | 29.75 / 24.5 | 22.5 / 21.5 |

### Key Findings
- **Half the recurrent state can be pruned with modest cost**: At 50% state reduction post-RFT, Gated DeltaNet 1.3B improves WikiText-2 perplexity from 16.8 to 16.3 while losing only 1.1–1.4 points on zero-shot average. At 7B–9B scale even pre-RFT, DRRQR and Grad degrade far more gracefully than magnitude pruning (e.g., on Qwen3.5 9B at 50%, DRRQR retains 71.4% zero-shot accuracy versus 50.9% for L1).
- **DRRQR is robust to calibration shift and aligns closely with Grad**: On DeltaNet 370M at 75% reduction, DRRQR and Grad share a median of 26 out of 32 retained channels per head (vs. 8 for random), indicating that loss gradients implicitly recover a similar rank-preserving subspace. Yet under calibration domain shift to PG19 or the Pile, Grad degrades from 44.9 to 53.8 / 51.0 perplexity, whereas DRRQR stays flat at 41.5–41.7 and already converges at $n=8$ calibration sequences.
- **State rank utilization and conditioning improve substantially**: On DeltaNet 370M at 75% reduction (pre-RFT), DRRQR raises mean per-head rank utilization from 0.053 to 0.170 while preserving the per-head allocation profile ($\rho=0.96$, vs. 0.124 and $\rho=0.68$ for L1), lifting $\sigma_{\min}$ of the retained $[\mathbf{Q}; \mathbf{K}]$ subspace from 0.10 to 0.96 without sacrificing $\sigma_{\max}=49.4$ and cutting $\kappa$ from 529 to 65.
- **Coupled $(\mathbf{K}, \mathbf{Q})$ selection is essential for rank- and gradient-based selectors**: Magnitude-based pruners ($L^1$, S-Wanda) collapse when scoring keys alone (exceeding 1596 perplexity on DeltaNet 1.3B) and often prefer query-only scoring over summed $(\mathbf{K}, \mathbf{Q})$ norms because some large-key channels carry weak queries. By contrast, DRRQR and Grad consistently achieve their lowest perplexity under joint $(\mathbf{K}, \mathbf{Q})$ selection.
- **Hybrid models shield long-context recall from linear state reduction**: Halving the state of purely recurrent Gated DeltaNet 1.3B drops NIAH 4K from 81.3 to 61.9, whereas halving all Gated DeltaNet layers in hybrid Qwen3.5 9B leaves RULER 4K (93.9→93.6) and NIAH 4K (100.0→100.0) intact, supporting a division of labor where softmax attention layers carry exact long-range retrieval.

## Highlights & Insights
- **Turning empirical low-rank observations into a principled pruning criterion**: Rather than treating low-rank hidden states as a descriptive curiosity, the paper derives the readout error amplification bound $\kappa(\mathbf{S}) \ge 1/\sqrt{u(\mathbf{S})}$ and translates key conditioning directly into Strong RRQR channel selection with deterministic guarantees.
- **Pinpointing the depthwise convolution barrier against rotation-based compression**: By showing both analytically and empirically why dense PCA rotations break per-channel causal `Conv1D` filters (collapsing standard models unless convolutions are explicitly shared across channels), the authors justify axis-aligned slicing as the practical path to drop-in Triton kernel speedups.
- **Gradient-free, low-sample calibration that scales cleanly**: DRRQR needs only forward activations from as few as 8 sequences and is immune to calibration domain shift, making it straightforward to transfer to Mamba-2, RWKV, GLA, and large hybrid deployments where full-model gradient collection is expensive.

## Limitations & Future Work
- **Not strictly lossless and exposes recall limits in purely recurrent models**: Competitive accuracy at 50%–75% compression generally still requires LoRA + distillation RFT, and purely recurrent models suffer noticeable long-context retrieval degradation once state capacity is halved.
- **Uniform per-head pruning ignores head heterogeneity**: Appendix C.1 shows that baseline per-head rank utilization spans an order of magnitude (0.01 to 0.16), yet the current implementation enforces a uniform $d_k'$ across all heads for tensor regularity; heterogeneous per-head budgets could better preserve high-utilization recall heads.
- **Modest single-batch decode gains and orthogonality to token-axis methods**: At batch size $B=1$, end-to-end decode speedup is only 1.03–1.05× because MLP weight reads dominate latency; combining channel-wise state reduction with token-axis routing or hybrid layer allocation remains promising future work.

## Related Work & Insights
- **vs SliceGPT / LLM-Pruner**: SliceGPT rotates and prunes the residual stream (rows of $\mathbf{W}_{\mathbf{Q}}, \mathbf{W}_{\mathbf{K}}$), leaving the attention state dimension unchanged, whereas this work prunes columns of $\mathbf{W}_{\mathbf{Q}}, \mathbf{W}_{\mathbf{K}}$ to shrink the sequence mixer state directly; the two approaches are complementary.
- **vs ThinK**: ThinK prunes KV cache key channels in softmax Transformers using attention magnitudes, whereas this paper targets the fixed-size matrix recurrence of linear attention under orthogonal invariance and depthwise convolution constraints.
- **vs FWSVD / ASVD & SSM Quantization (Quamba, MambaQuant, SSDi8)**: Low-rank weight factorization reduces parameter count while keeping the recurrence in the original $d_k$-dimensional space, yielding no sequence-mixer speedup; quantization compresses bit-width rather than state dimensionality and can be stacked orthogonally with DRRQR.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Connects effective-rank and condition-number theory directly to convolution-compatible structured state pruning with a deterministic Strong RRQR selector.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 370M to 9B models across DeltaNet, Gated DeltaNet, Mamba-2, and hybrid Qwen3.5, covering perplexity, zero-shot reasoning, long-context recall, calibration robustness, and H100 end-to-end speedups.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative linking theoretical bounds, architectural constraints, and empirical ablations, backed by thorough proofs and appendices.
- Value: ⭐⭐⭐⭐☆ Immediately actionable for deploying linear-attention and hybrid LLMs, especially highlighting how much recurrent state capacity can be reclaimed in hybrid architectures without harming long-context retrieval.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization](leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization.md)
- [\[ICLR 2027\] Do Vision Transformers Need All-to-All Attention? Global Communication Through Elastic Learned Cores](do_vision_transformers_need_all-to-all_attention_global_communication_through_el.md)
- [\[ICLR 2027\] LinQuant: Functional Invariances for Low-Precision Linear Recurrences](linquant_functional_invariances_for_low-precision_linear_recurrences.md)
- [\[NeurIPS 2025\] Linear Attention for Efficient Bidirectional Sequence Modeling](../../NeurIPS2025/model_compression/linear_attention_for_efficient_bidirectional_sequence_modeling.md)
- [\[ICLR 2026\] LaplacianFormer: Rethinking Linear Attention with Laplacian Kernels](../../ICLR2026/model_compression/laplacianformerrethinking_linear_attention_with_laplacian_kernel.md)

</div>

<!-- RELATED:END -->
