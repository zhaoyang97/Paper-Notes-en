---
title: >-
  [Paper Note] LinQuant: Functional Invariances for Low-Precision Linear Recurrences
description: >-
  [ICLR 2027][Model Compression][Linear Recurrence Quantization] LinQuant exploits seven functional invariances across basis changes and factor absorptions to recover 65%-86% of INT8 quantization loss in linear recurrences while accelerating prefill by up to 2.0x.
tags:
  - ICLR 2027
  - Model Compression
  - Linear Recurrence Quantization
  - Post-Training Quantization
  - Functional Invariances
date: 2026-12-19
content_hash: bda6938c502f3f23
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/linquant_functional_invariances_for_low-precision_linear_recurrences/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/linquant_functional_invariances_for_low-precision_linear_recurrences/) for clean math rendering, diagrams, and cross-venue search.

# LinQuant: Functional Invariances for Low-Precision Linear Recurrences

**Conference**: ICLR 2027  
**arXiv**: [2610.39418](https://arxiv.org/abs/2610.39418)  
**OpenReview**: [https://openreview.net/forum?id=6egpMpGwZE](https://openreview.net/forum?id=6egpMpGwZE)  
**Code**: [https://github.com/ntumm120/LinQuant](https://github.com/ntumm120/LinQuant)  
**Area**: Model Compression  
**Keywords**: Linear Recurrence Quantization, Post-Training Quantization, Functional Invariances, INT8/INT4 Kernels, State Space Models  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/linquant_functional_invariances_for_low-precision_linear_recurrences/](https://en.papernotes.org/ICLR2027/model_compression/linquant_functional_invariances_for_low-precision_linear_recurrences/)  

## TL;DR
LinQuant systematically characterizes seven full-precision functional invariances (four basis transformations and three decay/write factor absorptions) for linear, gated, and delta-rule recurrences, implementing fused INT8/INT4 chunkwise kernels that recover 65%–86% of naive INT8 perplexity degradation on Nemotron-H, Qwen3.5, and Kimi Linear while accelerating recurrent prefill by up to 2.0×.

## Background & Motivation
Linear recurrent sequence mixers—such as Mamba-2, Gated Linear Attention (GLA), Gated DeltaNet (GDN), and Kimi Delta Attention (KDA)—have emerged as practical sub-quadratic alternatives to softmax attention in both standalone and hybrid large language models (LLMs). During prefill, chunkwise-parallel algorithms recast most of the recurrent computation as dense intra-chunk matrix multiplications coupled with inter-chunk state propagation, making them natural candidates for low-precision execution. Yet unlike softmax attention, which benefits from mature low-precision kernels like FlashAttention-3 and SageAttention, low-precision execution inside linear recurrences remains underexplored: prior methods such as MambaQuant and Quamba2 primarily quantize surrounding projections and state readouts, while SSDi8 targets only Mamba-2 with a single fixed INT8 dataflow.

Directly quantizing native chunkwise recurrences often causes severe accuracy loss, and standard Transformer post-training quantization (PTQ) invariances—such as those in QuaRot, SpinQuant, and SmoothQuant—do not transfer blindly. Linear recurrences impose fundamentally different algebraic constraints because transformations must remain consistent with a hidden state carried and updated across chunks: channel-wise diagonal decay breaks commutation with general orthogonal key rotations, and delta-rule erasure terms invalidate diagonal query–key rescaling. Conversely, recurrent decay gates and write gates introduce new degrees of freedom absent from softmax attention, allowing the same full-precision chunkwise contraction to allocate multiplicative factors differently across operands—choices that do not commute with quantization.

This paper investigates which attention-inspired invariances survive in linear recurrences, what new constraints arise from recurrent dynamics, and what unique invariances emerge from chunkwise algorithms. **Core idea: exploit seven full-precision functional invariances—mixer-external basis changes along key and value axes and mixer-internal absorptions of decay and write factors—together with kernel fusion and rotated state storage to suppress quantization error and accelerate INT8/INT4 recurrent prefill without added kernel overhead.**

## Method

### Overall Architecture
LinQuant unifies modern linear recurrences (Linear Attention, Mamba-2, GLA, DeltaNet, GDN, and KDA) under a common state-update form parameterized by decay $\bm{\Lambda}_t$, write gate $\beta_t$, and delta-rule switch $\delta \in \{0,1\}$. It decomposes chunkwise-parallel prefill into four low-precision matrix contractions (state write, state read, local score, and intra-chunk output) plus an inter-chunk state pass (FP32 carry with an INT8 readout copy). Around this core, LinQuant applies mixer-external basis transformations to queries, keys, and values, redistributes decay and write factors across contraction operands inside the kernel, and fuses rotations and input quantization directly into adjacent convolution, activation, and normalization passes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Projection Outputs Q, K, V<br/>Conv & Activation"] --> B["Key-Axis Basis Transforms<br/>R_QK Rotation / D_QK Rescaling"]
    A --> C["Value-Axis Basis & Storage<br/>D_V Balancing + R_V Rotation"]
    B --> D["Intra-Kernel Factor Absorption<br/>Decay & Write-Gate Allocation"]
    C --> D
    D --> E["FP32 State Carry / INT8 Readout<br/>Inter- & Intra-Chunk Outputs"]
    E --> F["Inverse Transform Fused into Norm<br/>Restore Canonical Space"]
```

### Key Designs

**1. Key-Axis Basis Transforms: Structure-Aware Orthogonal Rotation and Diagonal Rescaling**

Concentrated outliers and magnitude imbalance across query and key channels drive quantization error in local scores and state contractions, yet any key-axis basis change must respect recurrent state dynamics. An orthogonal rotation $\bm{R}_{QK}$ applied jointly to queries and keys implicitly rotates the state's key axis and preserves exact arithmetic whenever $\bm{R}_{QK}$ commutes with the decay matrix $\bm{\Lambda}_t$. This holds globally for absent or scalar decay (LA, Mamba-2, DeltaNet, GDN). Under channel-wise diagonal decay (GLA, KDA), a dense rotation destroys the diagonal structure of $\bm{\Lambda}_t$, restricting $\bm{R}_{QK}$ to local rotations applied after decay weighting inside intra-chunk score contractions while leaving the carried state unrotated. Because per-channel causal convolutions and nonlinearities precede the recurrence, LinQuant applies random signed Hadamard rotations online after these layers.

Complementing rotation, diagonal rescaling $\bm{D}_{QK}$ transfers dynamic range reciprocally between queries and keys using calibration-derived channel scales $d_n = (\max_t |k_{t,n}| / \max_t |q_{t,n}|)^\kappa$ (with $\kappa = 1/2$ balancing query and key magnitudes). Because diagonal matrices commute with diagonal decay, $\bm{D}_{QK}$ remains valid across all linear-write recurrences (LA, Mamba-2, GLA). However, in delta-rule updates the erasure factor $\bm{I} - \beta_t \bm{k}_t \bm{k}_t^\top$ is quadratic in the keys, so non-trivial diagonal rescaling alters the erasure projection and is invalid for DeltaNet, GDN, and KDA.

**2. Value-Axis Basis Transforms and State Storage Basis: Rescaling Before Rotation**

Because all recurrences in the unified family act independently along the value dimension, both value-axis orthogonal rotation $\bm{R}_V$ and diagonal rescaling $\bm{D}_V$ are universally equivariant across all six architectures, requiring only an inverse transform before downstream normalization or output projection. Here $\bm{D}_V$ pulls each value channel's range toward the head-wise geometric mean, equalizing channel ranges at $\kappa = 1$. Under per-channel value quantization scales, $\bm{D}_V$ alone is absorbed by the scales and yields no gain, whereas $\bm{R}_V$ alone can severely harm accuracy when a few dominant channels carry most of the variance: un-rotating spreads quantization noise from large channels into small channels, spiking their relative MSE and even causing divergence on Nemotron-H.

Composing them as $\bm{R}_V \bm{D}_V$ resolves this pathology: $\bm{D}_V$ equalizes channel ranges prior to rotation so $\bm{R}_V$ mixes balanced operands, lowering relative quantization MSE across all channel ranks. Moreover, linear recurrences expose a choice of inter-chunk state storage basis under $\bm{R}_V$: the state can be stored directly in the rotated basis $\mathcal{Q}(\bm{R}_V \bm{S}_t)$ or mapped back to the canonical basis $\mathcal{Q}(\bm{S}_t)$ after each chunk write. While canonical storage helps unrotated Linear Attention slightly, it requires per-chunk inverse transforms inside the kernel (1.3×–2.9× slower). Pairing $\bm{D}_V$ with $\bm{R}_V$ makes rotated storage both accurate and fast, allowing forward and inverse transforms to fuse seamlessly into convolution and output normalization.

**3. Intra-Kernel Factor Absorption: Reallocating Decay and Write Gates Across Operands**

Within chunkwise state writes, token-wise decay and write factors can be continuously split between the value and key operands without altering full-precision semantics. For scalar decay (Mamba-2, GDN), tail decay $\bm{\Gamma}^{\rightarrow}_{[i]}$ is split via $\eta \in [0,1]$:

$$\bm{H}_{[i]} = \bigl((\bm{\Gamma}^{\rightarrow}_{[i]})^{\eta} \odot (\bm{B}_{[i]}\bm{V}_{[i]})\bigr)^{\top}\bigl((\bm{\Gamma}^{\rightarrow}_{[i]})^{1-\eta} \odot \bm{K}_{[i]}\bigr)$$

interpolating between key-side absorption ($\eta = 0$) and SSDi8's value-side absorption ($\eta = 1$). For diagonal decay (GLA, KDA), LinQuant factors out each token's channel-wise maximum as a scalar magnitude $\bm{E}_{[i]}$ for splitting while keeping relative channel decay on keys; empirically, the slowest channel barely decays, so $\bm{E}_{[i]}$ captures only 0.6%–2% of log decay and yields negligible benefit. For write gating $\bm{B}_{[i]}$, linear writes split directly via $\xi \in [0,1]$, whereas delta-rule writes also involve $\bm{B}_{[i]}$ inside the lower-triangular WY system that produces pseudo-values. LinQuant introduces two parameters $(\sigma, \tau) \in [0,1]^2$, where $\sigma$ splits $\bm{B}_{[i]}$ across the two key factors of the Gram matrix and $\tau$ splits the remaining compensation between pseudo-values and keys. Shifting more of the write gate onto keys (e.g., $\sigma = 0, \tau = 1$) rather than FLA's default $(\sigma, \tau) = (1, 1)$ substantially lowers state-write Frobenius error under coarse scales.

**4. Low-Precision Triton Kernels and Pass Fusion**

LinQuant implements custom INT8 Triton kernels for all six recurrence families—plus packed INT4 kernels on RTX A5000 and A100 GPUs—executing state write, state read, and local score contractions on integer Tensor Cores with INT32 accumulation, while retaining an FP32 state carry (read via an INT8 per-channel copy) and floating-point Gram/triangular chunk preparation for delta-rule models. Rescalings and absorptions fold into existing scales and operands, value rotations fuse into preceding convolutions and trailing RMSNorm, and input quantization fuses into operand preparation kernels. For grouped shared keys (as in Mamba-2), head-specific decay weights are applied to shared key tiles directly in registers without materializing expanded tensors. In the SSDi8 pipeline, $\bm{R}_{QK}$ and $\bm{D}_{QK}$ fuse directly into the operand-preparation pass at zero measured latency overhead.

### Loss & Training
LinQuant is a pure post-training quantization (PTQ) framework requiring no retraining or weight fine-tuning. Symmetric static quantization scales and diagonal rescaling factors are calibrated from maximum absolute activations over a small unlabeled calibration set (8 windows of 2048 WikiText-2 tokens in controlled studies; 8 Pile validation windows for recurrence-only pretrained hybrids; 512 Pile sequences plus 128 WikiText-2 GPTQ samples for the W4A8 SSDi8 pipeline). Candidate invariance combinations and exponents ($\kappa \in \{1/4, 1/2, 3/4, 1\}$, $\eta \in \{0, 1/4, 1/2, 3/4, 1\}$) are selected by minimum cross-entropy on a disjoint held-out calibration split, restricting production selections to zero-overhead configurations without intra-kernel inverse state rotations.

## Key Experimental Results

### Main Results
WikiText-2 test perplexity (sequence length 2048) across production-scale hybrids (recurrence-only INT8 with static per-head key / per-channel value scales) and the full W4A8 SSDi8 pipeline on Mamba-2 and Nemotron-H:

| Model | Recurrence | Setting | FP16 / BF16 | W4A16 Ref. | Baseline (Naive INT8 / SSDi8) | LinQuant | Recovery | Selected Inv. |
|-------|------------|---------|-------------|------------|-------------------------------|----------|----------|---------------|
| Nemotron-H Base | Mamba-2 | Recurrence INT8 | 6.035 | - | 6.162 | **6.054** | 85% | 1–4 |
| Nemotron-H Reasoning | Mamba-2 | Recurrence INT8 | 8.429 | - | 8.723 | **8.471** | 86% | 1, 5 |
| Qwen3.5-4B | Gated DeltaNet | Recurrence INT8 | 8.056 | - | 8.114 | **8.066** | 82% | 3, 4 |
| Qwen3.5-9B | Gated DeltaNet | Recurrence INT8 | 6.983 | - | 7.029 | **6.990** | 84% | 3, 4 |
| Kimi Linear 48B | KDA | Recurrence INT8 | 5.519 | - | 5.551 | **5.530** | 65% | 3, 4 |
| Mamba-2 1.3B | Mamba-2 | W4A8 (SSDi8) | 10.420 | 10.717 | 10.928 | **10.849** | 37% | 1, 2 |
| Mamba-2 2.7B | Mamba-2 | W4A8 (SSDi8) | 9.060 | 9.286 | 9.441 | **9.383** | 37% | 1, 2 |
| Mamba-2 8B | Mamba-2 | W4A8 (SSDi8) | 7.250 | 7.380 | 7.620 | **7.435** | 77% | 1, 2 |
| Nemotron-H Base | Mamba-2 | W4A8 (SSDi8) | 6.030 | 6.089 | 6.338 | **6.178** | 64% | 1, 2 |
| Nemotron-H Reasoning | Mamba-2 | W4A8 (SSDi8) | 8.423 | 8.511 | 8.921 | **8.650** | 66% | 1, 2 |

Timed from projection outputs through recurrence output on an RTX A5000 ($T=2048$), LinQuant's INT8 paths outperform FLA's BF16 kernels by up to **2.03×** on Nemotron-H (Mamba-2), **1.59×** on Qwen3.5 (GDN), and **1.34×** on Kimi Linear (KDA); packed INT4 paths reach 2.08×, 1.61×, and 1.37×. On long-context RULER retrieval with Nemotron-H Base, augmenting SSDi8 with LinQuant raises 4k mean accuracy from 93.0% to **98.0%** and 8k accuracy from 71.0% to **91.2%** (approaching FP16's 98.1%).

### Ablation Study
Share of the naive INT8 perplexity gap recovered (%) on WikiText-2 across individual invariances and key compositions on the five pretrained hybrids:

| Configuration | Nemotron-H Base | Nemotron-H Reas. | Qwen3.5-4B | Qwen3.5-9B | Kimi 48B | Note |
|---------------|-----------------|------------------|------------|------------|----------|------|
| (1) $\bm{R}_{QK}$ | 36% | 79% | -18% | -26% | - | Strongest solo gain on Mamba-2; hurts QK-normalized GDN alone |
| (2) $\bm{D}_{QK}$ ($\kappa=1/2$) | -22% | -15% | - | - | - | Degrades alone; helps only when paired with $\bm{R}_{QK}$ |
| (3) $\bm{R}_V$ (rotated storage) | div. | div. | 57% | -1% | 64% | Diverges under severe value-channel imbalance (Nemotron-H) |
| (4) $\bm{D}_V$ | 0% | 0% | -1% | 1% | -4% | Absorbed by per-channel value scales when applied alone |
| (7) Write gate on keys ($\sigma=0$) | - | - | 23% | 24% | - | Helps Qwen3.5 standalone, redundant atop $\bm{R}_V \bm{D}_V$ |
| $\bm{R}_V \bm{D}_V$ (rotated, $\kappa=1/2$) | 24% | 52% | 84% | **84%** | **65%** | Rescaling before rotation eliminates divergence and maximizes GDN/KDA recovery |
| $\bm{R}_{QK} + \bm{D}_{QK} + \bm{R}_V \bm{D}_V$ | **85%** | 95% | - | - | - | Key- and value-axis synergy recovers most INT8 loss on Mamba-2 |
| $\bm{R}_{QK} + \eta=0$ (key-side decay) | 31% | **86%** | - | - | - | Held-out selected zero-overhead stack for Nemotron-H Reasoning |

### Key Findings
- **Strong non-additive synergy between rescaling and rotation**: Under per-channel value scales, $\bm{D}_V$ alone has near-zero effect and $\bm{R}_V$ alone diverges on highly imbalanced models like Nemotron-H (where the top 4 value channels carry 75% of squared energy), yet composing $\bm{R}_V \bm{D}_V$ eliminates small-channel noise spillover and recovers 82%–84% of the gap on Qwen3.5 and up to 85%–99% alongside key-axis transforms on Nemotron-H.
- **Coarse scales and ultra-low bit widths amplify invariance gains**: In the 340M/1.3B controlled zoo, coarsening value scales to per-tensor $\langle T, T \rangle$ causes naive INT6/INT4 quantization to collapse (e.g., 1.3B `LA+β` INT4 perplexity explodes to 4185.7 vs. 44.9 with LinQuant). On pretrained Nemotron-H at INT4, naive quantization collapses to 6184 / 56297, whereas $\bm{R}_{QK} + \bm{D}_{QK}$ restores perplexity to 7.367 / 9.785.
- **Kernel fusion and selective floating-point preparation govern wall-clock speedup**: Running $\bm{R}_V$ as separate passes erases GDN's INT8 speedup at larger batches (dropping to 0.92×), whereas fusing it into convolution and RMSNorm sustains 1.06×–1.22× speedup. Meanwhile, floating-point Gram/triangular chunk preparation accounts for over one-third (GDN) to half (KDA) of FLA recurrence runtime, and quantizing those steps slows execution (1.04×–1.86×) due to sequential forward substitution and requantization.

## Highlights & Insights
- **Complete algebraic taxonomy of recurrent quantization invariances**: Rather than patching a single architecture, LinQuant maps out exact validity conditions across scalar decay, diagonal decay, and delta-rule updates, establishing a principled design space for low-precision recurrent mixers.
- **Noise-transfer explanation for rescaling-before-rotation**: Using a clean uniform rounding-noise model, the authors show that channel range imbalance $I = \overline{p^2} \cdot \overline{p^{-2}}$ governs how much noise rotation injects into small channels, explaining why pre-balancing with $\bm{D}_V$ unlocks rotated storage—an insight transferable to any architecture pairing per-channel quantization with Hadamard rotations.
- **Hardware-aware fusion with zero tensor expansion**: Applying head-specific decay to shared key tiles directly in registers avoids materializing expanded key tensors in Mamba-2, and fusing rotations into adjacent normalization/convolution passes turns theoretical invariances into zero-overhead production speedups.

## Limitations & Future Work
- **Persistent accuracy gap at INT4**: Although packed INT4 kernels halve operand memory and further reduce latency, none of the pretrained hybrids reach INT8 accuracy at INT4 (e.g., Qwen3.5-4B rises from 8.066 to 9.907; Kimi Linear 48B from 5.530 to 8.033), and Hopper (H100) GPUs lack native 4-bit integer Tensor Core instructions.
- **Limited leverage under diagonal decay**: Diagonal-decay absorption extracts a scalar factor close to 1 (moving only 0.6%–2% of log decay), while smaller quantile factors cause numerical growth; combined with the inability to apply global key rotations, Kimi Linear (KDA) recovers only 9% of its INT4 loss.
- **Scope confined to integer prefill**: The current kernels focus on static integer quantization for prefill and do not yet extend these invariances to low-precision floating-point formats (FP8/FP4), full end-to-end quantized hybrid stacks (projections + recurrence + attention), or cached autoregressive decoding.

## Related Work & Insights
- **vs QuaRot / SpinQuant / SmoothQuant**: Those methods target softmax Transformers via residual-stream and QKV basis transforms; LinQuant extends invariance-based PTQ to stateful linear recurrences, formalizing decay-commutation and delta-rule restrictions while introducing intra-kernel factor absorptions unique to chunkwise recurrences.
- **vs MambaQuant / Quamba2**: Prior SSM quantization methods focus primarily on surrounding linear projections and materialized scan readouts using mixer-agnostic rotations; LinQuant operates directly inside the chunkwise recurrence across six mixer families and complements projection-level rotations.
- **vs SSDi8**: SSDi8 provides a fixed INT8 Mamba-2 prefill pipeline corresponding to the $\eta = 1$ value-side endpoint of LinQuant's scalar-decay absorption; augmenting SSDi8 with fused $\bm{R}_{QK}$ and $\bm{D}_{QK}$ reduces its perplexity gap by 64%–77% on Mamba-2 8B and Nemotron-H at matched prefill latency while substantially improving long-context retrieval.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic algebraic characterization of functional invariances across modern linear, gated, and delta-rule recurrences.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Combines a 340M/1.3B controlled mixer zoo with production hybrids (Nemotron-H, Qwen3.5, Kimi Linear), long-context RULER tests, and real GPU kernel benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous derivations, clear intuition (notably the $\bm{R}_V \bm{D}_V$ rounding-noise analysis), and thorough ablation appendices.
- Value: ⭐⭐⭐⭐⭐ Releases practical INT8/INT4 Triton kernels and drops cleanly into SSDi8, offering immediate deployment value for hybrid LLM inference.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization](leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization.md)
- [\[ICLR 2027\] On State Reduction in Linear Attention](on_state_reduction_in_linear_attention.md)
- [\[ICLR 2026\] STaMP: Sequence Transformation and Mixed Precision for Low-Precision Activation Quantization](../../ICLR2026/model_compression/stamp_sequence_transformation_and_mixed_precision_for_low-precision_activation_q.md)
- [\[ICLR 2027\] Not How Many, But Which: Parameter Placement in Low-Rank Adaptation](not_how_many_but_which_parameter_placement_in_low-rank_adaptation.md)
- [\[ICLR 2027\] Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization](understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q.md)

</div>

<!-- RELATED:END -->
