---
title: >-
  [Paper Note] Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization
description: >-
  [ICLR 2027][Optimization & Theory][Optimizer-State Quantization] Redesigns 4-bit AdamW via preconditioner-space stochastic rounding (ZIP-SR), zero-excluding EDEN calibration (ZE-EDEN), NF4 first moments, and late-stage LM-head SR, cutting TorchAO's pretraining loss gap to 32-bit AdamW by up to 70.1%.
tags:
  - ICLR 2027
  - Optimization & Theory
  - AdamW
  - Optimizer-State Quantization
  - Stochastic Rounding
date: 2026-12-19
content_hash: 26c35e49edb0e924
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz/) for clean math rendering, diagrams, and cross-venue search.

# Rounding in Preconditioner Space: Redesigning 4-bit AdamW Optimizer-State Quantization

**Conference**: ICLR 2027  
**arXiv**: [2610.12444](https://arxiv.org/abs/2610.12444)  
**OpenReview**: [https://openreview.net/forum?id=Cb794G8ZzP](https://openreview.net/forum?id=Cb794G8ZzP)  
**Code**: [https://github.com/nubank/adamw4bit](https://github.com/nubank/adamw4bit)  
**Area**: Optimization & Theory  
**Keywords**: AdamW, optimizer-state quantization, preconditioner-space rounding, stochastic rounding, 4-bit quantization  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz/](https://en.papernotes.org/ICLR2027/optimization/rounding_in_preconditioner_space_redesigning_4-bit_adamw_optimizer-state_quantiz/)  

## TL;DR
This paper redesigns 4-bit AdamW optimizer-state quantization around the choice of rounding space—proposing zero-inclusive preconditioner-space stochastic rounding (ZIP-SR) and zero-excluding EDEN block calibration (ZE-EDEN), paired with NF4 first moments and targeted late-stage LM-head stochastic rounding—reducing TorchAO 4-bit AdamW's validation-loss gap to 32-bit AdamW by up to 70.1% across 130M–2.7B pretraining runs.

## Background & Motivation
In large-scale neural network training, AdamW stores FP32 first- and second-moment buffers that consume 8 bytes per parameter, creating a major persistent memory bottleneck. Block-wise dynamic quantization enabled practical 8-bit and 4-bit optimizers in bitsandbytes and TorchAO. When extending quantization to 4 bits, Li et al. (2023) identified the zero-point failure: rounding a small positive second-moment value to zero leaves only the tiny stabilizer $\epsilon$ in the update denominator, triggering an oversized parameter step. To prevent this failure, TorchAO 4-bit AdamW and subsequent 4-bit methods uniformly exclude zero from the second-moment codebook—typically adopting a strictly positive linear grid (Lin4-NZ) with a fixed positive floor.

This convention exposes a fundamental tension. Excluding zero avoids update explosions, but its positive floor inflates small second-moment entries and systematically suppresses the large-preconditioner tail. Conversely, retaining zero under conventional state-space rounding—whether round-to-nearest (State-RTN) or unbiased state-space stochastic rounding (State-SR)—still breaks down because AdamW transforms the second moment nonlinearly through $h_t(v) = (\sqrt{v/(1-\beta_2^t)} + \epsilon)^{-1}$: even zero-mean error in state space produces a next-step preconditioner bias that diverges as $\Theta(\epsilon^{-1})$. Meanwhile, for the first moment, TorchAO's signed dynamic codebook (SDyn4) allocates too many levels to low-density regions near zero, and during the cooldown phase of 2.7B-scale pretraining, deterministic rounding (RTN) of the LM-head first moment accumulates a persistent inward radial bias that drives gradient explosion and terminal loss divergence.

This paper shifts the design criterion from minimizing state-space reconstruction error to controlling how stored states perturb subsequent adaptive updates. **Core idea: move second-moment rounding decisions into preconditioner space (or calibrate a zero-excluding codebook's block scale to restore the suppressed preconditioner tail), and pair this with an NF4 first-moment codebook plus targeted stochastic rounding on the LM-head first moment during the final 10% of training, matching TorchAO's exact persistent memory footprint while closely tracking 32-bit AdamW.**

## Method

### Overall Architecture
Following AdamW's update-before-storage convention, each step computes the working moments $\tilde{\mathbf{m}}_t$ and $\tilde{\mathbf{v}}_t$ from previously decoded 4-bit states and the current gradient, applies the parameter update, and then compresses both working moments back into packed 4-bit buffers using blocks of 128 elements. The paper develops two complementary second-moment routes—zero-inclusive ZIP-SR and zero-excluding ZE-EDEN—and pairs both with a shared first-moment recipe combining NF4 and late-stage LM-head stochastic rounding, requiring zero additional per-parameter storage over TorchAO 4-bit AdamW.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current gradient + decoded states<br/>Compute working moments & update weights"] --> B["Second-moment 4-bit write-back"]
    A --> C["First-moment 4-bit write-back"]
    B -->|Zero-inclusive route| D["Preconditioner-Space Stochastic Rounding (ZIP-SR)<br/>Dyn4 codebook + Update-SR"]
    B -->|Zero-excluding route| E["Zero-Excluding Codebook & EDEN Calibration (ZE-EDEN)<br/>Dyn4-NZ + State-RTN + EDEN block scale"]
    C --> F["NF4 First-Moment Codebook<br/>Default NF4-RTN"]
    F -->|Final 10% of steps<br/>LM-head only| G["Targeted Late-Stage LM-Head SR<br/>Switch to NF4-SR"]
    D --> H["Packed 4-bit state storage<br/>1.0625 B/param (7.53x compression)"]
    E --> H
    F -->|Non-LM-head or first 90% steps| H
    G --> H
```

### Key Designs

**1. Preconditioner-Space Stochastic Rounding (ZIP-SR): eliminating zero-point failure without removing zero**

Conventional quantizers choose between adjacent second-moment levels $0 \le a < b$ in state space $v$. Even unbiased State-SR selects zero with probability $1 - \tilde{v}_t/b = \Theta(1)$ inside the zero-adjacent cell $(0, b)$. Proposition 1 proves that as $\epsilon \downarrow 0$ with $|g_{t+1}| = \mathcal{O}(\epsilon)$, any quantizer over $\{0, b\}$ maintains bounded next-step preconditioner bias $\Delta_r$ if and only if its zero-write probability satisfies $\mathbb{P}(Q(\tilde{v}_t)=0) = \mathcal{O}(\epsilon)$; thus both State-RTN and State-SR incur a $+\Theta(\epsilon^{-1})$ preconditioner blow-up.

ZIP-SR keeps the zero-inclusive dynamic-exponent codebook (Dyn4) intact but changes the rounding coordinate to the current-step preconditioner map $h_t(v) = (\sqrt{v/(1-\beta_2^t)} + \epsilon)^{-1}$. For any $\tilde{v}_t \in (a, b)$, Update-SR assigns the lower-endpoint probability via linear interpolation in preconditioner space:

$$\mathbb{P}\big(Q_{h_t, \mathrm{SR}}(\tilde{v}_t) = a\big) = \frac{h_t(\tilde{v}_t) - h_t(b)}{h_t(a) - h_t(b)}$$

When $a = 0$, this probability automatically shrinks to $\Theta(\epsilon)$, keeping the current-step preconditioner unbiased while concavity of $r_{t+1} \circ h_t^{-1}$ guarantees via Jensen's inequality that the expected next-step preconditioner lies strictly between the positive-floor value $r_{t+1}(b)$ and the unquantized value $r_{t+1}(\tilde{v}_t)$. Compared with a zero-excluding quantizer at the same floor $b$, Update-SR strictly reduces absolute preconditioner bias without overshooting. Proposition 2 further demonstrates a qualitative separation on a 1D quadratic: State-RTN settles into a nonzero two-cycle and State-SR becomes locally expansive near the optimum, whereas preconditioner-space rounding remains locally contractive and converges geometrically.

**2. Zero-Excluding Codebook & EDEN Calibration (ZE-EDEN): compensating for positive-floor distortion at zero memory cost**

As a complementary route, ZE-EDEN excludes zero by dropping 0 from Dyn4 to form the 15-level Dyn4-NZ codebook (normalized floor $0.00325$), ruling out zero-point failure by construction. However, forcing small second-moment coordinates up to the decoded floor $0.00325 s$ truncates the high-preconditioner tail, especially in embedding and LM-head tensors.

ZE-EDEN applies a guarded EDEN-inspired block calibration (Vargaftik et al., 2022) to each uncalibrated decoded block $Q(\mathbf{x})$ and absorbs the scalar factor $c_\tau$ directly into the existing FP32 block scale $s$:

$$\widetilde{\mathbf{x}} = c_\tau Q(\mathbf{x}), \qquad c_\tau = \frac{\|\mathbf{x}\|_2^2}{\max\{\langle \mathbf{x}, Q(\mathbf{x}) \rangle, \tau s^2\}}$$

with safeguard $\tau = 10^{-12}$. Whenever the positive floor inflates small entries so that $\langle \mathbf{x}, Q(\mathbf{x}) \rangle > \|\mathbf{x}\|_2^2$, the calibration factor satisfies $c_\tau < 1$, lowering the block's effective scale and floor to partially restore the suppressed large-preconditioner tail. On all-zero blocks, $c_\tau = 0$ also ensures exact zero reconstruction.

**3. NF4 First-Moment Codebook: aligning reconstruction levels with high-density momentum mass**

For a fixed preconditioner, the first moment enters AdamW linearly, making codebook fit a direct driver of update fidelity. Empirical histograms of block-normalized FP32 first moments during 834M pretraining reveal that both TorchAO's SDyn4 and bitsandbytes FP4 waste several levels on narrow, low-probability cells near zero—and SDyn4 is sign-asymmetric, reaching only $-0.8875$ on the negative side.

Replacing SDyn4 with 4-bit NormalFloat (NF4), constructed from standard normal quantiles with an exact zero, spreads reconstruction levels across the high-density bulk and cuts mean squared reconstruction error from $2.495 \times 10^{-3}$ (SDyn4) and $1.739 \times 10^{-3}$ (FP4) down to $1.056 \times 10^{-3}$. In the 834M component attribution study, switching the first moment to NF4 yields the single largest stepwise reduction in validation-loss gap (33.7%).

**4. Targeted Late-Stage LM-Head SR: preventing cooldown collapse from directional radial bias**

Although NF4-RTN is stable below 1B parameters, GPT-style 2.7B pretraining under NF4-RTN diverges sharply during learning-rate cooldown. Matched checkpoint interventions branched from step 97,831 isolate this failure specifically to deterministic rounding of the LM-head first moment: keeping all other layers in NF4-RTN while moving only the LM-head to FP32 or NF4-SR fully restores stability, whereas quantizing only the LM-head with NF4-RTN reproduces the collapse.

Crucially, magnitude-based metrics fail to explain the instability—NF4-SR actually incurs larger per-write RMS error (14.75% vs. 9.21%) and larger accumulated shadow-state error (32.18% vs. 20.95%) than NF4-RTN. Instead, the paper diagnoses directional distortion via the radial bias of the LM-head first moment:

$$b_{\mathrm{rad}}(\tilde{\mathbf{m}}_t) = \frac{\langle Q(\tilde{\mathbf{m}}_t) - \tilde{\mathbf{m}}_t, \tilde{\mathbf{m}}_t \rangle}{\|\tilde{\mathbf{m}}_t\|_2^2}$$

Under NF4-RTN, $b_{\mathrm{rad}}$ stays persistently negative during cooldown, compounding through the EMA recurrence until pre-clipping LM-head gradient norms spike to 2.044 (versus below 0.388 under NF4-SR). Because NF4 spans $[-1, 1]$ without clipping, coordinate-wise SR has zero conditional expected radial bias. Both final recipes therefore default to NF4-RTN everywhere and switch only the LM-head first moment to NF4-SR for the final 10% of training.

### Loss & Training
All 4-bit methods share TorchAO's exact tensor eligibility rule (moment tensors with at least 4,096 elements and size divisible by 128 are quantized; normalization layers remain in FP32) and use block size $B=128$ with one FP32 scale per block. Eligible tensors consume $1.0625$ bytes per parameter for both moments versus 8 bytes in FP32 ($7.53\times$ compression), saving roughly 19.2 GB in 2.7B pretraining and 21–56 GB in 3B–8B full-parameter SFT. Pretraining runs on FineWeb-Edu at 20 tokens per parameter with BF16 compute, FP32 master weights, AdamW $(\beta_1, \beta_2)=(0.9, 0.95)$, $\epsilon=10^{-8}$, gradient clipping 1.0, weight decay 0.1, and a warmup-stable-decay (WSD) schedule (10% linear warmup, 80% constant, 10% $1-\sqrt{u}$ cooldown). Full-parameter SFT trains for one epoch on 50,000 Tulu-3 examples with peak LR $10^{-5}$ and zero weight decay.

## Key Experimental Results

### Main Results
Table 1 summarizes three-seed pretraining validation-loss gaps relative to matched 32-bit AdamW runs on FineWeb-Edu. Both ZIP-SR and ZE-EDEN shrink TorchAO's gap at every model size and avoid TorchAO's terminal 2.7B divergence (even at the 95%-token checkpoint prior to divergence, TorchAO's gap was +0.0754 versus +0.0471 for ZE-EDEN and +0.0286 for ZIP-SR, corresponding to 37.6% and 62.1% reductions).

| Family | Size | 32-bit Val. Loss | TorchAO 4-bit Gap | ZE-EDEN Gap | ZIP-SR Gap | Best Reduction vs. TorchAO |
|--------|------|------------------|-------------------|-------------|------------|----------------------------|
| GPT-style | 162M | 3.1335 (0.0016) | +0.0290 (0.0028) | +0.0200 (0.0021) | **+0.0195** (0.0020) | 32.8% |
| GPT-style | 405M | 2.8197 (0.0008) | +0.0254 (0.0015) | **+0.0167** (0.0007) | +0.0180 (0.0005) | 34.3% |
| GPT-style | 1.4B | 2.5186 (0.0012) | +0.0521 (0.0048) | +0.0184 (0.0010) | **+0.0156** (0.0026) | 70.1% |
| GPT-style | 2.7B | 2.4044 (0.0019) | +1.5435† (0.1437) | +0.0535 (0.0024) | **+0.0343** (0.0027) | — (TorchAO diverges) |
| Llama-style | 130M | 2.6974 (0.0027) | +0.0205 (0.0015) | +0.0177 (0.0009) | **+0.0171** (0.0003) | 16.6% |
| Llama-style | 350M | 2.4054 (0.0014) | +0.0290 (0.0014) | **+0.0135** (0.0013) | **+0.0135** (0.0007) | 53.4% |
| Llama-style | 1.1B | 2.1467 (0.0002) | +0.0486 (0.0029) | +0.0226 (0.0026) | **+0.0198** (0.0003) | 59.3% |

Table 2 reports five-seed full-parameter SFT results on Tulu-3 (4-bit rows show mean paired differences relative to 32-bit AdamW). Both proposed recipes achieve lower validation loss than TorchAO, with ZE-EDEN matching or slightly improving upon 32-bit validation loss while keeping downstream benchmark accuracy close to 32-bit.

| Model | Config | Tulu Val. Loss ↓ | MMLU ↑ | GSM8K ↑ | HumanEval ↑ | IFEval strict ↑ |
|-------|--------|------------------|--------|---------|-------------|-----------------|
| Qwen3-8B-Base | 32-bit AdamW | 0.55135 (0.00010) | 78.5 (0.2) | 82.8 (0.6) | 72.6 (0.4) | 49.5 (2.1) |
| Qwen3-8B-Base | TorchAO 4-bit | +0.00060 (0.00009) | 0.0 (0.1) | +0.2 (1.1) | -0.1 (1.2) | +0.6 (1.8) |
| Qwen3-8B-Base | ZE-EDEN 4-bit | **-0.00003** (0.00014) | +0.1 (0.1) | +0.2 (0.9) | +1.1 (1.3) | -0.1 (2.4) |
| Qwen3-8B-Base | ZIP-SR 4-bit | +0.00042 (0.00016) | +0.1 (0.2) | +0.6 (0.6) | +0.5 (2.0) | -0.1 (1.9) |
| Llama-3.2-3B | 32-bit AdamW | 0.73255 (0.00044) | 52.0 (2.0) | 34.6 (1.2) | 33.4 (1.8) | 37.4 (1.9) |
| Llama-3.2-3B | TorchAO 4-bit | +0.00175 (0.00012) | +1.4 (1.5) | +0.4 (1.6) | +0.6 (1.4) | +0.4 (1.2) |
| Llama-3.2-3B | ZE-EDEN 4-bit | **-0.00035** (0.00016) | -0.4 (1.7) | -0.2 (1.5) | 0.0 (1.5) | +0.4 (2.4) |
| Llama-3.2-3B | ZIP-SR 4-bit | +0.00089 (0.00012) | +0.4 (1.1) | -0.4 (0.8) | 0.0 (1.4) | +0.2 (1.3) |

### Ablation Study
Table 3 details the stepwise component attribution on GPT-style 834M (RTN used for first moments throughout):

| Step | Config | First Moment | Second Moment | Rule | EDEN | Gap vs. 32-bit | Gain vs. Parent |
|------|--------|--------------|---------------|------|------|----------------|-----------------|
| 0 | TorchAO 4-bit | SDyn4 | Lin4-NZ | State-RTN | × | 0.0246 | — |
| 1 | Dyn4-NZ control | SDyn4 | Dyn4-NZ | State-RTN | × | 0.0312 | -26.9% (worse) |
| 2 | NF4 first moment | NF4 | Dyn4-NZ | State-RTN | × | 0.0207 | +33.7% |
| 3a | ZE-EDEN | NF4 | Dyn4-NZ | State-RTN | ✓ | 0.0177 | +14.7% (vs. Step 2) |
| 3b | ZIP-SR | NF4 | Dyn4 | Update-SR | × | 0.0140 | +32.5% (vs. Step 2) |

Table 4 isolates the late-training instability on GPT-style 2.7B via matched checkpoint continuations from step 97,831 (second moment fixed to Dyn4 Update-SR):

| LM-head $\mathbf{m}_t$ | Non-head $\mathbf{m}_t$ | Final Train Loss | Final Val. Loss | Note |
|------------------------|-------------------------|------------------|-----------------|------|
| FP32 | NF4-RTN | 2.392 | 2.440 | stable trajectory |
| NF4-RTN | FP32 | 2.529 | 2.579 | reproduces cooldown collapse |
| NF4-SR | FP32 | 2.391 | 2.440 | fully restores stability |

### Key Findings
- **Codebook swaps alone can hurt without preconditioner-aware fixes**: Replacing Lin4-NZ with Dyn4-NZ alone degrades the 834M gap by 26.9%. Switching the first moment to NF4 provides the largest single reduction (33.7%), and adding EDEN (14.7% further gain; 28.2% total vs. TorchAO) or switching to Dyn4 + Update-SR (32.5% further gain; 43.2% total) delivers the full improvement.
- **Complementary strengths across regimes**: ZIP-SR achieves the smallest gap in 5 of 7 pretraining settings (and ties in a 6th), with especially wide margins at 1.4B and 2.7B, whereas ZE-EDEN consistently attains the lowest validation loss in full-parameter SFT.
- **Schedule robustness**: Under cosine learning-rate decay on GPT-style 834M (seed 42, 32-bit loss 2.6274), the same ordering holds: TorchAO (+0.0280) > ZE-EDEN (+0.0147) > ZIP-SR (+0.0111).
- **Magnitude errors miss recurrent instability**: In the 2.7B LM-head diagnostics, NF4-SR has worse instantaneous RMS error (14.75% vs. 9.21%) and shadow-state error (32.18% vs. 20.95%) than NF4-RTN yet prevents gradient explosion, showing that eliminating persistent directional bias matters more than minimizing per-step L2 error in recurrent EMAs.

## Highlights & Insights
- **Preconditioner-space rounding overturns the zero-exclusion dogma**: Since Li et al. (2023), 4-bit AdamW designs have treated excluding zero as mandatory; this paper proves both theoretically and empirically that zero-point failure stems from state-space rounding, and changing the rounding coordinate alone drives zero-write probability to $\Theta(\epsilon)$.
- **Update-aligned quantization as a unifying principle**: From Update-SR on $h_t(v)$ and EDEN tail restoration to diagnosing LM-head divergence via radial bias $b_{\mathrm{rad}}$, every design targets optimization dynamics rather than state reconstruction. This principle transfers naturally to other low-bit adaptive optimizers such as 4-bit Muon, Shampoo, or Adafactor.
- **Strict memory discipline**: Neither ZIP-SR nor ZE-EDEN adds per-parameter state—ZE-EDEN folds $c_\tau$ into the existing FP32 block scale, and LM-head SR activates only during the final 10% of steps—achieving up to 70% gap reduction at the exact 1.0625 B/param footprint of TorchAO.

## Limitations & Future Work
- **Local and stylized theoretical guarantees**: Propositions 1 and 2 analyze conditional one-step preconditioner bias and a 1D quadratic toy problem rather than end-to-end convergence for quantized AdamW on general non-convex objectives.
- **Unresolved origin of late-stage directional bias**: While negative radial bias in the LM-head first moment cleanly predicts the 2.7B cooldown instability, why it emerges specifically during learning-rate decay and at larger scales remains an open question.
- **Missing wall-clock throughput and sub-4-bit exploration**: The paper quantifies persistent memory savings thoroughly but does not benchmark step-time or kernel overhead of Update-SR (square-root and RNG calls) or EDEN (extra block inner products) against TorchAO and FP32 AdamW; scaling beyond 2.7B / 20x Chinchilla tokens and pushing below 4 bits remain future work.

## Related Work & Insights
- **vs Li et al. (2023) / TorchAO 4-bit AdamW**: TorchAO uses SDyn4 for $\mathbf{m}_t$ and zero-excluding Lin4-NZ with state-space RTN for $\mathbf{v}_t$; this work shows zero can be safely retained via preconditioner-space SR (ZIP-SR) or compensated via Dyn4-NZ + EDEN (ZE-EDEN), substantially narrowing the gap to 32-bit AdamW across all tested scales.
- **vs SOLO (Xu et al., 2025) / FlashOptim (Gonzalez Ortiz et al., 2026)**: SOLO uses logarithmic-coordinate SR for EMA dynamics and FlashOptim applies square-root companding prior to 8-bit quantization; this paper keeps the decoded 4-bit codebook fixed and rounds directly in AdamW's exact preconditioner coordinate $h_t(v)$ (including $\epsilon$ and bias correction), cleanly controlling the $\Theta(\epsilon)$ zero-write rate.
- **vs Q-Adam-mini (Han et al., 2025)**: Q-Adam-mini applies stochastic rounding to embedding-layer momentum to prevent weight-norm explosion; this work pinpoints large-scale cooldown divergence to persistent negative radial bias in the LM-head first moment and fixes it with a minimal final-10% SR switch.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Reframing 4-bit optimizer quantization around rounding space cleanly overturns the zero-exclusion consensus with sharp theoretical grounding.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers multi-seed GPT/Llama pretraining (130M–2.7B), 3B/8B SFT, component attributions, and checkpoint interventions; wall-clock throughput benchmarks would make it complete.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive progression from theoretical diagnosis to controlled ablations and end-to-end validation, with rigorous appendix proofs.
- Value: ⭐⭐⭐⭐⭐ Drop-in 7.53x optimizer-state compression with zero extra memory overhead and open-source PyTorch code, immediately useful for LLM pretraining and full-parameter SFT.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives](on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_.md)
- [\[ICLR 2027\] Traversing the solution space of neural networks with Hessian Null Space Continuation](traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu.md)
- [\[ICLR 2027\] A Banach-Space Theory of Markovian Halpern Iteration for Non-Expansive Maps](a_banach-space_theory_of_markovian_halpern_iteration_for_non-expansive_maps.md)
- [\[NeurIPS 2025\] The Implicit Bias of Structured State Space Models Can Be Poisoned With Clean Labels](../../NeurIPS2025/optimization/the_implicit_bias_of_structured_state_space_models_can_be_poisoned_with_clean_la.md)
- [\[NeurIPS 2026\] Pion: A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation](../../NeurIPS2026/optimization/pion_a_spectrum-preserving_optimizer_via_orthogonal_equivalence_transformation.md)

</div>

<!-- RELATED:END -->
