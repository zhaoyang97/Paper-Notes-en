---
title: >-
  [Paper Note] Broken Symmetry in BF16 Attention: Why FlashAttention Gradients Blow Up Late in Training
description: >-
  [ICLR 2027][Pretraining][FlashAttention] Traces late-training BF16 FlashAttention-3 gradient blow-ups to a broken zero-sum conservation law in the score-gradient cast, and introduces GProj to restore FP32-level gradient accuracy and training loss at 4.7% step overhead.
tags:
  - ICLR 2027
  - Pretraining
  - FlashAttention
  - BF16 Training
  - Gauge Projection
date: 2026-12-19
content_hash: 3577d5d0c775b787
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_pretraining/broken_symmetry_in_bf16_attention_why_flashattention_gradients_blow_up_late_in_t/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_pretraining/broken_symmetry_in_bf16_attention_why_flashattention_gradients_blow_up_late_in_t/) for clean math rendering, diagrams, and cross-venue search.

# Broken Symmetry in BF16 Attention: Why FlashAttention Gradients Blow Up Late in Training

**Conference**: ICLR 2027  
**arXiv**: [2609.34272](https://arxiv.org/abs/2609.34272)  
**OpenReview**: [https://openreview.net/forum?id=LJvGaCWmFh](https://openreview.net/forum?id=LJvGaCWmFh)  
**Area**: Pretraining  
**Keywords**: FlashAttention, BF16 training stability, gauge projection, attention backward, numerical precision  
**Web**: [https://en.papernotes.org/ICLR2027/llm_pretraining/broken_symmetry_in_bf16_attention_why_flashattention_gradients_blow_up_late_in_t/](https://en.papernotes.org/ICLR2027/llm_pretraining/broken_symmetry_in_bf16_attention_why_flashattention_gradients_blow_up_late_in_t/)  

## TL;DR
This paper traces a silent thousandfold late-training gradient blow-up in BF16 FlashAttention-3 to a broken zero-sum conservation law caused by casting the softmax score gradient to BF16, and proposes GProj (gauge projection) to restore translation invariance and FP32-level gradient accuracy and final loss at only 4.7% step overhead.

## Background & Motivation
BF16 mixed-precision arithmetic and fused attention kernels such as FlashAttention-3 (FA3) are standard in large-scale pretraining. These kernels are typically validated once against a higher-precision reference on random, well-conditioned inputs and then trusted across trillions of tokens. Yet when the authors pretrain a 450M-parameter transformer on 50B tokens with FA3, training proceeds smoothly for 25B tokens before the gradient norm grows a thousandfold and the loss ends 0.2 nats above FP32 attention, all without a single NaN or overflow. Freezing the checkpoint at 33.6B tokens with bitwise-identical forward activations and recomputing only the attention backward of the two affected layers (layers 5 and 11) in FP32 removes nearly all excess gradient, localizing the fault directly to numerical error in the attention backward pass rather than the architecture or optimizer.

One part of this failure (Channel 1) is already known: FA3 merges scaling and row-maximum subtraction into a single fused multiply-add (FMA) in the forward softmax, so the largest score no longer maps exactly to zero. This corrupts the saved BF16 output $O$ and biases the backward row statistic $D = u^\top \widehat{o}$. Fixing the forward by subtracting the row maximum before scaling (FA3-SBS) stops the thousandfold norm blow-up, but it is not enough: the query gradients of affected layers remain wrong by over 200%, and training still drives their attention logits to $4\text{--}5\times 10^4$ versus under 10 under accurate gradients. The residual error comes from a second channel that no forward repair can touch. Exact attention obeys key-translation symmetry through a conservation law—each row of the softmax score gradient sums to zero—which cancels any common key offset. Casting the score gradient to BF16 before multiplying by the keys leaves a nonzero row mass $\rho \neq 0$, leaking a spurious term proportional to the mean key $\mu_k$ into the gradient. Late in training, as keys grow large and attention sharpens toward one-hot, the true gradient shrinks toward zero while this leak overwhelms the signal by orders of magnitude.

Existing remedies—FMA fixes, FP32 saved outputs, dynamic softmax shifting, or key smoothing (SageBwd)—either target only the forward pass or shrink $\mu_k$ without removing the nonzero row mass $\rho$. The authors instead restore the conservation law directly after the BF16 cast. **Core idea: introduce GProj (gauge projection), which measures the actual row mass $\rho$ of the cast BF16 score gradient and mass $m$ of the BF16 probabilities, then applies two rank-one corrections per row with $\lambda = \rho / m$—one inside the existing backward pass for $dQ$ and one in a second pass for $dK$—restoring FP32-level gradient fidelity without changing the saved forward state.**

## Method

### Overall Architecture
GProj targets BF16 FlashAttention-3 on Hopper GPUs while keeping BF16 matrix products, FP32 accumulators, and the standard BF16 saved output $O$ and FP32 log-sum-exp (LSE), storing no quadratic $O(N^2)$ buffers. The pipeline consists of three stages: a subtract-before-scale forward pass (FA3-SBS) removes Channel 1 saved-output error; Pass 1 of the backward pass accumulates the row masses of the cast score gradient $t$ and BF16 probabilities $r$ alongside $rK$ to apply the rank-one projection to $dQ$ while keeping the FP32 $dK$ accumulator; and a lightweight Pass 2 reuses the finalized per-row projection ratios $\lambda$ to subtract the rank-one leak from the FP32 $dK$ accumulator before casting to BF16.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Inputs: BF16 Q, K, V, dO<br/>and FP32 LSE"] --> B["Subtract-Before-Scale Forward (FA3-SBS)<br/>Explicitly round row-max subtraction before scaling"]
    B --> C["Operand-Mass Gauge Projection<br/>Pass 1 tracks ρ and m, applies rank-one dQ fix"]
    C --> D["Second-Pass Key Gradient Correction<br/>Reuses ρ/m and FP32 dK acc to remove dK leak"]
    D --> E["Outputs: BF16 dQ, dK, dV"]
```

### Key Designs

**1. Subtract-Before-Scale Forward (FA3-SBS): eliminating FMA cancellation in the saved output**

Native FA3 computes the softmax exponential argument via a single `fma(x, a, -round(m * a))`, which does not round the product separately and can leave a nonzero exponent even at the row maximum. Combined with a BF16 value-product weight and an FP32 denominator, this perturbs the saved output $\widehat{o}$ and introduces an error $e_\delta$ into $\widehat{\delta} = u^\top \widehat{o}$, injecting a query-gradient bias $E_\delta = -\alpha e_\delta \mu_k$.

GProj retains the one-line FA3-SBS forward fix: subtract the unscaled row maximum $x_{i,\max}$ in FP32 with explicit rounding before multiplying by $\alpha \log_2 e$. This restores exact one-key identities ($o_0 = v_0$) across all prescribed test cases and removes Channel 1 before the backward pass begins, ensuring accurate pre-cast centering.

**2. Operand-Mass Gauge Projection: restoring the zero-sum law after the BF16 cast for $dQ$**

Even with an exact forward pass, FA3 casts the score gradient $g$ to BF16 ($t$) before contracting with $K$. Rounding breaks $\mathbf{1}^\top g = 0$, leaving row mass $\rho = \sum_j t_j \neq 0$ and splitting the contraction error into an ordinary centered rounding term plus a mean-key leak $\alpha \rho \mu_k$. When late training produces large keys and near one-hot attention, the true gradient vanishes while the leak grows linearly with $\|\mu_k\|/\sigma_k$, a failure that no forward fix or key-centering heuristic can eliminate.

GProj projects the cast operand $t$ onto the zero-sum subspace along the kernel's actual BF16 probabilities $r = \mathrm{BF16}(P)$ as $t^\perp = t - \lambda r$. Crucially, the multiplier divides by the actual BF16 probability mass $m = \sum_j r_j$ ($\lambda = \rho / m$) rather than assuming $m = 1$, because BF16 probabilities do not necessarily sum to one and using $\lambda = \rho$ leaves a residual leak $\rho(1 - m)$. By linearity, $t^\perp$ is never materialized; Pass 1 accumulates $rK$, $\rho$, and $m$ on the fly and applies one FP32 rank-one correction before casting $dQ$ to BF16:

$$dQ = \alpha\big(tK - \lambda \odot (rK)\big), \qquad \lambda = \frac{\rho}{m}$$

Because the exact score gradient already satisfies $\mathbf{1}^\top g = 0$, the projection $\Pi_r = I - r\mathbf{1}^\top / m$ leaves $g$ untouched and removes only the row mass of the cast error $e = t - g$. Under a perfect forward, this tightens the query-gradient error bound to $|\alpha| u_b \sigma_k \sigma_a$, completely independent of $\mu_k$ and invariant to common key translations.

**3. Second-Pass Key Gradient Correction: removing the $dK$ leak once per-row $\lambda$ is known**

The key gradient $dK = \alpha t^\top Q$ contracts the same cast operand along queries and inherits its row-mass error, requiring the ideal correction $dK = \alpha\big(t^\top Q - r^\top(\lambda \odot Q)\big)$. However, FlashAttention accumulates $dK$ per key tile across all attending query rows, whereas each row's $\lambda_i = \rho_i / m_i$ is only known after that query row finishes traversing every key tile.

GProj therefore keeps Pass 1's native key accumulator $dK^{\mathrm{acc}}$ in FP32 rather than casting it immediately, and launches a second pass over the tiles. Pass 2 recomputes BF16 probabilities $\widetilde{r}$, reads the stored $\rho_i$ and $m_i$ to form $\lambda_i$, accumulates $C = \sum \widetilde{r}^\top \mathrm{BF16}(\lambda \odot Q)$, and subtracts it from $dK^{\mathrm{acc}}$ in FP32 before the final BF16 cast. This avoids an extra rounding step and leaves $O$, $dQ$, and $dV$ byte-identical; despite minor discrepancies from recomputing $\widetilde{r}$ and casting $\lambda_i q_i$, it lowers median $dK$ error from 13.3% to 0.371%, matching FP32 attention.

### A Worked Example
A four-key analytic witness with an exact forward pass (Section 3.4 and Appendix A) illustrates Channel 2 and GProj concretely. Set $q = 0$, $\alpha = 1/8$, upstream derivative $u = (1, 1)$, and $\eta = 3/1024$, with four keys $k_j = (65536, j - 1)$ for $j \in \{1, 2, 3, 4\}$ and values $(4, 4\eta)$, $(-4, 0)$, $(-4\eta, 0)$, $(0, 0)$. Every input and forward quantity is exact in BF16: attention is uniform ($p_j = 1/4$), $o = (-\eta, \eta)$, $u^\top o = 0$ exactly, and the exact score gradient is $g = (1 + \eta, -1, -\eta, 0)$. Because all four keys share the same first coordinate $65536$, the exact first coordinate of $G_Q$ is strictly $0$.

When $g$ is cast to BF16, $1 + 3/1024$ rounds to $1$ while the remaining entries are exact, giving $t = (1, -1, -\eta, 0)$ with row mass $\rho = -\eta = -3/1024$. Contracting $\alpha \sum_j t_j k_j$ directly yields $(1/8) \cdot (-3/1024) \cdot 65536 = -24$ in the first coordinate instead of $0$, despite an exact forward pass and saved output. GProj computes $r = (1/4, 1/4, 1/4, 1/4)$, $m = 1$, and $\lambda = \rho / m = -\eta$, subtracting the $-24$ leak via $\alpha \lambda \sum_j r_j k_j$ and returning exactly $0$.

## Key Experimental Results

### Main Results
Median full-tensor relative $L_2$ errors (%) against an FP64 reference across eight attention inputs captured from layers 5 and 11 (23.1B and 33.6B tokens) of the 450M FA3 run (FA3-SBS, GProj-Q, and GProj share byte-identical forward outputs):

| Method | $dQ$ Error (%) | $dK$ Error (%) | $dV$ Error (%) | Note |
|--------|----------------|----------------|----------------|------|
| FA3 | 773 | 85.6 | 0.369 | Native BF16 kernel; both channels active |
| QY-shift (source-faithful) | 1307 | 264 | 80.5 | Dynamic shift underflows at large logits |
| FA3-SBS | 219 | 13.3 | 0.334 | Fixes Channel 1 only; $dQ$ still >2x wrong |
| GProj-Q | 0.342 | 13.3 | 0.334 | Query correction only; $O, dK, dV$ unchanged |
| GProj | **0.342** | **0.371** | 0.334 | Full two-pass projection; matches FP32 |
| FP32 attention (eager) | 0.384 | 0.371 | 0.165 | BF16 interface, FP32 recomputed reference |
| FP32 attention (fused) | 0.385 | 0.371 | 0.165 | Fused FP32 baseline |

Matched from-scratch 50.0B-token training of the 450M Full-AttnRes model (16 H200 GPUs, identical seed and data order) and single-step timing (1 H200, sequence length 4096):

| Attention Variant | Final 0.84B Loss | Final Median gnorm | First gnorm > 10 | 33.6B L5/L11 Logit Scale | Step Time vs. FA3 |
|-------------------|------------------|--------------------|------------------|--------------------------|-------------------|
| FA3 | 1.866 | 30.705 | 29.9B | 12,843 / 51,057 | +0.00% (227.4 ms) |
| Key smoothing | 1.903 | 233.384 | 33.2B | 10,905 / 17,272 | — |
| FA3-SBS | 1.679 | 0.112 | never | 39,205 / 49,158 | — |
| GProj | **1.665** | **0.087** | **never** | **8 / 7** | **+4.73%** (238.1 ms) |
| FP32 attention (fused) | 1.665 | 0.097 | never | 7 / 7 | +33.43% (308.3 ms) |
| FP32 attention (eager) | 1.665 | 0.097 | never | 7 / 7 | +216.43% (719.4 ms) |

### Ablation Study
Performance across the 58-case synthetic numerical suite (common key shifts, packed/unequal layouts, singletons, tile boundaries, tiny upstream gradients, 4096-token sequences) and fixed-operand backend comparison:

| Config / Backend | Synthetic $dQ$ Med / Max (%) | Synthetic $dK$ Med / Max (%) | Real-Capture $dQ$ / $dK$ Med Ratio | Note |
|------------------|------------------------------|------------------------------|------------------------------------|------|
| FA3 | 0.2601 / 4794.33 | 0.2537 / 4.1051 | 7.729 / 0.8555 | 6/96 one-key violations; linear shift error |
| FA3-SBS | 0.2601 / 4794.53 | 0.2535 / 4.1050 | 2.187 / 0.1327 | Fixes one-key violations; keeps Channel 2 leak |
| GProj | **0.2238 / 2.4938** | **0.2219 / 2.7565** | **0.0034 / 0.0037** | Passes 60/60; 4 orders lower zero-coord error |
| FA2 (2.8.3.post1) | — | — | 7.729 / 0.8555 | Reproduces FA3 errors & 6/96 violations |
| SDPA cuDNN / flash / efficient | — | — | 2.15–2.22 / 0.127–0.133 | Clean forward like FA3-SBS, Channel 2 remains |

### Key Findings
- **Gradient error itself drives extreme logit growth**: In matched from-scratch runs that differ only in the backward pass, FA3-SBS still drives layers 4, 5, and 11 to logit scales near $5\times 10^4$ (99.6% of layer-11 rows with $p_{\max} > 0.999$) and drifts 0.01–0.02 nats above FP32, whereas GProj and FP32 stay below logit scale 27 with 0% near one-hot rows. This confirms a feedback loop between backward numerical error and logit growth.
- **The Channel 2 defect spans mainstream fused BF16 backends**: FA2 reproduces FA3's exact errors and 6/96 one-key violations, while PyTorch's cuDNN, flash, and efficient SDPA backends match FA3-SBS in the forward yet retain ~2.2x median relative $dQ$ error on late captures.
- **Forward and input-side heuristics fail to prevent late instability**: Key smoothing delays the blow-up by only ~3B tokens (29.9B to 33.2B) because once attention concentrates on a single large key, that key becomes the effective mean; QY-shift's $2r$ dynamic shift triggers exponential underflow into its $10^{-10}$ clamp on large near-tied logits, stalling near loss 2.28–2.30 after a spike at 6.3B tokens.
- **Low runtime cost and zero extra memory**: At 4096 tokens, GProj adds 4.73% to a full training step (versus +33.43% for fused FP32 and +216.43% for eager FP32) with identical 9.191 GiB peak memory and no extra saved forward state.

## Highlights & Insights
- **Diagnosing low-precision kernels via broken conservation laws**: Rather than stopping once the known FMA fix eliminated visible norm spikes, the authors use key-translation symmetry and $\mathbf{1}^\top g = 0$ to expose a second, silent error channel that forward-only repairs cannot reach.
- **Projecting with actual consumed operand mass $\rho/m$**: Measuring the mass $m$ of the BF16 probabilities actually multiplied in the kernel avoids the $\rho(1-m)$ residual left by assuming unit mass, while linearity keeps the correction rank-one with no $O(N^2)$ storage.
- **A transferable auditing recipe for low-precision kernels**: Checking exact algebraic identities directly on the quantized operands a kernel multiplies—and constructing minimal analytic witnesses—generalizes naturally to auditing FP8/FP4 attention, state-space models, and fused normalization kernels.

## Limitations & Future Work
- **Narrow hardware and scale coverage**: The study evaluates BF16 FlashAttention-3 on Hopper GPUs (SM90a) with head dimension 64 and a 450M-parameter model; behavior at larger model scales, head dimension 128, and FP8/FP4 attention remains to be verified.
- **Overhead scales with attention's step share**: The 4.73% step overhead is measured at 4096 tokens; because GProj adds an $rK$ contraction and a second pass for $dK$, relative cost will grow at longer context lengths where attention dominates step time.
- **Unprojected $dV$ and Pass 2 recomputation**: GProj leaves $dV$ to the native kernel (0.334% vs. 0.165% in FP32), and recomputing $\widetilde{r}$ plus casting $\lambda_i q_i$ in Pass 2 means $dQ$ and $dK$ do not share a bitwise-identical effective score operand. Future work can explore tighter fusion for $dK$ and extending gauge projection to sub-BF16 kernels.

## Related Work & Insights
- **vs FA3-SBS / Kimi K3 FP32 outputs / QY-shift**: These remedies target Channel 1 (saved-output error and row reduction $D$), stabilizing surface gradient norms without repairing the broken zero-sum law after the BF16 cast; GProj builds on FA3-SBS to close Channel 2 and prevent silent logit blow-up.
- **vs SageBwd Key Smoothing**: Key smoothing subtracts the mean key before quantization to shrink $\|\mu_k\|$, but leaves the nonzero row mass $\rho$ intact and still destabilizes around 33.2B tokens when attention concentrates on a single key; GProj eliminates $\rho$ directly.
- **vs QK-Norm / Entropy Control / Weight Rescaling**: Architectural and optimizer interventions suppress logit growth by altering model dynamics; this work shows that extreme logit growth can itself be an artifact of kernel gradient error, fixable inside the attention backward without changing the model.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints a subtle, previously unfixed conservation-law violation in BF16 fused attention backward with a clean rank-one projection fix.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Combines tight theory, an analytic witness, 127-document confirmation, multi-backend sweeps, a 60-case synthetic suite, and matched 50B-token from-scratch runs.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear detective-style progression from empirical failure to algebraic root cause and kernel fix, including an honest plain-transformer control.
- Value: ⭐⭐⭐⭐⭐ Addresses a silent numerical hazard in core LLM pretraining infrastructure, achieving FP32-level attention gradient accuracy for under 5% step overhead.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Late-to-Early Training: Enabling LLMs to Learn Late-Stage Knowledge Earlier for Faster and Better Training](../../ICLR2026/llm_pretraining/late-to-early_training_let_llms_learn_earlier_so_faster_and_better.md)
- [\[ICLR 2027\] UltraBERT: Beyond the Limit of BERT Pre-Training](ultrabert_beyond_the_limit_of_bert_pre-training.md)
- [\[ICLR 2027\] Delta-Matching: Closing the Final Gap of Native 8-bit Training for LLMs](delta-matching_closing_the_final_gap_of_native_8-bit_training_for_llms.md)
- [\[ICLR 2027\] Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](latent_taxonomies_how_property_induction_develops_in_language_model_pre-training.md)
- [\[ICLR 2026\] Deconstructing Positional Information: From Attention Logits to Training Biases](../../ICLR2026/llm_pretraining/deconstructing_positional_information_from_attention_logits_to_training_biases.md)

</div>

<!-- RELATED:END -->
