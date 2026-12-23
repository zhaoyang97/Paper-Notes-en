---
title: >-
  [Paper Note] Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization
description: >-
  [ICLR 2027][Model Compression][Weight Averaging] Formulates weight averaging as a lag-noise Pareto trade-off, derives the closed-form LNWA kernel family, and establishes a precision-dependent PTQ error theory explaining strategy ranking reversals across bit-widths.
tags:
  - ICLR 2027
  - Model Compression
  - Weight Averaging
  - Post-Training Quantization
  - LNWA
date: 2026-12-19
content_hash: 79a2036742f4fa1d
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q/) for clean math rendering, diagrams, and cross-venue search.

# Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization

**Conference**: ICLR 2027  
**arXiv**: [2610.05329](https://arxiv.org/abs/2610.05329)  
**OpenReview**: [https://openreview.net/forum?id=GYZUysAiKG](https://openreview.net/forum?id=GYZUysAiKG)  
**Code**: [https://github.com/MOFA-LAB/weight-averaging-for-ptq](https://github.com/MOFA-LAB/weight-averaging-for-ptq)  
**Area**: Model Compression  
**Keywords**: weight averaging, post-training quantization, large language models, lag-noise trade-off, LNWA  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q/](https://en.papernotes.org/ICLR2027/model_compression/understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q/)  

## TL;DR
This paper formalizes weight averaging during LLM pretraining as a Pareto trade-off between temporal lag (retaining optimization progress) and spatial noise (perturbation robustness), derives the closed-form LNWA kernel family, and builds a simplified GPTQ error theory that characterizes both fixed-precision noise tolerance and the precision threshold where the preferred averaging kernel reverses.

## Background & Motivation
Large language models (LLMs) are typically pretrained at high numerical precision but increasingly deployed with low-bit post-training quantization (PTQ) methods such as GPTQ and AWQ to cut memory and inference costs. This precision mismatch creates a sharp transition problem between pretraining and quantization: a model with lower pre-quantization validation loss does not necessarily perform better after quantization. In particular, late-stage learning-rate (LR) decay reduces pretraining loss further, yet tends to push weights into sharper regions that amplify quantization perturbations. Recent empirical studies have shown that keeping a stable learning rate and averaging the last few checkpoints (using uniform LAWA, linear WMA, or exponential EMA) can match LR decay at high precision while delivering stronger PTQ performance.

However, existing evidence for weight averaging at the pretraining-to-quantization handoff remains largely empirical, leaving practitioners without a principled mechanism for kernel selection. This gap makes gains fragile: on OPT-125M, the authors show that linearly weighted WMA outperforms uniformly weighted LAWA under 4-bit PTQ, yet their ranking reverses under 2-bit PTQ. No single fixed averaging kernel dominates across bit-widths, so applying a heuristic strategy blindly risks degrading downstream quantized performance and forces costly trial-and-error.

To resolve this, the paper examines stochastic training trajectories through a mean-plus-fluctuation decomposition: any checkpoint can be split into a shared latent-mean trajectory across random runs and a zero-mean spatial noise term induced by data ordering and mini-batch sampling. Averaging older weights suppresses spatial noise but pulls the model backward along the latent-mean progress direction, creating an unavoidable tension. **Core idea: formulate weight averaging as a lag-noise Pareto trade-off, derive a one-parameter closed-form kernel family (LNWA) tracing its Pareto frontier, and couple it with a simplified GPTQ reconstruction-error model to establish both a finite noise-tolerance threshold $\tau_b$ at fixed precision and a critical bit-width $b_{\mathrm{crit}}$ where the optimal kernel preference flips.**

## Method

### Overall Architecture
Rather than proposing a new quantizer, this work builds an end-to-end theoretical and kernel-selection framework spanning trajectory decomposition, Pareto-optimal averaging, and PTQ error analysis. Given the last $M$ checkpoints saved at fixed intervals under a stable learning rate (indexed by age $d \in \{0, \dots, M-1\}$ from newest to oldest), the framework first decomposes each checkpoint into latent mean and spatial noise to summarize any kernel $\bm{w}$ by two scalars: temporal lag $m(\bm{w})$ and spatial noise factor $R(\bm{w})$. It then solves a convex trade-off objective to obtain the LNWA Pareto-frontier kernel family, and feeds the averaged weights into a two-stage simplified GPTQ model to derive the fixed-precision noise-tolerance threshold $\tau_b$ and the precision reversal threshold $b_{\mathrm{crit}}$ for choosing $\lambda$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Stable-LR Pretraining<br/>Retain last M checkpoints"] --> B["Lag-Noise Decomposition<br/>Split latent mean & fluctuations"]
    B --> C["LNWA Pareto-Frontier Kernel<br/>Tune λ between m(w) and R(w)"]
    C --> D["Simplified GPTQ Error Model<br/>Pre-quantization + quantization terms"]
    D --> E["Fixed-Precision Noise Tolerance<br/>Threshold τ_b: tolerance vs degradation"]
    E -->|b <= b_crit| F["Low-Bit Favors Denoising<br/>Small λ near LAWA"]
    E -->|b > b_crit| G["High-Bit Favors Low Lag<br/>Moderate λ near WMA"]
```

### Key Designs

**1. Lag-Noise Decomposition: Turning weight averaging into a quantifiable two-objective conflict**

Prior work broadly attributes the PTQ benefits of weight averaging to flatter minima, which cannot explain why the same kernel wins at 4-bit but loses at 2-bit. The authors decompose each weight $\bm{\theta}_t$ into its conditional expectation across stochastic runs (the latent mean $\bm{\mu}_t$) and its run-specific zero-mean fluctuation (spatial noise $\bm{\epsilon}_t$). Applying a convex averaging kernel $\bm{w}$ over the last $M$ checkpoints splits the deviation from the idealized noise-free endpoint $\bm{\mu}_T$ into two explicit terms:

$$\bm{\theta}_{T}^{\bm{w}} - \bm{\mu}_{T} = -\underbrace{\left(\bm{\mu}_{T} - \sum_{d=0}^{M-1} w_{d}\bm{\mu}_{T-d}\right)}_{\text{temporal lag}} + \underbrace{\sum_{d=0}^{M-1} w_{d}\bm{\epsilon}_{T-d}}_{\text{spatial noise}}$$

When checkpoints are saved sparsely enough that spatial noise is weakly correlated with common covariance $\bm{\Sigma}$ and adjacent latent progress increments vary smoothly, these two effects collapse to two kernel-only scalar coordinates: the mean age $m(\bm{w}) = \sum_{d=0}^{M-1} d w_d$ measuring temporal lag, and the squared $\ell_2$ norm $R(\bm{w}) = \sum_{d=0}^{M-1} w_d^2$ scaling the retained noise covariance. Reducing lag preserves recent optimization progress, whereas reducing $R(\bm{w})$ suppresses stochastic variance, placing the two goals in direct competition.

**2. LNWA Pareto-Frontier Kernel: Unifying classical averaging rules in one closed-form family**

Any kernel off the lag-noise Pareto frontier wastes either progress or denoising capacity. Minimizing $R(\bm{w}) + \lambda m(\bm{w})^2$ over the simplex $\mathcal{W}_M$ for $\lambda \in [0, \infty]$ yields Lag-Noise Trade-off Weight Averaging (LNWA), a unique closed-form kernel supported on an active prefix of the $q$ most recent checkpoints ($2 \le q \le M$):

$$(\bm{w}_{\lambda})_{d} = \begin{cases} q^{-1} + \lambda m_{q}(\lambda)(\bar{d}_{q} - d), & 0 \le d < q, \\ 0, & q \le d < M, \end{cases}$$

where $\bar{d}_q = (q-1)/2$, $D_q = q(q^2-1)/12$, and $m_q(\lambda) = \bar{d}_q / (1 + \lambda D_q)$. Increasing $\lambda$ strictly decreases $m(\bm{w}_\lambda)$ and strictly increases $R(\bm{w}_\lambda)$, sweeping the entire Pareto frontier. Classical strategies emerge as special cases: $\lambda = 0$ recovers LAWA, $\lambda \to \infty$ recovers the unaveraged Stable-LR endpoint, linear WMA is an exact interior point with $\lambda_{\mathrm{WMA}} = \frac{6}{M(M^2-1)}$ ($\approx 0.006061$ for $M=10$), and EMA matches exactly for $M=2$ and admits a local $\mathcal{O}(\eta^2 M)$ approximation for $M>2$ (with $\eta = -\log\beta$).

**3. Simplified GPTQ Error Model: Linking pretraining kernels to quantized reconstruction error**

To connect the LNWA frontier to PTQ quality, the paper analyzes a tractable two-stage GPTQ model for each output channel: quantize the first weight group to $b$ bits, apply a least-squares error-compensation update to the second group, and then quantize the updated second group. Evaluating the expected output reconstruction error relative to the noise-free target $\bm{\mu}_T$ separates pre-quantization error $\mathcal{P}_0(\bm{w})$ from quantization-induced error $\gamma_b \mathcal{Q}(\bm{w})$:

$$\mathcal{E}_{b}(\bm{w}) = \mathcal{P}_{0}(\bm{w}) + \gamma_{b}\mathcal{Q}(\bm{w}), \quad \mathcal{Q}(\bm{w}) = \|\bm{\mu}_{T}^{\bm{w}}\|_{2}^{2} + P\sigma^{2}R(\bm{w}), \quad \gamma_{b} = \frac{c_{G}}{(2^{b}-1)^{2}}$$

This equation shows how bit-width $b$ governs the trade-off. Moving toward newer weights (larger $\lambda$) initially lowers $\mathcal{P}_0(\bm{w})$ by recovering recent progress, but strictly increases $\mathcal{Q}(\bm{w})$, whose weight $\gamma_b$ grows sharply as $(2^b - 1)^{-2}$ when precision drops.

**4. Fixed-Precision Noise Tolerance & Critical Precision Threshold: Characterizing degradation and preference reversal**

Parameterizing the frontier by the fraction of LAWA lag removed, $x = 1 - m(\bm{w}_\lambda)/m_0 \in [0, 1]$, Theorem 4.2 leverages the positive curvature of $\mathcal{E}_b(x)$ to prove that at any fixed precision $b \ge 2$ there is a unique tolerance threshold $\tau_b \in [0, 1)$. For $0 < x \le \tau_b$, lag reduction compensates for extra noise and beats LAWA; beyond $\tau_b$, retained spatial noise dominates and PTQ error strictly degrades.

Comparing the initial downward slope of $\mathcal{P}_0$ against the upward slope of $\gamma_b \mathcal{Q}$ yields Theorem 4.3's critical precision threshold:

$$b_{\mathrm{crit}} := \log_{2}\!\left(1 + \sqrt{\frac{2c_{G}\bar{\bm{\mu}}^{\top}\bm{u}}{\bm{u}^{\top}\bm{G}(\bm{\mu}_{T} - \bar{\bm{\mu}})}}\right)$$

Whenever $b \le b_{\mathrm{crit}}$, the global optimum collapses to $x_b = 0$ ($\tau_b = 0$), meaning any reduction in lag hurts PTQ and strong denoising (small $\lambda$ / LAWA) is optimal. Whenever $b > b_{\mathrm{crit}}$, $x_b > 0$ and increases strictly with $b$, so higher precision favors less temporal lag (moderate $\lambda$ / WMA), explaining the observed 4-bit vs. 2-bit ranking reversal.

### Loss & Training
No changes are made to the pretraining objective or optimizer. All OPT models are pretrained from scratch with standard autoregressive cross-entropy loss and AdamW ($\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}$, weight decay 0.1, global-norm gradient clipping 0.5). Learning rate warms up linearly over the first 1% of steps to $1.0\times 10^{-3}$ and stays constant for 89%; over the final 10%, training either continues at peak LR (Stable LR, saving the last $M=10$ checkpoints every 500 steps for averaging) or follows a cosine decay to 0 or 1% of peak LR.

## Key Experimental Results

### Main Results
The authors pretrain OPT-125M (2B tokens), OPT-350M (4B tokens), and OPT-1.3B (20B tokens) on FineWeb-Edu, apply GPTQ and AWQ at 4-bit (W4), 3-bit (W3), and 2-bit (W2) with group size 128 on a 128-sequence C4 calibration set, and evaluate perplexity (PPL, lower is better) on held-out RefinedWeb. Main comparisons are plotted in Figures 3–5 and 10–15; exact numbers are reported for OPT-125M FP validation PPL and Hessian trace (Figures 14–15), alongside the OPT-1.3B quantized trends (Figure 5):

| Model / Setting | Metric | LNWA (Ours) | Stable LR | LR Decay (1% / 0) | Key Observation |
|---|---|---|---|---|---|
| OPT-125M (FP, FineWeb-Edu) | Val PPL ↓ | **31.79** ($\lambda=0.008$) | 35.58 | 31.31 / 31.38 | Close to LR Decay, substantially better than Stable LR |
| OPT-125M (FP, Curvature) | Hessian Trace ↓ | **1,385** | 1,605 | 1,835 / 1,859 | Lowest local curvature, much flatter than LR Decay |
| OPT-1.3B (GPTQ W4/W3/W2) | Avg. PPL ↓ | **Best (beats both decays)** | Worse than LNWA | Higher (sharp W2 drop) | Largest gain over LR Decay appears at 2-bit (Fig. 5) |
| OPT-1.3B (AWQ W4/W3/W2) | Avg. PPL ↓ | **Best (beats both decays)** | Worse than LNWA | Higher (sharp W2 drop) | Consistent with GPTQ across quantizers (Fig. 5) |

### Ablation Study
Ablation and mechanism checks sweep the LNWA coefficient $\lambda$ across classical kernels and empirically test the theoretical assumptions:

| Analysis Dimension | Config / Scope | Key Result | Note |
|---|---|---|---|
| Classical kernel unification (Table 1) | LAWA / WMA / EMA / Stable | LAWA ($\lambda=0$) and Stable ($\lambda=\infty$) are endpoints; WMA matches $\lambda_{\mathrm{WMA}} = \frac{6}{M(M^2-1)}$ | For $M=10$, WMA maps to $\lambda \approx 0.006061$ on the LNWA frontier |
| Tolerance to degradation (Figs. 3, 10, 11) | $\lambda \in [0, 1]$, OPT-125M/350M/1.3B | $\Delta\mathrm{NLL} \le 0$ at small $\lambda$, then rises above LAWA at larger $\lambda$ | Confirms Theorem 4.2 across GPTQ, AWQ, W4/W3/W2, and FP |
| Precision preference reversal (Figs. 4, 12, 13) | LAWA, WMA, LNWA ($\lambda \in \{0.002, 0.004, 0.006, 0.008\}$) | Negative PPL-vs-$\lambda$ correlation ($r < 0$) at W4; positive ($r > 0$) at W2 | Sign flip holds across all three model scales and both GPTQ and AWQ |
| Assumption check (Appendix B.1, MNIST 16 runs) | Interval $h=500$; 650-dim output layer | Cross-step noise correlation drops to 0.101–0.117 (down to 0.015 at larger batch); top-10 directions explain only 3.98%–6.24% variance | Supports weak temporal correlation, dispersed noise, and positive increment alignment (36/36 pairs positive) |

### Key Findings
- **A finite noise-tolerance window exists at fixed precision**: Across 125M, 350M, and 1.3B models under both GPTQ and AWQ, small increases in $\lambda$ match or beat LAWA by recovering recent progress, whereas larger $\lambda$ values retain too much spatial noise and degrade NLL.
- **Preferred averaging kernels reverse systematically with bit-width**: At every tested scale, W4 (and FP) favors larger $\lambda$ (less lag), while W2 favors smaller $\lambda$ (less spatial noise), confirming that a single universal averaging kernel is suboptimal across precisions.
- **Weight averaging combines high accuracy with low curvature**: On OPT-125M, LNWA ($\lambda=0.008$) nearly matches cosine LR decay in FP validation PPL (31.79 vs. 31.31/31.38) while cutting the Hessian trace from 1,835–1,859 down to 1,385—even flatter than Stable LR (1,605).

## Highlights & Insights
- **Clean two-coordinate abstraction of averaging kernels**: Mapping heuristic kernels (LAWA, WMA, EMA) onto the $(m(\bm{w}), R(\bm{w}))$ plane immediately reveals Pareto dominance and yields the closed-form LNWA family without ad hoc kernel search.
- **Direct theoretical explanation of precision-dependent ranking flips**: Scaling the quantization error term by $\gamma_b \propto (2^b - 1)^{-2}$—roughly a 25x jump from 4-bit to 2-bit—cleanly explains why spatial noise dominates at ultra-low bit-widths and defines $b_{\mathrm{crit}}$.
- **Zero-retraining multi-precision deployment**: Because averaging operates only on $M=10$ checkpoints saved at the end of Stable-LR pretraining, teams can synthesize distinct Pareto-optimal checkpoints from the same training run—small $\lambda$ for 2-bit deployment and larger $\lambda$ for 4-bit or FP deployment.

## Limitations & Future Work
- **Idealized theoretical assumptions**: As noted in Appendix B.2, the proofs rely on randomized dither rounding, a global scale factor instead of group-wise scales, a two-stage GPTQ model, and isotropic uncorrelated spatial noise.
- **No tuning-free estimator for $b_{\mathrm{crit}}$ or optimal $\lambda$**: The closed-form $b_{\mathrm{crit}}$ in Theorem 4.3 depends on unobservable latent-mean quantities ($\bm{\mu}_T$, $\bm{u}$, $\bm{G}$), so selecting $\lambda$ in practice still requires a small validation sweep.
- **Limited scale and evaluation scope**: Experiments cover only OPT models (125M–1.3B) evaluated by perplexity under weight-only GPTQ/AWQ; modern architectures (7B+ Llama/Qwen, MoE), downstream zero-shot tasks, activation quantization (W4A4), and rotation-based PTQ (e.g., QuaRot, SpinQuant) remain untested.
- **Future directions**: Derive single-run proxy estimators for $b_{\mathrm{crit}}$ and $\lambda^\star$ from checkpoint differences, and extend the theory to group-wise quantization, W4A4 activation quantization, and WSD schedules.

## Related Work & Insights
- **vs Catalan-Tatjer et al. (2026) / LAWA (Sanyal et al., 2023)**: Prior work empirically demonstrated that Stable LR with uniform LAWA can match or beat LR decay after PTQ; this paper supplies the theoretical mechanism and shows LAWA is merely the $\lambda=0$ extreme of LNWA, suboptimal at higher precisions like W4.
- **vs WMA (Li et al., 2026c) / EMA (Morales-Brotons et al., 2024)**: These methods weight recent checkpoints more heavily to reduce lag without precision-aware selection rules; this paper locates WMA exactly on the LNWA frontier (and EMA as a local approximation) and explains why they help above $b_{\mathrm{crit}}$ yet underperform LAWA at 2-bit.
- **vs GPTQ (Frantar et al., 2022) / AWQ (Lin et al., 2024)**: Standard PTQ methods treat pretrained weights as fixed inputs; LNWA operates upstream during checkpoint synthesis and is orthogonal to both GPTQ and AWQ, yielding consistent gains when combined with either.

## Rating
- Novelty: ⭐⭐⭐⭐☆ The lag-noise Pareto formulation and critical bit-width theory cleanly explain why weight averaging rankings flip across quantization precisions.
- Experimental Thoroughness: ⭐⭐⭐☆☆ Validates across 125M–1.3B OPT models, GPTQ/AWQ, and MNIST multi-branch assumption checks, but lacks larger modern LLMs, downstream task benchmarks, and full numerical tables in the main text.
- Writing Quality: ⭐⭐⭐⭐☆ Well-structured progression from empirical puzzle to theorems and experiments, with thorough proofs and assumption verification in the appendix.
- Value: ⭐⭐⭐⭐☆ Gives pretraining practitioners a principled, zero-overhead recipe for tailoring averaged checkpoints to different target quantization bit-widths.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Training Dynamics Impact Post-Training Quantization Robustness](../../ICLR2026/model_compression/training_dynamics_impact_post-training_quantization_robustness.md)
- [\[ICLR 2026\] Post-Training Quantization for Video Matting](../../ICLR2026/model_compression/post-training_quantization_for_video_matting.md)
- [\[AAAI 2026\] Post Training Quantization for Efficient Dataset Condensation](../../AAAI2026/model_compression/post_training_quantization_for_efficient_dataset_condensation.md)
- [\[ICLR 2026\] SliderQuant: Accurate Post-Training Quantization for LLMs](../../ICLR2026/model_compression/sliderquant_accurate_post-training_quantization_for_llms.md)
- [\[ECCV 2024\] MetaAug: Meta-Data Augmentation for Post-Training Quantization](../../ECCV2024/model_compression/metaaug_meta-data_augmentation_for_post-training_quantization.md)

</div>

<!-- RELATED:END -->
