---
title: >-
  [Paper Note] From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation
description: >-
  [ICLR 2027][Model Compression][Multi-Teacher On-Policy Distillation] Controlled gradient, optimizer, precision, and vocabulary diagnostics showing how loss averaging, Adam momentum, and BF16 rounding govern capability integration in MOPD.
tags:
  - ICLR 2027
  - Model Compression
  - Multi-Teacher On-Policy Distillation
  - Loss Normalization
  - Optimizer Momentum
date: 2026-12-19
content_hash: f169a2de3a955b34
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio/) for clean math rendering, diagrams, and cross-venue search.

# From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation

**Conference**: ICLR 2027  
**arXiv**: [2610.02179](https://arxiv.org/abs/2610.02179)  
**OpenReview**: [https://openreview.net/forum?id=kqCLUujaMh](https://openreview.net/forum?id=kqCLUujaMh)  
**Paper**: [arXiv](https://arxiv.org/abs/2610.02179) / [OpenReview PDF](https://openreview.net/pdf?id=kqCLUujaMh)  
**Area**: Model Compression  
**Keywords**: multi-teacher on-policy distillation, loss normalization, optimizer momentum, vocabulary truncation, parameter update analysis  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio/](https://en.papernotes.org/ICLR2027/model_compression/from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio/)  

## TL;DR
This paper dissects the full chain from teacher supervision to student parameter updates and downstream capabilities in multi-teacher on-policy distillation (MOPD), revealing how loss averaging implicitly reweights responses, how Adam's first moment masks cross-teacher differences, how BF16 rounding creates an illusion of sparse updates, and why closer full-vocabulary gradient approximation does not consistently yield larger task gains.

## Background & Motivation
Reinforcement learning (RL) produces strong domain specialists in mathematics, coding, instruction following, and scientific reasoning, yet merging their strengths into a single student remains difficult. Multi-teacher on-policy distillation (MOPD) addresses this by supervising student-generated responses with next-token probability distributions from frozen domain teachers. In practice, however, strong teachers do not guarantee balanced capability integration. Existing recipes such as Open-MOPD and Nemotron 3 Ultra disagree on both loss normalization (global token averaging vs. domain-balanced weighting) and vocabulary supervision (sampled-token policy-gradient surrogates vs. top-$k$ KL losses), with conflicting empirical reports on whether broader vocabulary support actually helps.

These discrepancies persist because prior work largely inspects end-to-end benchmark scores while treating the intermediate chain—from teacher losses and gradient aggregation to optimizer steps, numerical writeback, and task learning curves—as a black box. Specifically, it remains unclear whether equalizing domain weights removes length bias, how much teacher-specific signal survives shared optimizer states, whether reported parameter update sparsity is intrinsic to distillation or an artifact of low-precision rounding, and whether higher gradient fidelity at fixed prefixes reliably predicts better downstream accuracy.

Using Qwen3-1.7B with four GRPO domain teachers trained from the same initialization, plus complementary diagnostics on SmolLM3-3B, the authors run controlled comparisons from identical student weights, response batches, and saved optimizer states. **Core idea: decompose MOPD into three coupled layers—loss aggregation weighting, optimizer momentum and numerical precision filtering, and vocabulary supervision breadth—via matched-state diagnostics, demonstrating that response weighting, truncation, and optimizer history interact strongly and must be chosen jointly.**

## Method

### Overall Architecture
Rather than proposing a standalone module, the paper establishes a controlled diagnostic and analytical framework covering the entire MOPD training pipeline. At each step, the student $p_\theta$ generates fresh on-policy responses for prompts spanning mathematics, code, instruction following, and science, and each frozen domain teacher $q_d$ scores every prefix $h_t=(x,y_{<t})$. The framework then isolates three mechanisms along the path from supervision to capability: first, it formulates three loss averaging rules and derives a covariance identity to separate between-domain and within-domain response weighting; second, it decouples current teacher gradients from saved Adam momentum and tracks cumulative weight displacement in both FP32 master weights and BF16 model weights; third, it evaluates sampled-token PG, top-$k$ intersection KL, and full-vocabulary KL across probability coverage, gradient cosine similarity, and 500-step task learning curves.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Four-Domain Prompts & On-Policy Rollouts<br/>Frozen Domain Teachers Score Prefixes"] --> B["Vocabulary Truncation & Intersection KL<br/>PG / Top-k Intersection KL / Full KL"]
    B --> C["Loss Averaging & Implicit Weighting<br/>GT / DT / DR & Covariance Decomposition"]
    C --> D["Optimizer Momentum & Precision Audit<br/>Adam vs SGD · FP32 vs BF16"]
    D --> E["Update Alignment & Four-Task Evaluation<br/>MATH-500 / LCB / IFBench / GPQA"]
```

### Key Designs

**1. Vocabulary Truncation & Intersection KL: Balancing Serving Constraints with Gradient Fidelity**

Computing full-vocabulary reverse KL across large vocabularies incurs heavy memory and communication overhead. Meanwhile, the sampled-token policy-gradient surrogate $\ell_{\mathrm{PG}}(y_t) = -\operatorname{sg}[\log q_d(y_t)-\log p_\theta(y_t)]\log p_\theta(y_t)$ is unbiased for the full reverse-KL gradient at any fixed prefix, but suffers from high single-sample variance. Standard student-top-$k$ distillation also hits a serving bottleneck: inference engines such as SGLang accept a single shared token ID list via `token_ids_logprob` rather than position-dependent student top-$k$ IDs, and querying the union across all positions inflates returned tensors to $L \times |U|$.

To resolve this without extra teacher queries, the authors adopt a top-$k$ intersection KL loss: each model independently returns its top-$k$ token IDs and probabilities ($S_k$ and $T_k$), which are intersected locally per position as $I_k = S_k \cap T_k$. Full-vocabulary probabilities are renormalized within $I_k$ to form $\bar{p}_\theta^{I_k}$ and $\bar{q}_d^{I_k}$, yielding:

$$\ell_{\mathrm{top}\text{-}k} = \sum_{v \in I_k} \bar{p}_\theta^{I_k}(v) \log \frac{\bar{p}_\theta^{I_k}(v)}{\bar{q}_d^{I_k}(v)}$$

Tokens outside $I_k$ receive strictly zero logit gradient, and empty intersections contribute zero loss. On Qwen3-1.7B, $I_{64}$ retains over 99.9% of total student probability mass on average and matches the full-vocabulary KL gradient direction with cosine above 0.999. On SmolLM3-3B, however, 98.56% mean post-training coverage still hides 3.65% of weighted prefixes below 90% coverage and relative gradient errors up to 24.54%, showing that mean coverage alone can conceal substantial truncation error.

**2. Loss Averaging & Implicit Weighting: Decoupling Domain Balance from Length Bias via Covariance**

In mixed-domain batches, response lengths vary dramatically—mathematics generates roughly three times as many tokens as instruction following under equal prompt counts. The paper unifies three weighting schemes: global token averaging (GT) weights responses by their share of all batch tokens, giving mathematics roughly 44% of the total loss weight; domain token averaging (DT, matching Open-MOPD's token-share correction) fixes each domain's total weight at $\lambda_d$ while still weighting responses by length within each domain; and domain response averaging (DR) weights both domains and within-domain responses equally.

To quantify how length weighting perturbs gradients even when domain shares are equalized, the authors derive an exact covariance identity for DT's within-domain gradient (with per-response mean gradient $g_i$, valid token count $T_i$, and unweighted domain means $\bar{g}_d, \bar{T}_d$):

$$\frac{\sum_{i \in \mathcal{B}_d} T_i g_i}{\sum_{i \in \mathcal{B}_d} T_i} = \bar{g}_d + \frac{\operatorname{Cov}_d(T, g)}{\bar{T}_d}$$

This identity shows that equalizing domain weights removes cross-domain imbalance but preserves within-domain length bias whenever longer responses carry systematically different gradients; DR eliminates this covariance term and shifts weight toward earlier positions. On matched batches and parameters, raw DT and DR gradients have a mean cosine of only 0.68. Doubling the training response cap from 4K to 8K further confirms that raw gradient shifts strictly follow GT >> DT >> DR.

**3. Optimizer Momentum & Precision Audit: Separating Current Supervision, Shared Momentum, and BF16 Artifacts**

Although DT and DR raw gradients diverge substantially (cosine 0.68), passing them through the same saved Adam state lifts their one-step parameter update cosine to 0.96. Similarly, one-step Adam updates induced by different domain teachers exhibit a mean pairwise cosine above 0.83. To separate current supervision from optimizer history $H$, the authors subtract the zero-gradient Adam step:

$$\delta U_d = U(g_d; H) - U(0; H)$$

Removing the momentum-driven drift $U(0; H)$ drops the mean pairwise cosine between teachers on routed domain inputs below 0.01 (and to 0.24–0.35 on shared prefixes); resetting the first moment ($m=0$) or switching to norm-matched SGD similarly collapses alignment to near zero. Shared Adam momentum thus accounts for most of the apparent update alignment across teachers, and because on-policy rollouts shift continuously during training, stale momentum can slow adaptation—explaining why momentum-free SGD outperforms Adam across all three averaging rules under the PG loss.

In parallel, auditing both FP32 master weights and BF16 model weights overturns the perception that distillation updates are inherently sparse. After 500 MOPD steps, roughly 97% of FP32 master weights differ from initialization and about one-third carry 90% of squared displacement, whereas after BF16 rounding only 7–11% of weights appear changed and 4% carry 90% of the energy. Moreover, one-step BF16 changed fractions are nearly identical across PG, Top-64, Teacher-64, Full KL, and even a zero-gradient control (~0.14%), proving that BF16 change counts primarily reflect optimizer history and rounding thresholds rather than vocabulary supervision breadth.

### Loss & Training
Main experiments use Qwen3-1.7B as the student and four frozen domain teachers trained independently from the same initialization with GRPO (500 updates for mathematics, code, and instruction following; 1,000 updates for science; thinking disabled). Each MOPD step samples one on-policy response per prompt across 64 prompts (16 per domain, temperature 1, top-$p$=1, default 4,096-token cap) for 500 steps across five seeds (42–46). AdamW uses learning rate $2.5 \times 10^{-7}$, $(\beta_1,\beta_2)=(0.9,0.98)$, zero weight decay, and global norm-1 clipping; momentum-free SGD uses learning rate $2.5 \times 10^{-2}$. Evaluation covers MATH-500, LiveCodeBench v6, IFBench strict (greedy decoding), and GPQA Diamond (average@32), with a 32,768-token generation limit.

## Key Experimental Results

### Main Results
Four-task accuracy and equal-weighted mean scores (%, mean ± SD across five seeds) for Qwen3-1.7B after 500 MOPD steps:

| Config (Optimizer / Loss / Averaging) | Math (MATH-500) | Code (LCB v6) | IF (IFBench) | Science (GPQA) | Mean |
|---|---|---|---|---|---|
| Initial student | 68.80 | 16.40 | 18.33 | 32.20 | 33.93 |
| Adam / PG / Domain responses (DR) | 73.36 ± 0.79 | 18.26 ± 0.71 | 28.07 ± 1.19 | 35.94 ± 1.42 | 38.91 ± 0.69 |
| Adam / PG / Domain tokens (DT) | 73.28 ± 0.69 | 19.24 ± 0.83 | 27.07 ± 1.01 | 34.93 ± 1.35 | 38.63 ± 0.65 |
| Adam / PG / Global tokens (GT) | 76.32 ± 0.73 | 17.91 ± 0.66 | 27.13 ± 1.24 | 33.81 ± 1.54 | 38.79 ± 0.70 |
| Adam / Top-16 KL / Domain responses (DR) | 75.48 ± 0.89 | 17.73 ± 0.62 | 26.80 ± 1.12 | 35.98 ± 1.31 | 39.00 ± 0.67 |
| Adam / Top-64 KL / Domain responses (DR) | 75.96 ± 0.80 | 18.29 ± 0.75 | 27.33 ± 1.00 | 34.68 ± 1.48 | 39.07 ± 0.68 |
| Adam / Top-64 KL / Domain tokens (DT) | 73.80 ± 0.97 | 18.86 ± 0.69 | 28.33 ± 1.35 | 35.19 ± 1.27 | 39.05 ± 0.72 |
| Adam / Top-64 KL / Global tokens (GT) | 74.20 ± 0.80 | 19.77 ± 0.88 | 28.67 ± 1.20 | 33.38 ± 1.61 | 39.01 ± 0.59 |
| SGD / PG / Domain responses (DR) | 76.48 ± 0.73 | 19.53 ± 0.79 | 28.20 ± 1.12 | 35.56 ± 1.36 | **39.94 ± 0.52** |
| SGD / PG / Domain tokens (DT) | 75.20 ± 0.87 | 20.28 ± 0.92 | 28.47 ± 1.12 | 33.88 ± 1.45 | 39.46 ± 0.55 |
| SGD / PG / Global tokens (GT) | 74.96 ± 1.05 | 19.24 ± 0.73 | 27.53 ± 1.35 | 35.32 ± 1.52 | 39.26 ± 0.60 |

### Ablation Study
Matched-state diagnostic measurements isolating averaging rules, optimizer history, numerical precision, response length caps, and vocabulary coverage:

| Diagnostic Axis | Comparison / Condition | Key Measurement | Note |
|---|---|---|---|
| Averaging & Optimizer Alignment | DT vs. DR (6 matched batches) | Raw grad cosine 0.68 → Adam update cosine 0.96 | Shared Adam state strongly attenuates gradient differences across rules |
| Cross-Teacher Update Alignment | All 4 teacher pairs (saved Adam) | Raw update cosine >0.83 → minus zero-grad step <0.01 | Pure teacher increments on routed inputs are nearly orthogonal |
| Numerical Precision & Sparsity | FP32 master vs. BF16 weights (500 steps) | Changed fraction 97% vs. 7–11%; 90% energy ~33% vs. ~4% | BF16 rounding hides widespread FP32 movement |
| Vocabulary Fidelity (Qwen) | PG (1/16/64 samples) vs. Top-64 vs. Full KL | Grad cosine 0.54 / 0.87 / 0.97 vs. >0.999 | Top-64 retains >99.9% mass yet task gains still flip with averaging |
| Vocabulary Fidelity (SmolLM3) | Top-64 intersection (initial / step 500) | Mean mass 97.42% / 98.56%; <90% share 8.42% / 3.65% | High mean coverage coexists with 2.16–24.54% relative gradient error |
| Response Cap Doubling (4K → 8K) | Mean score delta at step 100 (8K − 4K) | GT +1.05 / DT +0.32 / DR −0.83 pp | Token-averaged rules shift most under longer response caps |

### Key Findings
- **Distillation loss and averaging interact strongly enough to flip task gains**: Under PG, GT (giving mathematics ~44% weight) improves mathematics by 3.0 points over DR while lowering science by 2.1 points; under Top-64 intersection KL, GT instead drops mathematics by 1.8 points and boosts code by 1.5 points. Likewise, Top-64 beats PG on mathematics by 2.6 points under DR but trails PG by 2.1 points under GT.
- **Momentum-free SGD consistently beats Adam under PG**: Across DR, DT, and GT, SGD outperforms Adam on the four-task mean by 1.03, 0.83, and 0.47 points respectively with lower seed variance, supporting the hypothesis that stale momentum impedes adaptation as on-policy prefixes evolve.
- **Aggregate means conceal per-domain trade-offs**: Four-task mean spreads across GT, DT, and DR are tiny under Adam (0.28 pp for PG, 0.06 pp for Top-64), yet individual domains swing by 2–3 points. Single-step held-out KL audits confirm that DT and GT can lower four-domain mean KL while pushing instruction following away from its teacher.

## Highlights & Insights
- **Exact covariance lens for implicit weighting**: Expressing within-domain token averaging as the unweighted gradient plus a length-gradient covariance term cleanly explains why domain-balanced recipes still harbor length bias, and generalizes directly to any explicit rollout or position weighting scheme such as UC-MOPD.
- **Matched-state controls with zero-gradient subtraction**: Evaluating all losses and teachers from identical weights, rollouts, and optimizer states—then subtracting $U(0;H)$—isolates current supervision from momentum drift without trajectory divergence, offering a reusable diagnostic template for multi-task learning and online RL.
- **Debunking BF16 sparsity and one-step change proxies**: Pairing FP32/BF16 displacement audits with a zero-gradient control (which alone flips ~0.14% of BF16 weights) decisively shows that BF16 changed-parameter counts measure rounding thresholds and optimizer history rather than supervision breadth.

## Limitations & Future Work
- **Limited model scale and training horizon**: Core runs are restricted to Qwen3-1.7B over 500 steps (with SmolLM3-3B diagnostics); larger dense or MoE students and longer schedules may shift the balance between gradient variance and momentum smoothing.
- **Unexplored optimizer–loss combinations**: The paper does not report full end-to-end runs for SGD paired with Top-64 intersection KL or a sweep over smaller Adam $\beta_1$ values, nor does it fully pin down how gradient clipping and second-moment scaling mediate the opposite task shifts between PG and Top-64.
- **Diagnostic rather than prescriptive**: While the analysis clarifies failure modes in existing MOPD recipes, translating these findings into a concrete adaptive-momentum or variance-controlled weighting recipe remains open for future work.

## Related Work & Insights
- **vs Open-MOPD (Gao et al., 2026)**: Open-MOPD diagnoses cross-domain token imbalance and introduces token-share correction; this paper proves that correction reduces to DT, leaving within-domain length bias intact via the covariance term and overlooking optimizer-loss interactions.
- **vs Sparse Logit Sampling / Tail-Aware OPD (Anshumann et al., 2025; Huang & Wei, 2026)**: Prior studies focus on truncation bias and recovering tail probability mass in top-$k$ distillation; this work shows that even near-exact full-vocabulary gradient recovery (cosine >0.999 on Qwen) does not guarantee task improvements over noisy unbiased PG once averaging rules vary.
- **vs Dense Supervision, Sparse Updates (Yu et al., 2026) & RL with SGD (Mukherjee et al., 2026)**: Earlier geometry analyses emphasize sparse parameter subnetworks in distillation and RL; this paper demonstrates that much of the observed sparsity stems from BF16 rounding rather than FP32 dynamics, while extending the advantage of momentum-free SGD under shifting rollouts from RL to MOPD.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharp matched-state diagnostics and zero-gradient decomposition overturn several widely held assumptions about MOPD.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Five-seed main results backed by rich gradient, momentum, precision, and two-family diagnostics, though limited to 1.7B–3B scale and missing SGD+Top-64 or $\beta_1$ sweeps.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, disciplined prose where every mechanistic claim is paired with an exact identity or controlled measurement.
- Value: ⭐⭐⭐⭐⭐ Directly actionable guidance for researchers and practitioners tuning multi-teacher distillation, loss weighting, and post-training optimizers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation](up-mopd_update_projection_in_multi-teacher_on-policy_distillation.md)
- [\[ICLR 2027\] ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery](recal_calibrating_structured_pruning_for_on-policy_distillation_recovery.md)
- [\[ICLR 2027\] Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?](do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod.md)
- [\[ICLR 2027\] Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization](understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q.md)
- [\[ECCV 2024\] UNIC: Universal Classification Models via Multi-teacher Distillation](../../ECCV2024/model_compression/unic_universal_classification_models_via_multi-teacher_distillation.md)

</div>

<!-- RELATED:END -->
