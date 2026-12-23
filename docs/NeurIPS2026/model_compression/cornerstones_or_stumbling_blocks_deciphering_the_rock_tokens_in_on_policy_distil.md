---
title: >-
  [Paper Note] Cornerstones or Stumbling Blocks? Deciphering the Rock Tokens in On-Policy Distillation
description: >-
  [NeurIPS 2026][Model Compression][On-Policy Distillation] Deciphering persistent high-loss Rock Tokens in on-policy distillation via causal knockout and selective window-aware gradient freezing to achieve 1.7x training speedup with negligible accuracy loss.
tags:
  - NeurIPS 2026
  - Model Compression
  - On-Policy Distillation
  - Rock Tokens
  - Gradient Sparsification
date: 2026-10-29
content_hash: a73786848cc21bc5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil/) for clean math rendering, diagrams, and cross-venue search.

# Cornerstones or Stumbling Blocks? Deciphering the Rock Tokens in On-Policy Distillation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09253](https://arxiv.org/abs/2605.09253)  
**Code**: [https://github.com/YuxuanJiang1/Rock-Token](https://github.com/YuxuanJiang1/Rock-Token)  
**Area**: Model Compression  
**Keywords**: On-Policy Distillation, High-Loss Tokens, Rock Tokens, Gradient Sparsification, Policy Alignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil/](https://en.papernotes.org/NeurIPS2026/model_compression/cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil/)  

## TL;DR
This paper uncovers the persistent high-loss "Rock Tokens" phenomenon in On-Policy Distillation (OPD), proves via causal knockout that the vast majority are functionally neutral structural residuals, and introduces a window-aware selective gradient freezing strategy that achieves a 1.7× training wall-clock speedup with negligible accuracy degradation.

## Background & Motivation
On-Policy Distillation (OPD) has established itself as an indispensable cornerstone of the post-training pipeline for large reasoning models, enabling token-level refinement beyond supervised fine-tuning by optimizing students over their own self-generated rollouts against stronger teacher distributions, as recently showcased in frontier systems like DeepSeek-V4, MiMo, and Qwen-3. In contrast to Reinforcement Learning with Verifiable Rewards (RLVR) where token utility is implicitly inferred through terminal rewards or policy entropy at decisive "forking" points, OPD provides direct, dense supervision via per-token reverse KL divergence. Under standard optimization intuitions, high-loss tokens reflect positions where student-teacher misalignment is sharpest, and they are naturally expected to diminish steadily toward an optimization plateau as training converges.

However, comprehensive empirical investigations reveal a striking paradox: even after aggregate OPD training reaches apparent saturation, a stubborn subset of tokens continues to exhibit persistently high distillation loss. These tokens—termed Rock Tokens—account for as much as 18% of the generated output length while representing merely ~6% of the vocabulary. More perplexingly, despite contributing an overwhelmingly large fraction of total gradient norms and aligning positively with the balanced global descent direction, their individual KL loss remains stagnant across epochs. This divergence fails to contract under adaptive optimizers like Adam, which suppress their effective learning rate due to second-moment accumulation on high-frequency tokens.

This persistent resistance raises a fundamental dilemma: are Rock Tokens indispensable structural pillars preserving the student's fragile internal reasoning flow, or are they optimization stumbling blocks consuming gradient bandwidth on uncorrectable stylistic gaps? **Core idea: this paper formulates a context-aware detection metric to isolate true persistent high-loss tokens, demonstrates via inference-time causal knockout that over 96% are functionally neutral formatting and discourse scaffolds, and introduces window-aware gradient freezing that safely prunes these low-utility residuals to deliver a 1.7× wall-clock training speedup without hurting reasoning accuracy.**

## Method

### Overall Architecture
The methodology operates through a comprehensive three-stage investigative and operational pipeline: identification (What), mechanistic causation (Why), and intervention utility (How). The workflow begins by executing a two-stage off-policy and on-policy distillation setup to track token loss trajectories, applying sliding context-window representations to distinguish true context-consistent Rock Tokens from isolated sampling spikes. Next, inference-time causal probing suppresses token and window logits to identify genuine reasoning pillars versus stumbling blocks. Finally, a window-aware reweighting objective is incorporated into the on-policy distillation loss to selectively freeze updates on unproductive high-divergence regions during training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Student On-Policy Rollout Trajectories<br/>Qwen3-4B vs Qwen3-30B Teacher"] --> B["Context-Consistent Rock Token Identification<br/>Rctx burden scoring and window similarity filtering"]
    B --> C["Causal Knockout Probing<br/>Decode-time logit masking and Pillar sensitivity test"]
    C --> D["Window-Aware Selective Distillation<br/>Gradient freezing on Rock-associated regions"]
    D --> E["Efficient Aligned Student Policy<br/>Preserves AIME accuracy with 1.7x training speedup"]
```

### Key Designs

**1. Context-Consistent Rock Token Identification: Balancing Aggregate Burden and Local Invariance**
To isolate systematic optimization resistance from transient low-frequency artifacts, the framework first calculates an initial distillation burden score $R(v) = \bar{\ell}_v \cdot \mathrm{Freq}(v)$, where $\bar{\ell}_v$ is the empirical mean token-level KL loss at convergence and $\mathrm{Freq}(v)$ is corpus occurrence. Because ubiquitous tokens like whitespace, punctuation, and digits may register high aggregate burden due to isolated spikes, the method tracks persistent high-loss occurrences $\mathcal{O}_{\mathrm{PH}} = \{(i,t) : \ell^{\mathrm{pre}}_{i,t} \geq \tau_{\mathrm{pre}}, \ell^{\mathrm{post}}_{i,t} \geq \tau_{\mathrm{post}}\}$. For each occurrence, an encoder extracts representation $h_{i,t}^{(w)}$ over a radius-$w$ context window to measure pairwise similarity against other occurrences of the same token type:

$$\rho(o) = \frac{1}{|\mathcal{O}_{\mathrm{PH}}(v)| - 1} \sum_{o' \neq o} \mathbf{1}\left[\mathrm{sim}\left(h_{i,t}^{(w)}, h_{j,k}^{(w)}\right) \geq \gamma\right]$$

Occurrences satisfying $\rho(o) \geq \eta$ form the context-consistent set $\mathcal{R}(v)$, yielding the context-consistent rock rate $\mathrm{CCR}(v) = |\mathcal{R}(v)| / \mathrm{Freq}(v)$ and final score $R_{\mathrm{ctx}}(v) = R(v) \cdot \mathrm{CCR}(v)$. Empirical sweeps over cutoff $K$ identify $K=100$ as the optimal Pareto frontier balancing Jaccard subset stability (0.72) and total KL loss coverage (~60%). Decoding these top-100 tokens reveals that they cluster into four functional groups: LaTeX/math delimiters (`$`, `\\`, `=`, `{`, `}`), Markdown formatting (`\n\n`, `**`, `###`), discourse markers (`So`, `Wait`, `Let`), and digits—representing structural scaffolding rather than substantive mathematical logic.

**2. Causal Knockout Probing: Dissecting Indispensable Pillars from Neutral Residuals**
To directly assess whether the student model develops a path dependency requiring these tokens to maintain reasoning integrity, the method performs causal logit ablation at inference time. For an expanded candidate set $\widetilde{\mathcal{R}}$ ($K_{\text{screen}}=200$), a knockout policy $\pi_{\theta}^{\setminus v}$ is constructed by clamping the candidate's logit to $-\infty$ across all decoding steps, tracking benchmark accuracy delta $\Delta_{\mathcal{B}}(v) = \mathrm{Acc}_{\mathcal{B}}(\pi_{\theta}^{\setminus v}) - \mathrm{Acc}_{\mathcal{B}}(\pi_{\theta})$. To capture multi-token coordination within local high-loss spans, window-level ablation $\Delta_{\mathcal{B}}(W(v))$ is likewise evaluated. A candidate is categorized as a Strong Pillar if:

$$\min\{\Delta_{\mathcal{B}}(v), \Delta_{\mathcal{B}}(W(v))\} \leq -\varepsilon \quad (\varepsilon = 0.01)$$

under a paired bootstrap test ($10{,}000$ resamples, $\alpha=0.05$). Strikingly, Strong Pillars account for only 3.5% (7 tokens) on MATH-500 and 1.5% (3 tokens) on IFEval, with over 96% remaining functionally neutral. Crucially, the Strong Stumbling category is entirely empty, manifesting a perfect sign asymmetry (10 negative vs. 0 positive, binomial $p < 0.002$). Furthermore, Pillarhood exhibits negligible correlation ($|r| < 0.07$, $p > 0.30$) with standard heuristics such as token frequency, teacher/student entropy, and residual KL loss, proving that causal necessity is completely orthogonal to conventional difficulty metrics.

**3. Window-Aware Selective Distillation: Freezing Unproductive Gradient Bandwidth**
Recognizing that Rock Tokens fail to internalize teacher corrections while consuming significant backpropagation compute, the training objective incorporates a window-aware selective gradient mask. Defining the collective Rock-associated high-divergence region as $\mathcal{W}_{\mathcal{R}} = \bigcup_{v \in \mathcal{R}} W(v)$, the reweighted OPD objective modulates the local loss:

$$\mathcal{L}_{\text{weighted}} = \mathbb{E}_{x \sim \pi_{\theta}} \left[ \sum_{t=1}^{T} w(x_t, t) \cdot \ell_t \right], \quad w(x_t, t) = \begin{cases} \lambda, & x_t \in \mathcal{R} \text{ or } t \in \mathcal{W}_{\mathcal{R}} \\ 1, & \text{otherwise} \end{cases}$$

The primary strategy (Rock-Freeze) sets $\lambda = 0$ ("Just Not Train"), zeroing out optimization updates across the 18% of output positions occupied by persistent Rock regions. By comparing against unweighted baseline OPD ($\lambda=1$) and a frequency-matched random window freeze baseline, the formulation empirically decouples structural residual bypass from arbitrary token omission.

### Loss & Training
The framework utilizes KDFlow on 4× H100 GPUs with FSDP2 and bf16. Stage 1 executes off-policy distillation on 20k teacher-generated solutions from OpenThoughts3 with combined forward KL and cross-entropy ($\text{kd\_ratio}=0.5$, learning rate $2 \times 10^{-5}$, max sequence length 16,384) for 1 epoch. Stage 2 executes on-policy distillation initialized from Stage 1: the student generates 4 rollouts per prompt across 10k math prompts at temperature 1.0, optimizing pure reverse KL ($\text{kd\_ratio}=1.0$, learning rate $2 \times 10^{-6}$, gradient clipping 1.0, batch size 4).

## Key Experimental Results

### Main Results
The primary evaluation benchmarks competitive mathematical reasoning across AIME 2024, AIME 2025, and HMMT 2025-Feb (MathArena, 90 problems total) under zero-shot Pass@1, alongside MATH-500 and IFEval.

| Model / Distillation Setup | AIME/HMMT Avg. Pass@1 | Training Wall-Clock Speedup | MATH-500 Pass@1 | IFEval Accuracy |
|---|---|---|---|---|
| Stage 1 Off-Policy Warmup | 28.9% | - | 71.4% | 72.8% |
| Original OPD Baseline ($\lambda=1$) | 34.6% | 1.0× | 75.0% | 75.2% |
| Freq-Matched Window Freeze (Random, $\lambda=0$) | 30.2% | 1.7× | 72.1% | 73.1% |
| **Rock-Freeze Selective Distillation (Ours, $\lambda=0$)** | **34.2%** | **1.7×** | **74.8%** | **75.1%** |

### Ablation Study
The selection threshold sweeps and the statistical orthogonality of causal Pillarhood against distributional metrics are detailed below:

| Dimension / Candidate Predictor | Cutoff / Metric Formulation | MATH-500 Result / Pearson $r$ | IFEval Result / Pearson $r$ | Note |
|---|---|---|---|---|
| Candidate Cutoff $K=50$ | ~1.2% vocabulary | Jaccard Stability 0.81 | KL Coverage 49% | Under-selects persistent high-loss regions |
| **Definitional Cutoff $K=100$ (Ours)** | **~2.5% vocabulary** | **Jaccard Stability 0.72** | **KL Coverage 60%** | **Optimal sweet spot of stability and coverage** |
| Broad Cutoff $K=150$ | ~3.8% vocabulary | Jaccard Stability 0.57 | KL Coverage 66% | Selection stability degrades below 0.6 floor |
| Knockout Delta vs. Log Frequency | $\Delta_{\mathcal{B}}$ vs. $\log_{10}(\mathrm{Freq})$ | $r = +0.015\ (p=0.832)$ | $r = +0.030\ (p=0.677)$ | Occurrence frequency fails to predict necessity |
| Knockout Delta vs. Teacher Entropy | $\Delta_{\mathcal{B}}$ vs. $H(\pi_T)$ | $r = +0.063\ (p=0.378)$ | $r = -0.036\ (p=0.611)$ | Teacher uncertainty does not dictate student pillars |
| Knockout Delta vs. Post-OPD KL | $\Delta_{\mathcal{B}}$ vs. $\mathrm{KL}_{\mathrm{post}}$ | $r = +0.010\ (p=0.883)$ | $r = -0.048\ (p=0.503)$ | Persistent divergence does not signify functional utility |

### Key Findings
- **Selective pruning preserves reasoning ceiling while random pruning collapses**: Freezing randomly sampled frequency-matched windows severely degrades performance by 4.4% (dropping to 30.2%), whereas selectively zeroing Rock Token windows retains near-parity with baseline OPD (34.2% vs. 34.6%), proving that optimization signals in Rock regions are largely redundant.
- **Substantial efficiency gains in training throughput**: Bypassing backpropagation and optimizer updates on the ~18% Rock Token sequence budget yields a 1.7× wall-clock speedup across on-policy training cycles.
- **Pillarhood is task-specific and orthogonal to entropy**: Rare Strong Pillars (e.g., `certain`, `strategic`, `Initialize` in MATH-500; `tools`, `trade`, `-like` in IFEval) do not overlap across tasks, and cannot be captured by existing entropy-based or KL-based importance criteria.

## Highlights & Insights
- Provides the first systematic dissection of token-level optimization stagnation in on-policy distillation, revealing that a large portion of teacher-student divergence stems from stylistic inertia rather than cognitive error.
- Demonstrates via rigorous bootstrap sign-asymmetry and causal knockout that models do not suffer from harmful high-loss "stumbling blocks" at inference; stubborn tokens are either harmless formatting preferences or rare content-bearing pillars.
- Establishes a highly practical gradient-masking recipe for post-training alignment pipelines, confirming that uniform token weighting is suboptimal and computationally wasteful.

## Limitations & Future Work
- The empirical evaluations concentrate on competitive mathematical reasoning; open-ended natural language generation or code synthesis tasks with more flexible structural styles warrant further verification.
- The experiments focus on a 30B-MoE teacher to 4B-dense student distillation pairing; cross-family and extreme scale-gap dynamics remain to be explored.
- The binary gradient freeze mask ($\lambda=0$) is a blunt intervention; smooth, loss-curvature-aware adaptive damping functions could offer an even finer Pareto frontier.

## Related Work & Insights
- **vs TIP (Token Importance in On-Policy Distillation)**: While TIP boosts supervision on high-entropy and high-KL intersections, this paper demonstrates that the majority of high-loss positions are unproductive residuals, warning that loss-amplification schemes risk wasting capacity on unalignable structural tokens.
- **vs Forking Tokens in RLVR**: RLVR highlights high-entropy branching points where trajectory outcomes diverge; in contrast, this work shows that OPD's persistent high-loss tokens exhibit small individual gradient magnitudes that align with the global descent vector, yet stagnate due to optimizer second-moment accumulation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering identification and mechanistic characterization of the Rock Token phenomenon in OPD.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous combination of gradient geometry, causal knockout, multiple-testing controls, and full training runs.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive narrative structure connecting theoretical paradoxes to practical alignment recipes.
- Value: ⭐⭐⭐⭐⭐ Directly applicable to industrial-scale LLM post-training pipelines seeking substantial throughput acceleration.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)
- [\[NeurIPS 2026\] KL for a KL: On-Policy Distillation with Control Variate Baseline](kl_for_a_kl_on_policy_distillation_with_control_variate_baseline.md)
- [\[NeurIPS 2026\] SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision](sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision.md)
- [\[NeurIPS 2026\] Co-Evolving Policy Distillation](co_evolving_policy_distillation.md)
- [\[NeurIPS 2026\] Your Teacher Can’t Help You Here: Combating Supervision Fidelity Decay in On-Policy Distillation](your_teacher_cant_help_you_here_combating_supervision_fidelity_decay_in_on-polic.md)

</div>

<!-- RELATED:END -->
