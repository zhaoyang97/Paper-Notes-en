---
title: >-
  [Paper Note] ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery
description: >-
  [ICLR 2027][Model Compression][Structured Pruning] ReCal reweights structured pruning calibration with teacher-probe forward KL on teacher trajectories, improving post-OPD AIME math reasoning by up to 16.7 percentage points without altering pruning criteria or recovery training.
tags:
  - ICLR 2027
  - Model Compression
  - Structured Pruning
  - On-Policy Distillation
  - Knowledge Distillation
date: 2026-12-19
content_hash: b9e404446c3b9105
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/recal_calibrating_structured_pruning_for_on-policy_distillation_recovery/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/recal_calibrating_structured_pruning_for_on-policy_distillation_recovery/) for clean math rendering, diagrams, and cross-venue search.

# ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery

**Conference**: ICLR 2027  
**arXiv**: [2610.11332](https://arxiv.org/abs/2610.11332)  
**OpenReview**: [https://openreview.net/forum?id=zoxktKfA83](https://openreview.net/forum?id=zoxktKfA83)  
**Code**: [https://github.com/jianghoucheng/ReCal](https://github.com/jianghoucheng/ReCal)  
**Area**: Model Compression  
**Keywords**: Structured Pruning, On-Policy Distillation, Calibration Reweighting, Forward KL Divergence, Reasoning Recovery  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/recal_calibrating_structured_pruning_for_on-policy_distillation_recovery/](https://en.papernotes.org/ICLR2027/model_compression/recal_calibrating_structured_pruning_for_on-policy_distillation_recovery/)  

## TL;DR
This paper introduces ReCal, a plug-and-play recovery-aware calibration method that uses token-level forward KL between an unpruned teacher and a pruned probe on teacher trajectories to reweight pruning calibration statistics, substantially improving mathematical reasoning (up to +16.7 percentage points on AIME) and code generation after SFT-OPD recovery without changing the base pruning criterion or recovery pipeline.

## Background & Motivation
Structured pruning compresses large language models by removing entire feed-forward network (FFN) channels, attention heads, or layers, enabling direct deployment savings on standard hardware. For reasoning models that rely on long chains of thought, however, pruning severely degrades accuracy and requires post-pruning capability recovery. The prevailing recovery recipe uses two stages: offline distillation via supervised fine-tuning (SFT) on fixed teacher responses, followed by on-policy distillation (OPD) where a frozen teacher supervises trajectories sampled from the pruned student's own policy.

This two-stage pipeline suffers from an under-examined failure mode: even after offline SFT, pruned students frequently generate repetitive, truncated, or derailed prefixes, yet OPD queries teacher supervision precisely at those student-generated prefixes. On a flawed prefix, a teacher can agree with the student's local next-token prediction—such as teacher-confirmed repetition—so low reverse KL on student rollouts does not guarantee recovered reasoning. Fixed-prefix diagnostics in this paper reveal a sharp structural pattern behind this bottleneck: pruning damage is heavily concentrated on a small subset of vulnerable tokens, with the top 20% highest-damage tokens (Q5) accounting for over 80% of within-response KL divergence. Even after full SFT and OPD recovery, those same initially damaged tokens still carry 69.3% of the remaining discrepancy.

Standard calibration aggregates uniformly over calibration tokens, spending equal budget on insensitive tokens while allowing the hardest-to-recover predictions to be destroyed before distillation even starts. **Core idea: construct an unrecovered pruned probe using the base criterion, measure token-level forward KL between the teacher and probe on teacher trajectories, and use per-response normalized damage weights to reweight calibration statistics on the original unpruned model—preserving more recoverable channels while keeping the pruning rule, target widths, and SFT-OPD pipeline intact.**

## Method
ReCal operates strictly as a pre-pruning calibration plugin: rather than inventing a new channel-scoring formula or altering SFT/OPD objectives, it replaces uniform prompt-based calibration statistics with damage-weighted statistics computed on teacher trajectories, reshaping which FFN channels survive compression.

### Overall Architecture
The pipeline proceeds in three sequential stages. First, the base pruning criterion is applied at the target widths to obtain a temporary pruned probe, which is compared against the unpruned teacher on shared prefixes of teacher-generated responses to estimate token-level forward KL. Second, token damages are normalized within each response and used to recompute channel importance scores on the original unpruned model, producing the final pruning mask. Third, the resulting student goes through the exact same offline SFT and online OPD recovery procedure as the uncalibrated baseline.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unpruned Teacher +<br/>Balanced 4-Domain Responses"] --> B["Forward-KL Damage Localization<br/>Teacher vs. Probe on Shared Prefixes"]
    B --> C["Per-Response Normalized Weighting<br/>Prevent Long-Trace Dominance"]
    C --> D["Weighted Channel Rescoring<br/>Recompute Base Criterion on Teacher"]
    D --> E["Two-Stage SFT-OPD Recovery<br/>Unchanged Offline SFT + Online OPD"]
```

### Key Designs

**1. Forward-KL Damage Localization: pinpointing vulnerable teacher predictions on shared prefixes**

Measuring pruning damage on rollouts generated by the pruned model itself confounds structural capability loss with rollout drift once the student enters repetition or an invalid derivation. ReCal avoids this by evaluating the unpruned teacher and an unrecovered base-pruned probe on identical prefixes from teacher-generated responses (excluding prompt and padding tokens).

ReCal uses forward KL weighted by the teacher distribution because it specifically penalizes predictions that the teacher strongly supports but the pruned model fails to retain—the exact regime linked to sequence-level probability preservation via the KL chain rule and Pinsker's inequality (Appendix C). To keep estimation tractable over large vocabularies, ReCal retains the teacher's exact probabilities on its Top-16 tokens $S_{r,t}$ and collapses the remaining probability mass into a single residual bucket `other`, computing forward KL on this shared coarsened vocabulary:

$$\widehat{d}_{r,t}=\sum_{v\in S_{r,t}}p_{T}(v)\log\frac{p_{T}(v)}{p_{P}(v)}+p_{T}(\mathrm{other})\log\frac{p_{T}(\mathrm{other})}{p_{P}(\mathrm{other})}$$

Keeping the residual bucket—rather than renormalizing over Top-16 alone—ensures that probability mass leaking outside the teacher's top support is still captured as damage.

**2. Per-Response Normalized Weighting: neutralizing response-length bias in reasoning traces**

Teacher responses vary dramatically in length across domains and problems. Trajectory-level diagnostics show that summed token KL correlates strongly with response length (Spearman correlation 0.783–0.886 across probes). Directly aggregating raw token damages would let long mathematical derivations overwhelm shorter science or instruction-following traces, skewing the four-domain calibration balance.

To prevent length dominance, ReCal normalizes token damages within each response so that every response carries unit total weight (falling back to uniform weights over valid response tokens if the denominator is at most $10^{-9}$):

$$\widetilde{w}_{r,t}=\frac{\widehat{d}_{r,t}}{\sum_{u}\widehat{d}_{r,u}},\qquad \sum_{t=1}^{T_r}\widetilde{w}_{r,t}=1$$

This concentrates calibration focus on the most disrupted steps inside each trajectory while preserving equal representation across responses of different lengths.

**3. Weighted Channel Rescoring: plug-and-play adaptation for activation and gradient criteria**

Crucially, ReCal computes the weighted calibration statistics on the **original unpruned model** rather than on the probe, so any channel dropped by the probe remains eligible for selection in the final student. Per-layer retained FFN widths remain identical to the baseline (aligned to multiples of 128), and only the token aggregation changes from uniform to weighted expectation:

$$s_{j}^{\ell}=\frac{1}{R}\sum_{r=1}^{R}\sum_{t=1}^{T_{r}}\widetilde{w}_{r,t}c_{r,t,j}^{\ell},\qquad (m^{\star})_{j}^{\ell}=\mathbb{1}\bigl[j\in\operatorname{Top}_{k_{\ell}}(s^{\ell})\bigr]$$

This interface transfers cleanly across criteria: for activation-based adapters (Wanda-SP, FLAP WIFN, and Minitron), uniform second-moment or mean-absolute activation expectations are replaced with weighted expectations (with Minitron keeping its outer across-sequence squaring); for first-order gradient pruning (LLM-Pruner), token weights enter the response-token cross-entropy loss before differentiation over FFN projection parameters and groupwise scoring.

### Loss & Training
All paired Base and ReCal students undergo an identical two-stage recovery protocol to isolate the effect of structure selection:
- **Offline SFT**: Prompts are drawn from a 1:1:1:1 mixture of math, code, science, and instruction following, with targets generated by the unpruned teacher (temperature 0.6, top-p 0.95, truncated outputs filtered). Students train with AdamW (LR $10^{-5}$, cosine schedule with 5% warmup, batch size 32) for 2 epochs using next-token cross-entropy on assistant tokens only (20,480-token response limit).
- **Online OPD**: On a disjoint prompt pool, each update samples 64 prompts × 4 student rollouts (temperature 1.0, repetition penalty 1.05) for 200 updates at constant LR $10^{-6}$. Rather than full-vocabulary reverse KL, the practical implementation normalizes student probabilities $\widetilde{p}_S$ over the student's Top-16 tokens and feeds $-\widetilde{p}_S(v\mid h_t)[\log p_S(v\mid h_t)-\log p_T(v\mid h_t)]$ directly as the advantage in a clipped policy update (clip ratio 0.2), without GAE or external task rewards.

## Key Experimental Results
Experiments evaluate Qwen3-8B (thinking mode) and Qwen3-4B-Instruct-2507 (non-thinking mode). The main setting removes roughly 25% of total parameters by pruning gated FFN widths uniformly across layers (8B: 12,288 → 7,680; 4B: 9,728 → 6,144). Benchmarks cover math (AIME 2024–2026, averaged over 8 samples per problem), science (GPQA-Diamond), instruction following (IFBench strict instruction-level accuracy, IFB-S), and code generation (LiveCodeBench-v5 pass@1).

### Main Results
Comparison at ~25% whole-model parameter reduction for the default Wanda + ReCal configuration against four structured pruning baselines (scores in %):

| Model & Method | Stage | AIME24 | AIME25 | AIME26 | GPQA | IFB-S | LCB-v5 | Avg. |
|----------------|-------|--------|--------|--------|------|-------|--------|------|
| Qwen3-8B Unpruned | — | 66.2 | 55.8 | 62.1 | 54.5 | 23.0 | 46.4 | 51.3 |
| 8B Minitron | OPD | 16.7 | 10.0 | 15.4 | 35.9 | 21.2 | 19.9 | 19.9 |
| 8B FLAP | OPD | 31.7 | 25.4 | 30.0 | 43.4 | 20.1 | 24.7 | 29.2 |
| 8B LLM-Pruner | OPD | 18.8 | 7.9 | 10.4 | 34.8 | 22.4 | 17.5 | 18.6 |
| 8B Wanda | Pruned | 2.5 | 2.1 | 2.1 | 26.8 | 20.6 | 4.2 | 9.7 |
| 8B Wanda | SFT | 41.7 | 34.6 | 34.2 | 45.5 | 21.5 | 25.3 | 33.8 |
| 8B Wanda | OPD | 46.7 | 36.7 | 41.7 | 42.4 | 19.5 | 25.9 | 35.5 |
| **8B ReCal (Wanda+ReCal)** | Pruned | 33.3 | 23.7 | 20.0 | 35.4 | 20.1 | 16.9 | 24.9 |
| **8B ReCal (Wanda+ReCal)** | SFT | 51.7 | 39.6 | 46.3 | 43.4 | 21.5 | 26.5 | 38.2 |
| **8B ReCal (Wanda+ReCal)** | OPD | **52.9** | **42.9** | **49.6** | 40.4 | 18.3 | **28.3** | **38.7** |
| Qwen3-4B Unpruned | — | 63.3 | 45.8 | 54.2 | 60.6 | 34.3 | 31.9 | 48.4 |
| 4B Minitron | OPD | 6.2 | 2.1 | 6.2 | 35.4 | 30.2 | 21.7 | 17.0 |
| 4B FLAP | OPD | 27.9 | 17.5 | 19.2 | 38.9 | 30.8 | 22.3 | 26.1 |
| 4B LLM-Pruner | OPD | 8.7 | 0.8 | 8.7 | 35.9 | 27.9 | 15.1 | 16.2 |
| 4B Wanda | Pruned | 13.3 | 5.4 | 6.7 | 40.4 | 29.7 | 5.4 | 16.8 |
| 4B Wanda | SFT | 29.6 | 23.7 | 20.4 | 47.0 | 27.3 | 20.5 | 28.1 |
| 4B Wanda | OPD | 35.8 | 32.5 | 28.7 | 44.4 | 29.7 | 24.7 | 32.6 |
| **4B ReCal (Wanda+ReCal)** | Pruned | 20.4 | 10.4 | 10.8 | 37.9 | 30.2 | 15.1 | 20.8 |
| **4B ReCal (Wanda+ReCal)** | SFT | 41.7 | 31.7 | 29.2 | 43.9 | 27.3 | 22.9 | 32.8 |
| **4B ReCal (Wanda+ReCal)** | OPD | **42.5** | **34.2** | **35.0** | **47.0** | 28.8 | **25.3** | **35.5** |

### Ablation Study
The paper evaluates the combined calibration intervention rather than isolating teacher trajectories from KL weighting (explicitly noted in Section 7), and validates the mechanism through cross-criterion plug-and-play tests, compression-ratio sweeps, and fixed-prefix damage tracking:

| Analysis Axis | Config / Comparison | Key Metric Change | Note |
|---------------|---------------------|-------------------|------|
| Plug-and-play across criteria (8 pairs) | Base vs. Base+ReCal (OPD) | AIME 7/8 wins (up to +16.7 pts); LCB-v5 7/8 wins; GPQA 5/8 wins; IFB-S 0/8 wins | All 6 activation-based pairs improve on math; sole math exception is 8B LLM-Pruner (12.4%→9.2%, while GPQA +10.1 and LCB-v5 +10.8) |
| Compression-ratio sweep (15%/25%/35%) | Wanda vs. Wanda+ReCal (SFT AIME) | 8B: +3.6 / +9.0 / +14.6 pts; 4B: +1.8 / +9.6 / +7.6 pts | ReCal beats Base in all 18/18 model-criterion-ratio SFT comparisons; at 35%, 8B retains 27.1% vs. 12.5% |
| Vulnerable-token residual error (8B Wanda) | Fixed Q5 group post-OPD KL | 0.627 → 0.470 (-25.1%, paired diff -0.157 nats) | 95% CI [-0.177, -0.140]; Q3–Q5 improve after OPD while Q1/Q2 changes are not significant |
| Persistence across recovery (8-pair mean) | SFT vs. OPD AIME advantage | +7.9 pts (SFT) → +7.7 pts (OPD) | Calibration gains are established by SFT and persist cleanly through OPD |

### Key Findings
- **Reasoning survives pruning before any recovery**: Immediately after pruning, 8B Wanda + ReCal retains 25.7% three-year AIME accuracy versus just 2.2% for standard Wanda (4B: 13.9% vs. 8.5%), showing that damage-weighted calibration directly preserves critical reasoning channels.
- **Channel replacement concentrates in deeper layers**: Activation-based pairs keep 75.8%–79.3% of baseline deletions (Spearman rank correlation 0.784–0.839), with larger mask changes in middle and late layers; 4B LLM-Pruner replaces 37.6% of its deletion set.
- **Task trade-offs are real**: While math and code benefit broadly, IFBench declines in all 8 pairs even though instruction responses exhibit high mean KL damage—demonstrating that high token divergence is not interchangeable with task importance across all capabilities.
- **Improved generation completion**: Across all 7 post-OPD pairs with completion diagnostics, ReCal yields 12 to 116 net rescued completions per 720 paired AIME rollouts, and 8B models enter OPD with 1.9–3.6 percentage points higher teacher-student Top-16 overlap.

## Highlights & Insights
- **Linking pre-recovery signals to post-recovery bottlenecks**: The fixed-prefix tracking in Section 3 provides crisp empirical motivation, showing that the top 20% initially damaged tokens still carry 69.3% of residual KL after full SFT + OPD recovery.
- **Low-friction plug-and-play engineering**: ReCal leaves target widths, base scoring formulas, and SFT/OPD training code untouched, requiring only a single probe pass and normalized reweighting to unlock substantial reasoning gains across 7 of 8 model-criterion pairs.
- **Thoughtful calibration details for reasoning LLMs**: Combining Top-16 + residual-bucket forward KL (to catch tail probability leakage) with per-response normalization (to prevent long chain-of-thought traces from dominating) directly addresses practical failure modes of reasoning-model calibration and transfers naturally to quantization calibration or distillation initialization.

## Limitations & Future Work
- **Confounded teacher-trajectory and weighting effects**: Baselines calibrate on prompts whereas ReCal uses both teacher responses and forward-KL weights; an ablation with uniformly weighted teacher responses is missing, leaving the separate contribution of trajectory choice versus damage weighting unresolved.
- **Narrow architectural and model scope**: Experiments only cover uniform-width gated FFN pruning on two Qwen3 checkpoints; generalization to attention-head pruning, layer pruning, non-uniform layerwise sparsity, and other model families remains untested.
- **Instruction-following regressions and gradient-criterion sensitivity**: IFBench drops in all 8 pairs and 8B LLM-Pruner regresses by 3.2 points on AIME, suggesting that raw forward KL may over-prioritize high-entropy reasoning tokens at the expense of strict formatting constraints; future work could investigate task-aware weighting or criterion-agnostic probes (given the 0.963–0.975 cross-probe damage rank correlation observed in Appendix B.3).

## Related Work & Insights
- **vs NIRVANA / DarwinLM (recovery-aware structured pruning)**: DarwinLM evaluates candidate architectures via brief training in an evolutionary search and NIRVANA models fine-tuning dynamics with function-space saliency and KL sample selection; ReCal avoids candidate training and layer-budget search by fixing per-layer widths and reweighting tokens within each trajectory using an unrecovered probe—much cheaper, though without cross-layer width reallocation.
- **vs ShortOPD / Entropy-Aware OPD (modifying OPD recovery)**: ShortOPD schedules short-to-long rollouts to curb teacher-confirmed repetition and Entropy-Aware OPD adapts the online forward-KL objective using teacher uncertainty; these intervene during recovery training, making them orthogonal and composable with ReCal's pre-recovery structure selection.
- **vs RESP / RED (reasoning-oriented compression)**: RESP scores channels via decode-only gradients on self-generated reasoning traces and RED uses activation-aware initialization for reasoning distillation; ReCal instead uses teacher-probe forward KL on fixed teacher prefixes to explicitly protect disrupted teacher-supported continuations.

## Rating
- Novelty: ⭐⭐⭐⭐ Sharp problem framing linking pruning calibration to persistent OPD residual error, though the core mechanism (teacher trajectories + forward-KL weighting) is straightforward.
- Experimental Thoroughness: ⭐⭐⭐⭐ Covers two models, four pruning criteria, three compression ratios, and thorough fixed-prefix and rollout diagnostics, missing only a uniform-weight teacher-response ablation.
- Writing Quality: ⭐⭐⭐⭐⭐ Disciplined and candid reporting that clearly surfaces IFBench trade-offs, the 8B LLM-Pruner exception, and theoretical scope limits.
- Value: ⭐⭐⭐⭐ Immediately reusable pre-pruning calibration recipe for teams running structured pruning followed by distillation recovery on reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation](up-mopd_update_projection_in_multi-teacher_on-policy_distillation.md)
- [\[ICLR 2027\] Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?](do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod.md)
- [\[ICLR 2027\] From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation](from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio.md)
- [\[NeurIPS 2026\] SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision](../../NeurIPS2026/model_compression/sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision.md)
- [\[ACL 2025\] STUN: Structured-Then-Unstructured Pruning for Scalable MoE Pruning](../../ACL2025/model_compression/stun_moe_pruning.md)

</div>

<!-- RELATED:END -->
