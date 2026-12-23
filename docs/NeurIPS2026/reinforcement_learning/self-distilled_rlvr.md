---
title: >-
  [Paper Note] Self-Distilled RLVR
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Reinforcement Learning][Self-Distillation] RLSD uses verifiable rewards to set the sign of token advantages and reference-conditioned self-distillation to adjust their magnitude, reaching 56.18% mean accuracy across five multimodal reasoning benchmarks.
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "Self-Distillation"
  - "Credit Assignment"
  - "Verifiable Rewards"
  - "Privileged Information Leakage"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/self-distilled_rlvr/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/self-distilled_rlvr/) for clean math rendering, diagrams, and cross-venue search.

# Self-Distilled RLVR

**Conference**: NeurIPS 2026  
**arXiv**: [2604.03128](https://arxiv.org/abs/2604.03128)  
**OpenReview**: [https://openreview.net/forum?id=TAt6jrbMb8](https://openreview.net/forum?id=TAt6jrbMb8)  
**Paper**: [https://arxiv.org/abs/2604.03128](https://arxiv.org/abs/2604.03128)  
**Area**: Reinforcement Learning  
**Keywords**: Reinforcement Learning, Self-Distillation, Credit Assignment, Verifiable Rewards, Privileged Information Leakage  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/self-distilled_rlvr/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/self-distilled_rlvr/)  

## TL;DR
RLSD preserves the sign of GRPO's group-relative advantage and uses reference-conditioned self-distillation to adjust token advantage magnitudes, outperforming GRPO by 2.32 percentage points on average across five multimodal reasoning benchmarks.

## Background & Motivation
In reinforcement learning with verifiable rewards (RLVR), the verifier can tell whether the final answer is right but not which step made it right. GRPO therefore gives every token in a response the same advantage: pivotal calculations and connective wording receive the same reinforcement or penalty. On-policy distillation (OPD) lets an external teacher score student rollouts token by token, but it requires maintaining an additional model and compatible vocabularies for direct token-distribution comparisons.

On-policy self-distillation (OPSD) uses one model in both roles, giving the teacher extra context such as a reference answer or reasoning trace. Figures 2–3 show that, in the tested setting, OPSD's validation accuracy rises and then declines, and the model refers at test time to a solution it was not given. The paper calls this behavior privileged information leakage; it is not evidence that the model reproduced the reference answer verbatim.

**Core idea: Rather than make the student imitate the reference-conditioned teacher distribution, use the probability changes induced by the reference answer to redistribute credit from the environment reward.**

## Method

### Overall Architecture
For each question, the student samples a group of responses. The verifier checks final answers and the binary rewards are centered and normalized within the group to produce each response's group-relative advantage $A$. The teacher reads those same responses with the reference answer to compute privileged information gain for the sampled tokens. Sign-aware reweighting combines that gain with the sign of $A$, and clipping and annealing limit the change in weights. The resulting token advantages replace uniform advantages in GRPO; inference needs only the question and the student policy, not the teacher or reference answer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Question and student policy"] --> B["On-policy sampling<br/>Generate a group of responses"]
    B --> C["Verify final answers<br/>Compute group-relative advantages"]
    B --> D["Privileged Information Gain<br/>Same responses, with and without the reference"]
    C --> E["Sign-Aware Reweighting"]
    D --> E
    E --> F["Clipping and Annealing"]
    F --> G["Update the student policy"]
```

### Key Designs
**1. Privileged Information Gain: Compare the same token in two contexts**

For a token $y_t$ already sampled by the student, both branches read the same question and response prefix. The teacher additionally receives the final reference answer $r$; the two roles use the same model in principle, while the experiments use a periodically refreshed teacher snapshot. Let $P_T$ and $P_S$ be the two probabilities assigned to $y_t$. Their log difference $\Delta_t=\operatorname{sg}(\log P_T-\log P_S)$ says whether the reference answer makes the token more or less likely. Stop-gradient, denoted by $\operatorname{sg}$, makes this a weight rather than a gradient for imitating the teacher distribution. The teacher does not generate a new response; it adds one forward pass per response.

**2. Sign-Aware Reweighting: Use the ratio for positive advantages and its reciprocal for negative ones**

Preserving the original sign is not enough. If the same evidence ratio were applied to correct and incorrect responses, teacher-supported tokens would receive both stronger reinforcement and stronger penalties. RLSD instead uses the sign of the advantage to orient the log difference:

$$
w_t=\exp\!\bigl(\operatorname{sign}(A)\Delta_t\bigr).
$$

In a mixed-outcome group, correct responses use $P_T/P_S$, giving more positive credit to tokens supported by the reference answer. Incorrect responses use $P_S/P_T$, assigning a larger penalty to tokens made less likely by the reference. Unchanged probabilities give a weight of $1$, and if $A=0$ the reweighted advantage remains zero. The Bayesian interpretation in Appendix A.5 applies to the raw ratio $P_T/P_S$, not the reciprocal used for $w_t$ when the advantage is negative: if both branches consistently approximate the relevant conditionals of one joint distribution, the raw ratio approximates $P(r\mid x,y_{\le t})/P(r\mid x,y_{<t})$. This measures evidence of compatibility, not a token's causal contribution to correctness.

**3. Clipping and Annealing: Limit how much credit the teacher can redistribute**

Algorithm 1 clips $w_t$ to $[1-\epsilon_w,1+\epsilon_w]$ and interpolates with a weight of $1$ so that individual probability ratios cannot overwhelm the group-relative advantage:

$$
\hat A_t=A\bigl[(1-\lambda)+\lambda\operatorname{clip}(w_t,1-\epsilon_w,1+\epsilon_w)\bigr].
$$

The experiments use $\epsilon_w=0.2$ and linearly decay $\lambda$ from $0.5$ to $0$ over the first 50 training steps. The initial multiplier is therefore only in $[0.9,1.1]$, and the range narrows over time. A positive multiplier preserves each sampled token's advantage sign, but changing relative weights can still rotate the aggregate parameter gradient. Appendix A.6 establishes sign preservation, the absence of additional teacher-selected imitation targets, and bounded teacher weights; these properties do not guarantee that outputs never exhibit leakage or that training must converge.

### Loss & Training
Following §4.2, replace $A$ with $\hat A_t$ in GRPO's clipped surrogate. The current-to-old policy probability ratio remains the basis for GRPO's policy clipping; it is distinct from the teacher-to-student evidence ratio used to assign credit. Equation (16) instead shows a minimum over evidence weights and does not include GRPO's policy ratio. This note follows the advantage calculation in Algorithm 1 and the integration described in §4.2 without treating these expressions as equivalent.

The experiments use lower and upper policy clipping thresholds of $0.2$ and $0.28$ for GRPO-based methods, with no KL penalty or entropy regularization. RLSD adds no distillation loss or auxiliary value head. The teacher snapshot is synchronized with the student every 10 training steps and frozen between refreshes. At $\lambda=0$, advantage construction reverts to standard GRPO, but training continues from the policy shaped by earlier reweighting.

## Key Experimental Results

### Main Results
The base model is Qwen3-VL-8B-Instruct, post-trained on MMFineReason-123K, a hard subset retaining questions that Qwen3-VL-4B-Thinking failed to answer on all 4 independent attempts. Training samples 8 responses per question at temperature 1.0; prompt and response limits are each 4096 tokens during both training and evaluation. GRPO, GRPO + OPSD, and RLSD use a learning rate of $10^{-6}$, versus $10^{-5}$ for OPSD and SDPO. The privileged context also differs: verified reasoning traces for OPSD, a previously successful rollout for SDPO, and only the final reference answer for RLSD. The values below reproduce Table 2 as accuracy (%), with an equally weighted mean over the five benchmarks.

| Model / Method | MMMU | MathVista | MathVision | ZeroBench | WeMath | Mean Accuracy |
|----------------|------|-----------|------------|-----------|--------|---------------|
| Base LLM (without this study's post-training) | 62.44 | 73.80 | 47.37 | 19.76 | 54.10 | 51.49 |
| GRPO (standard RLVR) | 65.11 | 76.20 | 48.82 | 22.60 | 56.57 | 53.86 |
| OPSD (on-policy self-distillation) | 63.82 | 75.10 | 47.53 | 21.06 | 54.95 | 52.49 |
| SDPO (rich-feedback self-distillation) | 65.11 | 74.00 | 47.27 | **25.15** | 52.19 | 52.74 |
| GRPO + OPSD (linear loss combination) | 63.22 | 75.90 | 48.52 | 22.16 | 54.76 | 52.91 |
| **RLSD (proposed)** | **67.22** | **78.10** | **52.73** | 24.85 | **58.00** | **56.18** |

### Ablation Study
Figure 3 varies the OPSD distillation target; it does not ablate individual RLSD components. Figure 1 compares optimization steps, not wall-clock time or total compute.

| Source | Comparison | Observation | Interpretation limit |
|--------|------------|-------------|----------------------|
| Fig. 1(b) | RLSD (200 steps) vs. GRPO (200 / 400 steps) | 200-step RLSD exceeds 400-step GRPO | The cached caption does not give the exact 400-step mean |
| Fig. 3(a,b) | Full vocabulary, teacher Top-1, and student Top-1 over 100 steps | Leakage counts rise for all three OPSD variants; teacher Top-1 is highest, student Top-1 lowest | This does not establish zero leakage counts for RLSD |
| Fig. 3(c) | On-policy teacher–student KL for OPD vs. OPSD | OPD continues to decline; OPSD drops briefly and then plateaus | The curves are consistent with a KL floor but do not prove the optimum was reached |
| Fig. 5(c) | Clipping ratio during RLSD training | About 3%–6% | A clipping frequency, not an accuracy or leakage rate |

### Key Findings
- **Where the gains occur**: Mean accuracy is 4.69 percentage points above the base model, 2.32 above GRPO, and 3.27 above GRPO + OPSD. RLSD exceeds GRPO by 3.91 points on MathVision, but trails SDPO by 0.30 points on ZeroBench.
- **Training dynamics**: Over the 200 steps in Figure 5, RLSD improves faster initially, reaches a higher training reward, and retains higher policy entropy than GRPO. These observations do not by themselves establish the mechanism or convergence over longer runs.
- **Qualitative credit assignment**: In Figure 6, counting and subtraction receive greater positive credit in a correct rollout, while the equation from a misread bar diagram and its wrong answer receive stronger penalties in an incorrect rollout. Two examples are not a systematic evaluation of step-level attribution.

## Highlights & Insights
- **Separate the KL floor from training behavior**: Section 3.2.1 and Appendix A.1 decompose forward KL for a fixed teacher, question, and response prefix. Averaged over the reference information, the loss is the KL from the marginal teacher to the student plus $I(Y_t;R\mid X,Y_{<t})$. A student capable of representing the marginal teacher can eliminate only the first term. The second is positive only if the teacher distribution varies with the hidden reference, and it can change when the teacher changes across steps.
- **A per-sample deviation is not bias in the mean gradient**: The reference-specific deviation in Appendix A.2 has zero mean at the fixed context but can affect individual updates. Its variance generally includes cross terms between vocabulary entries; mutual information alone does not establish a monotonic relation. Nor does the KL floor alone imply training collapse. Figure 3 supplies behavioral evidence for the tested setting.
- **Only an outcome-level reference is needed**: RLSD does not require a verified reasoning trace. It is not free: it pays for an extra teacher forward pass to obtain token weights, but adds neither an external large teacher nor a process reward model.

## Limitations & Future Work
- **Empirical scope**: The reported measurements cover one multimodal base model and one hard training subset. Section 8 mentions preliminary results on text reasoning, video understanding, and other model families, but does not give numbers for them in this version.
- **Evidence is not attribution**: The Bayesian interpretation depends on a consistent approximation to both conditional distributions. Long reference prompts or imperfect comprehension can make the ratio noisy, and sign preservation cannot correct an erroneous verifier judgment.
- **Individual effects are unmeasured**: The report does not isolate the effects of sign-aware weighting, clipping, annealing, or teacher refresh frequency. Comparisons across baselines also need to account for different learning rates and sources of privileged context.

## Related Work & Insights
- **vs GRPO [1]**: The verifier still determines the response-level advantage; RLSD changes only how the sampled tokens in a response are weighted.
- **vs OPSD / SDPO [7, 8]**: These baselines use privileged context for distillation supervision. RLSD uses it only as a stop-gradient advantage multiplier, without fitting the teacher distribution.
- **vs OPD / MOPD [4, 6]**: RLSD does not use an independently trained large teacher. The GRPO + OPSD entry in Table 2 is inspired by MOPD, not a direct comparison with the original MOPD method.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Starts from information asymmetry and uses teacher probability differences for credit assignment rather than imitation.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers five multimodal reasoning benchmarks and training diagnostics, but needs broader model coverage and component ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Connects the theoretical motivation to the algorithm clearly, though Eq. (16) should be distinguished from the integration description.
- Value: ⭐⭐⭐⭐⭐ Offers an RLVR credit assignment approach without an external teacher model or step-by-step annotation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Beyond Pass@1: Self-Play with Variational Problem Synthesis Sustains RLVR](../../ICLR2026/reinforcement_learning/beyond_pass_1_self-play_with_variational_problem_synthesis_sustains_rlvr.md)
- [\[NeurIPS 2026\] Advancing Entropy-Level Credit Assignment in RLVR via Proximal Entropy Policy Optimization](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/advancing_entropy-level_credit_assignment_in_rlvr_via_proximal_entropy_policy_op/)
- [\[NeurIPS 2026\] Self-Improving World Modelling with Latent Actions](self-improving_world_modelling_with_latent_actions.md)
- [\[ICML 2026\] Beyond the Proxy: Trajectory-Distilled Guidance for Offline GFlowNet Training](../../ICML2026/reinforcement_learning/beyond_the_proxy_trajectory-distilled_guidance_for_offline_gflownet_training.md)
- [\[NeurIPS 2026\] Stabilizing Knowledge, Promoting Reasoning: Dual-Token Constraints for RLVR](stabilizing_knowledge_promoting_reasoning_dual-token_constraints_for_rlvr.md)

</div>

<!-- RELATED:END -->
