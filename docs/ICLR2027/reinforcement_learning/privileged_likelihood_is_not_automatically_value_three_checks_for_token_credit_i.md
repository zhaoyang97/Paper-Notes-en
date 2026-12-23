---
title: >-
  [Paper Note] Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation
description: >-
  [ICLR 2027][Reinforcement Learning][On-Policy Self-Distillation] A three-check theoretical and empirical framework showing that privileged-likelihood scores do not automatically equal token action values, explaining severe RLVR degradation on AIME 2025 and strong SDPO gains on SciKnowEval Biology.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - On-Policy Self-Distillation
  - Token Credit Assignment
  - RLVR
date: 2026-12-19
content_hash: 289a9e02d518ea93
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i/) for clean math rendering, diagrams, and cross-venue search.

# Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation

**Conference**: ICLR 2027  
**arXiv**: [2608.09263](https://arxiv.org/abs/2608.09263)  
**OpenReview**: [https://openreview.net/forum?id=vhGIb7G58i](https://openreview.net/forum?id=vhGIb7G58i)  
**Area**: Reinforcement Learning  
**Keywords**: On-Policy Self-Distillation, Token Credit Assignment, Privileged-Likelihood Score, Reinforcement Learning, Mathematical Reasoning  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i/](https://en.papernotes.org/ICLR2027/reinforcement_learning/privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i/)  

## TL;DR
This paper introduces a three-check diagnostic framework for on-policy self-distillation (OPSD) covering outcome alignment, cross-fitted self-dependence, and loss-to-gradient dynamics, demonstrating that privileged-likelihood scores do not automatically track token action values: on AIME 2025 the score separates correct from incorrect trajectories at chance level (AUC=0.505) and all five dense RL variants trail outcome-only GRPO by 30–40 pp (24.2%–33.9% vs 64.2%), whereas on SciKnowEval Biology strong trajectory separation (AUC=0.813–0.924) accompanies +26.8–28.0 pp SDPO gains.

## Background & Motivation
Reinforcement learning from verifiable rewards (RLVR), exemplified by GRPO, has become a standard post-training paradigm for reasoning in large language models, yet exact-answer verifiers emit only a single scalar reward at the end of a trajectory. Broadcasting that sequence-level advantage uniformly across all tokens assigns the same supervision to a decisive algebraic insight and a boilerplate formatting token. To obtain denser token-level credit, on-policy self-distillation (OPSD) methods such as SDPO, RLSD, and RLCSD condition a frozen or self-copied teacher on privileged training-time context—such as reference solutions, environment feedback, or judge critiques—and use the resulting one-sided or two-sided log-likelihood ratio (the privileged-likelihood score) as token-level supervision.

The central tension is that existing OPSD recipes implicitly treat this privileged-likelihood score as a proxy for the token-level action value $Q^\pi(s_t, v)$, even though the two quantities answer fundamentally different questions: a likelihood ratio measures how the model's token preference shifts when extra context is added, whereas an action value estimates the expected terminal utility of selecting that token and continuing under policy $\pi$. In practice, concurrent studies have surfaced sharply conflicting outcomes—some report that privileged teachers overfit reference surface forms, ignore solution correctness, or suppress exploration, while others report gains when anchoring token scores to verifier rewards or altering privileged context construction—leaving practitioners without a principled way to tell when dense distillation will help or hurt.

Rather than proposing another distillation loss, this paper reframes privileged-likelihood scores as empirical hypotheses that must be validated before entering policy optimization. **Core idea: audit any privileged-likelihood token score through three separate theoretical and empirical checks—outcome alignment (Q1), feedback self-dependence via cross-fitting (Q2), and loss-to-gradient dynamics (Q3)—before treating likelihood shifts as token-level credit.**

## Method

### Overall Architecture
The paper organizes on-policy self-distillation into a three-stage diagnostic framework along the pipeline from privileged token scoring to parameter updates. Given a prompt $x$ and a rollout $y \sim \pi_{\mathrm{old}}(\cdot \mid x)$, a privileged teacher $q_{\mathrm{score}}$ conditioned on a helpful context $c$ (one-sided) or a helpful/harmful pair $(c^+, c^-)$ (two-sided) produces raw token-level log-likelihood contrasts $d$ or $d_\pm$. Before allowing those scores to shape updates to policy parameters $\theta$, the framework independently inspects whether the score tracks task utility, whether self-generated feedback introduces circular agreement, and how centering, gating, and regularization transform token advantages into parameter gradients.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Sampled Rollouts & Privileged Context<br/>Compute one-sided / two-sided scores"] --> B["Outcome-Alignment Check (Q1)<br/>Verify action-value alignment<br/>and screen trajectory AUC"]
    B --> C["Cross-Fitting Self-Dependence Check (Q2)<br/>Score with donor-rollout feedback<br/>to remove target self-dependence"]
    C --> D["Loss-to-Gradient Dynamics Check (Q3)<br/>Track centering, clipping & KL<br/>from token scores to parameter gradients"]
    D -->|All three checks pass| E["Use as Validated Token Credit<br/>in RL Policy Updates"]
    D -->|Any check fails| F["Flag Biased Supervision<br/>Fallback or Redesign Context"]
```

### Key Designs

**1. Outcome-Alignment Check (Q1): Testing whether likelihood ratios track action values**

To address the implicit assumption that a likelihood ratio automatically ranks token utility, the authors establish an exact local equivalence condition (Proposition 1): at an interior policy, a token score $d(s, \cdot)$ induces a proportional first-order change to the action value $Q^\pi(s, \cdot)$ across all zero-sum probability perturbations if and only if there exist token-independent state scalars $\omega_0(s)$ and $\omega_1(s) > 0$ such that

$$d(s, v) = \omega_0(s) + \omega_1(s)\, Q^\pi(s, v).$$

Under binary terminal rewards, hindsight credit assignment shows that a log-ratio $\log(q_1(v \mid s) / q_0(v \mid s))$ equals the log-odds shift $\operatorname{logit} P(U=1 \mid s, v) - \operatorname{logit} P(U=1 \mid s)$—and thus monotonically ranks action values—only when $q_1$ and $q_0$ are coherent success and failure conditionals of a single joint distribution. Free-form "helpful" and "harmful" critiques generated by an LLM judge rarely satisfy this coherence requirement and often differ in formatting, length, or masked values. The authors therefore propose trajectory-level AUC (pooled, length-adjusted, and within-prompt) as a necessary first-pass screen: if averaged token scores cannot even separate correct trajectories from incorrect ones, the underlying token scores cannot be assigning accurate credit.

**2. Cross-Fitting Self-Dependence Check (Q2): Isolating target-to-feedback circularity**

When privileged context is a judge critique or environment feedback written after reading the student's rollout, the scoring context $c(y)$ depends directly on the trajectory $y$ being evaluated. As a result, a high likelihood score can merely reflect textual agreement between the rollout and a description written specifically about it—even when the rollout is wrong.

To test whether apparent signal survives removing this loop, the authors introduce a prompt-grouped cross-fitting protocol: rollout–feedback pairs within each prompt are partitioned into folds via a content-independent random permutation, and each target rollout $y^{\mathrm{tar}}$ is scored using feedback $c$ generated from a donor rollout in the opposite fold. Proposition 2 proves target-side conditional independence, $c \perp y^{\mathrm{tar}} \mid x, f$. Crucially, the authors emphasize that cross-fitting defines a distinct held-out-feedback scoring rule rather than a debiased estimator of own-rollout scoring; independence alone never guarantees that the resulting objective aligns with task utility, so the cross-fitted score must still pass Q1.

**3. Loss-to-Gradient Dynamics Check (Q3): Tracing centering, loss geometry, and weighting to parameter updates**

Even a score with nonzero signal passes through a chain of transformations—$d_\pm \to A^C \to A_{i,t} \to \nabla_{\mathbf{z}}\mathcal{L} \to \nabla_\theta\mathcal{L}$—that can distort or reverse its effect. Subtracting the policy-weighted baseline $\sum_{v'} \pi_{\mathrm{old}}(v' \mid s) d_\pm(s, v')$ yields the centered token advantage $A^C$, whose mean can have either sign for two-sided scores, allowing centering to flip a positive raw score into a negative update.

Near confident predictions where off-token mass $\varepsilon = 1 - \pi_\theta(v \mid s) \to 0$, Proposition 3 proves that the Euclidean-logit gradient magnitude decays as $O(\varepsilon)$ for bounded additive scores and as $\Theta(\varepsilon \log(1/\varepsilon))$ for reverse KL toward a fixed full-support target, concentrating update mass onto high-entropy positions where the model is most uncertain. Finally, Proposition 4 refutes the common intuition that preserving each token's advantage sign and mean-one total weight preserves the policy gradient: because per-token score-function vectors $h_{i,t} = \nabla_\theta \log \pi_\theta(v_{i,t} \mid s_{i,t})$ point in different directions in parameter space, reweighting $A_i^U$ by positive mean-one weights $w_{i,t}$ still shifts the expected parameter gradient $g_A - g_U$, as shown by a closed-form two-coordinate counterexample.

### Loss & Training
In the main AIME experiments, all six configurations share the same base model (`gpt-oss-20b`, low effort), DeepScaleR training data, optimizer, rollout batches, and equivalent-answer verifier. Outcome-only GRPO uses the leave-one-out utility advantage $A_i^U = U_i - \frac{1}{K-1}\sum_{j \neq i} U_j$. All five dense-reward variants enable the two-sided token term $d_\pm(s_{i,t}, v) = \log q_{\mathrm{score}}(v \mid s_{i,t}, c_i^+) - \log q_{\mathrm{score}}(v \mid s_{i,t}, c_i^-)$ only when $A_i^U \neq 0$, clip the combined advantage to $[-1, 1]$ (with advantage normalization disabled), and apply PPO importance-ratio clipping:

- **Three additive variants**: compress centered advantages via $B(z) = 0.5\tanh(z/0.5)$ into $[-0.5, 0.5]$ and prevent the token term from reversing the sign of $A_i^U$, toggling low-entropy gating $g_{H,i,t} = \min(1, H_{i,t}/0.2)$, pre-centering source clipping $d_\pm^{\mathrm{clip}} = \operatorname{clip}(d_\pm, -2, 2)$, or both.
- **Two KL-regularized variants**: incorporate the log-ratio against a fixed reference policy $\ell(s, v) = \log \frac{\pi_{\mathrm{old}}(v \mid s)}{\pi_{\mathrm{ref}}(v \mid s)}$. Full KL uses $A_{i,t}^{C,\mathrm{full}} = \operatorname{ctr}_{s_{i,t}}[d_\pm^{\mathrm{clip}} - \ell](v_{i,t})$, while Projected KL keeps only the least-squares component aligned with the feedback score via slope $\widehat{\gamma}_{s_{i,t}}$, giving $A_{i,t}^{C,\mathrm{proj}} = 0.25(1 - \widehat{\gamma}_{s_{i,t}})A_{i,t}^{C,\mathrm{clip}}$.
- **Positive comparison**: Qwen3-8B (thinking disabled and enabled) is trained with one-sided SDPO on SciKnowEval Biology using only the gold answer (`"The correct answer is [gold answer]."`) as privileged context and evaluated via held-out Avg@8 on 50 questions.

## Key Experimental Results

### Main Results
At the latest shared AIME 2025 checkpoint (update 49), every dense token-score configuration substantially underperforms outcome-only GRPO (all exact paired sign-flip $p$-values fall below the 0.005 Bonferroni threshold). By contrast, on SciKnowEval Biology, one-sided SDPO achieves large held-out gains alongside strong trajectory-level outcome separation.

| Benchmark & Model | Configuration | Core Advantage / Signal | Accuracy (AIME Avg@4 / Bio Avg@8) | Gain (pp) |
|---|---|---|---|---|
| AIME 2025 (`gpt-oss-20b`) | Outcome-only GRPO | $A_i^U$ | 64.2% | – |
| AIME 2025 (`gpt-oss-20b`) | Entropy-gated additive | $A_i^U + g_{H,i,t} B(A_{i,t}^C)$ | 33.9% | -30.4 [-42.9, -17.9] |
| AIME 2025 (`gpt-oss-20b`) | Entropy-gated + source-clipped | $A_i^U + g_{H,i,t} B(A_{i,t}^{C,\mathrm{clip}})$ | 30.0% | -34.2 [-45.8, -23.3] |
| AIME 2025 (`gpt-oss-20b`) | Source-clipped additive | $A_i^U + B(A_{i,t}^{C,\mathrm{clip}})$ | 27.5% | -36.7 [-49.2, -24.2] |
| AIME 2025 (`gpt-oss-20b`) | Projected KL correction | $A_i^U + A_{i,t}^{C,\mathrm{proj}}$ | 25.0% | -39.2 [-50.8, -27.5] |
| AIME 2025 (`gpt-oss-20b`) | Full KL-regularized | $A_i^U + A_{i,t}^{C,\mathrm{full}}$ | 24.2% | -40.0 [-52.5, -27.5] |
| SciKnowEval Biology (`Qwen3-8B`) | SDPO (Thinking disabled) | One-sided gold-answer context | 31.50% $\to$ 58.25% | +26.75 |
| SciKnowEval Biology (`Qwen3-8B`) | SDPO (Thinking enabled) | One-sided gold-answer context | 26.25% $\to$ 54.25% | +28.00 |

### Ablation Study
The diagnostic table below summarizes Q1 (outcome alignment) and Q2 (cross-fitting) trajectory-level AUCs across AIME 2025 and SciKnowEval Biology, with 95% prompt-bootstrap confidence intervals in brackets.

| Task & Score Construction | Pooled / Raw AUC | Length-Adjusted / Centered AUC | Within-Prompt AUC | Diagnostic Note |
|---|---|---|---|---|
| AIME: Implemented two-sided score | 0.505 [0.483, 0.524] | 0.474 [0.452, 0.494] | 0.499 [0.469, 0.533] | Chance level; favors incorrect rollouts after length adjustment |
| AIME: Feedback from same rollout | 0.588 [0.500, 0.673] | 0.551 [0.463, 0.625] | 0.609 [0.542, 0.670] | Confounded by target-to-feedback self-dependence |
| AIME: Other-rollout masked feedback | 0.512 [0.440, 0.579] | 0.485 [0.423, 0.548] | 0.516 [0.450, 0.574] | Drops back to chance once self-dependence is removed |
| AIME: Other-rollout correct-fact feedback | 0.416 [0.347, 0.484] | 0.446 [0.382, 0.513] | 0.587 [0.525, 0.646] | Flips direction across pooled vs within-prompt views |
| Bio: SDPO (Thinking disabled) | 0.924 | 0.751 (Centered) | 0.833 | Strong separation predicts large SDPO gain |
| Bio: SDPO (Thinking enabled) | 0.813 | 0.626 (Centered) | 0.709 | Remains well above chance after centering |

### Key Findings
- **Negative one-sided residuals and strong diagnostic contrast**: Across 18 DeepScaleR checkpoints, the mean one-sided teacher–policy residual is negative for both correct ($-0.0334$) and incorrect ($-0.0502$) rollouts—with over 99% of regraded correct trajectories having negative total log-ratios—and a tiny relative gap of $+0.017$. Although an external judge selects the better solution at 94.4% (51/54) accuracy from the same inputs, the base model's token likelihoods fail to extract that signal. Conversely, AUCs of 0.813–0.924 on SciKnowEval Biology accurately foreshadow +26.75 to +28.00 pp SDPO improvements.
- **Highest-entropy tokens dominate advantage mass**: In a separate ungated additive analysis, the top entropy decile accounts for 57%–71% of the total absolute token-advantage mass—precisely the regime where the likelihood score is least informative about reasoning quality.
- **Accuracy collapse is not caused by incomplete formatting**: At update 49, the five dense configurations produce boxed, complete answers 94.2%–98.3% of the time (0%–4.2% truncation), far higher than outcome-only GRPO's 76.7% boxed completion (23.3% truncation), showing that dense scores push the model toward neatly formatted but mathematically wrong solutions.
- **KL regularization stabilizes drift without restoring accuracy**: Additive variants increase token entropy and reference-policy KL, whereas both KL-regularized variants hold entropy and KL near outcome-only levels yet still collapse to 24.2%–25.0% accuracy—confirming Proposition 10 that KL regularization yields a finite local target, not necessarily a correct one.

## Highlights & Insights
- **A crisp three-part audit for OPSD assumptions**: Decomposing "privileged likelihood $\neq$ action value" into outcome alignment, feedback self-dependence, and loss-to-gradient dynamics cleanly reconciles why OPSD succeeds in some recent papers while failing dramatically in others.
- **Cheap pre-training gatekeeping**: Computing pooled, length-adjusted, and within-prompt trajectory AUCs alongside cross-fitting provides a low-cost empirical screen that can catch broken token credit signals before committing to expensive RL runs.
- **Refuting the sign-and-mean-one safety myth**: Proposition 4's two-coordinate counterexample proves that preserving per-token advantage signs and mean-one sequence budgets still alters expected parameter gradients, offering a transferable caution for any verifier-anchored token-reweighting method.

## Limitations & Future Work
- **Confounded positive vs negative comparison**: The negative AIME 2025 study uses `gpt-oss-20b` with two-sided judge critiques, whereas the positive SciKnowEval Biology comparison uses `Qwen3-8B` with one-sided gold-answer context; a closed-loop experiment on the same model and math benchmark—redesigning the privileged score to lift AUC and recover RL gains—remains open.
- **Single-seed matched runs and template asymmetry**: Each AIME training configuration uses a single random seed (uncertainty is quantified via prompt-cluster bootstrap), and the positive vs negative feedback templates differ slightly in value masking and formatting instructions, which can inject non-mathematical likelihood contrast.
- **Future directions**: Systematically evaluate alternative privileged-context constructions within the same task (e.g., template-matched counterfactual hints or calibrated conditional estimators) and integrate Q1/Q2 diagnostics as online gating criteria so dense token distillation activates only when outcome alignment is empirically verified.

## Related Work & Insights
- **vs OPSD / SDPO (Zhao et al., 2026a; Hübotter et al., 2026)**: Those methods distill directly from a privileged teacher via KL divergence; this work corroborates SDPO's effectiveness in high-AUC settings (SciKnowEval Biology) while formalizing the failure boundaries where likelihood targets decouple from utility.
- **vs RLCSD / RLSD (Pan et al., 2026; Yang et al., 2026)**: Both anchor two-sided or one-sided privileged scores to verifier rewards; this paper evaluates five closely related additive and KL-regularized configurations and proves (Proposition 4 and Table 3) that verifier anchoring does not prevent 30–40 pp degradation when the token score lacks outcome alignment.
- **vs Concurrent failure analyses (Harne et al., 2026; Ichihara et al., 2026; Kaur et al., 2026)**: Concurrent empirical works identify stopword bias, cross-problem solution invariance, and exploration suppression; this paper complements them with unified formal propositions (affine equivalence, cross-fitted independence, boundary logit-gradient rates, and parameter-gradient deflection) and controlled training comparisons.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharp conceptual and theoretical decomposition of OPSD's core assumption into three independently testable checks.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Rigorous AIME 2025 paired comparisons, multiple AUC slices, cross-fitting controls, and a Biology contrast, though lacking a same-benchmark positive recovery loop.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear structure, disciplined proofs, and well-calibrated empirical claims throughout.
- Value: ⭐⭐⭐⭐⭐ Directly actionable diagnostic checklist for anyone deploying token-level self-distillation or dense credit assignment in RLVR.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] On-Policy Self-Distillation with Sampled Demonstrations Reduces Output Diversity](on-policy_self-distillation_with_sampled_demonstrations_reduces_output_diversity.md)
- [\[ICLR 2027\] Beyond Uniform Token-Level Trust Region in LLM Reinforcement Learning](beyond_uniform_token-level_trust_region_in_llm_reinforcement_learning.md)
- [\[ICLR 2027\] Tail-Likelihood Reinforcement Learning](tail-likelihood_reinforcement_learning.md)
- [\[ICLR 2027\] Spatial But Not Temporal Reward Sparsity Drives Slow Policy Learning](spatial_but_not_temporal_reward_sparsity_drives_slow_policy_learning.md)
- [\[ICLR 2027\] Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL](three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast.md)

</div>

<!-- RELATED:END -->
