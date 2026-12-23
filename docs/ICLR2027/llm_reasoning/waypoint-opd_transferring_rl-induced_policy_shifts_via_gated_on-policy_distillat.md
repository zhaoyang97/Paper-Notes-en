---
title: >-
  [Paper Note] Waypoint-OPD: Transferring RL-Induced Policy Shifts via Gated On-Policy Distillation
description: >-
  [ICLR 2027][LLM Reasoning][On-Policy Distillation] Waypoint-OPD gates endpoint RL policy shifts using directional agreement from an intermediate teacher checkpoint, outperforming prior OPD baselines across six math and code settings.
tags:
  - ICLR 2027
  - LLM Reasoning
  - On-Policy Distillation
  - Policy-Shift Transfer
  - Weak-to-Strong Generalization
date: 2026-12-19
content_hash: b80320987a05d91c
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat/) for clean math rendering, diagrams, and cross-venue search.

# Waypoint-OPD: Transferring RL-Induced Policy Shifts via Gated On-Policy Distillation

**Conference**: ICLR 2027  
**arXiv**: [2610.21601](https://arxiv.org/abs/2610.21601)  
**OpenReview**: [https://openreview.net/forum?id=ndjcK7Ozn2](https://openreview.net/forum?id=ndjcK7Ozn2)  
**Code**: [https://github.com/hhhbxloveai/WaypointOPD](https://github.com/hhhbxloveai/WaypointOPD)  
**Area**: Reasoning  
**Keywords**: On-Policy Distillation, Policy-Shift Transfer, RL Reasoning, Temporal Agreement Gating, Weak-to-Strong Generalization  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat/](https://en.papernotes.org/ICLR2027/llm_reasoning/waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat/)  

## TL;DR
Waypoint-OPD uses an intermediate checkpoint (Waypoint) from the same teacher reinforcement learning (RL) run to measure directional agreement between early and late policy shifts on student-visited prefixes, gating the endpoint shift with one extra frozen-teacher scoring pass to achieve the highest domain average across all six math and code settings on Qwen3-8B, 14B, and 30B-A3B.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) substantially improves mathematical and code reasoning in large language models (LLMs), yet repeated on-policy rollout generation, verification, and optimization are expensive. Transferring the policy improvements learned by a smaller RL-trained teacher to larger or differently structured students offers a way to amortize this cost. Standard on-policy distillation (OPD) aligns the student's next-token distribution directly with the Final teacher on student-generated prefixes, tying supervision to the teacher's absolute capability ceiling. Recent policy-shift methods such as Direct-OPD and OPD2 instead extract the log-probability difference between pre-RL and post-RL teacher checkpoints as an implicit reward, enabling weak-to-strong transfer without imitating a weaker teacher's absolute distribution.

However, an endpoint shift computed solely from the Initial and Final checkpoints hides how local action preferences evolved during teacher RL. The exact same nonzero endpoint difference can arise from early and late updates that consistently reinforce each other, or from an early overshoot that is partially reversed later in training. Endpoint-only transfer feeds both cases into the student with equal weight, exposing on-policy updates to transient or oscillating preferences.

This paper leverages an intermediate checkpoint (Waypoint) saved along the same teacher RL trajectory to decompose the endpoint change into two consecutive segment shifts and test their directional agreement on the student's local high-probability candidates. **Core idea: keep the centered Initial-to-Final policy shift as the transferred signal, and gate it at each student-generated prefix by the student-weighted cosine agreement between the Initial-to-Waypoint and Waypoint-to-Final shifts, retaining consistent improvements while suppressing reversals.**

## Method

### Overall Architecture
Waypoint-OPD operates in a verifier-free on-policy distillation loop. Only the student policy $\pi_\theta$ is updated, while its initial checkpoint $\pi_S$ remains fixed as a KL anchor and three frozen teacher checkpoints from the same RL run—Initial ($\pi_0$), Waypoint ($\pi_m$), and Final ($\pi_1$)—provide scoring. At each optimization step, the student generates on-policy responses, extracts its top-$k$ candidate tokens and normalized local weights at every valid prefix, and scores those candidates with all three frozen teachers. Centered early and late segment shifts produce a prefix-level positive-cosine gate, which is batch-normalized and combined with the centered endpoint shift into detached candidate advantages for a dual-clipped PPO update with a KL penalty toward $\pi_S$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompt Input<br/>On-Policy Student Rollout"] --> B["Local Candidate Extraction<br/>Top-k Tokens & Normalized Weights"]
    B --> C["Three Frozen Teachers<br/>Initial / Waypoint / Final Scoring"]
    C --> D["Student-Local Trajectory Consistency<br/>Centered Segment Shifts & Weighted Cosine"]
    D --> E["Agreement Gating & Batch Normalization<br/>Positive-Cosine Gate & Mean Scaling"]
    E --> F["Dense Candidate Objective & Dual-Clipped PPO<br/>Zero-Sum Advantages + KL Anchor"]
```

### Key Designs

**1. Student-Local Trajectory Consistency: separating sustained policy shifts from reversals on likely student actions**

The raw endpoint log-ratio $\delta_t = \log \pi_1 - \log \pi_0$ collapses the entire RL run into one vector and cannot tell whether local preferences evolved steadily or oscillated. At each student-visited prefix $s_t$, Waypoint-OPD selects the student's top-$k$ most probable next-token candidates $\mathcal{K}_t = \operatorname{TopK}(\pi_\theta(\cdot \mid s_t), k)$ (with $k=16$) and normalizes the student probabilities over this support into local weights $q_t(a)$. Evaluating consistency on $\mathcal{K}_t$ focuses both computation and agreement estimation on the actions that actually receive student updates rather than low-probability tail tokens.

All three frozen teachers score $\mathcal{K}_t$ to form two consecutive shifts, $\delta_t^{(1)} = \log \pi_m - \log \pi_0$ and $\delta_t^{(2)} = \log \pi_1 - \log \pi_m$, which telescope exactly to $\delta_t = \delta_t^{(1)} + \delta_t^{(2)}$. Because adding an action-independent constant leaves relative preferences unchanged yet distorts angles between raw vectors, the method applies the $q_t$-centering operator $C_{q_t}[z](a) = z(a) - \mathbb{E}_{b \sim q_t}[z(b)]$ to obtain $u_t = C_{q_t}[\delta_t^{(1)}]$, $v_t = C_{q_t}[\delta_t^{(2)}]$, and the centered endpoint shift $d_t = u_t + v_t$. Directional agreement is then measured via the $q_t$-weighted cosine similarity:

$$
c_t = \frac{\langle u_t, v_t \rangle_{q_t}}{\|u_t\|_{q_t} \|v_t\|_{q_t}}, \quad \langle u_t, v_t \rangle_{q_t} = \sum_{a \in \mathcal{K}_t} q_t(a)\, u_t(a)\, v_t(a)
$$

Crucially, Waypoint acts purely as a consistency probe rather than an imitation target or curriculum stage; at fixed student prefixes and weights, the transferred endpoint vector $d_t$ is invariant to the choice of Waypoint.

**2. Agreement Gating and Batch-Scale Normalization: suppressing reversals without shrinking the distillation-to-KL balance**

From $c_t$, Waypoint-OPD computes a single prefix-shared gate $g_t = \max(0, c_t) \in [0, 1]$. Aligned shifts (e.g., $u = v = d/2$) yield $c_t = 1$ and $g_t = 1$, preserving the full endpoint signal, whereas reversals with the same net endpoint (e.g., $u = 2d, v = -d$) yield $c_t = -1$ and $g_t = 0$, zeroing out the update at that prefix. When either centered segment norm is at most $\varepsilon = 10^{-8}$, a low-norm fallback sets $g_t = 1$ to avoid unstable direction estimates from near-zero variation.

Because $g_t \in [0, 1]$ attenuates rewards on average—and attenuation strengthens as training progresses (Appendix G shows mean $g_t$ dropping from 0.810 in the first 20 steps to 0.683 in the last 20 steps)—raw gating shifts the effective balance between the distillation signal and the fixed KL penalty $\beta$. To stabilize the average gate scale across rollout batches $B$, all gated rewards over valid response prefixes $B_{\text{pref}}$ are multiplied by a shared positive factor:

$$
\kappa_B = \operatorname{clip}\!\left(\frac{\tau}{\max\!\left(|B_{\text{pref}}|^{-1}\sum_{t \in B_{\text{pref}}} g_t,\, \varepsilon_{\text{num}}\right)},\; \kappa_{\min},\; \kappa_{\max}\right)
$$

with target gate mean $\tau = 0.8$ and clip bounds $[\kappa_{\min}, \kappa_{\max}] = [0.75, 1.5]$. Sharing a single positive scalar preserves relative prefix weights, zero gates, and candidate preference signs while keeping the mean rescaled gate close to $\tau$.

**3. Dense Candidate Objective and Dual-Clipped PPO: translating zero-sum candidate advantages into stable local updates**

Instead of supervising only the single sampled token, Waypoint-OPD assigns detached dense coefficients $A_t(a) = \operatorname{sg}[\kappa_B\, q_t(a)\, g_t\, d_t(a)]$ across all $a \in \mathcal{K}_t$. Because $d_t$ is $q_t$-centered, these coefficients satisfy the zero-sum property $\sum_{a \in \mathcal{K}_t} A_t(a) = 0$. Differentiating with respect to student logits cancels the shared Softmax partition term, yielding exact local gradients $-A_t(b)$ for $b \in \mathcal{K}_t$ and $0$ for non-candidate tokens, which reduces variance and keeps updates localized on the top-$k$ support.

### Loss & Training
Holding rollout responses and candidate supports fixed during differentiation, the local on-policy surrogate combines the dense candidate objective with a sampled-token KL penalty anchoring $\pi_\theta$ to $\pi_S$:

$$
\mathcal{J}_{\text{WP}}(\theta) = \mathbb{E}_{x \sim \mathcal{D}}\!\left[\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[\sum_{t=1}^{T}\sum_{a \in \mathcal{K}_t} A_t(a)\log \pi_\theta(a \mid s_t)\right] - \beta\,\widehat{D}_{\text{KL}}(\pi_\theta(\cdot \mid x)\,\|\,\pi_S(\cdot \mid x))\right]
$$

In practice, the surrogate is optimized via candidate-wise dual-clipped PPO, which matches the exact gradient of $\mathcal{J}_{\text{WP}}$ at the rollout policy while guarding against large policy steps. Both Qwen3-4B teachers are trained with GRPO for 1,200 steps (DeepMath $\ge 6$ difficulty, ~57K examples for math; Eurus-RL-Code, ~25K examples for code), with step 600 used as the default Waypoint. Student transfer runs for 100 steps in `verl` on 8 NVIDIA H20 GPUs using DAPO-Math-17K (math) and a Codeforces-derived prompt set (code), with batch size 256, mini-batch size 64, rollout $n=1$, learning rate $10^{-6}$, $\beta = 2.5$, $k = 16$, and max response length 16,384; student checkpoints are selected by AIME 2024 validation accuracy.

## Key Experimental Results

### Main Results
All students (dense Qwen3-8B/14B and MoE Qwen3-30B-A3B) are trained from the same Qwen3-4B teacher checkpoints (Final averages: 56.13% math, 55.37% code). Math reports `mean@32` across seven competition benchmarks (AIME 24/25/26, HMMT Feb/Nov 25, HMMT Feb 26, AMC 23); code reports `mean@8` across MBPP, MBPP+, and LiveCodeBench v4/v5/v6.

| Student | Method | Math AIME24 | Math AIME25 | Math AIME26 | Math 7-Bench Avg. | Code LCB v6 | Code 5-Bench Avg. |
|---|---|---|---|---|---|---|---|
| Qwen3-4B (Teacher Ref.) | Final (Step 1200) | 65.83 | 60.00 | 60.83 | 56.13 | 37.00 | 55.37 |
| Qwen3-8B | Base | 29.17 | 20.83 | 18.33 | 26.04 | 25.21 | 41.03 |
| Qwen3-8B | OPD | 63.65 | 49.69 | 54.90 | 51.04 | 29.71 | 43.91 |
| Qwen3-8B | OPD2 | 64.48 | 48.33 | 53.96 | 51.46 | 34.00 | 51.21 |
| Qwen3-8B | Direct-OPD | 67.29 | 55.31 | 57.40 | 53.96 | 34.43 | 50.59 |
| Qwen3-8B | **Waypoint-OPD** | **68.85** | **57.92** | **60.21** | **56.14** | **35.86** | **53.25** |
| Qwen3-14B | Base | 30.00 | 27.50 | 20.00 | 27.32 | 25.14 | 47.72 |
| Qwen3-14B | OPD | 69.17 | 55.52 | 58.44 | 56.17 | 32.00 | 51.66 |
| Qwen3-14B | OPD2 | 69.48 | 46.98 | 54.38 | 52.83 | 36.93 | 55.60 |
| Qwen3-14B | Direct-OPD | 70.10 | 56.46 | 61.98 | 57.61 | 36.21 | 56.30 |
| Qwen3-14B | **Waypoint-OPD** | **70.21** | **60.52** | **63.75** | **59.20** | **38.29** | **57.82** |
| Qwen3-30B-A3B | Base | 31.67 | 22.50 | 22.50 | 28.03 | 30.93 | 50.33 |
| Qwen3-30B-A3B | OPD | 63.54 | 49.06 | 57.50 | 51.22 | 33.07 | 51.91 |
| Qwen3-30B-A3B | OPD2 | 64.90 | 51.77 | 60.42 | 52.68 | 35.43 | 55.96 |
| Qwen3-30B-A3B | Direct-OPD | 69.17 | 54.69 | 61.98 | 55.96 | 36.86 | 56.35 |
| Qwen3-30B-A3B | **Waypoint-OPD** | **70.94** | **58.44** | **63.65** | **57.85** | **38.64** | **57.54** |

Waypoint-OPD attains the highest domain average in all six domain–student settings. Over Direct-OPD, it gains +2.18, +1.59, and +1.89 points in math (winning 19 of 21 per-benchmark comparisons) and +2.66, +1.52, and +1.19 points in code (winning all 15 comparisons against Direct-OPD). Demonstrating weak-to-strong transfer, the 14B and 30B-A3B students surpass the 4B Final teacher by +3.07 and +1.72 points in math (with 14B beating the teacher on all seven benchmarks) and by +2.45 and +2.17 points in code.

### Ablation Study
Component ablations and Waypoint position sensitivity on Qwen3-8B mathematical reasoning (`mean@32` across seven benchmarks):

| Config | AIME24 | AIME25 | AIME26 | 7-Bench Avg. | Note |
|---|---|---|---|---|---|
| **Waypoint-OPD (Step 600)** | 68.85 | 57.92 | **60.21** | 56.14 | full model (default Waypoint) |
| No gate ($g_t = 1$) | 66.25 | 54.27 | 56.67 | 53.50 | -2.64 avg; drops on all 7 benchmarks |
| Shuffled gate (within-batch perm.) | 63.33 | 52.92 | 54.58 | 51.20 | -4.94 vs full, -2.30 vs ungated |
| No normalization ($\kappa_B = 1$) | 68.13 | 56.46 | 58.33 | 55.22 | -0.92 vs full, still +1.26 over Direct-OPD |
| Direct-OPD (endpoint baseline) | 67.29 | 55.31 | 57.40 | 53.96 | endpoint log-ratio only |
| Waypoint @ Step 500 | 69.06 | **58.13** | 59.79 | **56.18** | +0.04 vs Step 600; insensitive |
| Waypoint @ Step 700 | **69.27** | 57.60 | 59.79 | 56.13 | -0.01 vs Step 600; insensitive |

### Key Findings
- **Prefix-specific gate alignment drives the gain**: Removing the gate drops the average by 2.64 points, whereas randomly permuting gates across valid prefixes in the same batch—preserving both the gate distribution and $\kappa_B$—causes a 4.94-point drop (2.30 points worse than no gating). This rules out random attenuation as the mechanism and confirms that matching each gate to its own prefix's temporal agreement is essential.
- **Robust to Waypoint position and slightly faster in wall-clock time**: Moving the Waypoint across teacher RL steps 500, 600, and 700 changes the 7-benchmark average by only 0.05 points (56.13–56.18). Moreover, despite adding one frozen-teacher scoring pass, 100 steps of Qwen3-8B math training finish 3.73% faster than Direct-OPD (8h 02m vs 8h 21m on 8 H20 GPUs) because Waypoint-OPD generates shorter responses on 87 of 100 steps and cuts the 16,384-token truncation rate from 14.83% to 11.97%.
- **Stronger late-stage filtering and sustained training gains**: Mean gate values decline from 0.810 in the first 20 steps to 0.683 in the last 20 steps while zero-gate prefixes rise from 7.26% to 16.59%, indicating increased reversal filtering as student trajectories evolve. Matched-step learning curves show Waypoint-OPD consistently leading Direct-OPD from step 60 onward across AIME 2025, AIME 2026, and HMMT Nov 2025.

## Highlights & Insights
- **Repurposing intermediate checkpoints as consistency probes**: Rather than using intermediate checkpoints as easier imitation targets or curricula, Waypoint-OPD uses them solely to audit whether the endpoint shift evolved consistently. This decouples signal quality estimation from the transferred target, preserving the full Final RL gain without capping the student at intermediate teacher quality.
- **Dual benefit of $q_t$-centering**: Centering shifts under the student's local top-$k$ distribution simultaneously removes action-independent logit offsets that distort cosine angles and enforces zero-sum candidate advantages, canceling the Softmax partition gradient so updates stay strictly on the top-$k$ support.
- **Transferable trajectory-auditing recipe**: Any iterative post-training run (RLHF, DPO, multi-stage SFT) naturally produces intermediate checkpoints; gating parameter or policy updates by segment-level directional agreement can transfer to preference transfer, model merging, and process reward denoising.

## Limitations & Future Work
- **Directional agreement does not guarantee correctness**: As the authors explicitly note, consistent early and late shifts are a heuristic weighting signal rather than proof of correctness; systematic reward hacking or shortcuts reinforced throughout teacher RL will still receive high gate values.
- **Narrow model-family and validation scope**: Experiments cover only the Qwen3 family (shared tokenizer) with non-thinking 4B teachers, and checkpoints for both math and code students are selected using AIME 2024 validation accuracy, introducing potential domain mismatch for code checkpoint selection.
- **Single Waypoint and future extensions**: Only a single midpoint split is evaluated (steps 500–700 out of 1,200) without testing extreme early/late placements; future work could examine multi-waypoint variance across finer segments, cross-tokenizer semantic transfer, or hybrid gating with sparse verifier feedback.

## Related Work & Insights
- **vs Direct-OPD (Feng et al., 2026)**: Direct-OPD transfers the endpoint log-ratio $\log \pi_1 - \log \pi_0$ directly on student rollouts; Waypoint-OPD augments it with intermediate-checkpoint agreement gating and $q_t$-centered batch scaling, adding +1.19 to +2.66 points across all six math and code settings while slightly reducing wall-clock training time.
- **vs OPD2 (Heo et al., 2026)**: OPD2 filters sampled-token updates by sign agreement between centered teacher-minus-base and teacher-minus-student advantages; Waypoint-OPD instead uses internal temporal consistency along the teacher's own RL trajectory and applies continuous dense gating over top-$k$ candidates.
- **vs RG-OPD (Akhondzadeh et al., 2026)**: RG-OPD gates full trajectories using external verifier rewards against teacher–student log-likelihood gaps; Waypoint-OPD requires no verifier queries during transfer and operates at finer prefix-level granularity.
- **vs Pro-KD / Progressive Distillation**: Progressive distillation treats intermediate checkpoints as sequential imitation targets or curricula; Waypoint-OPD never imitates the Waypoint checkpoint, always transferring the centered Initial-to-Final shift while using Waypoint strictly to suppress local reversals.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clean, principled idea that repurposes an intermediate RL checkpoint as a local directional-agreement gate without altering the endpoint target.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Solid coverage across math and code, three student scales (dense and MoE), and targeted ablations (shuffled-gate control, step sensitivity, runtime/length diagnostics), though limited to one model family.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem formulation, restrained derivations, and candid scope statements (including that agreement does not guarantee correctness).
- Value: ⭐⭐⭐⭐☆ Minimal engineering overhead with no extra teacher training or verifier calls, making it immediately practical for weak-to-strong reasoning transfer.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Teach Yourself Where to Look: On-Policy Attention Self-Distillation for Reasoning](teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning.md)
- [\[ICLR 2027\] Nice Fold or Hero Call: Learning Budget-Efficient Thinking under Policy-Dependent Solvability](nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent.md)
- [\[EMNLP 2026\] Counterfactual Constraint-Conditioned On-Policy Distillation for Multi-Constraint Instruction Following](../../EMNLP2026/llm_reasoning/counterfactual_constraint_conditioned_on_policy_distillation_for_multi_constrain.md)
- [\[NeurIPS 2026\] SFT-then-RL Outperforms Mixed-Policy Methods for LLM Reasoning](../../NeurIPS2026/llm_reasoning/sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning.md)
- [\[ICLR 2027\] LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning](ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_.md)

</div>

<!-- RELATED:END -->
