---
title: >-
  [Paper Note] Your Teacher Can’t Help You Here: Combating Supervision Fidelity Decay in On-Policy Distillation
description: >-
  [NeurIPS 2026][Model Compression][On-Policy Distillation] Combats supervision fidelity decay in long-chain on-policy distillation via Lookahead Group Reward (LGR) and entropy-triggered tree attention.
tags:
  - NeurIPS 2026
  - Model Compression
  - On-Policy Distillation
  - Knowledge Distillation
  - Tree Attention
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/your_teacher_cant_help_you_here_combating_supervision_fidelity_decay_in_on-polic/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/your_teacher_cant_help_you_here_combating_supervision_fidelity_decay_in_on-polic/) for clean math rendering, diagrams, and cross-venue search.

# Your Teacher Can’t Help You Here: Combating Supervision Fidelity Decay in On-Policy Distillation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.30833](https://arxiv.org/abs/2605.30833)  
**OpenReview**: [https://openreview.net/forum?id=FKhBVYNfpr](https://openreview.net/forum?id=FKhBVYNfpr)  
**Code**: [https://github.com/zui-jiang/LGR](https://github.com/zui-jiang/LGR)  
**Area**: Model Compression  
**Keywords**: On-Policy Distillation, Knowledge Distillation, Supervision Fidelity Decay, Lookahead Group Reward, Tree Attention  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/your_teacher_cant_help_you_here_combating_supervision_fidelity_decay_in_on-polic/](https://en.papernotes.org/NeurIPS2026/model_compression/your_teacher_cant_help_you_here_combating_supervision_fidelity_decay_in_on-polic/)  

## TL;DR
To tackle Supervision Fidelity Decay (SFD)—where teacher corrective signals collapse on long student rollouts—this paper introduces Lookahead Group Reward (LGR) and entropy-triggered tree attention to actively maintain supervision quality in on-policy distillation.

## Background & Motivation
With the breakthrough of large reasoning models on complex mathematics and programming tasks, transferring long-chain reasoning capabilities to smaller, deployable models has become a focal research challenge. On-policy distillation (OPD) trains the student model on its self-generated rollouts using reverse-KL token-level supervision from a stronger teacher. By directly rolling out student trajectories, OPD circumvents the severe exposure bias and distribution mismatch of traditional teacher-forcing off-policy distillation, becoming the standard paradigm for reasoning model compression.

However, existing OPD methods implicitly rely on a strong assumption: that the teacher serves as a static oracle whose supervisory fidelity remains invariant regardless of the student's autoregressive trajectory. This assumption breaks down in practice: as student reasoning chains lengthen, autoregressive compounding drift drives the student's context progressively out of the teacher's training distribution. The authors formalize this failure mode as Supervision Fidelity Decay (SFD): along extended rollouts, the teacher's next-token distribution becomes diffuse, its maximum probability collapses, and the reverse-KL policy gradient degenerates into an uninformative student-only signal that reinforces existing student modes, inducing a self-reinforcing vicious drift cycle that severely impairs performance on ultra-long generations (e.g., at 39k tokens).

To resolve this bottleneck, empirical analyses reveal a crucial insight: even when the teacher's distribution is near-uniform on an out-of-distribution prefix, candidate student tokens induce substantially different teacher peak probabilities at the very next position. **The core idea is to shift on-policy distillation from passively fitting degraded local teacher distributions to actively guiding trajectories: by evaluating candidate tokens based on the next-step teacher confidence they induce via Lookahead Group Reward (LGR) and executing it efficiently with entropy-triggered tree attention, the student is steered into states where the teacher retains high supervisory fidelity.**

## Method

### Overall Architecture
Under standard on-policy reverse-KL distillation, the objective is equivalent to a policy gradient formulation with token advantage $A_t = 1 + \log \pi_\theta(x_t|\mathbf{x}_{<t}) - \log \pi_T(x_t|\mathbf{x}_{<t})$. When SFD occurs, the teacher's variance across tokens vanishes ($\Delta_T(t) \to 0$), erasing the corrective learning signal. Lookahead Group Reward (LGR) augments the advantage function with a group-normalized confidence reward $r_{\text{conf}}$ derived from the teacher's one-step-ahead peak probability over the student's top-$K$ candidates. To overcome the prohibitive computational overhead of forward lookahead evaluation, LGR couples an entropy-based gating mechanism with multi-branch tree attention.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Student Rollout Trajectory<br/>x ~ π_θ(·|c)"] --> B["Entropy Trigger Gating<br/>Compute student entropy H_t > τ"]
    B -->|Low-entropy routine tokens| C["Standard Reverse-KL<br/>Routine REINFORCE advantage update"]
    B -->|High-entropy decision tokens| D["Batched Tree-Attention Verification<br/>Prefix concatenated with top-K candidate branches"]
    D --> E["One-Step Lookahead Confidence Evaluation<br/>Compute r_raw = max π_T(v|x_<t, x_t^(k))"]
    E --> F["Group-Normalized Reward & Combined Loss<br/>LGR = A_t^(k) + γ · r_conf"]
    C --> G["Joint Back-propagation Policy Update"]
    F --> G
```

### Key Designs

**1. Supervision Fidelity Decay Dynamics and One-Step Lookahead Discriminability**
The paper defines supervision quality as a functional $\mathcal{C}[\pi_\theta] = \mathbb{E}_{c \sim \rho_{\pi_\theta}^L}[f_T(c)]$ with local quality $f_T(c) = \max_v \pi_T(v|c)$. As student rollouts expand, the state visitation distribution $\rho_{\pi_\theta}^L$ drags context into OOD regimes, causing sigmoidal decay in $\mathcal{C}^{(t)}[\pi_\theta]$ and contracting the effective learning horizon $t_{\text{eff}}$. Theoretical analysis proves that the teacher's gradient signal-to-noise ratio is bounded by its log-variance:
$$\Delta_T(t) \le \log^2 |\mathcal{V}| - \text{Ent}(\pi_T(\cdot|\mathbf{x}_{<t}))^2$$
When local teacher entropy approaches uniform, the teacher signal vanishes and induces compounding drift $\mathbb{E}[d_{t+1}|d_t] \ge d_t$. Crucially, Proposition 3 proves that the one-step-ahead discriminability $D_{\text{ahead}}(t) = \max_{k, k'} |\max_v \pi_T(v|\mathbf{x}_{<t}, x_t^{(k)}) - \max_v \pi_T(v|\mathbf{x}_{<t}, x_t^{(k')})|$ is mathematically independent of the local teacher entropy at step $t$. Even when local supervision has completely failed, candidate tokens at step $t$ steer the context toward states with distinctly higher or lower teacher confidence at step $t+1$, providing an active signal to break the vicious cycle.

**2. Group-Normalized Lookahead Confidence Reward**
To measure the capability of a candidate action to preserve future supervisory fidelity, the raw lookahead confidence reward is defined as the teacher's peak next-token probability: $r_{\text{raw}}(x_t) = \max_{v \in \mathcal{V}} \pi_T(v|\mathbf{x}_{<t}, x_t, \mathbf{c})$. Because the absolute magnitude of $r_{\text{raw}}$ fluctuates wildly across positions, prompts, and difficulty levels, raw values introduce high gradient variance. Inspired by GRPO, LGR applies group normalization across the student's top-$K$ candidates:
$$r_{\text{conf}}(x_t) = \frac{r_{\text{raw}}(x_t) - \mu_K}{\sigma_K + \epsilon}$$
where $\mu_K$ and $\sigma_K$ denote the group mean and standard deviation. Group normalization cancels out baseline level shifts and preserves relative candidate ranking. The per-token multi-sample loss is then formulated as:
$$\mathcal{L}_t^{LGR(topk)} = \sum_{k=1}^K \pi_\theta(x_t^{(k)}|\mathbf{x}_{<t}) \cdot \left[ A_t^{(k)} + \gamma \cdot r_{\text{conf}}(x_t^{(k)}) \right]$$

**3. Entropy Trigger and Tree Attention Acceleration**
Naively evaluating $K$ candidates across an entire sequence of length $L$ requires $K \cdot L$ teacher prefill passes, which is computationally intractable. LGR introduces a two-fold efficiency design: first, an entropy trigger restricts lookahead computation strictly to high-uncertainty decision points $\mathcal{S} = \{t: \text{Ent}(\pi_\theta(\cdot|\mathbf{x}_{<t})) > \tau\}$. Because student predictions at confident tokens carry negligible policy gradient mass from non-top-1 tokens, this gating filters the active evaluation subset to roughly 10%–20% of tokens without accuracy loss. Second, leveraging tree-attention masks (similar to Medusa/EAGLE), the main rollout sequence and all candidate tokens across positions in $\mathcal{S}$ are packed into a single forward pass under an attention mask $\mathbf{M}$. Each candidate attends causally to the shared prefix $\mathbf{x}_{\le t-1}$ but remains isolated from sibling branches, delivering up to a 1000× speedup over unbatched prefills.

### Loss & Training
The overall training procedure executes as follows:
1. Roll out student sequence $\mathbf{x} \sim \pi_\theta(\cdot|\mathbf{c})$ and compute student per-step entropy $\text{Ent}_t$.
2. Identify the high-entropy subset $\mathcal{S}$ and retrieve top-$K$ candidate tokens ($K=5$).
3. Construct tree-attention inputs and mask $\mathbf{M}$, then execute a single forward pass with the teacher model to extract $r_{\text{raw}}^{(k)}$.
4. Standardize rewards via group normalization into $r_{\text{conf}}$ using confidence weight $\gamma \in [1.0, 1.5]$.
5. Apply $\mathcal{L}_t^{LGR(topk)}$ (or single-sample $\mathcal{L}_t^{LGR}$) for $t \in \mathcal{S}$ and standard reverse-KL loss for $t \notin \mathcal{S}$, updating the student parameters $\theta$ via back-propagation.

## Key Experimental Results

### Main Results
Evaluation spans two distillation setups: a 1.5B student (DeepSeek-R1-Distill-Qwen-1.5B with SkyWork-OR1-Math-7B for math and DeepCoder-14B for code) and a 7B student (DeepSeek-R1-Distill-Qwen-7B with DeepSeek-R1-Distill-Qwen-32B as teacher) across math (AIME-24/25/26, HMMT-25/26) and code (LiveCodeBench v6) benchmarks (reported in mean@8 / pass@8):

| Model / Distillation Method | AIME-24 | AIME-25 | AIME-26 | HMMT-25 | HMMT-26 | LCB_v6 | Average mean@8 |
|---|---|---|---|---|---|---|---|
| **7B Student Configuration** | | | | | | | |
| DeepSeek-R1-32B Teacher | 80.83/93.33 | 50.83/73.33 | 70.00/83.33 | 50.83/70.00 | 43.94/63.64 | 68.34/82.16 | - |
| 7B Base Student Model | 52.08/80.00 | 43.33/63.33 | 42.92/63.33 | 24.17/43.33 | 28.03/39.39 | 41.96/61.23 | 38.75 |
| + GRPO (Outcome RL) | 67.50/83.33 | 52.08/66.67 | 62.08/80.00 | 32.22/55.17 | 36.74/54.55 | 50.67/69.33 | 50.22 |
| + OPD (9k standard R-KL) | 62.08/76.67 | 45.42/63.33 | 52.50/76.67 | 27.50/50.00 | 32.95/45.45 | 54.24/72.01 | 45.78 |
| + OPD (topk multi-sample) | 57.50/80.00 | 45.00/66.67 | 52.08/70.00 | 29.58/56.67 | 30.30/42.42 | 53.36/71.81 | 44.64 |
| + JSD Distillation | 60.83/83.33 | 45.83/56.67 | 51.25/66.67 | 25.83/43.33 | 31.82/42.42 | 50.39/68.01 | 44.33 |
| + REOPOLD (Relaxed OPD) | 57.08/83.33 | 47.50/70.00 | 54.17/80.00 | 30.00/56.67 | 32.95/46.88 | 54.41/72.47 | 46.02 |
| **+ LGR (Ours)** | **61.67/83.33** | **49.58/73.33** | **53.75/80.00** | **31.67/60.00** | **34.85/51.52** | **58.59/74.45** | **48.35** |
| **+ LGR (topk, Ours)** | 61.67/80.00 | 47.08/66.67 | 53.75/76.67 | 27.92/53.33 | 30.68/36.36 | 56.61/73.34 | 46.29 |
| **LGR Gain over OPD (Δ)** | -0.41 | **+4.16** | **+1.25** | **+4.17** | **+1.90** | **+4.35** | **+2.57** |

### Ablation Study
On the 1.5B student setup evaluated across AIME benchmarks, the authors ablate alternative confidence metrics and sensitivity to reward weight $\gamma$:

| Ablation Variable | AIME-24 (mean/pass) | AIME-25 (mean/pass) | AIME-26 (mean/pass) | Note |
|---|---|---|---|---|
| **Confidence Metric** | | | | |
| Perplexity (PPL) | 37.92 / 70.00 | 26.67 / 43.33 | 26.67 / 53.33 | Highly sensitive to low-probability tail tokens |
| Entropy | 42.08 / 73.33 | 29.58 / 46.67 | 25.83 / 53.33 | Noisy indicator smoothed across entire vocabulary |
| Sampled Probability (Sampled-pp) | 43.75 / 70.00 | 29.17 / 43.33 | 32.50 / 50.00 | Subject to stochastic sampling variance |
| **Peak Probability Max-pp (Ours)** | **46.67 / 73.33** | **35.42 / 50.00** | **34.17 / 63.33** | Directly reflects proximity to teacher distribution |
| **Confidence Weight $\gamma$** | | | | |
| $\gamma = 0.1$ | 43.33 / 73.33 | 31.67 / 46.67 | 32.08 / 56.67 | Signal too weak, degenerating to baseline OPD |
| $\gamma = 1.0$ (Default) | **46.67 / 73.33** | **35.42 / 50.00** | **34.17 / 63.33** | Optimal balance and peak reasoning accuracy |
| $\gamma = 1.5$ | 44.58 / 76.67 | 34.17 / 50.00 | 33.75 / 63.33 | Stable, competitive performance |
| $\gamma = 10.0$ | 37.08 / 70.00 | 30.00 / 40.00 | 28.33 / 50.00 | Induces reward hacking via repetitive tokens |

### Key Findings
- **Gains Expand with Rollout Length**: At a restricted generation budget of 3k tokens, where SFD is negligible, LGR performs similarly to OPD. As reasoning length extends to 16k and 39k, OPD degrades sharply (falling from 34.17 to 30.00 on AIME-26), whereas LGR climbs to 34.92 (+4.92 points over OPD at 39k), confirming the targeted alleviation of SFD in long-context reasoning.
- **Optimization Stabilization Alone Does Not Fix SFD**: Divergence variants (JSD) and heuristic reward clipping (REOPOLD) fail to outpace standard OPD (average 44.33 and 46.02 vs. 45.78), showing that the root problem is distributional teacher decay rather than gradient clipping artifacts.
- **Stable Gating Ratio**: The entropy trigger activates on approximately 15%–25% of tokens in early training and settles steadily to ~10% later, providing self-adaptive acceleration without manual stage tuning.

## Highlights & Insights
- **Challenging the Static Oracle Assumption in OPD**: Uncovers and formally models Supervision Fidelity Decay (SFD) in on-policy LLM distillation, proving mathematically why compounding student drift leads to reverse-KL gradient collapse on long reasoning paths.
- **Lookahead Discriminability Amid Local Failure**: Demonstrates the non-obvious theoretical property that next-step peak probability preserves strong candidate discriminability even when the teacher's current local entropy is completely flat, unlocking effective trajectory steering.
- **Practical Synergy with Tree Attention**: Adapts speculative decoding tree-attention masks to post-training distillation, transforming a theoretically heavy multi-branch lookahead into a single parallel teacher forward pass.

## Limitations & Future Work
- **Strict Requirement for White-Box Teacher Logits**: LGR requires access to complete teacher logits and output distributions, rendering it inapplicable to proprietary black-box reasoning APIs (e.g., OpenAI o1/o3).
- **Assumed Monotonicity Under Extreme OOD**: The relative ranking assumption relies on the teacher maintaining calibrated ranking on mild OOD prefixes; for extreme catastrophic shifts or poorly calibrated teachers, ranking fidelity may degrade.
- **Static Gating Thresholds and Multi-Step Extensions**: Current candidates $K$ and threshold $\tau$ are static constants; dynamically adjusting them during training or extending one-step lookahead to multi-step planning remain compelling avenues for exploration.

## Related Work & Insights
- **vs MiniLLM / GKD**: Pioneered on-policy student rollouts with reverse-KL to tackle exposure bias, but assumed an unyielding oracle; LGR identifies the SFD ceiling and introduces future fidelity rewards.
- **vs REOPOLD**: REOPOLD attempts to stabilize training through reward clipping and low-reward token filtering; LGR demonstrates that optimization fixes cannot restore collapsed teacher signals and instead actively steers trajectories.
- **vs G-OPD / TSD-KD**: While prior efforts focused on reward extrapolation or filtering student uncertain tokens, LGR explicitly couples token choices with future trajectory supervision quality.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates and theoretically analyzes Supervision Fidelity Decay in on-policy distillation, introducing a principled lookahead group reward.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation on 1.5B and 7B models across six rigorous math/code benchmarks with in-depth trajectory length ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical proofs paired with intuitive empirical validations and clear, fluent prose.
- Value: ⭐⭐⭐⭐⭐ Offers a high-impact, computationally practical foundation for distilling long-chain reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision](sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision.md)
- [\[NeurIPS 2026\] KL for a KL: On-Policy Distillation with Control Variate Baseline](kl_for_a_kl_on_policy_distillation_with_control_variate_baseline.md)
- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)
- [\[NeurIPS 2026\] The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes](the_many_faces_of_on-policy_distillation_pitfalls_mechanisms_and_fixes.md)
- [\[NeurIPS 2026\] Cornerstones or Stumbling Blocks? Deciphering the Rock Tokens in On-Policy Distillation](cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil.md)

</div>

<!-- RELATED:END -->
