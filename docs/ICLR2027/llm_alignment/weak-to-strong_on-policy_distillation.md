---
title: >-
  [Paper Note] Weak-to-Strong On-Policy Distillation
description: >-
  [ICLR 2027][Alignment & RLHF][Weak-to-Strong Generalization] W2S-OPD synthesizes a distributionally adjacent proxy teacher by adding weak contrast-pair logit differences to the student's base model, enabling a strong student to surpass weak domain teachers and improve from purely weaker models.
tags:
  - ICLR 2027
  - Alignment & RLHF
  - Weak-to-Strong Generalization
  - On-Policy Distillation
  - LLM Post-Training
date: 2026-12-19
content_hash: 69137f5ca66e74bc
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_alignment/weak-to-strong_on-policy_distillation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_alignment/weak-to-strong_on-policy_distillation/) for clean math rendering, diagrams, and cross-venue search.

# Weak-to-Strong On-Policy Distillation

**Conference**: ICLR 2027  
**arXiv**: [2607.26246](https://arxiv.org/abs/2607.26246)  
**Code**: [https://github.com/Yu-Fangxu/W2S-OPD](https://github.com/Yu-Fangxu/W2S-OPD)  
**Area**: LLM Alignment  
**Keywords**: weak-to-strong generalization, on-policy distillation, proxy teacher synthesis, reasoning transfer, LLM post-training  
**Web**: [https://en.papernotes.org/ICLR2027/llm_alignment/weak-to-strong_on-policy_distillation/](https://en.papernotes.org/ICLR2027/llm_alignment/weak-to-strong_on-policy_distillation/)  

## TL;DR
W2S-OPD synthesizes a proxy teacher in logit space by adding the logit difference of a cheap weak contrast pair onto the strong student's frozen base model, enabling the student to outperform direct on-policy distillation, surpass weak domain teachers, and improve even when every supervision source is weaker than itself.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) and knowledge distillation dominate post-training for large language model (LLM) reasoning, yet each carries a structural limitation: RLVR relies on sparse outcome rewards that offer weak credit assignment, while off-policy distillation suffers from exposure bias on fixed teacher trajectories. On-policy distillation (OPD) bridges both by scoring the student's own rollouts with token-level teacher supervision. However, its two mainstream regimes—strong-to-weak compression (e.g., distilling a 235B model into 8B/14B variants) and same-origin multi-expert consolidation (e.g., MOPD and DeepSeek-V4)—both presuppose teachers at least as capable as the student.

Near the capability frontier, this premise breaks down on two fronts: no larger teacher exists to distill from, and running domain-specific RL at the student's full scale across multiple domains is prohibitively expensive. Directly applying OPD with a weaker teacher fails because distributional mismatch between the weak teacher and strong student blunts the learning signal, while pulling the student toward a weaker target caps its performance at the teacher's ceiling and risks eroding its general capabilities.

This paper reframes weak-to-strong distillation from imitating a weak model's absolute distribution to transferring a directional capability delta. **Core idea: isolate a scale-transferable capability direction from the logit difference of a small positive-negative contrast pair, re-anchor it onto the student's own frozen base model to form a distributionally adjacent proxy teacher, and distill it via Top-K reverse-KL on-policy distillation.**

## Method

### Overall Architecture
W2S-OPD improves a strong student policy $\pi_S$ using only smaller, inexpensive weak models across three stages: instantiating a weak contrast pair, synthesizing a proxy teacher in logit space, and performing Top-$K$ reverse-KL on-policy distillation. Given a prompt, the student generates an on-policy rollout; at every prefix position, the frozen student base model and the frozen positive/negative weak models produce output logits, which are combined into a proxy teacher distribution anchored at the student base. The student then updates its parameters by minimizing per-token reverse KL against this proxy teacher over its truncated Top-$K$ vocabulary support.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt x & Frozen Student Base"] --> B["Three Weak-Model Contrast-Pair Instantiations<br/>Pre/Post-RL · Small/Large Base · Correct/Wrong Hints"]
    A --> S["Student Policy On-Policy Rollout y"]
    B --> C["Logit-Space Proxy Teacher Synthesis & Composition<br/>Base Anchor + α · Contrast Logit Difference"]
    S -->|Per-token prefix scoring| C
    S --> D["Top-K Reverse-KL On-Policy Distillation<br/>Minimize Reverse KL on Top-32 Support"]
    C -->|Proxy teacher distribution| D
    D --> E["Improved Strong Student Policy"]
```

### Key Designs

**1. Three Weak-Model Contrast-Pair Instantiations: Extracting Transferable Capability Directions Cheaply**

Imitating a weak model directly entangles its useful skills with its limited competence and style quirks. W2S-OPD instead pairs a stronger positive model $m^+$ with a weaker negative model $m^-$ so that subtracting their logits cancels shared weaknesses and isolates the incremental capability direction. The paper introduces three practical instantiations. First, **Pre-RL / Post-RL** pairs a small RL-trained domain expert (e.g., `Qwen3-4B-RL`) with its pre-RL base (`Qwen3-4B`), isolating the exact skill instilled by RL without paying the cost of RL at the student's scale.

Second, **Smaller / Larger Base Models** pairs two off-the-shelf base checkpoints of different sizes (e.g., `Qwen3-4B` vs. `Qwen3-0.6B`), both weaker than the 8B student; their difference extracts capability emerging purely from scale with zero extra data, reward engineering, or training. Third, **Correct / Wrong Hints** uses a single small base model (`Qwen3-4B`) conditioned on identically formatted correct versus wrong solution hints; shared formatting cancels hint-induced style shifts and isolates an instance-level direction toward the right answer.

**2. Logit-Space Proxy Teacher Synthesis & Composition: Anchoring Directions at the Student Base**

Even a clean capability direction can destabilize distillation or degrade general ability if the target distribution drifts too far from the student. Inspired by decoding-time controlled generation (DExperts and Proxy-Tuning), W2S-OPD anchors the proxy teacher at the frozen student base logits $z_{\mathrm{base}}$ and injects the contrast logit difference scaled by an amplification coefficient $\alpha \ge 0$:

$$\pi_{T,\alpha}(\cdot\mid s_t) = \mathrm{softmax}\Big(z_{\mathrm{base}}(s_t) + \alpha\big(z^+(s_t) - z^-(s_t)\big)\Big)$$

Here $\alpha$ controls the tradeoff between signal strength and distributional proximity: small $\alpha$ yields weak supervision close to the base model, whereas overly large $\alpha$ distorts the target distribution away from the student. Theoretically (Appendix B), defining the token-level capability reward $r(s,a)=\log\pi^+(a\mid s)-\log\pi^-(a\mid s)$ reveals that $\pi_{T,\alpha}$ is the exact closed-form maximizer of expected capability reward under a KL trust region of strength $1/\alpha$ centered at $\pi_{\mathrm{base}}$. Equivalently, it acts as a product of experts where weak models enter only via probability ratios, preventing them from imposing a capability ceiling. Extending to $K$ contrast pairs simply sums their weighted logit differences on the shared anchor:

$$\pi_{T,\bm{\alpha}}(\cdot\mid s_t) = \mathrm{softmax}\Big(z_{\mathrm{base}}(s_t) + \sum_{k=1}^{K}\alpha_k\big(z_k^+(s_t) - z_k^-(s_t)\big)\Big)$$

Because product-of-experts composition is invariant to ordering, multi-domain skills merge without sequential forgetting; in practice, setting $\alpha_k \in \{0,1\}$ routes each query by domain label to its matching contrast pair within a single distillation run.

**3. Top-K Reverse-KL On-Policy Distillation: Low-Variance, Communication-Efficient Supervision**

With the proxy teacher defined, the student samples trajectories $y \sim \pi_S(\cdot\mid x)$ on-policy and minimizes per-token reverse KL so that corrections occur on states the student actually visits. Transferring full-vocabulary logits (~150K tokens for Qwen3) across workers is communication-prohibitive, whereas single-token OPD—using only the sampled token's log-ratio as an RL advantage—suffers from higher variance.

Exploiting the peakedness of teacher distributions, W2S-OPD ships only the top-$K$ token indices and log-probabilities ($K=32$) per position and minimizes reverse KL over the renormalized truncated support $\mathcal{K}_t$:

$$\mathcal{L}^{\text{top-}K}_{\text{W2S-OPD}}(\pi_S) = \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_S(\cdot\mid x)}\left[\sum_{t=1}^{|y|}\mathrm{KL}\big(\bar{\pi}_S^{\mathcal{K}_t}\,\big\|\,\bar{\pi}_{T,\alpha}^{\mathcal{K}_t}\big)\right]$$

This dense objective differentiates directly through the divergence without advantage estimation or clipping, preserving near-lossless supervision at a fraction of the communication cost.

### Loss & Training
All runs use the `verl` framework on 2 NVIDIA B200 GPUs with `Qwen3-8B` (non-thinking mode) as both the student and frozen anchor. Distillation trains for 100 steps with batch size 64, constant learning rate $2\times 10^{-6}$, sampling temperature and top-$p$ of 1.0, max prompt length 2048, max response length 16384, teacher Top-$K=32$, and $\alpha=1.0$ for math / $0.75$ for code. In the Pre-RL / Post-RL setting, `Qwen3-4B` domain experts are trained via GRPO (500 steps on DeepMath-103K Level-6 for math; 300 steps on Eurus-RL-Code for code; batch size 128, $G=8$ rollouts, learning rate $1\times 10^{-6}$, KL coefficient 0). Evaluation averages accuracy over 32 samples per math problem (verified by Math-Verify) and 4 samples per code problem.

## Key Experimental Results

### Main Results
Evaluated across four competition math benchmarks (AIME24, AIME25, HMMT25 Feb./Nov.) and three code generation benchmarks (HumanEval+, MBPP+, LiveCodeBench-V6), W2S-OPD consistently improves the 8B student across all three contrast settings and outperforms both SFT and direct OPD in the Pre-RL / Post-RL setting.

| Setting / Method | AIME24 | AIME25 | HMMT25 (Feb.) | HMMT25 (Nov.) | Math Avg. | HumanEval+ | MBPP+ | LCB | Code Avg. |
|---|---|---|---|---|---|---|---|---|---|
| Neg. Model (Qwen3-4B) | 21.6 | 19.9 | 10.0 | 8.2 | 14.9 | 79.9 | 63.6 | 20.9 | 54.8 |
| Pos. Model (Qwen3-4B-RL) | 62.0 | 57.9 | 34.8 | 40.4 | 48.8 | 86.3 | 71.0 | 27.1 | 61.5 |
| Student Base (Qwen3-8B) | 26.1 | 21.1 | 11.6 | 9.0 | 17.0 | 81.2 | 70.0 | 21.7 | 57.6 |
| Pre/Post-RL Single-Teacher SFT | 60.2 | 54.4 | 30.7 | 37.6 | 45.7 | 82.5 | 71.8 | 24.8 | 59.7 |
| Pre/Post-RL Single-Teacher OPD | 62.1 | 54.8 | 30.6 | 38.3 | 46.5 | 83.1 | 71.2 | 22.0 | 58.7 |
| **Pre/Post-RL Single-Teacher W2S-OPD** | **68.9** | **60.1** | **35.1** | **43.1** | **51.8** (+5.3 vs OPD) | **84.8** | **72.4** | **26.8** | **60.9** (+2.2 vs OPD) |
| Pre/Post-RL Multi-Teacher SFT | 63.5 | 54.6 | 29.6 | 39.4 | 46.8 | 84.0 | 71.4 | 25.7 | 60.4 |
| Pre/Post-RL Multi-Teacher OPD | 64.3 | 54.9 | 29.6 | 37.4 | 46.5 | 83.4 | 69.5 | 25.6 | 59.5 |
| **Pre/Post-RL Multi-Teacher W2S-OPD** | **67.4** | **61.0** | **34.7** | **45.2** | **52.1** (+5.6 vs OPD) | **85.2** | **71.0** | **27.1** | **61.1** (+1.6 vs OPD) |
| Smaller/Larger (4B vs 0.6B) W2S-OPD | 33.1 | 25.9 | 13.0 | 20.1 | 23.0 (+6.0 vs Base) | 81.7 | 71.1 | 23.7 | 58.8 (+1.2 vs Base) |
| Correct/Wrong Hints (4B) W2S-OPD | 27.7 | 23.3 | 12.0 | 10.7 | 18.4 (+1.4 vs Base) | 82.5 | 70.8 | 22.7 | 58.7 (+1.1 vs Base) |

### Ablation Study
The table below summarizes out-of-domain (OOD) transfer after math-only distillation (GPQA-Diamond and IFBench), base-model capability-gap ablation (fixing the 4B positive model while varying the negative model), and per-step training runtime.

| Analysis / Config | Metric 1 | Metric 2 | Note |
|---|---|---|---|
| OOD: Positive Model (4B-RL) | GPQA-Diamond: 51.8 | IFBench: 26.0 | weak domain expert baseline |
| OOD: Student Base (8B) | GPQA-Diamond: 38.9 | IFBench: 26.3 | un-distilled student base |
| OOD: OPD | GPQA-Diamond: 54.4 | IFBench: 25.9 | degrades IFBench below student base |
| **OOD: W2S-OPD** | **GPQA-Diamond: 56.5** | **IFBench: 27.0** | +2.1 / +1.1 over OPD, improves over base |
| Base Gap: 4B − 1.7B | Math Avg.: 21.7 | Gain vs Base: +4.7 | narrower gap still transfers |
| **Base Gap: 4B − 0.6B** | **Math Avg.: 23.0** | **Gain vs Base: +6.0** | wider capability gap yields stronger signal |
| Runtime: OPD | Step time: 868 s | Relative: 1.00x | single 4B teacher forward |
| Runtime: W2S-OPD | Step time: 1043 s | Relative: 1.20x | 3 frozen forward passes add only 20% overhead |

To inspect what each contrast teaches, the authors classify the top-1% highest-$\Delta_t$ tokens ($\Delta_t = \log\pi^+(x_t\mid s_t)-\log\pi^-(x_t\mid s_t)$) across 200 math traces into eight Schoenfeld reasoning episodes using ThinkARM:

| Contrast Source | Read | Analyze | Plan | Implement | Explore | Verify | Monitor | Answer |
|---|---|---|---|---|---|---|---|---|
| All tokens (baseline) | 10.3 | 33.2 | 8.6 | 40.7 | 0.5 | 2.4 | 0.5 | 3.8 |
| Pre-RL / Post-RL | 9.6 | 40.5 | 15.7 | 24.0 | 1.2 | 4.3 | 1.8 | 2.9 |
| Smaller / Larger | 6.5 | 44.4 | 12.6 | 27.7 | 0.8 | 4.2 | 0.9 | 2.9 |
| Correct / Wrong Hints | 5.2 | 29.8 | 20.2 | 19.6 | 1.1 | 5.4 | 2.3 | 16.4 |

### Key Findings
- **Surpassing the weak domain teacher**: Under Pre-RL / Post-RL, direct OPD stalls at 46.5 average math accuracy—below the 4B-RL teacher (48.8)—whereas W2S-OPD reaches 51.8 (single-teacher, +11.4% relative over OPD) and 52.1 (multi-teacher, +12.0% relative over OPD), clearly outperforming the teacher itself.
- **Improving from purely weaker sources**: Even when every source model is weaker than the 8B student (4B vs. 0.6B base models or a single 4B model with contrastive hints), W2S-OPD still lifts math accuracy by +6.0 / +1.4 and code accuracy by +1.2 / +1.1 without any extra RL training.
- **Wide optimal band for $\alpha$**: Small $\alpha$ under-injects the capability direction and lags behind OPD, moderate $\alpha$ beats OPD across a broad range, and excessive $\alpha$ pushes the proxy teacher away from the student distribution and degrades performance.
- **Complementary reasoning signals**: Post-RL and hint contrasts emphasize reasoning-framework tokens such as Plan (15.7% / 20.2% vs. 8.6% baseline) and Monitor (1.8% / 2.3% vs. 0.5%), with hints also concentrating heavily on Answer tokens (16.4%), whereas the scale contrast emphasizes core solving steps in Analyze (44.4%) and Implement (27.7%).

## Highlights & Insights
- **Internalizing decoding-time proxy tuning into a single student**: By converting DExperts/Proxy-Tuning logit arithmetic into an on-policy distillation target, W2S-OPD retains distributionally adjacent, ceiling-free supervision during training while incurring zero multi-model overhead at inference time.
- **Clean theoretical grounding via KL trust regions and products of experts**: Appendix B shows that logit-space re-anchoring is exact KL-regularized reward maximization centered at the student base, unifying why W2S-OPD beats weak teachers, why moderate $\alpha$ is optimal, and why multi-teacher composition is order-invariant.
- **Actionable complementarity across weak supervision sources**: The same objective seamlessly consumes RL deltas, model-scale deltas, and context-hint deltas; because they reinforce distinct reasoning episodes (framework vs. execution), combining heterogeneous weak pairs within one proxy teacher is an appealing next step.

## Limitations & Future Work
- **Shared-vocabulary requirement and narrow model family scope**: Logit-space subtraction requires identical tokenizers across the student base and contrast pair, and experiments only test `Qwen3` models (0.6B/1.7B/4B $\to$ 8B, non-thinking mode), leaving frontier scales (70B+) and cross-family settings unverified.
- **Unknown saturation limit of weak-to-strong supervision**: As noted in the paper's discussion, it remains open how far weak-to-strong distillation can push a frontier student before gains saturate, and how to systematically construct more informative weak pairs.
- **Untested fusion of heterogeneous contrast types**: Although the multi-proxy formulation supports arbitrary weighted combinations, the multi-teacher experiments only route math and code experts via 0/1 domain labels rather than jointly superposing RL, scale, and hint contrasts on the same task.

## Related Work & Insights
- **vs Direct On-Policy Distillation (OPD / GKD / MOPD)**: Standard OPD pulls the student directly toward a teacher distribution and thus requires a teacher at least as strong as the student; W2S-OPD targets the student base shifted by a weak contrast delta, avoiding the weak-teacher ceiling and preventing OOD degradation on IFBench.
- **vs Direct-OPD (concurrent work)**: Direct-OPD also transfers a weak teacher's pre-/post-RL log-ratio as a dense reward, but is restricted to RL-trained teachers and math benchmarks; W2S-OPD generalizes to scale and hint contrasts, unifies multi-teacher composition, and validates across math, code, and OOD tasks.
- **vs Weak-to-Strong Generalization & Proxy-Tuning**: Prior weak-to-strong methods rely mainly on trajectory-level supervision, while Proxy-Tuning keeps multiple models active at decoding time; W2S-OPD distills token-level proxy-tuning signals into one student policy.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Turning weak contrast-pair logit deltas into an anchored on-policy proxy teacher is simple, well-motivated, and broadly extensible across three distinct weak-supervision sources.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across 4 math, 3 code, and 2 OOD benchmarks plus multi-teacher, $\alpha$-sensitivity, runtime, and Schoenfeld token analyses, though limited to Qwen3 up to 8B.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, disciplined math, and tight alignment between the theoretical view in Appendix B and the empirical diagnostics.
- Value: ⭐⭐⭐⭐☆ Offers a practical, low-overhead post-training recipe for continuing to improve strong LLMs when stronger teachers are unavailable and full-scale RL is costly.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Weak-to-Strong Generalization with Failure Trajectories](../../ICLR2026/llm_alignment/weak-to-strong_generalization_with_failure_trajectories.md)
- [\[ICLR 2027\] Efficient Best-of-N Policy Evaluation for Inference-Time Alignment](efficient_best-of-n_policy_evaluation_for_inference-time_alignment.md)
- [\[ICLR 2027\] Metropolis-Hastings Dominates Importance Resampling for Policy Composition](metropolis-hastings_dominates_importance_resampling_for_policy_composition.md)
- [\[ICLR 2027\] Dynamic Minimax Regret Optimization for Robust LLM Post-Training](dynamic_minimax_regret_optimization_for_robust_llm_post-training.md)
- [\[ACL 2025\] Synergistic Weak-Strong Collaboration by Aligning Preferences](../../ACL2025/llm_alignment/synergistic_weak-strong_collaboration_by_aligning_preferences.md)

</div>

<!-- RELATED:END -->
