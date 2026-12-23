---
title: >-
  [Paper Note] Rebellious Student: Reversing Teacher Signals for Reasoning Exploration with Self-Distilled RLVR
description: >-
  [NeurIPS 2026][Model Compression][Self-Distillation] RLRT inverts self-distillation on successful rollouts to reinforce self-driven reasoning tokens over teacher imitation, significantly outperforming GRPO and standard self-distillation across math reasoning benchmarks.
tags:
  - NeurIPS 2026
  - Model Compression
  - Knowledge Distillation
  - Reinforcement Learning
  - LLM Reasoning
date: 2026-10-30
content_hash: 5b4fa7ec4a35041f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/rebellious_student_reversing_teacher_signals_for_reasoning_exploration_with_self/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/rebellious_student_reversing_teacher_signals_for_reasoning_exploration_with_self/) for clean math rendering, diagrams, and cross-venue search.

# Rebellious Student: Reversing Teacher Signals for Reasoning Exploration with Self-Distilled RLVR

**Conference**: NeurIPS 2026  
**arXiv**: [2605.10781](https://arxiv.org/abs/2605.10781)  
**Paper**: [https://arxiv.org/abs/2605.10781](https://arxiv.org/abs/2605.10781)  
**Code**: [https://github.com/beanie00/self-distillation-analysis](https://github.com/beanie00/self-distillation-analysis)  
**Area**: Model Compression  
**Keywords**: self-distillation, reinforcement learning, verifiable rewards, reasoning exploration, advantage reweighting  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/rebellious_student_reversing_teacher_signals_for_reasoning_exploration_with_self/](https://en.papernotes.org/NeurIPS2026/model_compression/rebellious_student_reversing_teacher_signals_for_reasoning_exploration_with_self/)  

## TL;DR
Addressing the drawback where self-distillation overwrites a model's independent reasoning on successful rollouts, this paper proposes RLRT to invert teacher guidance on correct trajectories by amplifying self-driven exploration tokens, substantially outperforming GRPO and conventional self-distillation across mathematical reasoning benchmarks.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) has become the dominant post-training paradigm for mathematical and logical reasoning in large language models, yet it suffers fundamentally from a severe credit-assignment bottleneck stemming from sparse, trajectory-level terminal scalar rewards. To overcome this limitation, self-distillation has emerged as a compelling approach: utilizing two views of the exact same model—a "teacher" conditioned on privileged information such as ground-truth solutions or successful peer attempts, and a "student" without privileged context—to convert sparse trajectory-level rewards into dense, token-level supervisory signals via distribution matching or divergence-weighted credit assignment.

However, the efficacy of distilling the teacher into the student is strictly contingent on the correctness of the generated rollout. On failed trajectories, conditioning the teacher on corrective guidance helps steer the student toward viable solution spaces it could not navigate independently, providing indispensable token-by-token error correction. In stark contrast, when the student has already reached the correct answer through its own deduction, standard distillation forces the model to overwrite its autonomous choices with the teacher's preferred phrasing and steps. Instead of fostering reasoning capability, this mechanism reduces post-training to rigid behavioral imitation, inducing optimization ambiguity, gradient conflicts, and even catastrophic policy collapse in mathematical domains.

This core tension motivates reading the self-distillation signal in reverse: when the student arrives at the correct answer along a path that deviates sharply from what the privileged teacher would have predicted, these discrepant tokens do not represent random noise or mistakes. Rather, they demarcate the pivotal inflection points where the student successfully exercised independent, self-driven reasoning. **Core idea: reverse the self-distillation signal on verified correct rollouts by leveraging teacher-student information asymmetry to identify high-influence decision positions and switching advantage reweighting from teacher imitation to self-driven exploration amplification.**

## Method

### Overall Architecture
RLRT (RLVR with Reversed Teacher) refines the token-level credit assignment mechanism within the standard GRPO framework without altering rollout sampling, reward evaluation, or proximal clipping boundaries. In each training iteration, the student policy samples a group of candidate reasoning trajectories given an input prompt and computes trajectory-level verifiable rewards along with group-standardized advantages. For verified correct trajectories, the model evaluates the teacher distribution conditioned on privileged solutions, quantifies token-level information asymmetry, and modulates policy advantages to amplify tokens where the student diverged from the teacher. For failed trajectories, the model maintains vanilla GRPO scalar advantage updates, strictly preventing the amplification of erroneous divergence.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input prompt x"] --> B["Student policy generates rollout group {y^(k)}"]
    B --> C["Compute verifiable rewards r(y^(k)) and group advantages A^(k)"]
    C -->|r=1 correct rollout| D["Information asymmetry measurement & critical position identification<br/>D_t = log P_S(y_t) - log P_T(y_t)"]
    C -->|r=0 failed rollout| G["Retain standard GRPO scalar advantage A^(k)"]
    D --> E["Reversed teacher reweighting & advantage clipping<br/>w_t = (P_S / P_T)^sign(A)"]
    E --> F["Reward-gated adaptive advantage update<br/>Modulate policy gradient via A_t^RLRT"]
    G --> F
    F --> H["Parameter update: reinforce self-driven reasoning & exploration"]
```

### Key Designs

**1. Information asymmetry measurement & critical position identification: grounding high-value decision steps via a Bayesian lens**

Conventional RLVR exploration methods assign uniform or heuristic exploration bonuses across all positions, failing to separate inert syntax from structural reasoning choices. RLRT formalizes token-level information asymmetry as $\hat{D}_t(y_t) = \log \frac{P_S^t(y_t)}{P_T^t(y_t)}$ and position-level asymmetry as its expected value $\bar{D}_t = \mathrm{KL}(P_S^t \parallel P_T^t)$. Viewing the privileged teacher through a Bayesian formulation conditioned on the success event $R=1$, namely $P_T^t(v) = \pi_\theta(v \mid h_t, R=1)$, Bayes' rule reveals a direct link between correctness probability and token likelihood. Crucially, defining the true outcome influence of position $t$ as $\mathrm{Inf}_S(t) := \mathbb{E}_{v \sim P_S^t}[|f(v) - \bar{f}_S^t|]$, the paper establishes a theoretical upper bound via Pinsker's inequality:

$$\mathrm{Inf}_S(t)^2 \le 2 \bar{D}_t$$

This theoretical guarantee proves that when position-level asymmetry $\bar{D}_t \approx 0$, token variations exert negligible impact on trajectory correctness (inert tokens); conversely, high $\bar{D}_t$ isolates critical branching positions where token selection determines the solution path. Furthermore, the sign of $\hat{D}_t(v)$ cleanly delineates search directions: $\hat{D}_t(v) < 0$ corresponds to teacher-favored choices marking the exploit direction, whereas $\hat{D}_t(v) > 0$ marks student-chosen alternatives that defied the teacher yet succeeded, defining the explore direction.

**2. Reversed teacher reweighting & advantage clipping: amplifying self-driven decisions on correct rollouts**

Contrasting with prior self-distillation frameworks (e.g., RLSD) that boost teacher-aligned tokens, RLRT explicitly inverts the probability ratio. On successful rollouts carrying positive group advantage, the per-token modulation weight is defined as:

$$w_t^{\mathrm{RLRT}} = \exp\left(\mathrm{sign}(A) \cdot \hat{D}_t\right) = \left(\frac{P_S^t(y_t)}{P_T^t(y_t)}\right)^{\mathrm{sign}(A)}$$

Whenever the student samples a token with $P_S^t(y_t) > P_T^t(y_t)$, $w_t^{\mathrm{RLRT}} > 1$, which amplifies the gradient update for this self-driven choice. Conversely, tokens merely following the teacher's default expectation receive attenuated credit. To maintain optimization stability and prevent policy collapse from extreme probability ratios, RLRT incorporates a mixing factor $\lambda$ and a bounded clipping radius $\varepsilon_w$:

$$A_t^{\mathrm{RLRT}, (k)} = A^{(k)} \cdot \left[(1 - \lambda) + \lambda \cdot \mathrm{clip}\left(w_t^{\mathrm{RLRT}}, 1 - \varepsilon_w, 1 + \varepsilon_w\right)\right]$$

**3. Reward-gated adaptive advantage update: isolating policy gradients from spurious exploration**

Amplifying teacher-divergent tokens carries severe risks if applied indiscriminately: on failed trajectories ($r=0$), reinforcing tokens that deviate from the teacher would heavily reward hallucinations and flawed deductions, triggering unbounded entropy growth and length explosion. RLRT introduces an essential reward-gated update rule: the reversed teacher weights are applied exclusively when the trajectory is strictly verified as correct ($r(y^{(k)}) = 1$). For incorrect rollouts ($r(y^{(k)}) = 0$), the advantage remains untouched at the vanilla GRPO baseline scalar $A^{(k)}$. Ablation studies demonstrate that removing this gate causes training to collapse within 40 steps, proving that effective exploration must be firmly grounded in verified success.

### Loss & Training
RLRT inherits the standard GRPO clipped surrogate objective, substituting the group advantage at each token step $t$ with the reward-gated reverse advantage $A_t^{\mathrm{RLRT}, (k)}$. Training utilizes AdamW with warmup, asymmetric clipping bounds $\varepsilon_{\mathrm{low}}=0.2, \varepsilon_{\mathrm{high}}=0.28$ following DAPO, token-level loss aggregation, no explicit KL penalty, and retains standard deviation normalization across group advantages to maintain stable gradient magnitudes.

## Key Experimental Results

### Main Results
All models were trained on DAPO-Math-17k and comprehensively evaluated across six demanding math reasoning benchmarks: AIME24, AIME25, AIME26, HMMT26, AMC23, and MATH500. Metrics include average accuracy over 16 generations (avg@16) and coverage pass rate (pass@16) across base, instruction-tuned, and thinking-tuned model variants.

| Backbone | Method | AIME24 (avg/pass) | AIME26 (avg/pass) | HMMT26 (avg/pass) | AMC23 (avg/pass) | MATH500 (avg/pass) |
|---|---|---|---|---|---|---|
| Qwen3-4B-Base | GRPO | 15.0 / 40.0 | 12.3 / 36.7 | 10.0 / 27.3 | 58.3 / 87.5 | 80.2 / 94.2 |
| Qwen3-4B-Base | RLSD | 13.3 / 40.0 | 9.0 / 26.7 | 6.2 / 27.3 | 55.2 / 82.5 | 77.9 / 91.2 |
| Qwen3-4B-Base | **RLRT (Ours)** | **22.5 / 50.0** | **19.8 / 40.0** | **15.9 / 33.3** | **63.9 / 95.0** | **83.8 / 94.2** |
| Qwen3-8B-Base | GRPO | 19.8 / 40.0 | 16.5 / 36.7 | 11.0 / 33.3 | 62.5 / 90.0 | 83.6 / 95.4 |
| Qwen3-8B-Base | RLSD | 17.3 / 40.0 | 13.5 / 36.7 | 8.1 / 27.3 | 64.2 / 87.5 | 80.9 / 92.4 |
| Qwen3-8B-Base | **RLRT (Ours)** | **27.9 / 63.3** | **21.9 / 53.3** | **15.9 / 33.3** | **67.3 / 97.5** | **84.4 / 95.6** |
| Qwen3-8B (Thinking off) | GRPO | 70.2 / 86.7 | 62.9 / 86.7 | 41.7 / 66.7 | 93.6 / 100.0 | 94.8 / 98.2 |
| Qwen3-8B (Thinking off) | SDPO | 26.9 / 63.3 | 14.4 / 36.7 | 18.6 / 30.3 | 72.8 / 95.0 | 82.2 / 94.4 |
| Qwen3-8B (Thinking off) | SRPO | 15.4 / 26.7 | 8.3 / 26.7 | 9.7 / 21.2 | 49.2 / 77.5 | 75.0 / 90.2 |
| Qwen3-8B (Thinking off) | RLSD | 65.4 / 83.3 | 57.7 / 83.3 | 39.2 / 51.5 | 93.6 / 100.0 | 93.1 / 98.2 |
| Qwen3-8B (Thinking off) | **RLRT (Ours)** | **70.6 / 93.3** | **65.0 / 86.7** | **43.2 / 69.7** | **95.5 / 100.0** | **94.9 / 98.2** |

### Ablation Study
Ablations examine the role of the reward gate ($r=1$ conditioning) and the sensitivity to the advantage clipping bound $\varepsilon_w$.

| Setup | Config | Training Dynamics & Benchmark Impact | Note |
|---|---|---|---|
| Qwen3-4B-Instruct | RLRT (Gated) | Stable convergence, consistently highest score | Length remains bounded throughout |
| Qwen3-4B-Instruct | w/o Reward Gate (RLRT-all) | Training collapses around step 40 | Unbounded entropy growth and length divergence |
| Qwen3-8B-Base | Clipping $\varepsilon_w = 0.2$ | Closely tracks vanilla GRPO trajectory | Over-constrained weights suppress exploration signal |
| Qwen3-8B-Base | Clipping $\varepsilon_w = 0.5$ | Outperforms GRPO, trails $\varepsilon_w = 1.0$ | Moderate exploration boost |
| Qwen3-8B-Base | Clipping $\varepsilon_w = 1.0$ (Default) | Dominant training curve across all steps | Maximizes valuable exploration on base checkpoints |

### Key Findings
- **Causal validation of critical branching points**: Injecting a reflection prompt ("Wait, let me reconsider.") at the token with maximum KL divergence ($\max_t \bar{D}_t$) flips incorrect trajectories to correct (flip $\to$ Right) on hard problems at more than double the rate observed at random or minimum KL positions. Under RLRT, this critical flip rate expands from 18% to over 40% as training proceeds, whereas GRPO allows it to decay, proving that RLRT concentrates exploration precisely where decisions matter.
- **Genuine tail exploration over candidate re-ranking**: Analysis of token-level distributional shift (JS divergence from base policy) indicates that while GRPO and RLSD retain ~80% of top-20 base candidates, RLRT drops candidate overlap to ~50% and elevates tokens with base probability under $10^{-3}$ to the top-1 position more than $10\times$ as frequently as baselines.
- **Base models reap the largest dividend**: RLRT yields an 18.0% average gain on Qwen3-4B-Base and 12.0% on Qwen3-8B-Base, compared to 3.4% on Instruct and 2.2% on Thinking-tuned models, confirming that uncollapsed pre-trained policies possess broader latent reasoning paths that benefit most from reversed distillation.

## Highlights & Insights
- **Counter-intuitive paradigm shift**: Rather than treating privileged teacher models as immutable targets to emulate, this work demonstrates that teacher imitation on already-correct rollouts harms reasoning, turning information asymmetry into an exploration mechanism.
- **Grounded, high-value exploration**: Unlike entropy regularization or semantic similarity heuristics that encourage random or surface variations, RLRT restricts exploratory reinforcement strictly to trajectories verified by verifiable rewards.
- **Plug-and-play credit modulation**: Requiring no auxiliary networks, additional critics, or complex off-policy replay loops, RLRT integrates into standard GRPO pipelines with minimal forward-pass ratio computation.

## Limitations & Future Work
- **Strict dependence on verifiable rewards**: The method assumes access to binary, noise-free verifiers (e.g., exact math answers or unit tests). Applying RLRT to open-ended generation with noisy reward models may inadvertently reinforce hallucinations.
- **Single modality of privileged context**: Current investigations rely primarily on ground-truth solutions as teacher context; exploring process-level critique, tool traces, or multi-modal hints remains open.
- **Restricted to self-distillation settings**: Experiments are conducted where student and teacher share weights; extending reversed guidance to heterogeneous, external teacher-student pairs warrants further study.

## Related Work & Insights
- **vs RLSD**: RLSD uses teacher-student divergence purely as a magnitude weight to pull the policy closer to the teacher on correct solutions; RLRT inverts the exponent, explicitly reinforcing tokens where the student diverged from the teacher.
- **vs SDPO / SRPO**: SDPO introduces explicit distribution-matching KL losses that cause rapid training collapse on base models; SRPO splits updates across correct and incorrect rollouts but suffers from conflicting optimization objectives. RLRT maintains a unified policy gradient framework.
- **vs Entropy & Diversity Baselines (GRPO+EB, DIVER)**: Entropy bonuses inject unstructured stochasticity, while sequence diversity relies on heuristic embeddings. RLRT concentrates exploration on causally verified critical tokens, consistently dominating pass@k scaling curves up to $k=256$.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Inverting distillation guidance to drive RL exploration provides a fresh, theoretically grounded perspective.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across causal interventions, distributional shifts, multi-benchmark evaluations, and thorough ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, elegant theoretical integration linking Pinsker's bound with Bayesian inference, and compelling empirical evidence.
- Value: ⭐⭐⭐⭐⭐ Highly practical and impactful for mitigating policy collapse and boosting reasoning capabilities in LLM post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AVSD: Adaptive-View Self-Distillation by Balancing Consensus and Teacher-Specific Privileged Signals](avsd_adaptive-view_self-distillation_by_balancing_consensus_and_teacher-specific.md)
- [\[NeurIPS 2026\] SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision](sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision.md)
- [\[NeurIPS 2026\] Structural Rationale Distillation via Reasoning Space Compression](https://en.papernotes.org/NeurIPS2026/model_compression/structural_rationale_distillation_via_reasoning_space_compression/)
- [\[CVPR 2026\] Masking Teacher and Reinforcing Student for Distilling Vision-Language Models](../../CVPR2026/model_compression/masking_teacher_and_reinforcing_student_for_distilling_vision-language_models.md)
- [\[NeurIPS 2026\] Transcoder Adapters for Reasoning-Model Diffing](https://en.papernotes.org/NeurIPS2026/model_compression/transcoder_adapters_for_reasoning-model_diffing/)

</div>

<!-- RELATED:END -->
