---
title: >-
  [Paper Note] Reinforcement Learning from Rich Feedback with Distributional DAgger
description: >-
  [NeurIPS 2026][Reinforcement Learning][imitation learning] Addressing the lack of credit assignment in RLVR and the failure of prior self-distillation objectives (reverse KL, Jensen-Shannon) to guarantee monotonic policy improvement, this paper proposes DistIL, a distributional DAgger algorithm with forward cross-entropy and future-aware sequence-level credit assignment, achieving monotonic improvement guarantees, sublinear regret, and significant Pass@N improvements.
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "imitation learning"
  - "DAgger"
  - "self-distillation"
  - "credit assignment"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/reinforcement_learning_from_rich_feedback_with_distributional_dagger/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/reinforcement_learning_from_rich_feedback_with_distributional_dagger/) for clean math rendering, diagrams, and cross-venue search.

# Reinforcement Learning from Rich Feedback with Distributional DAgger

**Conference**: NeurIPS 2026  
**arXiv**: [2606.05152](https://arxiv.org/abs/2606.05152)  
**OpenReview**: [https://openreview.net/forum?id=6ux7PyTXx9](https://openreview.net/forum?id=6ux7PyTXx9)  
**Code**: [https://github.com/rishabh-1086/distIL](https://github.com/rishabh-1086/distIL)  
**Area**: Reinforcement Learning  
**Keywords**: reinforcement learning, imitation learning, DAgger, self-distillation, credit assignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/reinforcement_learning_from_rich_feedback_with_distributional_dagger/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/reinforcement_learning_from_rich_feedback_with_distributional_dagger/)  

## TL;DR
Addressing the lack of credit assignment in RLVR and the failure of prior self-distillation objectives (reverse KL, Jensen-Shannon) to guarantee monotonic policy improvement, this paper proposes DistIL, a distributional DAgger algorithm with forward cross-entropy and future-aware sequence-level credit assignment, achieving monotonic improvement guarantees, sublinear regret, and significant Pass@N improvements.

## Background & Motivation
In the post-training of reasoning large language models, reinforcement learning from verifiable rewards (RLVR, exemplified by GRPO and its variants) has become the dominant paradigm. However, standard RLVR relies strictly on a binary, terminal correctness scalar: the entire generated trajectory receives a uniform outcome signal broadcast across all tokens. This outcome-level supervision provides little credit assignment to distinguish which reasoning steps actually drove success or failure, suffers from vanishing gradients when all sampled rollouts in a group fail or succeed, and struggles to generalize to domains lacking automated final-answer verifiers.

Crucially, many practical reasoning environments provide feedback that is far richer than a single binary outcome bit, including execution logs, compiler error traces, unit-test diagnostics, and natural language critiques or hints. To exploit these informative signals, a growing body of work explores on-policy self-distillation (such as SDPO with reverse KL and OPSD with Jensen-Shannon divergence), conditioning the current policy on privileged feedback to construct a teacher distribution that is distilled back into the unconditioned student. Yet these existing self-distillation paradigms suffer from severe theoretical and algorithmic limitations: first, minimizing general $f$-divergences (such as reverse KL or JS) fails to guarantee monotonic policy improvement; when student and teacher probability masses differ across actions, natural policy gradient updates can inadvertently penalize intermediate-quality actions and increase probability mass on zero-reward actions. Second, prior methods rely exclusively on tokenwise local gradient approximations that treat the student visitation distribution as fixed, severing the connection between early decisions and downstream teacher-student divergence and trapping optimization in strictly suboptimal policies.

Inspired by the classical DAgger framework in imitation learning, this paper reframes self-distillation as distributional imitation learning over states visited by the learner. **The core idea is to propose DistIL, a distributional variant of DAgger that optimizes a forward cross-entropy loss against a feedback-conditioned teacher on student-visited states, paired with full sequence-level gradients that propagate future teacher-student discrepancies back to earlier decisions, provably ensuring monotonic policy improvement, sublinear regret, and explicit maximization of a lower bound on the likelihood of success.**

## Method

### Overall Architecture
DistIL operates in a finite-horizon contextual Markov decision process (contextual MDP). For each sampled problem prompt $x \sim \rho$, the student policy $\pi_\theta$ autoregressively generates a response trajectory $y = (y_1, \dots, y_H)$ and collects rich environmental feedback $f$ (such as compiler execution error traces or verified reference traces). The feedback is incorporated into the model parameters (or an exponential moving average copy of the student) to form a privileged teacher distribution $\pi_T(\cdot \mid x, f, y_{1:t-1})$. Instead of providing a single scalar label at each visited prefix state $s_t = (x, y_{1:t-1})$, DistIL provides local distributional supervision over student-visited states.

Algorithmically, DistIL replaces the reverse-KL objective $\mathrm{KL}(\pi_S \| \pi_T)$ used in SDPO with a forward cross-entropy loss evaluated along rollouts drawn from the student policy:
$$\mathcal{L}_{\mathrm{DistIL}}(\theta) := \mathbb{E}_{x \sim \rho, y \sim \pi_\theta(\cdot \mid x)} \left[ \sum_{t=1}^{H} H^{\times}\big(\pi_T(\cdot \mid x, y_{1:t-1}), \pi_\theta(\cdot \mid x, y_{1:t-1})\big) \right]$$
This formulation naturally accommodates black-box teachers (requiring only action samples from $\pi_T$ to yield unbiased gradient estimates) as well as white-box models with accessible log-probabilities. By taking the full derivative of the sequence-level expected loss with respect to $\theta$, the resulting gradient cleanly decomposes into two complementary components: a teacher-weighted local imitation term and a future-aware credit assignment term that backpropagates future trajectory discrepancies into early token logits.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input problem prompt<br/>x ~ ρ"] --> B["Student policy generates rollout<br/>y ~ π_θ(·|x)"]
    B --> C["Collect rich feedback and form privileged teacher<br/>f and π_T = sg(π_ϕ(·|s_t, f))"]
    C --> D["Construct forward cross-entropy objective<br/>H×(π_T(·|s_t), π_θ(·|s_t))"]
    D --> E["Future-aware credit assignment<br/>Weight ∇log π_θ by downstream C_fut"]
    D --> F["Teacher-weighted local imitation<br/>-Σ π_T(a|s_t) ∇log π_θ(a|s_t)"]
    E --> G["Sequence-level policy update & teacher EMA<br/>PPO-clipped update for θ, update ϕ ← βϕ + (1-β)θ"]
    F --> G
```

### Key Designs

**1. Teacher-weighted local imitation: eliminating non-monotonic reward degradation**

Prior self-distillation frameworks (e.g., SDPO and OPSD) optimize reverse KL or JS divergence, weighting the student score function by the local log-likelihood ratio $\log \frac{\pi_T(y \mid s_t)}{\pi_\theta(y \mid s_t)}$. The authors prove in Propositions 1 and 2 that for general $f$-divergences, even when the teacher possesses a strictly positive average reward margin over the student ($\Delta > 0$), the first-order change in expected reward under natural policy gradient is determined by the covariance between the reward and the ratio gradient $\mathbb{C}\mathrm{ov}_{y \sim \pi_\theta}(r(y), g(y))$. If the student over-samples mediocre-reward actions relative to the teacher, reverse KL treats this surplus as an error to suppress; after softmax normalization, this update can shift probability mass into zero-reward bad actions, causing the overall expected reward to decrease.

DistIL computes the inner gradient of forward cross-entropy directly as $\nabla_\theta H^{\times}(\pi_T(\cdot \mid s_t), \pi_\theta(\cdot \mid s_t)) = -\sum_y \pi_T(y \mid s_t) \nabla_\theta \log \pi_\theta(y \mid s_t)$. This weights updates strictly in proportion to teacher probabilities rather than log-ratios, pulling the student toward the teacher's distribution. Under mild tangent-space realizability (Proposition 4), the natural policy gradient step satisfies $J(\pi_{\theta'}) = J(\pi_\theta) + \eta \Delta + O(\eta^2)$, guaranteeing that whenever the privileged teacher outperforms the student ($\Delta > 0$), the student's expected reward monotonically improves.

**2. Future-aware credit assignment: escaping suboptimal local attractors**

Previous methods drop the gradient of the trajectory visitation distribution, relying solely on local tokenwise discrepancy. In Proposition 3, the authors construct a two-step contextual MDP showing that local credit assignment yields an identically zero gradient for the initial decision at a symmetric initialization, locking optimization into a strictly suboptimal policy with expected reward $1/3$. In contrast, computing the full sequence-level gradient propagates downstream disagreement into the initial step, guiding the policy to an optimal expected reward of $2/5$.

By differentiating through the autoregressive trajectory probability, DistIL derives an explicit future-credit assignment term:
$$\mathbb{E}_{x \sim \rho, y \sim \pi_\theta(\cdot \mid x)}\left[\sum_{t=1}^{H}\nabla_{\theta}\log\pi_{\theta}(y_{t}\mid s_{t})\left(\sum_{\tau>t}H^{\times}\Big(\pi_{T}(\cdot\mid s_{\tau}),\;\pi_{\theta}(\cdot\mid s_{\tau})\Big)\right)\right]$$
This term assigns credit to an action at step $t$ according to the cumulative future cross-entropy mismatch incurred along subsequent prefixes. Actions that lead to states with large downstream teacher-student disagreement receive an explicit penalty. To avoid generation-length bias in extended chain-of-thought outputs, the future credit is normalized by $\frac{1}{|y_j| - t - 1}$.

**3. Teacher-weighted likelihood of success lower bound: explaining Pass@N gains**

In verifiable reasoning environments, test-time evaluation relies heavily on sampling coverage metrics (such as Pass@N, Best@N, and Maj@N). DistIL establishes a formal theoretical connection to maximum-likelihood reinforcement learning (Proposition 5). For binary correctness rewards $r(x, y) \in \{0, 1\}$ and success probability $p_\pi(x) := \mathbb{E}_{y \sim \pi}[r(x, y)]$, minimizing forward cross-entropy maximizes a lower bound on the teacher-weighted log-likelihood of success:
$$-H^\times\big(\pi_T(\cdot \mid x), \pi_\theta(\cdot \mid x)\big) \leq p_{\pi_T}(x) \log p_{\pi_\theta}(x)$$
This property does not hold for reverse-KL objectives like SDPO. By up-weighting problem prompts where the privileged teacher is highly likely to succeed, DistIL concentrates optimization on expanding high-reward probability mass, providing a solid theoretical justification for its consistent empirical gains in Best@N and Maj@N.

### Loss & Training
In practical implementations, DistIL generates $G$ rollouts per prompt and computes both local imitation and normalized future-credit terms, yielding the batch policy gradient:
$$\nabla_{\theta}\mathcal{L}_{\mathrm{DistIL}} = \frac{1}{G}\sum_{j=1}^{G}\sum_{t=1}^{|y_{j}|} \left( C^{\mathrm{fut}}_{j,t} \cdot \nabla_{\theta}\log\pi_{\theta}(y_{j,t}\mid s_{t}) - \sum_{a \in \mathcal{K}} \mathsf{sg}\big(\pi_{\phi}(a\mid s_{t},f_{j})\big) \cdot \nabla_{\theta}\log\pi_{\theta}(a\mid s_{t}) \right)$$
where the teacher support set $\mathcal{K}$ is truncated to the Top-100 tokens to balance computational efficiency and filter out uninformative long-tail noise. The student policy parameters $\theta$ are updated using a PPO-style clipped objective, and the teacher parameters $\phi$ track $\theta$ via exponential moving average: $\phi \leftarrow \beta \phi + (1-\beta) \theta$.

## Key Experimental Results

### Main Results
The authors evaluate DistIL across three distinct reasoning domains:
1. **Scientific Reasoning (SciKnowEval L3)**: Evaluated across chemistry, physics, biology, and materials science on Qwen3-8B and Olmo3-7B-Instruct under 1-hour and 5-hour wall-clock training budgets.
2. **Code Generation with Execution Feedback (LiveCodeBench v6)**: Rollouts receive compiler execution traces and error logs, evaluated on exact Score and partial Accuracy at step 80.
3. **Challenging Mathematical Competition Problems**: 738 difficult problems with Pass@512 = 0 for Qwen3-4B-Instruct, trained using ground-truth solutions as privileged feedback and evaluated on AIME24, AIME25, HMMT25, AMC23, and Minerva.

The table below presents scientific reasoning results on SciKnowEval L3 (Avg@16):

| Model & Method | Chemistry (1h / 5h) | Physics (1h / 5h) | Biology (1h / 5h) | Materials (1h / 5h) | Average (1h / 5h) |
|---|---|---|---|---|---|
| **Qwen3-8B** (Base) | 41.2 / 59.2 | 30.8 / 58.9 | 47.5 / - | - / - | - / - |
| + GRPO (off-policy) | 65.9 / 74.5 | 63.8 / 72.7 | 35.1 / 59.9 | 74.3 / 77.1 | 59.8 / 71.1 |
| + GRPO (on-policy) | 63.3 / 63.4 | 63.6 / 63.6 | 49.8 / 49.8 | 73.9 / 74.1 | 62.7 / 62.7 |
| + SDPO | 73.0 / 80.2 | 68.0 / 72.4 | 52.9 / 63.6 | 72.2 / 75.9 | 66.5 / 73.0 |
| + **DistIL (Ours)** | **75.8** / **80.8** | **72.7** / **80.8** | **53.3** / **66.6** | **74.9** / 76.2 | **69.2** / **76.1** |
| **Olmo3-7B-Instruct** | 22.8 / 37.7 | 16.2 / 36.7 | 28.4 / - | - / - | - / - |
| + GRPO (off-policy) | 39.7 / 56.7 | 55.3 / 63.3 | 35.6 / 55.8 | 70.9 / 75.0 | 50.4 / 62.7 |
| + GRPO (on-policy) | 51.4 / 57.5 | 62.7 / 62.7 | 49.8 / 49.8 | 73.3 / 73.5 | 59.3 / 60.9 |
| + SDPO | 70.2 / 79.2 | 59.8 / 64.9 | 49.5 / 52.9 | 71.8 / 78.1 | 62.8 / 68.8 |
| + **DistIL (Ours)** | **72.1** / **81.0** | **67.4** / **74.5** | 47.8 / 55.3 | **73.5** / 76.9 | **65.2** / **71.9** |

The table below presents mathematical reasoning performance on Qwen3 models (Avg@16 / Pass@16):

| Backbone | Method | AIME24 (Avg/Pass) | AIME25 (Avg/Pass) | HMMT25 (Avg/Pass) | AMC23 (Avg/Pass) | Minerva (Avg/Pass) |
|---|---|---|---|---|---|---|
| **Qwen3-4B** | Base Model | 61.4 / 82.0 | 50.3 / 69.5 | 30.3 / 48.8 | 93.8 / 98.8 | 43.2 / 48.6 |
| | SFT | 55.8 / 80.9 | 43.1 / 67.4 | 29.7 / 46.0 | 91.7 / 97.0 | 41.9 / 50.4 |
| | GRPO | 61.4 / 82.0 | 50.3 / 69.5 | 30.3 / 48.8 | 93.8 / 98.8 | 43.2 / 48.6 |
| | SDPO | 60.9 / 85.4 | 49.6 / 74.1 | 32.8 / 50.9 | 93.9 / 99.8 | 43.4 / 52.0 |
| | OPSD | 63.2 / 85.4 | 51.5 / 76.1 | **33.0** / 54.2 | 94.5 / 99.6 | 43.4 / 51.8 |
| | **DistIL (Ours)** | **65.3** / **87.5** | **55.3** / **77.6** | **33.0** / **56.6** | **94.8** / **100.0** | **44.2** / **52.9** |
| **Qwen3-8B** | Base Model | 75.9 / 86.8 | 66.9 / 79.6 | 44.7 / 65.6 | 95.6 / 100.0 | 48.9 / 56.3 |
| | SFT | 74.2 / 85.3 | 65.3 / 80.7 | 42.2 / 64.4 | 96.3 / 100.0 | 48.2 / 56.2 |
| | GRPO | 75.9 / 86.8 | 66.9 / 79.6 | 44.7 / 65.6 | 95.6 / 100.0 | 48.9 / 56.3 |
| | SDPO | **76.9** / 89.5 | 68.3 / 84.0 | 45.6 / 71.2 | 96.5 / 100.0 | 49.2 / 57.7 |
| | OPSD | 76.5 / **91.3** | 69.7 / 83.3 | 45.5 / 68.2 | 96.2 / 100.0 | 49.2 / 57.8 |
| | **DistIL (Ours)** | 76.4 / 90.7 | **71.1** / **85.0** | **46.4** / **71.4** | **96.6** / **100.0** | **49.5** / **58.4** |

### Ablation Study
The ablation experiments isolate the impact of full sequence-level credit assignment and teacher vocabulary truncation size $K$:

| Ablation Setting | Benchmark Domain | Metric & Key Result | Core Finding |
|---|---|---|---|
| **DistIL (Full)** | Scientific (Materials) | Smooth training curve reaching Avg@16 of 76.2 | Full sequence-level credit assignment effectively stabilizes training and prevents collapse |
| **CE Baseline (Local Credit)** | Scientific (Materials) | High variance, plateauing at a noticeably lower accuracy | Dropping future-credit assignment fails to capture long-horizon dependencies in multi-step reasoning |
| **Top-1 Distillation** ($K=1$) | Scientific (Physics) | Lowest final accuracy and slowest convergence | A single discrete token fails to convey the distributional nuance and uncertainty of the teacher |
| **Top-100 Distillation** ($K=100$) | Scientific (Physics) | Highest final performance and most stable trajectory | Captures essential teacher probability mass while filtering out uninformative long-tail noise |
| **Full Vocabulary** ($K=\mathrm{Full}$) | Scientific (Physics) | Slightly lower than Top-100 | Incorporating very low probability tokens introduces gradient variance without useful supervision |

### Key Findings
- **Training Stability and Monotonicity**: On scientific benchmarks, SDPO experienced severe instability with prolonged training (a sharp collapse in biology Best@16 after ~100 steps and substantial oscillations in chemistry and physics). In contrast, DistIL established a performance lead within ~20 steps and maintained stable, monotonic improvement throughout training, directly corroborating the theoretical guarantee of Proposition 4.
- **Bootstrapping from Zero-Success Hard Problems**: On the 738 extreme mathematical problems where base models achieve Pass@512 = 0, GRPO failed completely (advantage collapsed to zero across all rollouts), while naive SFT suffered catastrophic degradation. DistIL successfully harnessed ground-truth solution feedback, boosting Qwen3-4B Avg@16 on AIME25 from 50.3 to 55.3.
- **Exploitation of Rich Environmental Signals**: On LiveCodeBench v6, DistIL achieved 0.656 partial accuracy and 0.482 exact score, substantially outperforming GRPO (0.600 / 0.405) which cannot leverage compiler logs, and outpacing SDPO (0.643 / 0.467) due to its reward-aligned objective and sequence-level credit assignment.

## Highlights & Insights
- **Theoretical demystification of divergence choices in self-distillation**: By formally constructing counterexamples, the paper demonstrates why reverse KL and generic $f$-divergences fail to guarantee policy improvement under natural policy gradient, establishing a rigorous foundation for objective design in RL with rich feedback.
- **Endogenous credit assignment via full gradients**: Instead of relying on auxiliary process reward models (PRMs) or heuristic entropy weightings, DistIL derives future-aware credit assignment directly from the sequence-level expectation over the student's visitation distribution.
- **Native compatibility with black-box teachers**: The forward cross-entropy loss permits unbiased estimation via teacher sampling alone, eliminating the need to access teacher output logits and paving the way for distillation from proprietary APIs, complex compilers, and human annotators.

## Limitations & Future Work
- **Reliance on Teacher Superiority ($\Delta \geq 0$)**: The monotonic improvement and regret guarantees depend strictly on the feedback-conditioned teacher achieving higher expected reward than the unconditioned student. In open-ended domains where environment feedback is noisy or misleading, teacher hallucination could propagate erroneous gradient signals.
- **Computational Overhead of Sequence-Level Rollouts**: Computing cumulative future cross-entropy across lengthy chain-of-thought responses introduces memory and latency overhead compared to simple tokenwise cross-entropy, although parallel tensor operations mitigate this cost.
- **Future Directions**: Exploring adaptive integration with active uncertainty exploration and investigating whether models can autonomously synthesize verifiable feedback in uncurated, open-ended environments.

## Related Work & Insights
- **vs GRPO / RLVR (Shao et al., 2024)**: GRPO provides only sparse, outcome-level supervision broadcast uniformly across all tokens and fails completely when all rollouts in a group yield identical rewards. DistIL transforms rich feedback into dense, token-level distributional supervision with principled sequence-level credit assignment.
- **vs SDPO (Hübotter et al., 2026) & OPSD (Zhao et al., 2026)**: SDPO relies on reverse KL and OPSD uses Jensen-Shannon divergence, both employing local tokenwise gradient truncations. DistIL proves that both divergence choices lack monotonic improvement guarantees, replacing them with a forward cross-entropy objective and full future-aware credit assignment.
- **vs Process Reward Models (Lightman et al., 2023)**: PRMs require labor-intensive step-level annotations or separately trained verifier models. DistIL directly incorporates rich feedback into the teacher prompt, achieving dense process supervision without auxiliary model training.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formally identifies the non-monotonic failure modes of existing self-distillation divergences and establishes a novel distributional DAgger paradigm for rich feedback RL.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across scientific reasoning, coding with compiler feedback, and hard math competitions across two model families and multiple metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical derivations seamlessly connected to algorithm design, with illuminating counterexamples and lucid explanations.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational, theoretically grounded framework for post-training LLMs using rich interactive environmental feedback.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Delayed Homomorphic Reinforcement Learning for Environments with Delayed Feedback](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/delayed_homomorphic_reinforcement_learning_for_environments_with_delayed_feedbac/)
- [\[NeurIPS 2026\] Quantile Geometry Regularization for Distributional Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/quantile_geometry_regularization_for_distributional_reinforcement_learning/)
- [\[NeurIPS 2026\] Quotient-Categorical Representations for Bellman-Compatible Average-Reward Distributional Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/quotient-categorical_representations_for_bellman-compatible_average-reward_distr/)
- [\[ICML 2026\] Distributional Inverse Reinforcement Learning](../../ICML2026/reinforcement_learning/distributional_inverse_reinforcement_learning.md)
- [\[NeurIPS 2026\] Learning Chance-Constrained MDPs with Bellman Distributional Certificates](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/learning_chance-constrained_mdps_with_bellman_distributional_certificates/)

</div>

<!-- RELATED:END -->
