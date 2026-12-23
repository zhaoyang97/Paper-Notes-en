---
title: >-
  [Paper Note] Rethinking On-Policy Self-Distillation for Thinking Models
description: >-
  [NeurIPS 2026][Model Compression][On-Policy Self-Distillation] Demonstrates that privileged-context on-policy self-distillation severely degrades thinking models by penalizing exploratory forking tokens and suppressing test-time search.
tags:
  - NeurIPS 2026
  - Model Compression
  - On-Policy Self-Distillation
  - Thinking Models
  - Test-Time Search
date: 2026-10-30
content_hash: dbc524eaafe5c29d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/rethinking_on-policy_self-distillation_for_thinking_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/rethinking_on-policy_self-distillation_for_thinking_models/) for clean math rendering, diagrams, and cross-venue search.

# Rethinking On-Policy Self-Distillation for Thinking Models

**Conference**: NeurIPS 2026  
**arXiv**: [2607.05184](https://arxiv.org/abs/2607.05184)  
**OpenReview**: [https://openreview.net/forum?id=TQYJEnjfUC](https://openreview.net/forum?id=TQYJEnjfUC)  
**Area**: Model Compression  
**Keywords**: on-policy self-distillation, thinking models, privileged context, fork suppression, test-time search  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/rethinking_on-policy_self-distillation_for_thinking_models/](https://en.papernotes.org/NeurIPS2026/model_compression/rethinking_on-policy_self-distillation_for_thinking_models/)  

## TL;DR
Reveals that privileged-context on-policy self-distillation (OPSD) severely undermines long reasoning trajectories in thinking models, driven by a mechanistic failure mode where privileged teachers penalize exploratory forking positions and eliminate the model's test-time search and backtracking capabilities.

## Background & Motivation
As large language models transition from standard instruction-following models toward test-time deliberative reasoners—such as OpenAI o1, DeepSeek-R1, and Qwen3-Think—they achieve major breakthroughs in complex mathematical and algorithmic reasoning by branching into plausible cases, validating intermediate steps, hedging, backtracking, and correcting erroneous deductions before finalizing an answer. To enable self-improvement without relying on expensive supervision from larger external teachers, on-policy self-distillation (OPSD) has emerged as an appealing paradigm. In this setting, a single model serves simultaneously as student and teacher: the teacher is augmented with privileged information (such as ground-truth answers or reference solutions) to evaluate the student's on-policy sampled completions via per-token divergence. Because this recipe effectively boosted standard instruction-tuned models while bypassing off-policy distribution shifts, it seemed natural that thinking models—equipped with test-time deliberation—would assimilate privileged context even more effectively.

However, applying existing privileged-context self-distillation methods directly to long-trajectory thinking models produces unexpected, catastrophic degradation. Across five Qwen3 and OLMo thinking models ranging from 1.7B to 8B parameters trained on OpenThoughts, privileged OPSD with full reference solutions incurs relative drops of up to 17% in avg@16 accuracy across AIME 2024, AIME 2025, and HMMT 2025. Crucially, this collapse cannot be explained merely by the discrepancy between short training completion budgets (4,096 tokens) and long evaluation budgets (38,912 tokens): under the identical short-budget on-policy training setup, vanilla on-policy distillation (OPD) using an unprivileged larger teacher consistently improves the thinking student; yet supplying the teacher with privileged context immediately flips this gain into a severe deficit. Furthermore, while the privileged teacher itself maintains high pass@k alongside substantially shorter rollouts, the trained student merely inherits the superficial behavior of generating shorter responses while completely losing the test-time compute scaling benefits normally unlocked by long rollout budgets.

This counterintuitive finding exposes a fundamental conflict between privileged token-level supervision and the test-time search dynamics of deliberative models. Through micro-level diagnostics of high-entropy decision points in reasoning traces, the authors discover that privileged context fundamentally inverts the learning gradient on exploratory nodes. **The core idea is that privileged self-distillation degrades thinking models via "fork suppression": because the privileged teacher already knows the ground-truth solution, it assigns negative credit to the student's exploratory hypotheses, hesitation markers, and self-correction tokens (e.g., "wait", "hmm", "but"), systematically dismantling the test-time search mechanism essential for complex problem solving.**

## Method

### Overall Architecture
The paper presents a formal deconstruction and diagnostic framework for on-policy self-distillation in thinking models. The overall workflow consists of three interconnected components: first, formulating a context-explicit on-policy distillation objective to control the density of teacher privilege; second, establishing a fork–lock diagnostic based on predictive entropy to categorize decision points within the reasoning rollout; third, analyzing token-level credit assignment via counterfactual scoring on fixed rollouts and evaluating performance across varying test-time rollout budgets.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input problem x and privileged context c"] --> B["Privileged on-policy self-distillation<br/>Construct self-teacher objective with context c"]
    B --> C["Fork-lock diagnostic system<br/>Partition decision points via top-1 probability entropy"]
    C --> D["Per-token credit reversal analysis<br/>Compare advantage signs at correction markers"]
    D --> E["Budget-dependent scaling evaluation<br/>Assess reasoning collapse from 4k to 38k budgets"]
    E --> F["Output: Identify fork suppression and negative transfer"]
```

### Key Designs

**1. Privileged on-policy self-distillation: Decoupling privileged context in the dual-role objective**
To isolate the exact impact of privileged supervision, the authors formulate the on-policy distillation objective in a context-explicit structure. Given an input question $x$, the student policy $\pi_S$ samples an on-policy completion rollout $y \sim \pi_S(\cdot \mid x)$. The teacher policy $\pi_T$, which shares initial weights and architecture with the student, receives the problem along with additional privileged context $c$ (such as a full reference solution $c_{\text{dense}}$ or a sparse boxed final answer $c_{\text{sparse}}$), scoring the student's prefix:
$$\mathcal{L}_{\mathrm{OPD}}=\sum_{t} D\left(\pi_{T}(\cdot \mid x, c, y_{<t}), \pi_{S}(\cdot \mid x, y_{<t})\right)$$
The divergence $D$ is instantiated as Jensen-Shannon Divergence (JSD with mixture parameter $\alpha=0.5$). When $c=\emptyset$, the framework reduces to unprivileged vanilla OPD; when $\pi_T$ and $\pi_S$ share the base checkpoint and $c \neq \emptyset$, it instantiates privileged OPSD. This formulation clearly distinguishes the influence of teacher privilege density from the underlying policy optimization dynamics.

**2. Fork-lock diagnostic system: Quantifying exploration entropy and branching structure**
To analyze structural shifts within reasoning trajectories, the authors adapt forking-path theory to define micro-level "fork" and "lock" metrics. In thinking traces, tokens do not contribute equally to reasoning: deterministic steps (such as algebraic manipulations) contrast with critical, high-entropy choice points. The framework classifies token positions along sampled rollouts using top-candidate dominance in the teacher distribution:
- **Fork position**: The top candidate probability satisfies $P_{\text{top}} < 0.25$, indicating that multiple distinct continuations remain plausible and the model is evaluating alternative hypotheses;
- **Lock position**: The top candidate probability satisfies $P_{\text{top}} > 0.65$, indicating that the local continuation is largely determined.
While instruction-tuned models exhibit virtually invariant fork rates (~0.06) across privileged conditions, thinking models supervised by a dense privileged teacher suffer a steep drop in median fork rate from 0.083 to 0.035, accompanied by a lock rate rise from 0.69 to 0.77. This demonstrates that privileged teacher context directly strips away deliberative branching.

**3. Per-token credit reversal analysis: Uncovering negative penalties on self-correction markers**
To explain why fork rates decline, the authors conduct a counterfactual scoring experiment on fixed reasoning rollouts. Holding a student-generated rollout $y$ fixed, both an unprivileged teacher and a privileged teacher score each token $y_t$, computing the log-probability ratio $\log \pi_T(y_t \mid y_{<t}, x) - \log \pi_S(y_t \mid y_{<t}, x)$ as a proxy for the token's learning advantage. The analysis reveals a striking sign reversal:
When a student notices an inconsistency and initiates a self-correction branch using epistemic tokens (such as "wait", "hmm", "but", "maybe"), the unprivileged teacher assigns positive advantage, encouraging exploration under uncertainty. Conversely, the privileged teacher—already conditioned on the gold solution—views such reconsideration as inefficient detour, assigning massive negative credit to critical correction tokens (e.g., -4.97 on "wait" and -12.70 on "but"), while rewarding locally fluent but unreflective continuations. Consequently, the distilled student learns to suppress hesitation and error recovery at test time.

**4. Budget-dependent scaling evaluation: Exposing long-budget reasoning collapse**
To uncover failure modes masked by standard single-budget evaluations, the authors establish an evaluation protocol spanning rollout budgets of 4,096, 8,192, 16,384, 32,768, and 38,912 tokens with 16 samples per problem. The results reveal a deceptive dual-phase curve: under short budgets (4k–8k tokens), OPSD models exhibit marginal pass@1 gains because privileged distillation compresses verbose exploration into concise continuations. However, when the rollout budget expands beyond 32k tokens, base thinking models achieve substantial accuracy leaps via extended test-time search and error correction, whereas OPSD-trained students suffer length collapse (contracting to ~80% of baseline length) and flatline, completely forfeiting test-time compute scaling gains on competition mathematics.

### Loss & Training
Training employs generalized JSD distillation ($\alpha=0.5$) over completion tokens generated on-policy with temperature 1.0 and top-$p=1.0$. Rollouts are capped at 4,096 tokens with effective batch size 64. Learning rates are set to $5 \times 10^{-6}$ for smaller models (1.7B, 4B, 7B) and $2 \times 10^{-6}$ for Qwen3-8B, optimized with cosine decay, 10% warmup, and zero weight decay over 1 epoch on 8 H100 GPUs. Math models are trained on a cleaned 15k subset of OpenThoughts with reference solutions as privileged context, and Countdown models are trained on 15k examples from Countdown-CoT-20k. Evaluation is conducted using vLLM at temperature 0.6 and top-$p=0.95$ for thinking models, generating 16 samples up to a 38,912-token cap.

## Key Experimental Results

### Main Results
On challenging competition mathematics benchmarks—AIME 2024, AIME 2025, and HMMT 2025 (30 problems each)—the authors evaluate avg@16 accuracy across five thinking models before and after dense privileged OPSD under an extended generation cap of 38,912 tokens.

| Model | Training Config | AIME 2024 | AIME 2025 | HMMT 2025 | Average | Relative Change |
|---|---|---|---|---|---|---|
| Qwen3-1.7B (Thinking) | Base | 0.502 | 0.398 | 0.215 | 0.372 | Baseline |
| Qwen3-1.7B (Thinking) | +OPSD (Dense Privileged) | 0.435 | 0.302 | 0.185 | 0.308 | -17.2% |
| Qwen3-4B (Thinking) | Base | 0.727 | 0.635 | 0.410 | 0.591 | Baseline |
| Qwen3-4B (Thinking) | +OPSD (Dense Privileged) | 0.683 | 0.556 | 0.362 | 0.534 | -9.6% |
| Qwen3-8B (Thinking) | Base | 0.758 | 0.700 | 0.448 | 0.635 | Baseline |
| Qwen3-8B (Thinking) | +OPSD (Dense Privileged) | 0.721 | 0.613 | 0.400 | 0.578 | -9.0% |
| Qwen3-4B-Think-2507 | Base | 0.804 | 0.804 | 0.552 | 0.720 | Baseline |
| Qwen3-4B-Think-2507 | +OPSD (Dense Privileged) | 0.787 | 0.731 | 0.529 | 0.683 | -5.1% |
| OLMo-7B-Think | Base | 0.719 | 0.667 | 0.452 | 0.612 | Baseline |
| OLMo-7B-Think | +OPSD (Dense Privileged) | 0.715 | 0.652 | 0.446 | 0.604 | -1.3% |

### Ablation Study

**1. Privileged Context vs. On-Policy Distillation (Qwen3-1.7B on OpenThoughts)**
To verify whether the degradation stems from teacher privilege rather than the on-policy distillation framework itself, the authors compare unprivileged larger teacher OPD against privileged variants under identical training hyperparameters.

| Config | Teacher Type | Teacher Privilege | AIME24 | AIME25 | HMMT25 | Average | Note |
|---|---|---|---|---|---|---|---|
| Base (Qwen3-1.7B) | - | - | 0.502 | 0.398 | 0.215 | 0.372 | Untrained baseline |
| +Vanilla OPD | Qwen3-8B | None ($c=\emptyset$) | 0.540 | 0.385 | 0.252 | 0.392 | Unprivileged teacher yields solid gains (+2.0%) |
| +OPD (Gold Demo) | Qwen3-8B | Dense Solution | 0.467 | 0.344 | 0.240 | 0.350 | Privileged larger teacher drops below baseline (-2.2%) |
| +OPSD (Gold Demo) | Self (1.7B) | Dense Solution | 0.435 | 0.302 | 0.185 | 0.308 | Self-teacher with privilege causes largest collapse (-6.4%) |

**2. Deliberation Marker Density Ablation (7,200 Paired Thinking Rollouts)**
To confirm that deliberation tokens are actively suppressed within trajectories rather than merely reduced in raw count due to shorter rollouts, marker densities (occurrences per 1,000 generated tokens, /1k) are evaluated across 7,200 paired rollouts.

| Marker Family | Representative Tokens | Base /1k | OPSD /1k | $\Delta$ /1k [95% CI] | Raw $\Delta$ [95% CI] |
|---|---|---|---|---|---|
| Verification | check, verify, double check | 1.63 | 1.35 | -0.28 [-0.32, -0.25] | -8.8 [-9.5, -8.1] |
| Backtracking | wait, actually, wrong, mistake | 6.45 | 6.29 | -0.16 [-0.32, -0.02] | -23.5 [-29.0, -19.1] |
| Hedging | maybe, probably, might, seems | 3.79 | 3.62 | -0.17 [-0.25, -0.10] | -17.0 [-18.5, -15.5] |

### Key Findings
- **Dichotomy between instruction and thinking models**: On Countdown, standard instruction models benefit reliably from OPSD (Qwen3-4B-Instruct gains from 0.527 to 0.559; OLMo-7B-Instruct gains from 0.474 to 0.494), whereas corresponding thinking models show neutral or negative changes. In SD-Zero pipelines, the self-revision phase aids both model types, but the subsequent OPSD phase further boosts instruction models by +2.6 points while degrading thinking models by -3.3 points.
- **Monotonic harm of privileged context density**: Sparse privilege (final answer only) causes mild degradation and modest length shrinkage, whereas dense privilege (full reference solution) delivers deceptive short-budget boosts but severely degrades long-budget pass@k while shrinking rollout length by ~20%.
- **Collapse of long-budget compute scaling**: At restrictive 4k evaluation budgets, OPSD-trained models match or slightly exceed baseline performance due to aggressive pruning of verbose steps. When budgets expand to 38k, base thinking models leverage test-time compute to solve difficult problems, while OPSD students prematurely terminate reasoning, flattening the scaling curve.

## Highlights & Insights
- Uncovers the "curse of omniscience" in privileged teacher supervision: while a privileged teacher perceives the optimal path effortlessly from an omniscient perspective, an unprivileged student must navigate blind combinatorial search. Supervising a blind searcher with omniscient token probabilities penalizes the very hesitation and backtracking required for exploration.
- Establishes the "fork suppression" mechanism: conceptualizes reasoning in thinking models as tree search over high-entropy branch points. Lexical markers such as "wait" operate as backtracking operators, and privileged distillation directly cripples these operators.
- Provides crucial guidance for long-horizon agent training: highlights that in agent frameworks incorporating privileged hints (such as Composer 2.5), training recipes must restrict privileged information density and avoid applying divergence penalties indiscriminately across high-entropy decision tokens.

## Limitations & Future Work
- **Lack of direct causal intervention**: The findings establish strong observational, diagnostic, and counterfactual correlations, but do not directly prove causality via gradient-masking intervention during backward passes.
- **Absence of a positive mitigation method**: The paper primarily presents a rigorous negative result without proposing an alternative loss or filtering technique that successfully leverages privileged solutions without degrading fork rates.
- **Scope confined to verifiable math tasks**: Quantitative benchmarks are focused on mathematics and Countdown where accuracy is unambiguous; the dynamics of privileged self-distillation in open-ended or continual learning settings remain unexplored.

## Related Work & Insights
- **vs. Vanilla On-Policy Distillation (Agarwal et al., 2024)**: Unprivileged OPD using stronger teachers preserves exploration dynamics and provides genuine reasoning gains; the paper demonstrates that adding privileged context to the teacher flips these gains into harmful degradation.
- **vs. Self-Distillation for Continual Learning & Compression (SDFT / SDPO / CRISP, Shenfeld et al., 2026; Sang et al., 2026)**: Prior work validated OPSD primarily on instruction models or for length compression; this study delineates the exact operational boundaries where privileged supervision breaks down in deliberative thinking models.
- **vs. Epistemic Verbalization Suppression (Kim et al., 2026)**: While concurrent work attributes distillation failure to the loss of uncertainty phrasing, this paper subsumes lexical markers under the broader architectural concept of forking positions across mathematical and logical decision points.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic revelation and mechanistic deconstruction of privileged self-distillation failure in thinking models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 5 models, multiple benchmarks, budget scaling curves from 4k to 38k, and micro-diagnostics across 7,200 paired traces.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative progression connecting high-level degradation to token-level fork mechanics.
- Value: ⭐⭐⭐⭐⭐ Delivers an essential warning and analytical blueprint for the post-training and self-improvement of reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)
- [\[NeurIPS 2026\] Few-Step Diffusion Language Models via Trajectory Self-Distillation](few_step_diffusion_language_models_via_trajectory_self_distillation.md)
- [\[NeurIPS 2026\] Co-Evolving Policy Distillation](co_evolving_policy_distillation.md)
- [\[NeurIPS 2026\] Training with Harnesses: On-Policy Harness Self-Distillation for Complex Reasoning](training_with_harnesses_on-policy_harness_self-distilla.md)
- [\[NeurIPS 2026\] Procedural Memory Distillation: Online Reflection for Self-Improving Language Models](procedural_memory_distillation_online_reflection_for_self-improving_language_mod.md)

</div>

<!-- RELATED:END -->
