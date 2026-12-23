---
title: >-
  [Paper Note] TTCS: Test-Time Curriculum Synthesis for Self-Evolving
description: >-
  [NeurIPS 2026][LLM Reasoning][Test-Time Training] TTCS introduces a co-evolving test-time training framework coupling a capability-aware synthesizer and an online solver via iterative GRPO, transforming noisy pseudo-labels into a reliable curriculum for mathematical reasoning.
tags:
  - NeurIPS 2026
  - LLM Reasoning
  - Test-Time Training
  - Self-Evolving
  - Curriculum Synthesis
date: 2026-10-25
content_hash: 2545c52ec02871ca
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/ttcs_test_time_curriculum_synthesis_for_self_evolving/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/ttcs_test_time_curriculum_synthesis_for_self_evolving/) for clean math rendering, diagrams, and cross-venue search.

# TTCS: Test-Time Curriculum Synthesis for Self-Evolving

**Conference**: NeurIPS 2026  
**arXiv**: [2601.22628](https://arxiv.org/abs/2601.22628)  
**Code**: [https://github.com/XMUDeepLIT/TTCS](https://github.com/XMUDeepLIT/TTCS)  
**Area**: LLM Reasoning  
**Keywords**: test-time training, self-evolving, curriculum synthesis, GRPO, reinforcement learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/ttcs_test_time_curriculum_synthesis_for_self_evolving/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/ttcs_test_time_curriculum_synthesis_for_self_evolving/)  

## TL;DR
TTCS proposes a co-evolving test-time training framework that couples a synthesizer and a solver initialized from the same base model via iterative GRPO, dynamically synthesizing tractable curriculum variants aligned with the solver's capability frontier to turn noisy pseudo-labeling into stable self-evolution.

## Background & Motivation
Reinforcement learning with verifiable rewards (RLVR) has significantly advanced large language models on complex mathematical and scientific reasoning benchmarks. However, this paradigm depends heavily on massive, high-quality supervised data and external verifiers, encountering a critical scalability bottleneck. To reduce reliance on external human annotations, self-evolving and test-time training (TTT) have attracted intense research interest. Specifically, test-time reinforcement learning (TTRL) adapts model parameters dynamically during inference on unlabeled test queries using pseudo-labels obtained via majority voting.

Despite its promise, test-time reinforcement learning suffers from fundamental failures when confronted with competition-level reasoning benchmarks such as AIME24/25. First, pseudo-labels become systematically unreliable: for questions exceeding the model's current capability, the vast majority of sampled reasoning chains are wrong, causing majority voting to converge to an erroneous consensus and delivering noisy, misguiding reward signals. Second, the optimization landscape lacks intermediate, learnable samples: optimizing directly on a tiny set of extremely difficult test questions leaves the policy with an unclimbable gap, causing gradient collapse and training instability.

Standard test-time scaling addresses hard questions by expending additional compute on the exact same instance via repeated sampling or voting, which improves the odds of stumbling upon an answer but does not make the underlying problem easier to learn. TTCS reinterprets test questions not as static targets to be repeatedly queried, but as structural anchors to construct a local training distribution. By building a progressive curriculum of tractable variants around each anchor question, the model masters adjacent skills at its capability boundary before tackling the hard target. **Core idea: reframe test-time adaptation into a co-evolving dual-agent framework where a capability-aware synthesizer and an online solver iteratively evolve via GRPO, leveraging variance-driven boundary rewards and mixed-batch online filtering for stable, label-free test-time self-evolution.**

## Method

### Overall Architecture
TTCS initializes two distinct policies from the exact same pretrained base model: a question synthesizer $\pi_\phi$ and a reasoning solver $\pi_\theta$. In each test-time co-evolution iteration, the synthesizer conditioned on the test questions generates auxiliary question variants, which are evaluated by the current solver to gauge self-consistency. The solver provides capability-boundary and diversity rewards to update the synthesizer's distribution. In parallel, the solver performs online reinforcement learning on a mixed batch of original test instances and synthetic variants, utilizing self-consistency pseudo-labels and filtering to update its reasoning policy.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unlabeled Test Questions x_test"] --> B["Test Questions Guided Synthesis<br/>Preserve reasoning structure & vary surface forms"]
    B --> C["Capability-Adaptive Reward & Diversity Penalties<br/>Solver consistency score + variance-driven boundary reward"]
    C --> D["Synthesizer GRPO Update<br/>Shift generative distribution to capability frontier"]
    D --> E["Mixed Data Construction & Online Data Filtering<br/>Resampled test & synthetic batch + intermediate difficulty filtering"]
    E --> F["Solver GRPO Update<br/>Optimize on self-consistency pseudo-labels"]
    F -->|Feedback current solver capability| C
    F --> G["Self-Evolved High-Reasoning Model"]
```

### Key Designs

**1. Test Questions Guided Synthesis: preserving reasoning core while varying surface forms**

Generating questions from scratch easily causes task drifting or produces degenerate text. To ensure that auxiliary problems remain aligned with the target distribution, the synthesizer $\pi_\phi^t$ conditions on each test question $x_{\text{test}}$ to generate $M$ auxiliary variants $\{x'_i\}_{i=1}^M$. This design enforces the preservation of the essential mathematical reasoning structure (e.g., specific algebraic invariants, geometric relationships, or extremal conditions) while modifying surface attributes, such as contextual entities, variable notations, and numerical constraints. Consequently, the synthetic questions form a task-relevant local training manifold tightly wrapping around the reference questions.

**2. Capability-Adaptive Reward: variance-driven targeting of the capability frontier**

Synthetic questions must match the solver's immediate developmental stage: trivial questions offer zero learning gradient, whereas overly difficult questions yield only noisy failures. TTCS utilizes the solver as an online assessor, drawing $K$ candidate solutions for each synthetic variant $x'_i$ to compute the self-consistency score $s(x'_i) = \frac{1}{K}\sum_{k=1}^K \mathbb{I}[y_{i,k} = \hat{y}_i]$. The outcome variance of the Bernoulli response distribution peaks precisely when $s(x'_i) \approx 0.5$, marking the exact capability frontier where the model is near mastery yet still exploratory. TTCS formalizes this via a bell-shaped reward:
$$\mathcal{R}_{\text{cap}}(x'_i) = \big(4\,s(x'_i)(1-s(x'_i))\big)^\gamma$$
where the scalar 4 normalizes the maximum reward to 1, and $\gamma$ modulates sharpness. When $s(x'_i) \to 0$ or $1$, the reward vanishes, compelling the synthesizer to focus on problems situated at the solver's learning boundary.

**3. Similarity Penalty Reward: mitigating mode collapse and verbatim duplication**

Self-evolving synthesis risks two failure modes: verbatim copying of the prompt questions and collapsing into repetitive, near-identical variants within the rollout. TTCS integrates a composite similarity penalty $\mathcal{R}_{\text{sim}}(x'_i) = \lambda_1 \mathcal{R}_{\text{ref}}(x'_i, x_{\text{test}}) + \lambda_2 \mathcal{R}_{\text{group}}(x'_i, \{x'_{i'}\}_{i' \neq i})$. The reference penalty $\mathcal{R}_{\text{ref}}$ combines string overlap, Jaccard similarity, and skeleton matching to penalize trivial paraphrases, while the group penalty $\mathcal{R}_{\text{group}}$ applies agglomerative hierarchical clustering over pairwise BLEU distances to punish intra-group redundancy. With format validation, the final synthesizer reward is defined as:
$$\mathcal{R}(x'_i) = \mathbb{I}_{\text{valid}}(x'_i) \cdot \max\big(0, \mathcal{R}_{\text{cap}}(x'_i) - \mathcal{R}_{\text{sim}}(x'_i)\big)$$

**4. Mixed Data Construction and Online Data Filtering: balancing grounding with training stability**

Training solely on synthetic data induces error accumulation and model collapse, whereas training only on sparse test queries suffers from extreme data scarcity. TTCS constructs a balanced training batch $\mathcal{B}_{\text{train}}^t = \mathcal{B}_{\text{test}}^t \cup \mathcal{B}_{\text{syn}}^t$ by combining resampled test questions with newly generated curriculum variants. For each sample, the solver samples $G$ reasoning chains, extracts majority voting pseudo-label $\hat{y}^*$, and measures sample consistency $s(x) = \frac{1}{G}\sum_{i=1}^G \mathbb{I}[y_i = \hat{y}^*]$. An online filtering mechanism retains only samples satisfying $|s(x) - 0.5| \leq \delta$, eliminating both trivial memorization and degenerate noise before computing solver policy updates.

### Loss & Training
Both the synthesizer and the solver are updated online using Group Relative Policy Optimization (GRPO). For the synthesizer $\pi_\phi$, the objective optimizes the probability ratio clipped within a trust region regularized by the KL divergence:
$$\mathcal{J}_{\text{GRPO}}(\phi) = \mathbb{E}\Bigg[\frac{1}{M}\sum_{i=1}^M \min\left(\frac{\pi_\phi(x'_i \mid x)}{\pi_{\phi_{\text{old}}}(x'_i \mid x)}A_i,\, \text{clip}\left(\frac{\pi_\phi(x'_i \mid x)}{\pi_{\phi_{\text{old}}}(x'_i \mid x)}, 1-\epsilon, 1+\epsilon\right)A_i\right) - \beta \mathbb{D}_{\text{KL}}(\pi_\phi \parallel \pi_{\text{old}})\Bigg]$$
The solver $\pi_\theta$ follows an identical GRPO structure over filtered mixed-batch instances using advantages computed from binary self-consistency agreement rewards. Learning rates for both agents are set to $1\times 10^{-6}$, weight decay to 0.01, and KL penalty coefficient $\beta=0.01$. In each iteration, the synthesizer is updated for 5 steps and the solver for 15 steps.

## Key Experimental Results

### Main Results
Evaluations span competition-level benchmarks (AMC23, AIME24, AIME25) and standard mathematics benchmarks (MATH-500, Minerva, OlympiadBench). AIME24/25 are evaluated via mean@32, while others use greedy decoding pass@1.

| Model / Method | AIME 2024 | AIME 2025 | AMC23 | MATH-500 | Minerva | OlympiadBench | AVG |
|---|---|---|---|---|---|---|---|
| **Qwen2.5-Math-1.5B** | | | | | | | |
| Pretrained Base | 7.10 | 4.20 | 27.50 | 33.20 | 9.60 | 22.20 | 17.30 |
| Self-Consistency | 13.30 | 10.00 | 50.00 | 49.80 | 10.70 | 31.90 | 27.62 |
| R-Zero | 10.00 | 4.58 | 47.50 | 66.20 | 30.88 | 31.01 | 31.70 |
| TTRL | 13.23 | 9.38 | 55.00 | 71.20 | 34.93 | 35.61 | 36.56 |
| **TTCS (Ours)** | **19.79** | **13.33** | **62.50** | **76.80** | **40.44** | **36.05** | **41.49** |
| **Qwen2.5-Math-7B** | | | | | | | |
| Pretrained Base | 12.90 | 7.90 | 45.00 | 52.80 | 18.80 | 18.70 | 26.02 |
| Self-Consistency | 20.00 | 13.30 | 52.50 | 62.20 | 22.10 | 22.80 | 32.15 |
| R-Zero | 18.13 | 7.81 | 65.00 | 78.60 | 43.38 | 39.47 | 42.07 |
| TTRL | 35.52 | 14.06 | 67.50 | 83.40 | 49.26 | 40.80 | 48.42 |
| **TTCS (Ours)** | **37.19** | **19.90** | **75.00** | **84.60** | **53.31** | **45.25** | **52.54** |
| **Qwen3-4B-Base** | | | | | | | |
| Pretrained Base | 12.10 | 5.40 | 45.00 | 72.40 | 32.70 | 39.90 | 34.58 |
| Self-Consistency | 20.00 | 10.00 | 57.50 | 79.60 | 41.20 | 44.10 | 42.07 |
| R-Zero | 11.35 | 8.65 | 55.00 | 76.20 | 45.96 | 42.73 | 39.98 |
| TTRL | 16.67 | 17.81 | 57.50 | 80.40 | 45.96 | 43.18 | 43.59 |
| **TTCS (Ours)** | **25.00** | **19.58** | **60.00** | **81.80** | **52.21** | **44.66** | **47.21** |

### Ablation Study
Ablations on Qwen2.5-Math-1.5B dissect the individual contributions of the key architectural components.

| Config | AMC23 | OlympiadBench | Minerva | Note |
|---|---|---|---|---|
| **TTCS (Full Model)** | **62.50** | **36.05** | **40.44** | Full co-evolving framework |
| w/o Synthesizer Training | 55.00 (-7.50) | 32.79 (-3.26) | 37.50 (-2.94) | Freezing synthesizer leads to static, misaligned question difficulty |
| w/o Online Data Filter | 60.00 (-2.50) | 33.68 (-2.37) | 38.60 (-1.84) | Removing $|s(x)-0.5|\leq \delta$ admits low-information samples |
| w/o Diversity Penalty | 55.00 (-7.50) | 35.31 (-0.74) | 39.34 (-1.10) | Dropping similarity penalties leads to repetitive paraphrasing |

Furthermore, replacing the co-evolving 1.5B synthesizer with a frozen, significantly stronger Qwen2.5-14B-Instruct model yielded an average score of 21.84 on AIME24/AIME25/Minerva, which is substantially lower than TTCS's 24.52. This demonstrates that curriculum adaptivity to the learner's capability is more decisive than the raw capacity of a static teacher.

### Key Findings
- **Synthesizer training acts as the core driver**: Disabling synthesizer updates causes a sharp 7.50 drop on AMC23, indicating that fixed question generation cannot keep pace with the solver's moving capability frontier.
- **Superior gains on hard competition problems**: On AIME24, TTCS exceeds TTRL by +6.56 points on 1.5B; on AIME25, it outperforms TTRL by +5.84 points on 7B, proving that intermediate curriculum synthesis resolves the pseudo-label noise bottleneck.
- **Robustness in data-scarce regimes**: With only 10% of AIME24 (just 3 test questions), TTCS attains 13.33 points versus TTRL's 9.48, showing that synthetic problem expansion effectively amplifies limited test signals.
- **Generalization beyond mathematical reasoning**: Adapting on AIME25 transfers positively to general-domain benchmarks like MMLU-Pro and SuperGPQA, and out-of-domain evaluation confirms universal reasoning gains rather than test-set memorization.

## Highlights & Insights
- **From static test solving to local distribution synthesis**: Transcends passive test-time scaling by transforming intractable test questions into problem-anchored training curricula, unlocking learnability where direct optimization fails.
- **Variance-driven capability frontier targeting**: Elegantly ties RL policy gradient variance to learning zone theory: by optimizing for $s(x)(1-s(x))$, the bell-shaped reward naturally seeks problems with maximal learning signals without ground-truth answers.
- **Autonomous co-evolution beats static strong teachers**: Empirically confirms that a lightweight co-evolving model outperforms a frozen 10x larger teacher model, establishing a scalable foundation for zero-external-supervision agent evolution.

## Limitations & Future Work
- **Increased test-time computational overhead**: Compared to simple decoding passes, iterative rollouts and dual-agent parameter backpropagation entail noticeable latency, which limits instant-inference settings.
- **Domain-dependent structural mutability**: While mathematical formulations lend themselves naturally to preserving invariants while changing surface realizations, extending this to unstructured, open-domain reasoning requires broader semantic operators.
- **Future directions**: Integrating parameter-efficient fine-tuning (e.g., LoRA) for rapid test-time gradient adaptation, and extending curriculum co-evolution to code synthesis and interactive agent environments.

## Related Work & Insights
- **vs TTRL (Test-Time Reinforcement Learning)**: TTRL relies directly on majority voting over hard test questions, leading to noisy, misguiding pseudo-labels when the model lacks competence. TTCS synthesizes intermediate variants at the solver's frontier to ensure valid supervision.
- **vs R-Zero**: R-Zero adopts ungrounded adversarial co-evolution from zero data, which is susceptible to training instability and drifting away from specific tasks. TTCS anchors generation to test questions while using diversity penalties to maintain target alignment.
- **vs Test-Time Scaling (Self-Consistency)**: Passive test-time scaling keeps model weights frozen and aggregates multiple stochastic passes. TTCS executes active parameter adaptation, exceeding the performance ceiling of static inference.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Brilliant co-evolving curriculum design bridging test-time training and reinforcement learning]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across 3 model backbones, 6 math benchmarks, transfer tasks, and thorough ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical formulation, solid variance analysis, and articulate narrative]
- Value: ⭐⭐⭐⭐⭐ [Presents an impactful new paradigm for autonomous post-training and test-time reasoning evolution]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Seirênes: Adversarial Self-Play with Evolving Distractions for LLM Reasoning](https://en.papernotes.org/NeurIPS2026/llm_reasoning/seir%C3%AAnes_adversarial_self_play_with_evolving_distractions_for_llm_reasoning/)
- [\[NeurIPS 2026\] LLMs Improving LLMs: Agentic Discovery for Test-Time Scaling](llms_improving_llms_agentic_discovery_for_test_time_scaling.md)
- [\[NeurIPS 2026\] Natural Synthesis: Outperforming Reactive Synthesis Tools with Large Reasoning Models](https://en.papernotes.org/NeurIPS2026/llm_reasoning/natural_synthesis_outperforming_reactive_synthesis_tools_with_large_reasoning_mo/)
- [\[NeurIPS 2026\] ExComm: Exploration-Stage Communication for Error-Resilient Agentic Test-Time Scaling](https://en.papernotes.org/NeurIPS2026/llm_reasoning/excomm_exploration_stage_communication_for_error_resilient_agentic_test_time_sca/)
- [\[NeurIPS 2026\] MindLoom: Composing Thought Modes for Frontier-Level Reasoning Data Synthesis](https://en.papernotes.org/NeurIPS2026/llm_reasoning/mindloom_composing_thought_modes_for_frontier_level_reasoning_data_synthesi/)

</div>

<!-- RELATED:END -->
