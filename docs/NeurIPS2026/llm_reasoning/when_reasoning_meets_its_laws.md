---
title: >-
  [Paper Note] When Reasoning Meets Its Laws
description: >-
  [NeurIPS 2026][llm_reasoning][Laws of Reasoning] Theoretical formalization of reasoning compute scaling linearly and accuracy decaying exponentially with complexity, benchmarked via LoRe-Bench and improved through SFT-Compo.
tags:
  - NeurIPS 2026
  - llm_reasoning
  - Laws of Reasoning
  - Compute Law
  - Compositionality
date: 2026-10-26
content_hash: c4e5f4c66e4928fa
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/when_reasoning_meets_its_laws/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/when_reasoning_meets_its_laws/) for clean math rendering, diagrams, and cross-venue search.

# When Reasoning Meets Its Laws

**Conference**: NeurIPS 2026  
**arXiv**: [2512.17901](https://arxiv.org/abs/2512.17901)  
**Code**: [https://github.com/ASTRAL-Group/LoRe](https://github.com/ASTRAL-Group/LoRe)  
**Area**: LLM Reasoning  
**Keywords**: Large Reasoning Models, Laws of Reasoning, Compute Law, Compositionality, Supervised Fine-Tuning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/when_reasoning_meets_its_laws/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/when_reasoning_meets_its_laws/)  

## TL;DR
This paper introduces the Laws of Reasoning (LoRe) framework, theoretically formalizing linear compute scaling and exponential accuracy decay with respect to problem complexity, evaluates models via LoRe-Bench, and introduces SFT-Compo to enforce compute compositionality, substantially improving general reasoning performance.

## Background & Motivation
Large Reasoning Models (LRMs) such as OpenAI o1 and DeepSeek-R1 have demonstrated remarkable progress in tackling complex mathematical and algorithmic challenges via extended Chain-of-Thought (CoT) reasoning. However, empirical observations indicate that their internal reasoning behaviors are frequently counterintuitive and erratic. Whereas humans naturally adapt thinking time to task complexity, existing LRMs often allocate disproportionately longer reasoning chains to simpler sub-problems while experiencing sudden accuracy drops, yet underthink on composite, more complex questions. This suboptimal allocation—manifesting as either overthinking or underthinking—severely undermines the reliability and efficiency of test-time scaling.

The fundamental tension stems from how CoT supervision is curated. Training chains are derived either from heuristic human annotations or unconstrained reinforcement learning rollouts, which lack explicit theoretical principles governing how much reasoning budget a problem of a given complexity truly warrants. Existing adaptive reasoning techniques attempt to mitigate this through post-hoc length penalties or test-time heuristics, but these remain ad-hoc fixes rather than principled solutions. A foundational question remains unaddressed: can we theoretically formalize optimal reasoning behaviors from first principles, evaluate whether current LRMs adhere to them, and leverage these laws to systematically enhance reasoning capabilities?

This paper addresses this challenge by establishing an axiomatic theoretical foundation grounded in computation theory. **The core idea is to formalize the Laws of Reasoning (LoRe)—hypothesizing linear compute scaling and exponential accuracy decay against Turing machine complexity—characterize them via the tractable properties of monotonicity and compositionality in LoRe-Bench, and enforce compute compositionality through SFT-Compo fine-tuning to boost general reasoning.**

## Method

### Overall Architecture
The LoRe framework conceptualizes the reasoning process of an autoregressive reasoning model $M_\theta$ under a thinking-then-answering paradigm. For a question $x$, the model generates a reasoning path $r$ followed by an answer $y$. The reasoning compute $C_\theta(x) = \mathbb{E}[\ell(r)]$ is quantified as the expected number of generated reasoning tokens, and the reasoning accuracy $A_\theta(x)$ is the probability of producing the correct ground-truth answer. The problem complexity $\kappa(x)$ is formally grounded as the minimal number of unit-cost primitive steps executed by a fixed deterministic Turing machine to solve $x$.

Building on this formulation, LoRe proposes two fundamental hypotheses: the Compute Law (reasoning compute scales linearly with complexity, $C_\theta(x) \propto \kappa(x)$) and the Accuracy Law (reasoning accuracy decays exponentially with complexity under independent step failure, $A_\theta(x) = \exp(-\lambda_\theta \kappa(x))$). Because exact Turing complexity $\kappa(x)$ is computationally intractable to measure directly on arbitrary natural questions, LoRe establishes two tractable proxy properties: **Monotonicity** (higher complexity implies non-decreasing compute and non-increasing accuracy) and **Compositionality** (for independent questions, composite compute equals the sum of individual computes, and composite accuracy equals the product of individual accuracies). Authors prove that these two properties are mathematically sufficient to imply the fundamental laws, construct LoRe-Bench to audit them, and develop SFT-Compo to enforce compute compositionality.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Independent Question Pair (x1, x2) and Composite Question x12=x1⊕x2"] --> B["Multi-Path Rollout Sampling<br/>Sample K Candidate Reasoning Paths via Teacher"]
    B --> C["Compositional Consistency Filtering<br/>Filter All-Correct Triplet Minimizing Additive Gap"]
    C --> D["SFT-Compo Supervised Fine-Tuning<br/>Train Target Model on Curated Triplet Dataset"]
    D --> E["Law-Compliant Robust Reasoning Model"]
```

### Key Designs

**1. Axiomatic Formalization of Compute and Accuracy Laws: Grounding Complexity in Primitive Turing Steps**
To avoid vague subjective definitions of question difficulty, this design formalizes problem complexity as the minimum length of a valid primitive transition sequence $\kappa(x) \triangleq \min\{\ell(\tau): v(x, \tau)=1\}$ verified by a binary verifier. Under efficient allocation, an optimal model's reasoning compute must satisfy $C_\theta(x) = \alpha_\theta \kappa(x) + o(\kappa(x))$, where the sublinear term $o(\kappa(x))$ captures minor transitional overhead. Concurrently, modeling each primitive step as succeeding with an independent probability yields the exponential decay law $\log A_\theta(x) = -\lambda_\theta \kappa(x)$. The paper provides formal mathematical proofs establishing that compute/accuracy monotonicity alongside compositionality over independent questions constitute sufficient conditions to guarantee these scaling laws.

**2. Tractable Proxy Verification: Benchmarking Monotonicity and Compositionality in LoRe-Bench**
Because searching for the global minimal solution length $\kappa(x)$ is intractable, LoRe-Bench operationalizes the two core properties into tractable empirical benchmarks. For monotonicity, LoRe-Mono curates 10 seed problems across 4 diverse domains (math, science, language, code) and generates 30 deterministic variants per seed by applying primitive update rules $N$ times ($N \in [1, 30]$), strictly enforcing monotonic complexity while pruning shortcut answer patterns; performance is assessed via Spearman correlation $\rho$. For compositionality, LoRe-Compo samples question pairs $(x_1, x_2)$ from MATH500 across mutually disjoint mathematical subject categories to ensure conceptual independence, concatenating them into composite questions $x_{12}$ across 250 triplets. Compositional compliance is quantified using Normalized Mean Absolute Deviation (nMAD):
$$\mathrm{nMAD}_{f} = \frac{\sum |f_\theta(x_{12}) - (f_\theta(x_1) + f_\theta(x_2))|}{\sum |f_\theta(x_1) + f_\theta(x_2)|}$$
where $f_\theta$ evaluates either reasoning compute $C_\theta$ or negative log accuracy $-\log A_\theta$.

**3. SFT-Compo Fine-Tuning: Enforcing Additive Compute Conservation via Triplet Path Filtering**
Empirical audits reveal that while current LRMs generally follow monotonicity, they exhibit stark deviations from compositionality. To address this deficit, SFT-Compo constructs training triplets from independent question categories in DeepScaler. For each triplet $(x_1, x_2, x_{12})$, a stronger teacher model (DeepSeek-R1-Distill-Qwen-14B) generates $K=8$ candidate reasoning rollouts. Rather than randomly picking correct paths, SFT-Compo specifically selects the combination of correct reasoning paths that minimizes the additive compute discrepancy:
$$(r_1^*, r_2^*, r_{12}^*) = \arg\min_{r_1, r_2, r_{12}} |\ell(r_1) + \ell(r_2) - \ell(r_{12})| \quad \text{s.t. } r_1, r_2, r_{12} \text{ each yield a correct final answer}$$
Supervising target models on the resulting 3.9K curated examples forces models to internalize linear compute allocation under task composition.

### A Worked Example
Consider DeepSeek-R1-Distill-Qwen-1.5B evaluating an arithmetic and algebra composite query:
- Sub-question $x_1$ (summation) requires an average compute of $C_\theta(x_1) = 2177$ tokens, achieving accuracy $A_\theta(x_1) = 1.0$;
- Sub-question $x_2$ (squaring) requires $C_\theta(x_2) = 3546$ tokens, achieving accuracy $A_\theta(x_2) = 1.0$;
- On the concatenated composite problem $x_{12} = x_1 \oplus x_2$, the base model severely underthinks, generating only $C_\theta(x_{12}) = 732$ tokens (vastly below the expected $2177 + 3546 = 5723$ tokens), causing accuracy to collapse to $A_\theta(x_{12}) = 0.25$;
- Following SFT-Compo fine-tuning, the model appropriately scales its thinking budget on the composite query to $C_{\tilde{\theta}}(x_{12}) = 4300$ tokens, correctly solving both sequential sub-tasks and boosting composite accuracy to $A_{\tilde{\theta}}(x_{12}) = 0.875$.

### Loss & Training
SFT-Compo employs standard cross-entropy auto-regressive language modeling loss across the filtered triplet dataset $\mathcal{D}_{\text{comp}}$:
$$\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{(x, o^*) \in \mathcal{D}_{\text{comp}}} \sum_{t=1}^{|o^*|} \log p_\theta(o^*_t \mid x, o^*_{<t})$$
Training details: The training triplets are extracted from DeepScaler using GPT-4.1-mini annotations across Algebra, Geometry, Number Theory, Calculus, and Counting & Probability. Rollouts are gathered using DeepSeek-R1-Distill-Qwen-14B with $K=8$ per question, forming a 3.9K triplet dataset. Fine-tuning runs for 5 epochs with batch size 16 (batch size 8, gradient accumulation 2), learning rate searched over $\{1\times 10^{-6}, 5\times 10^{-6}, 5\times 10^{-5}\}$, and zero warmup.

## Key Experimental Results

### Main Results
The models are evaluated across 6 rigorous mathematical and scientific reasoning benchmarks (AIME 2024, AIME 2025, AMC 2023, MATH500, GSM8K, OlympiadBench). Pass@1 accuracy (%) averaged over 8 sampled rollouts is reported:

| Base Model | Method | AIME24 | AIME25 | AMC23 | MATH500 | GSM8K | Olympiad | Avg Pass@1 | Gain |
|---|---|---|---|---|---|---|---|---|---|
| **DeepSeek-R1-1.5B** | Base | 18.8 | 20.4 | 59.7 | 71.6 | 81.2 | 33.8 | 47.6 | Baseline |
| | SFT (Control) | 20.4 | 21.5 | 59.6 | 76.4 | 81.7 | 36.1 | 49.3 | +1.7 |
| | **SFT-Compo (Ours)** | **26.2** | **21.7** | **65.0** | **77.6** | **85.1** | **38.7** | **52.4** | **+4.8** |
| **DeepSeek-R1-7B** | Base | 36.3 | 27.5 | 79.0 | 86.8 | 91.0 | 48.1 | 61.5 | Baseline |
| | SFT (Control) | 40.0 | 32.5 | 80.4 | 88.0 | 91.6 | 48.4 | 63.5 | +2.0 |
| | **SFT-Compo (Ours)** | **43.3** | **33.2** | **80.6** | **88.8** | **91.6** | **50.5** | **64.7** | **+3.2** |
| **DeepSeek-R1-8B** | Base | 28.3 | 22.9 | 71.9 | 76.4 | 86.5 | 40.9 | 54.5 | Baseline |
| | SFT (Control) | 30.4 | 24.2 | 75.2 | 82.6 | 88.0 | 44.7 | 57.5 | +3.0 |
| | **SFT-Compo (Ours)** | **31.3** | **29.2** | **76.9** | **83.0** | **89.5** | **46.8** | **59.5** | **+5.0** |
| **Phi-4-mini (3.8B)** | Base | 32.5 | 24.6 | 71.9 | 86.4 | 91.4 | 50.0 | 59.5 | Baseline |
| | SFT (Control) | 40.0 | 26.2 | 73.4 | 87.0 | 91.6 | 49.5 | 61.3 | +1.8 |
| | **SFT-Compo (Ours)** | **43.7** | **31.7** | **76.9** | **87.0** | **92.8** | **51.2** | **63.9** | **+4.4** |

### Ablation Study
Evaluation of standard LRMs on LoRe-Mono (Spearman rank correlation $\rho$) and LoRe-Compo (normalized mean absolute deviation $\mathrm{nMAD}$):

| Model Size | Model Architecture | Compute Monotonicity $\rho_{C_\theta} \uparrow$ | Log Accuracy Monotonicity $\rho_{\log A_\theta} \downarrow$ | Compute Compositionality $\mathrm{nMAD}_{C_\theta} \downarrow$ | Accuracy Compositionality $\mathrm{nMAD}_{\log A_\theta} \downarrow$ |
|---|---|---|---|---|---|
| 1.5B | DeepSeek-R1-1.5B | 0.875 | -0.868 | 0.528 | 2.368 |
| 1.5B | Thinkless-1.5B | 0.976 | -0.960 | 0.339 | 0.694 |
| 3.8B | Phi-4-mini | 0.988 | -0.954 | 0.322 | 0.732 |
| 7B | DeepSeek-R1-7B | 0.991 | -0.978 | 0.337 | 1.170 |
| 7B | AdaptThink-7B | 0.995 | -0.972 | 0.327 | 0.791 |
| 8B | DeepSeek-R1-8B | 0.988 | -0.947 | 0.423 | 0.818 |
| 14B | Nemotron-14B | 0.993 | -0.913 | 0.354 | 1.188 |
| 14B | DeepSeek-R1-14B | 0.990 | -0.981 | 0.368 | 1.310 |
| 32B | Sky-T1-32B | 0.967 | -0.963 | 0.392 | 1.900 |
| 80B | Qwen3-80B-Next | 0.992 | -0.973 | 0.411 | 1.487 |

### Key Findings
- **Monotonicity is broadly satisfied, but compositionality fails across current LRMs**: While most models exhibit compute correlations close to 1.0 on LoRe-Mono, all models show substantial deviations on LoRe-Compo ($\mathrm{nMAD}_{C_\theta}$ ranging between 0.32 and 0.53, and $\mathrm{nMAD}_{\log A_\theta}$ reaching up to 2.37). Length-controlled baselines (Thinkless and AdaptThink) do not solve this compositional deviation.
- **SFT-Compo restores linear compositionality**: After SFT-Compo, $\mathrm{nMAD}_{C_\theta}$ drops from 0.528 to 0.314 on the 1.5B model (a 40.5% reduction) and from 0.423 to 0.328 on the 8B model (a 22.5% reduction), with points aligning tightly along the $y=x$ identity line.
- **Synergistic transfer across properties and laws**: Enforcing compute compositionality spontaneously improves log-accuracy compositionality ($\mathrm{nMAD}_{\log A_\theta}$ drops by 71.1% on 1.5B from 2.368 to 0.685, and by 35.4% on 7B), while concurrently elevating compute monotonicity in the code domain for the 1.5B model from 0.151 to 0.914.
- **Law compliance outperforms unconstrained distillation**: SFT-Compo consistently outperforms the uniformly sampled control SFT baseline across all benchmarks and sizes, confirming that gains stem from theoretical compliance rather than mere teacher distillation.

## Highlights & Insights
- **Formal mathematical bridge between computation theory and LLM reasoning**: Grounds reasoning difficulty in deterministic Turing machine transition counts, proving that monotonicity and compositionality are sufficient axioms for linear compute scaling and exponential accuracy decay.
- **Emergence of multi-law synergy through single-property optimization**: Constraining only the additive conservation of compute tokens implicitly rectifies multiplicative accuracy decay and cross-domain monotonicity, revealing deep coupling in autoregressive reasoning representations.
- **Data-efficient post-training recipe for reasoning models**: Demonstrates that distilling only 3.9K compositionally consistent triplet trajectories produces substantial gains across competition-grade benchmarks (+7.4% on AIME 2024 for 1.5B, +11.2% for Phi-4-mini).

## Limitations & Future Work
- **Approximation of concept independence**: Conceptual independence is operationalized via pre-defined mathematical categories; exploring information-theoretic or causal formulations of task independence remains an open avenue.
- **Scope of LoRe-Mono seed questions**: LoRe-Mono currently evaluates 40 synthetic seed questions; extending this to broader open-ended coding, procedural planning, and multi-modal settings is needed.
- **Restricted access to closed-source frontier models**: Evaluation is focused exclusively on open-weight reasoning architectures due to sampling token budget constraints, leaving closed-source models (such as o1/o3) unexamined.

## Related Work & Insights
- **vs Test-Time Scaling (S1, AlphaOne, CyclicReflex)**: Test-time techniques enforce length or reflection dynamically at inference, but risk erratic early termination. LoRe shapes the foundational allocation tendencies within model weights during training.
- **vs RL with Length Penalties (Thinkless, AdaptThink)**: Direct length penalty RL often leads to pathological underthinking on challenging sub-problems. In contrast, LoRe-Compo enforces proportional allocation tailored to intrinsic composite task complexity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a rigorous axiomatic framework connecting Turing machine complexity to empirical LLM reasoning scaling laws.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensively benchmarks 10 LRMs on synthetic and competition datasets, accompanied by rigorous control baselines and mathematical proofs.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional clarity, clean mathematical derivations, and crisp visual exposition.
- Value: ⭐⭐⭐⭐⭐ Offers a practical and theoretically grounded data curation strategy to curb overthinking and underthinking in reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] When Reasoning Meets Compression: Understanding the Effects of LLMs Compression on Large Reasoning Models](../../ICLR2026/llm_reasoning/when_reasoning_meets_compression_understanding_the_effects_of_pruning_and_quant.md)
- [\[NeurIPS 2026\] Predicting and Improving Test-Time Scaling Laws via Reward Tail Guided Search](https://en.papernotes.org/NeurIPS2026/llm_reasoning/predicting_and_improving_test_time_scaling_laws_via_reward_tail_guided_search/)
- [\[ICLR 2026\] Verifying Chain-of-Thought Reasoning via Its Computational Graph](../../ICLR2026/llm_reasoning/verifying_chain-of-thought_reasoning_via_its_computational_graph.md)
- [\[NeurIPS 2026\] Thinking Inertia: LLMs Keep Thinking When Told Not To](https://en.papernotes.org/NeurIPS2026/llm_reasoning/thinking_inertia_llms_keep_thinking_when_told_not_to/)
- [\[NeurIPS 2026\] When Form Changes but Logic Doesn’t: Building Logic-invariant LLMs through Logical Structure](https://en.papernotes.org/NeurIPS2026/llm_reasoning/when_form_changes_but_logic_doesnt_building_logic-invariant_llms_through_logical/)

</div>

<!-- RELATED:END -->
