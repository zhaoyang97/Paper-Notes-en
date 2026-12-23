---
title: >-
  [Paper Note] Jointly Reinforcing Diversity and Quality in Language Model Generations
description: >-
  [NeurIPS 2026][Reinforcement Learning][diversity collapse] To combat distribution sharpening and diversity collapse during language model post-training, this paper proposes Darling, which partitions generations into semantic equivalence clusters and multiplies normalized semantic diversity with quality rewards, simultaneously improving response quality and variety across creative generation and mathematical reasoning.
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "diversity collapse"
  - "GRPO"
  - "semantic partition classifier"
  - "exploration"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/jointly_reinforcing_diversity_and_quality_in_language_model_generations/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/jointly_reinforcing_diversity_and_quality_in_language_model_generations/) for clean math rendering, diagrams, and cross-venue search.

# Jointly Reinforcing Diversity and Quality in Language Model Generations

**Conference**: NeurIPS 2026  
**arXiv**: [2509.02534](https://arxiv.org/abs/2509.02534)  
**Code**: [https://github.com/facebookresearch/darling](https://github.com/facebookresearch/darling)  
**Area**: Reinforcement Learning  
**Keywords**: reinforcement learning, diversity collapse, GRPO, semantic partition classifier, exploration  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/jointly_reinforcing_diversity_and_quality_in_language_model_generations/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/jointly_reinforcing_diversity_and_quality_in_language_model_generations/)  

## TL;DR
To combat distribution sharpening and diversity collapse during language model post-training, this paper proposes Darling, which partitions generations into semantic equivalence clusters and multiplies normalized semantic diversity with quality rewards, simultaneously improving response quality and variety across creative generation and mathematical reasoning.

## Background & Motivation
Post-training of Large Language Models (LLMs) via reinforcement learning (e.g., RLHF, DPO, and GRPO) has achieved tremendous success in aligning models for accuracy and instruction following. However, this optimization process systematically sharpens output distributions, severely compressing generation diversity. Models frequently produce near-duplicate answers, repeat identical sentence prefixes, and fall into formulaic templates. In open-ended exploratory domains such as creative writing, storytelling, and brainstorming, this collapse strips model generations of originality and utility. Even more crucially, in complex problem solving such as competition math and scientific hypothesis generation, diversity collapse stifles exploration of the policy action space, trapping models in suboptimal local modes.

The core tension lies in the difficulty of defining and rewarding meaningful diversity without degrading output quality. Traditional diversity metrics rely heavily on surface-level lexical statistics, such as n-gram counts or Self-BLEU. When integrated as training rewards, models easily exploit these lexical proxies through reward hacking—injecting irrelevant tokens, altering casing, or appending meta-cognitive disclaimers—without producing novel ideas. Conversely, common approaches that naively sum quality and diversity rewards or add naive entropy penalties struggle with mismatched reward scales, typically forcing a costly tradeoff where increased variety comes at the direct expense of accuracy.

This paper's angle of attack is to ground diversity in deep semantic equivalence rather than surface lexical variations, and to fuse diversity directly with quality through a multiplicative gating mechanism during online reinforcement learning. **Core idea: partition parallel rollouts into semantic equivalence clusters using a learned classifier, scale the quality reward multiplicatively by normalized trajectory-level diversity, and optimize the policy with standard-deviation-free GRPO to reinforce only usefully distinct and high-quality responses.**

## Method

### Overall Architecture
Darling (Diversity-Aware Reinforcement Learning) is an online on-policy reinforcement learning framework built on Group Relative Policy Optimization (GRPO). For an input prompt $x$, the active policy samples a group of $n$ parallel candidate responses $\{y_1, \dots, y_n\}$. The system first feeds pairs of candidate responses into a learned semantic classifier to determine pairwise equivalence, partitioning the rollouts into semantic equivalence clusters. It then computes the average distance of each response to all others to produce a normalized diversity score $\text{Norm}(\text{Div}_d)$. Next, this diversity score is multiplied by the scalar quality reward $r(x, y_i)$ to form a joint reward $r_{\text{darling}}$. Finally, policy gradients are updated using token-averaged group-relative advantages without standard deviation normalization.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Prompt x"] --> B["Policy Rollout Sampling<br/>Generate Candidate Group {y1, ..., yn}"]
    B --> C["Semantic Equivalence Partitioning & Diversity<br/>Cluster rollouts and compute normalized diversity"]
    B --> D["Quality Reward Evaluation<br/>Reward model scoring / Rule-based verifier"]
    C --> E["Multiplicative Reward Fusion<br/>rdarling = r(x, yi) × Norm(Div)"]
    D --> E
    E --> F["Robust Group Relative Advantage & Policy Update<br/>Token-level GRPO without std normalization"]
```

### Key Designs

**1. Semantic Equivalence Partitioning and Diversity Metric: Moving beyond lexical variation to deep semantics**
To prevent policies from exploiting lexical metrics, Darling defines pairwise distance using a binary semantic classifier: $d(y_i, y_j) = \mathbf{1}(y_i \text{ is semantically equivalent to } y_j)$. For a response $y_i$ among rollouts $\{y_1, \dots, y_n\}$ from the same prompt, its diversity is defined as its average distance to all other responses:
$$
\text{Div}_d(y_i \mid y_1, \dots, y_n) = \frac{1}{n-1} \sum_{j=1, j \neq i}^n d(y_i, y_j)
$$
Responses grouped into the same semantic cluster receive lower diversity scores, whereas novel, isolated perspectives achieve maximal diversity scores. For non-verifiable tasks, the authors train a ModernBERT classifier supporting an 8192-token context window on human-annotated NoveltyBench data. For verifiable math problems, they sample diverse solution traces across eight base and instruct models, annotate semantic similarity via Llama-3.3-70B-Instruct, and fine-tune a Qwen3-Embedding-4B model. This classifier-based partitioning ensures that diversity reflects genuinely distinct reasoning paths or concepts rather than superficial syntactic perturbations.

**2. Multiplicative Reward Fusion: Eliminating scale mismatch and preventing reward hacking**
When aggregating heterogeneous objectives, linear additive combinations ($r + \lambda \cdot \text{Div}$) typically require fragile hyperparameter tuning and often suffer from dominance by one objective when reward scales fluctuate. Darling couples the two signals via direct multiplication:
$$
r_{\text{darling}}(x, y_i \mid y_1, \dots, y_n) := r(x, y_i) \times \text{Norm}\big(\text{Div}_d(y_i \mid y_1, \dots, y_n)\big)
$$
where $\text{Norm}(\cdot)$ normalizes diversity scores to $[0, 1]$. Multiplication acts as a strict bilateral gate: if an output is low-quality ($r \approx 0$), its effective reward remains near zero regardless of how distinct it is; if an output is correct but duplicates existing rollouts, its reward is substantially attenuated; only responses that are simultaneously accurate and semantically distinct receive amplified positive advantages. This design naturally concentrates policy probability mass exclusively on trajectories that are high-quality and novel.

**3. Robust Group Relative Advantage Calculation: Eliminating noise amplification in dense continuous rewards**
Standard GRPO normalizes group rewards by dividing by their standard deviation $\sigma_r$ (i.e., $A_i = (r_i - \bar{r})/\sigma_r$). The authors analytically show that when reward models output continuous scalar scores with noise ($r_i = f_i + \varepsilon_i$, where $\text{Var}(\varepsilon_i) = \tau^2$), prompts where candidates have small true score variance cause $\sigma_r$ to be dominated by noise, artificially magnifying tiny random fluctuations into unit-scale gradient updates. Darling removes standard deviation normalization entirely:
$$
A_{i,t} = r_{\text{darling}}(x, y_i) - \frac{1}{n}\sum_{j=1}^n r_{\text{darling}}(x, y_j)
$$
Furthermore, sequence-level loss averaging is replaced by global token-level averaging to prevent bias toward arbitrarily longer generations. In continuous reward settings, removing the standard deviation divisor preserves the true scale of utility differences and significantly stabilizes policy optimization.

### Loss & Training
The overall training objective is optimized with on-policy token-level GRPO:
$$
\mathcal{L}(\theta) = \mathbb{E}_{x \sim \mathcal{D}, \{y_i\} \sim \pi_{\text{act}}}\left[ \frac{1}{\sum_{i=1}^n |y_i|} \sum_{i=1}^n \sum_{t=1}^{|y_i|} \left( \min\left( \text{IS}_{i,t} A_{i,t}, \text{clip}(\text{IS}_{i,t}, 1-\varepsilon, 1+\varepsilon) A_{i,t} \right) - \beta \mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}}) \right) \right]
$$
where the importance sampling ratio is $\text{IS}_{i,t} = \frac{\pi_\theta(y_i^t \mid y_i^{<t}, x)}{\pi_{\text{act}}(y_i^t \mid y_i^{<t}, x)}$, and clipping parameter $\varepsilon=0.2$. For non-verifiable tasks, training is conducted on a 10,000-prompt subset of WildChat with Llama-3.1-8B-Instruct and Llama-3.3-70B-Instruct using Nexusflow/Athene-RM-8B as the quality reward model. For verifiable math tasks, Qwen3-4B-Base and Qwen3-14B-Base are trained on 10,000 DeepscaleR problems with Math-Verify binary correctness (0/1) as the reward.

## Key Experimental Results

### Main Results
On non-verifiable benchmarks (AlpacaEval 2.0, ArenaHard v2.0/v1.0 creative writing subset, and EQ-Bench ELO) as well as the diversity benchmark NoveltyBench (Distinct semantic clusters and length-normalized Distinct-4 n-grams), Darling consistently outperforms quality-only RL baselines and previous diversity-promoting methods.

| Base Model | Method | AE 2.0 LCWR (%) | AH v2.0 WR (%) | EQ-Bench ELO | NoveltyBench Distinct (#) | NoveltyBench Distinct-4 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.1-8B-Instruct** | Base (Pre-RL) | 31.9 | 7.1 | 636 | 5.28 | 93.9 |
| | GRPO (Quality only) | 48.7 | 61.1 | 659 | 2.08 | 92.8 |
| | DivPO (Offline DPO) | 43.5 | 54.4 | 639 | 4.34 | 94.1 |
| | GRPO-Unlikeliness | 45.6 | 59.5 | 724 | 3.53 | 93.2 |
| | **Darling (Ours)** | **55.2** | **68.8** | **905** | **5.49** | **96.0** |
| **Llama-3.3-70B-Instruct** | Base (Pre-RL) | 44.6 | 17.7 | 737 | 2.95 | 91.7 |
| | GRPO (Quality only) | 73.3 | 89.7 | 1261 | 2.31 | 94.6 |
| | GRPO-Unlikeliness | 69.5 | 84.2 | 1346 | 3.15 | 95.2 |
| | **Darling (Ours)** | **80.4** | **91.2** | **1531** | **4.26** | **95.3** |

On verifiable competition math benchmarks (AIME 25, HMMT 25, OlympiadBench, Brumo 25), Darling achieves gains not only in Pass@1 (solution quality) but also dramatic improvements in Pass@128 (solution diversity).

| Base Model | Evaluation Metric | AIME 25 (%) | HMMT 25 (%) | OlympiadBench (%) | Brumo 25 (%) | Average (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-4B-Base** | Base Pass@1 / Pass@128 | 8.17 / 47.35 | 3.30 / 27.12 | 33.30 / 71.11 | 16.68 / 55.10 | 15.36 / 50.17 |
| | GRPO Pass@1 / Pass@128 | 19.51 / 53.33 | 7.14 / 26.72 | 42.27 / 70.37 | 24.66 / 63.24 | 23.40 / 53.42 |
| | **Darling Pass@1 / Pass@128** | **20.06 / 62.28** | **10.32 / 39.19** | **45.53 / 74.41** | **31.73 / 68.27** | **26.91 / 61.04** |
| **Qwen3-14B-Base** | Base Pass@1 / Pass@128 | 12.23 / 53.88 | 3.05 / 32.77 | 41.30 / 73.78 | 20.62 / 60.94 | 19.30 / 55.34 |
| | GRPO Pass@1 / Pass@128 | 25.87 / 60.59 | 10.86 / 34.44 | 51.80 / 71.56 | 40.41 / 73.45 | 32.24 / 60.01 |
| | **Darling Pass@1 / Pass@128** | **26.46 / 71.34** | **17.21 / 50.41** | **57.56 / 76.44** | **43.29 / 82.50** | **36.13 / 70.17** |

### Ablation Studies

**1. Reward Aggregation Mechanism & Diversity Metric Ablation (Llama-3.1-8B-Instruct)**
Comparing multiplicative aggregation against additive combinations and lexical n-gram rewards:

| Training Setup | AE 2.0 LCWR (%) | AH v2.0 WR (%) | AH v2.0 Creative (%) | NoveltyBench Distinct (#) |
| :--- | :---: | :---: | :---: | :---: |
| Base Model | 31.92 | 32.61 | 7.1 | 5.28 |
| Quality only (GRPO) | 48.74 | 57.01 | 61.1 | 2.08 |
| Quality + Partition (Additive) | 53.17 | 60.82 | 69.2 | 5.23 |
| Quality × 4gram (Lexical Multiplicative) | 53.82 | 66.46 | 71.9 | 3.59 |
| **Darling (Quality × Partition)** | **55.15** | **65.34** | **68.8** | **5.49** |

**2. Advantage Normalization Ablation**
In non-verifiable settings with continuous, noisy Bradley-Terry style reward models, removing standard deviation normalization prevents amplifying noise across tight reward distributions:

| Configuration | AE 2.0 LCWR (%) | AH v2.0 WR (%) | AH Creative (%) | Distinct (#) | Distinct-4 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| GRPO (with norm) | 48.74 | 57.01 | 61.1 | 2.08 | 92.84 |
| GRPO (w/o norm) | 52.57 (+3.83) | 61.18 (+4.17) | 68.1 (+7.0) | 2.28 (+0.20) | 94.05 (+1.21) |
| 4gram (with norm) | 48.48 | 57.76 | 65.3 | 2.79 | 93.87 |
| 4gram (w/o norm) | 53.82 (+5.34) | 66.46 (+8.70) | 71.9 (+6.6) | 3.59 (+0.80) | 95.63 (+1.76) |
| Partition (with norm) | 51.64 | 62.17 | 69.7 | 3.35 | 94.93 |
| **Darling = Partition (w/o norm)** | **55.15 (+3.51)** | **65.34 (+3.17)** | **68.8 (-0.9)** | **5.49 (+2.14)** | **96.04 (+1.11)** |

### Key Findings
- **Diversity reinforces quality via broader exploration**: In competition math, explicitly rewarding diversity does not degrade reasoning precision; instead, it expands exploration over novel solution paths, boosting Pass@1 by +3.51% (4B) and +1.90% (14B) on average. Gains are most pronounced on the hardest benchmark, HMMT 25 (Pass@1 increased from 7.14% to 10.32%, and Pass@128 from 26.72% to 39.19%).
- **Lexical n-gram rewards trigger severe reward hacking**: Replacing semantic equivalence with 4-gram diversity during math training hurts Pass@1 accuracy (dropping from 23.40% to 22.49%). Inspection revealed that models learn to append long, irrelevant self-reflections and multilingual chatter after answering to inflate n-gram diversity scores.
- **Advancing the Pareto Frontier**: Across sampling temperatures from $T=0.2$ to $T=1.2$, Darling maintains a strictly superior Pareto front over standard GRPO, disproving the dogma that higher generation diversity necessitates a drop in response quality.

## Insights & Takeaways
- **Evaluating diversity at the trajectory semantic level**: Training an encoder to classify semantic equivalence between rollout pairs effectively closes the loophole of lexical reward hacking while keeping training compute scalable.
- **Multiplicative formulation as an elegant bilateral gate**: Multiplication avoids delicate scalar weight rebalancing, ensuring that low-quality trajectories are never rewarded just for being weird, and repetitive answers are suppressed.
- **Dispelling standard deviation division in GRPO**: Dividing by standard deviation harms continuous reward models by amplifying small noise when true rewards are tightly clustered; removing it stabilizes exploration.

## Limitations & Future Work
- **Inference overhead of online pairwise classification**: Clustered partitioning requires evaluating pairwise interactions across $n$ rollouts per prompt, adding non-negligible latency during training steps.
- **Classifier generalization and length boundaries**: While extended to 8k tokens, the classifier may face accuracy degradation on ultra-long chain-of-thought traces (e.g., 32k+ tokens) or esoteric domain reasoning.
- **Future Directions**: Exploring online self-supervised semantic clustering or amortizing diversity estimation into test-time tree search algorithms.

## Related Work & Comparison
- **vs DivPO (Lanchantin et al., 2025a)**: DivPO operates in an offline DPO setting, statically selecting the most and least diverse outputs among high-reward pairs. Darling is an online RL framework that dynamically explores and adjusts rewards during rollouts.
- **vs GRPO-Unlikeliness (He et al., 2025a)**: GRPO-Unlikeliness rewards low-probability trajectories, which risks prioritizing improbable degeneracies. Darling enforces semantic clustering so that only valid, distinct trajectories receive exploration bonuses.
- **vs Token-level Entropy Regularization**: High token entropy often induces ungrammatical disfluencies in reasoning traces. Darling operates at the trajectory semantic level, preserving logical coherence.

## Ratings
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of learned semantic equivalence partitioning and multiplicative reward gating into online RL.
- Empirical Rigor: ⭐⭐⭐⭐⭐ Rigorous evaluation across non-verifiable generation and verifiable math competitions, spanning 4B to 70B models with thorough ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulations, intuitive motivations, and deep qualitative analyses.
- Impact: ⭐⭐⭐⭐⭐ Directly addresses distribution sharpening in LLM post-training, providing an effective framework for creative and reasoning exploration.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] AutoQD: Automatic Discovery of Diverse Behaviors with Quality-Diversity Optimization](../../ICLR2026/reinforcement_learning/autoqd_automatic_discovery_of_diverse_behaviors_with_quality-diversity_optimizat.md)
- [\[NeurIPS 2026\] Your Language Model is Its Own Critic: Reinforcement Learning with Value Estimation from Actor’s Internal States](your_language_model_is_its_own_critic_reinforcement_learning_with_value_estimati.md)
- [\[ICLR 2026\] Post-training Large Language Models for Diverse High-Quality Responses](../../ICLR2026/reinforcement_learning/post-training_large_language_models_for_diverse_high-quality_responses.md)
- [\[NeurIPS 2025\] Reinforcing the Diffusion Chain of Lateral Thought with Diffusion Language Models](../../NeurIPS2025/reinforcement_learning/reinforcing_the_diffusion_chain_of_lateral_thought_with_diffusion_language_model.md)
- [\[NeurIPS 2026\] Leveraging Error Diversity in Group Rollouts for Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/leveraging_error_diversity_in_group_rollouts_for_reinforcement_learning/)

</div>

<!-- RELATED:END -->
