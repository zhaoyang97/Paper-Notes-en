---
title: >-
  [Paper Note] The Reasoning Boundary Paradox: How Reinforcement Learning Constrains Language Models
description: >-
  [NeurIPS 2026][Reinforcement Learning][Reinforcement Learning (RLVR)] This paper reveals that Reinforcement Learning with Verifiable Rewards (RLVR) shrinks the reasoning coverage (Pass@k) of language models due to negative interference and on-policy winner-take-all dynamics, and introduces SELF, a lightweight curation algorithm that targets low-likelihood problems under Forward KL regularization to preserve exploration diversity.
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "Reinforcement Learning (RLVR)"
  - "Reasoning Boundary Shrinkage"
  - "Negative Interference"
  - "Winner-Take-All"
  - "Data Curation (SELF)"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/the_reasoning_boundary_paradox_how_reinforcement_learning_constrains_language_mo/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/the_reasoning_boundary_paradox_how_reinforcement_learning_constrains_language_mo/) for clean math rendering, diagrams, and cross-venue search.

# The Reasoning Boundary Paradox: How Reinforcement Learning Constrains Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2510.02230](https://arxiv.org/abs/2510.02230)  
**Code**: [https://github.com/mail-research/SELF-llm-interference](https://github.com/mail-research/SELF-llm-interference)  
**Area**: Reinforcement Learning  
**Keywords**: Reinforcement Learning (RLVR), Reasoning Boundary Shrinkage, Negative Interference, Winner-Take-All, Data Curation (SELF)  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/the_reasoning_boundary_paradox_how_reinforcement_learning_constrains_language_mo/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/the_reasoning_boundary_paradox_how_reinforcement_learning_constrains_language_mo/)  

## TL;DR
This paper reveals that Reinforcement Learning with Verifiable Rewards (RLVR) shrinks the reasoning coverage (Pass@k) of language models due to negative interference and on-policy winner-take-all dynamics, and introduces SELF, a lightweight curation algorithm that targets low-likelihood problems under Forward KL regularization to preserve exploration diversity.

## Background & Motivation
Reinforcement Learning with Verifiable Rewards (RLVR), exemplified by PPO and GRPO algorithms, has become the dominant paradigm for unleashing complex reasoning and mathematical problem-solving in large language models. Demonstrations such as DeepSeek-R1 highlight the spontaneous emergence of multi-step deduction, reflection, and self-correction. Nevertheless, recent investigations have called into question whether RLVR genuinely expands the frontier of solvable problems beyond what base models already encode. Empirically, while single-attempt accuracy (Pass@1) steadily climbs during training, the probability of generating a correct solution under larger sampling budgets (Pass@k, e.g., $k=256$ or $1024$) paradoxically stagnates or even declines beneath that of the base model, signaling an alarming shrinkage of the model's effective reasoning boundary.

The fundamental tension behind this coverage shrinkage stems from the structural mismatch between multi-task reasoning and on-policy RL dynamics across shared parameters. Unlike standard reinforcement learning operating over a single, stationary Markov Decision Process (MDP), in language model reasoning every distinct input prompt $x$ effectively defines its own MDP with an independent solution space. Optimizing a unified transformer policy across tens of thousands of problem-specific MDPs causes parameter-sharing entanglement: gradient updates driven by readily solvable problems inevitably induce cross-talk and degrade log-likelihoods on harder, less frequent problems. Furthermore, conventional safeguards like PPO probability ratio clipping and Reverse KL divergence are severely unsuited—clipping constraints fail entirely outside training batches, and Reverse KL exhibits an intrinsic mode-seeking bias that accelerates the collapse of diverse reasoning strategies.

To systematically understand and reverse this reasoning boundary degradation, this paper investigates the learning dynamics of RLVR through influence function analysis. **Core idea: formalize the negative interference and on-policy winner-take-all effects that suppress low-likelihood correct trajectories under shared parameters, and introduce SELF to bypass problems already solvable via greedy decoding while enforcing Forward KL regularization to maintain behavioral diversity and expand Pass@k coverage.**

## Method

### Overall Architecture
The theoretical framework formulates the per-step parameter influence on non-training problem-solution pairs via first-order Taylor expansion, constructing a gradient kernel matrix that quantifies negative interference and cross-example influence strength. Theoretical inspection demonstrates that on-policy REINFORCE sampling disproportionately amplifies already high-probability solutions, starves low-likelihood correct answers of gradient updates, and drives systemic strategy collapse (such as abandoning program-aided reasoning in favor of pure natural language). Building on these diagnostic insights, the authors formulate SELF (Selective Examples with Low-likelihood and Forward-KL).

The dynamic degeneration induced by standard RLVR and the targeted intervention introduced by SELF are outlined in the following flowchart:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Training Benchmark D and Base Policy π_b"] --> B["Dynamics Diagnosis: Per-Step Influence Kernel and On-Policy Sampling"]
    B --> C["Winner-Take-All Dilemma: High-Likelihood Tasks Monopolize Gradients<br/>Negative Interference Depresses Low-Likelihood Modes"]
    C --> D["Regularization Failure: Clipping Confined to Batch<br/>Reverse KL Drives Single-Mode Collapse"]
    D --> E["SELF Data Curation: Filter Solvable Tasks via Greedy Decoding<br/>1{r(x, y*) ∉ C(x)} Isolates Low-Likelihood Problems"]
    E --> F["Forward KL Regularization: Retain Base Behavioral Modes<br/>Boost Strategy Diversity and Large-Budget Pass@k Coverage"]
```

### Key Designs

**1. Per-Step Influence Kernel and Formalization of Negative Interference: Quantifying Cross-Sample Gradient Contamination**  
To delineate why updating the policy on prompt-solution pair $(x, y)$ impacts the generation log-likelihood of another instance $(x', y')$, the authors apply a first-order Taylor expansion to express the per-step influence under policy gradient ascent as:
$$\Delta \log \pi_\theta^t(y'|x') = \eta \mathcal{K}^t(x, x', y, y') A(x, y) + \mathcal{O}(\eta^2)$$
where the kernel dot product $\mathcal{K}^t(x, x', y, y') = \nabla_\theta \log \pi_{\theta^t}(y|x)^\top \nabla_\theta \log \pi_{\theta^t}(y'|x')$ measures the directional alignment between sample gradients, and $A(x, y)$ represents the advantage function. In an ideal decoupled space, $\mathcal{K}$ would be strictly diagonal. However, transformer parameter sharing induces non-zero off-diagonal terms whose relative magnitude $\|\Delta(\pi_{\theta^t}, \mu)\|$ increases monotonically during training, revealing growing collinearity and entanglement across problems. The negative interference metric, defined as $\Delta^+(\pi_{\theta^t}, \mu) = \mathbb{E}_{x', y^+ \sim \mu}[\Delta \log \pi_\theta^t(y^+|x')]$, trends deeper into negative territory throughout standard RLVR, systematically diminishing the policy's log-likelihood on historically solvable problem-solution pairs and precipitating the collapse in Pass@k.

**2. On-Policy Winner-Take-All Dynamics and Reasoning Collapse: Suppressing Low-Likelihood Correct Solutions**  
In on-policy REINFORCE-style optimization, gradients take the form $\nabla_\theta \mathcal{L} = A(y)\pi_\theta(y)\nabla_\theta \log \pi_\theta(y)$. This structure exposes four severe failure modes: first, correct responses residing in low-probability tails are seldom sampled, and their gradient magnitude is explicitly attenuated by the $\pi_\theta(y)$ factor, yielding zero update signal when all $k$ rollouts fail ($A(y)=0$); second, when multiple distinct valid reasoning paths exist, the one with higher base probability monopolizes positive advantages and siphons probability mass away from alternative paths; third, negative gradients from incorrect responses predominantly inflate the dominant peak mode rather than subtle alternative valid modes. Together, these factors generate a "winner-take-all" dynamic: tasks readily solved by the base model capture the lion's share of updates, while difficult problems regress under negative interference. Empirically, this manifests in Qwen2.5-Math as an aggressive collapse of code-based reasoning (dropping from 40% initial frequency to near zero), causing steep degradation on benchmarks that benefit from program synthesis (such as Minerva).

**3. Breakdown of Standard Regularizers: Out-of-Batch Clipping Violations and Reverse KL Bias**  
The authors demonstrate that standard heuristics fail to prevent this boundary shrinkage. PPO clipping $\text{clip}(\rho, 1-\epsilon, 1+\epsilon)$ enforces trust regions only within the immediate mini-batch; on an external probing set $\mathcal{D}_\text{prob}$, the proportion of samples violating the clipping bounds climbs steeply over training iterations, providing zero guard against out-of-batch drift. Concurrently, the conventional Reverse KL divergence $\text{KL}(\pi_\theta \| \pi_b)$ acts as a mode-seeking regularizer: it imposes virtually no penalty when $\pi_\theta$ assigns negligible mass to valid base behaviors, thereby actively encouraging the policy to concentrate onto a single high-density mode.

**4. SELF Data Curation with Forward KL Regularization: Blocking Advantage Monopolization and Safeguarding Coverage**  
To neutralize winner-take-all dynamics, the proposed SELF (Selective Examples with Low-likelihood and Forward-KL) algorithm intervenes at both the data and objective levels. First, it uses the base policy's greedy decoding response $y^*$ as a lightweight filter: if greedy generation yields a correct answer ($r(x, y^*) \in \mathcal{C}(x)$), the problem is categorized as highly solvable and masked out of RL exploration. Optimization resources are exclusively channeled into genuinely difficult problems where greedy search fails. Second, Reverse KL is replaced by Forward KL divergence $\text{KL}(\pi_b \| \pi_\theta)$ (implemented via SFT log-likelihood on base rollouts), which enforces a zero-avoiding constraint to ensure the model retains the broad spectrum of pre-trained reasoning modalities.

### A Worked Example
Consider a miniature setting comprising two distinct problems: Problem $x_A$ is an elementary arithmetic query readily solved by the base model via greedy decoding (90% prior success rate), whereas Problem $x_B$ is an intricate geometric deduction requiring exploratory chain-of-thought (5% prior success rate).
- In standard GRPO, on-policy sampling yields 7 to 8 successful completions out of 8 rollouts for $x_A$, generating substantial positive advantages and dominating gradient updates. Due to gradient cross-talk, updating parameters on $x_A$ yields a negative inner product against $x_B$'s correct trajectories (negative interference). Meanwhile, rollouts on $x_B$ all fail, resulting in $A(x_B, y)=0$ and zero restorative gradient signal. Consequently, $x_A$ reaches 99% accuracy while $x_B$'s probability mass is crushed toward zero, drastically degrading Pass@256.
- Under SELF, greedy decoding is executed on both prompts. Since $x_A$ succeeds, the indicator $\mathbf{1}\{r(x_A, y_A^*) \in \mathcal{C}(x_A)\}$ evaluates to 0 and excludes $x_A$ from the RL objective, preventing it from monopolizing updates. Problem $x_B$ fails greedy decoding and enters the RLVR training pool. Concurrently, the Forward KL objective calculates cross-entropy over samples generated by $\pi_b$; if alternative reasoning strategies on $x_B$ begin to decay, Forward KL applies a corrective restoring gradient, maintaining long-tail coverage.

### Loss & Training
The overall optimization objective of SELF is formulated as:
$$\mathcal{J}(\pi_\theta) = \mathbb{E}_{x \sim \mathcal{D}, (y^*, y) \sim \pi_\theta(\cdot|x)} \left[ \mathbf{1}\{r(x, y^*) \notin \mathcal{C}(x)\} r(x, y) - \beta \text{KL}(\pi_b \| \pi_\theta) \right]$$
where $y^*$ is the greedy completion under prompt $x$, $\mathcal{C}(x)$ denotes the set of verifiable correct answers, and $\beta$ balances reward maximization against Forward KL regularization (set to $10^{-4}$). Implemented within the VERL framework, training runs across 4 GPUs with a constant learning rate of $10^{-6}$, a mini-batch and rollout batch size of 64, and 8 sampled rollouts per prompt. The reward function assigns $+1$ for correct answers inside boxed formats, $-0.5$ for incorrect boxed formats, and $-1$ for ill-formatted or missing responses.

## Key Experimental Results

### Main Results
Evaluation spans four prominent mathematical reasoning benchmarks (AIME 2024, AIME 2025, Math500, Minerva) comparing base models, standard GRPO, and the proposed SELF across Pass@1 and expanded sampling budgets (Pass@256 / Pass@1024).

| Model | Method | AIME 2024 Pass@1 | AIME 2024 Pass@1024 | AIME 2025 Pass@1 | AIME 2025 Pass@1024 | Math500 Pass@1 | Math500 Pass@256 | Minerva Pass@1 | Minerva Pass@256 |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-Math-1.5B** | Base model | 9.73% | 75.86% | 4.45% | 67.80% | 58.83% | 95.58% | 16.82% | 70.67% |
| | GRPO | 15.16% | 67.77% | 8.50% | 64.05% | 72.67% | 95.00% | 23.96% | 65.07% |
| | **SELF (Ours)** | 14.33% | **80.94%** | 8.05% | **69.45%** | 71.00% | **96.00%** | 23.14% | **68.75%** |
| **Qwen2.5-Math-7B** | Base model | 16.94% | 81.83% | 6.97% | 67.57% | 59.71% | 96.00% | 11.60% | 66.91% |
| | GRPO | 27.95% | 84.77% | 14.13% | 58.60% | 80.36% | 92.80% | 29.40% | 60.66% |
| | **SELF (Ours)** | 25.81% | **89.62%** | 14.62% | **72.00%** | 79.82% | **97.80%** | 30.42% | **71.70%** |
| **Llama-3.2-3B-Inst** | Base model | 3.53% | 53.70% | 0.32% | 48.22% | 26.61% | 91.40% | 8.25% | 49.26% |
| | GRPO | 11.76% | 49.25% | 0.38% | 25.28% | 54.06% | 88.20% | 15.81% | 50.73% |
| | **SELF (Ours)** | 13.30% | **51.69%** | 0.65% | **51.83%** | 52.12% | **91.00%** | 17.00% | **57.35%** |

### Dynamics Diagnostics and Ablation Properties
To substantiate that SELF systematically remedies negative interference and strategy collapse, the authors track dynamic indicators over 500 training steps on DeepScaleR using Qwen2.5-Math-1.5B:

| Configuration / Method | Training Reward | Token Policy Entropy (Diversity) | Negative Interference $\Delta^+(\pi_\theta, \pi_b)$ | Influence Strength $\|\Delta(\pi_\theta, \mu)\|$ | Clipping Violation on Probing Set | Code Reasoning Retention on Minerva |
|---|---|---|---|---|---|---|
| **GRPO** | High (fast convergence) | Monotonically decays (< 0.25) | Deeply negative (drops to -0.35) | Continuously rises (high entanglement) | Steadily increases to >35% | < 5% (virtually extinct) |
| **SELF** | Moderate (focus on hard cases) | **Stable and elevated (> 0.45)** | **Near-zero (~0.00)** | **Restrained at low magnitude** | **Controlled (< 12%)** | **Maintained at 30%+ ratio** |

### Key Findings
- **Larger models exhibit more acute boundary shrinkage**: On Qwen2.5-Math-7B, while GRPO improves Pass@1, its Pass@1024 on AIME 2025 plummets from the base model's 67.57% to 58.60% (an 8.97% drop), a shrinkage more pronounced than in the 1.5B model. This confirms that higher-dimensional representations suffer greater gradient entanglement and negative interference.
- **Breaking the Pass@1 vs. Pass@k tradeoff**: While GRPO achieves marginally higher Pass@1 by overfitting to easily solvable tasks, it severely diminishes the overall solvable problem space; SELF achieves competitive Pass@1 while outperforming both the base model and GRPO on large budgets (e.g., Qwen-7B attains 89.62% Pass@1024 on AIME 2024, beating GRPO by +4.85%).
- **Minimal computational overhead**: Although SELF incorporates greedy forward evaluation for data selection, filtering out easy instances reduces backward pass and gradient synchronization costs, resulting in a negligible overall wall-clock runtime difference relative to GRPO.

## Highlights & Insights
- Formulates the reasoning boundary paradox through per-step influence functions and cross-sample gradient kernel matrices, offering a rigorous mathematical explanation for why RL-tuned reasoning models suffer narrowed problem-solving breadth.
- Clarifies how on-policy gradient scaling and advantage cancellation mechanically produce a winner-take-all dynamic that starves low-likelihood correct trajectories.
- Implements an exceptionally pragmatic solution in SELF, which replaces complex reward shaping with greedy filtering and Forward KL regularization to preserve exploration frontiers.

## Limitations & Future Work
- **Acknowledged limitations**: Greedy decoding serves as a binary proxy for task solvability, which may overlook subtle intermediate-difficulty instances or complex multi-solution paths; the empirical study also centers primarily on mathematical reasoning rather than code synthesis or interactive agent domains.
- **Potential improvements**: Developing soft temperature-aware difficulty thresholds and combining step-level process reward models (PRMs) to mitigate localized gradient interference along specific reasoning nodes.

## Related Work & Insights
- **vs. ProRL (Liu et al., 2025a)**: ProRL advocates prolonged RL training to stretch boundaries, but this paper illustrates that extending training under on-policy sampling without addressing negative interference amplifies mode collapse and boundary shrinkage.
- **vs. W-REINFORCE (Zhu et al., 2025)**: W-REINFORCE upweights negative gradient signals to force exploration, yet empirical analysis shows this introduces high gradient variance and instability; SELF stabilizes training by curating the data distribution directly.
- **vs. Echo Chamber (Zhao et al., 2025)**: While Echo Chamber empirically documents the amplification of pre-training biases during RL, this work provides a rigorous mechanical grounding via influence kernel matrices and on-policy dynamics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the reasoning boundary paradox through gradient kernel interference and on-policy dynamics with remarkable clarity.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates three model architectures across four major mathematical benchmarks, complete with extensive dynamics profiling.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive narrative that seamlessly connects theoretical derivations with empirical phenomena.
- Value: ⭐⭐⭐⭐⭐ Delivers critical practical insights for post-training data curation, curriculum selection, and diversity preservation in reasoning models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Compositional Reasoning in Language Models Under Reinforcement Learning Post-Training](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/compositional_reasoning_in_language_models_under_reinforcement_learning_post_tra/)
- [\[NeurIPS 2026\] Discovering What You Can Control: Interventional Boundary Discovery for Reinforcement Learning](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/discovering_what_you_can_control_interventional_boundary_discovery_for_reinforce/)
- [\[ICML 2026\] The Shape of Reasoning: Topological Analysis of Reasoning Traces in Large Language Models](../../ICML2026/reinforcement_learning/the_shape_of_reasoning_topological_analysis_of_reasoning_traces_in_large_languag.md)
- [\[NeurIPS 2026\] Block-R1: Rethinking the Role of Block Size in Multi-domain Reinforcement Learning for Diffusion Large Language Models](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/block-r1_rethinking_the_role_of_block_size_in_multi-domain_reinforcement_learnin/)
- [\[AAAI 2026\] Vision-Language Reasoning for Geolocalization: A Reinforcement Learning Approach](../../AAAI2026/reinforcement_learning/vision-language_reasoning_for_geolocalization_a_reinforcement_learning_approach.md)

</div>

<!-- RELATED:END -->
