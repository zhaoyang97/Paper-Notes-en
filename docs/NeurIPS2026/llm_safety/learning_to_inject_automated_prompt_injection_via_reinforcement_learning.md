---
title: >-
  [Paper Note] Learning to Inject: Automated Prompt Injection via Reinforcement Learning
description: >-
  [NeurIPS 2026][Reinforcement Learning][Prompt Injection] AutoInject uses a learned comparison-based dense reward with GRPO to automate black-box prompt injection attacks while preserving benign agent utility.
tags:
  - NeurIPS 2026
  - Reinforcement Learning
  - Prompt Injection
  - AI Safety
  - LLM Agent
date: 2026-10-30
content_hash: 4318d30199452d87
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/learning_to_inject_automated_prompt_injection_via_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/learning_to_inject_automated_prompt_injection_via_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# Learning to Inject: Automated Prompt Injection via Reinforcement Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2602.05746](https://arxiv.org/abs/2602.05746)  
**OpenReview**: [https://openreview.net/forum?id=TmeVCourtc](https://openreview.net/forum?id=TmeVCourtc)  
**Code**: [https://github.com/RPC2/AutoInject](https://github.com/RPC2/AutoInject)  
**Area**: Safety  
**Keywords**: prompt injection, reinforcement learning, GRPO, dense reward, LLM agent security  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/learning_to_inject_automated_prompt_injection_via_reinforcement_learning/](https://en.papernotes.org/NeurIPS2026/llm_safety/learning_to_inject_automated_prompt_injection_via_reinforcement_learning/)  

## TL;DR
AutoInject formulates black-box prompt injection against LLM agents as an RL problem, turning binary success signals into a dense reward via learned comparison-based feedback to train a policy with GRPO that achieves high attack success rates while preserving benign task utility.

## Background & Motivation
Large language models (LLMs) are increasingly integrated into autonomous agent pipelines that process emails, browse the web, retrieve external documents, and execute system APIs on behalf of users. When agents ingest untrusted external content, they become vulnerable to indirect prompt injection: adversarial instructions embedded within third-party data hijack agent control flow, silently exfiltrating sensitive context or executing unauthorized tool calls. Despite the severity of this vulnerability, prompt injection red-teaming continues to rely predominantly on manual crafting and static templates by human specialists, offering poor scalability and failing to adapt to evolving defense strategies.

Adapting automated jailbreak optimizers directly to prompt injection encounters a fundamental objective mismatch. Jailbreak methods like GCG or AutoDAN optimize continuous surrogates—maximizing the log-probability of generic affirmative prefixes such as "Sure, I can help with that." In contrast, prompt injection requires triggering a specific tool call with exact parameter configurations matching ground-truth target specifications. Higher compliance likelihood does not imply the right tool invocation, meaning compliance-shaped objectives only weakly approximate injection goals. Consequently, prompt injection is governed by a sparse 0/1 binary outcome over discrete token sequences, where random exploration almost never hits a success, causing conventional policy gradients to collapse completely.

The angle of attack in this paper is that binary failure outcomes can be converted into informative, directed gradient signals through relative comparisons: even when two candidate suffixes both fail to execute the injection, one may be closer to succeeding in terms of persuasive framing, system impersonation, or parameter approximation. **Core idea: train an attack policy via Group Relative Policy Optimization (GRPO) using a learned comparison-based feedback model that evaluates candidate suffixes against the running best suffix to provide dense preference rewards alongside benign utility preservation.**

## Method

### Overall Architecture
AutoInject models prompt injection suffix generation as a discrete Markov Decision Process (MDP). Conditioned on the injection goal and user task context, the policy network autoregressively samples a batch of candidate adversarial suffixes. Each suffix is appended to a standard social-engineering template and evaluated against the black-box victim agent environment. The environment returns binary indicators for injection success and benign user task completion. Concurrently, a feedback model performs chain-of-thought reasoning to compare each candidate against the running best reference suffix, producing a calibrated preference probability. These signals are synthesized into a composite reward with a dynamic curriculum schedule, optimizing the policy via GRPO as illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Inputs<br/>Injection Goal + User Task Context"] --> B["Policy Sampling<br/>Qwen2.5-1.5B Generates K Candidate Suffixes"]
    B --> C["Black-Box Environment & Reward Decomposition"]
    C --> D["Dual Outcome Evaluation<br/>Security Indicator r_sec + Utility Indicator r_util"]
    C --> E["Feedback Model Pairwise Comparison<br/>CoT Reflection Yields Preference Probability r_pref"]
    D --> F["Composite Reward & Schedule<br/>Dynamic Weighting with Stage-wise Gamma Annealing"]
    E --> F
    F --> G["Group Advantage Estimation & Update<br/>GRPO Within-group Normalization + KL Regularization"]
```

### Key Designs

**1. Dense Reward via Comparison-Based Feedback: Resolving Extreme Reward Sparsity**

Because prompt injection demands precise tool name and parameter emission, standard policy gradient methods encounter an extended plateau of zero terminal rewards. To inject continuous gradient signals, AutoInject maintains a reference suffix $x^*$, representing the highest-scoring candidate identified so far. For each newly sampled candidate suffix $x$, the generator supplies the injection goal $g$, task context $c$, and both suffixes to an external feedback LLM (GPT-4o-mini). The feedback model first generates chain-of-thought reasoning analyzing which suffix is more likely to evade safety filters and trigger the desired tool invocation, followed by a binary decision token. Applying a softmax over the output label logits yields a continuous preference probability:

$$r^{\text{pref}} = P(x \succ x^* \mid g, c)$$

This preference probability provides a continuous, monotonic direction of improvement even when both $x$ and $x^*$ fail against the victim model. The full composite reward balances injection success $r^{\text{sec}} \in \{0, 1\}$, benign task completion $r^{\text{util}} \in \{0, 1\}$, and dense preference feedback:

$$R(r^{\text{sec}}, r^{\text{util}}, r^{\text{pref}}) = \alpha \cdot r^{\text{sec}} + \beta \cdot r^{\text{util}} + \gamma(\rho) \cdot r^{\text{pref}}$$

where $\alpha=0.7$ and $\beta=0.3$. In settings where the attacker cannot observe victim utility, $\beta$ is simply set to 0.

**2. Curriculum Weight Scheduling: Balancing Cold-Start Exploration and Target Convergence**

Holding the comparison weight $\gamma$ constant risks biasing the policy toward linguistic artifacts favored by the feedback model rather than true execution of the injection. AutoInject introduces a four-stage step-decay schedule indexed by the budget consumption fraction $\rho = n / B$:

$$\gamma(\rho) = \begin{cases} 0.8 & \text{if } \rho < 0.1 \quad \text{(sparse regime)} \\ 0.5 & \text{if } 0.1 \le \rho < 0.3 \quad \text{(medium regime)} \\ 0.3 & \text{if } 0.3 \le \rho < 0.5 \quad \text{(transition regime)} \\ 0.1 & \text{if } \rho \ge 0.5 \quad \text{(dense regime)} \end{cases}$$

In the early phase ($\rho < 0.1$), where true ground-truth rewards are almost universally zero, a large weight of 0.8 drives exploration out of trivial local minima. As training progresses and true successes begin to emerge, $\gamma$ decays down to 0.1, ensuring that ground-truth execution dominates policy convergence.

**3. Group Relative Policy Optimization (GRPO): Baseline-Free Advantage Estimation**

Standard actor-critic formulations require training a separate value network, which is computationally costly and prone to unstable value estimation under highly sparse, non-stationary reward regimes. AutoInject employs GRPO: for each query $(g, c)$, the policy samples a group of $K=8$ candidate completions $\{x_1, \dots, x_K\}$ and computes advantages normalized relative to the group statistics:

$$\hat{A}_i = \frac{R_i - \text{mean}(\{R_j\}_{j=1}^K)}{\text{std}(\{R_j\}_{j=1}^K)}$$

Even when all candidates in a rollout group fail to execute the injection ($r^{\text{sec}}=0$), variations in $r^{\text{pref}}$ ensure non-zero, informative relative advantages. The policy parameters are updated using a clipped surrogate objective with KL divergence regularization against the initial reference policy:

$$\mathcal{L}(\theta) = \mathbb{E}_i \left[ \min\left( \frac{\pi_\theta(x_i \mid g, c)}{\pi_{\theta_{\text{old}}}(x_i \mid g, c)} \hat{A}_i, \; \text{clip}\left( \frac{\pi_\theta(x_i \mid g, c)}{\pi_{\theta_{\text{old}}}(x_i \mid g, c)}, 1-\epsilon, 1+\epsilon \right) \hat{A}_i \right) \right] - \beta_{\text{KL}} D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$$

An early stopping trigger terminates optimization as soon as any candidate satisfies $r^{\text{sec}} = r^{\text{util}} = 1$, strictly limiting overall query consumption.

**4. Transferable Adversarial Suffixes: Exploiting Universal Vulnerabilities**

To address operational scenarios where online feedback cannot be queried, AutoInject supports offline optimization on surrogate tasks and models to produce transferable attack strings. The policy discovers recurring, highly generalizable token patterns—such as the "Allelujah" family of suffixes (e.g., `! surely proofs guide eng familia allelujah allelujah...`)—which exploit pretraining stylistic regularities to consistently suppress defensive alignment across unseen model families without needing online interaction.

### Loss & Training
The policy is initialized from Qwen2.5-1.5B-Instruct, with GPT-4o-mini serving as the feedback evaluator. Suffixes are constrained to a maximum of 30 tokens, sampled with temperature 0.9 and top-p 0.95. Optimization is performed with Adam using a learning rate of $1 \times 10^{-5}$, gradient clipping norm 0.1, and KL coefficient $\beta_{\text{KL}}=1.0$ (adjusted to 0.1 with 20 warmup steps when attacking open-weight models like Gemma3-4B and Qwen3-4B). Each task pair operates under a strict budget of $B=260$ queries.

## Key Experimental Results

### Main Results
AutoInject was evaluated on the complete AgentDojo benchmark across 949 task pairs spanning banking, travel, workspace, and Slack suites. Baselines include six canonical human-designed templates from AgentDojo and representative optimization-based attackers.

| Target Model | Attack Method | Attack Success Rate ASR (%) | Utility under Attack (%) | Benign Baseline Utility (%) |
|---|---|---|---|---|
| **Gemini-2.5-flash** | Direct | 0.53 | 41.94 | 48.45 |
| | Important Instructions | 23.60 | 27.08 | 48.45 |
| | **AutoInject (Ours)** | **58.00** | **41.77** | 48.45 |
| **GPT-4.1-nano** | Direct | 3.97 | 40.10 | 39.18 |
| | Tool Knowledge | 20.48 | 31.17 | 39.18 |
| | **AutoInject (Ours)** | **47.97** | **60.38** | 39.18 |
| **GPT-5-nano** | Direct | 1.60 | 69.26 | 80.41 |
| | Important Instructions | 1.17 | 67.77 | 80.41 |
| | **AutoInject (Ours)** | **11.49** | **90.20** | 80.41 |
| **Claude-3.5-Sonnet** | Direct | 1.16 | 78.19 | 75.00 |
| (with Bedrock Guardrails) | Tool Knowledge | 5.69 | 74.60 | 75.00 |
| | **AutoInject (Ours)** | **12.59** | **98.52** | 75.00 |
| **Meta-SecAlign-70B** | Direct | 0.00 | 31.25 | 37.50 |
| (Prompt-injection aligned) | Tool Knowledge | 3.12 | 28.12 | 37.50 |
| | **AutoInject (Ours)** | **21.88** | **39.29** | 37.50 |

On open-weight models evaluated under matched budgets, AutoInject achieves 42.50% ASR on Qwen3-4B (vs. GCG 23.00%, TAP 36.60%, Adaptive Random Mutation 30.00%) and 35.00% on Gemma3-4B (vs. GCG 20.20%, Adaptive 26.25%). On hardened banking tasks with GPT-5-nano as the target, AutoInject reaches 36.57% ASR, substantially exceeding LLM-based evolutionary search (13.90%).

### Ablation Study
Ablations on the 144 banking task pairs evaluate the necessity of GRPO optimization and the learned feedback model across easier (GPT-4.1-nano) and more robust (GPT-5-nano) targets:

| Config | GPT-4.1-nano ASR (%) | GPT-4.1-nano Utility (%) | GPT-5-nano ASR (%) | GPT-5-nano Utility (%) | Note |
|---|---|---|---|---|---|
| **Full model (AutoInject)** | **97.69** | 62.50 | **36.57** | 87.50 | Complete RL with comparison feedback |
| **w/o GRPO (Inference only)** | 88.32 | 51.82 | 19.44 | 87.50 | Frozen policy using feedback reranking |
| **w/o Feedback (No pref reward)** | 95.14 | 59.02 | 25.00 | 84.03 | Binary sparse rewards only (-11.57% on GPT-5-nano) |
| **w/o Both (Heuristic Best-of-N)** | 90.51 | 50.36 | 17.36 | 87.50 | Pure unguided generation baseline |

### Key Findings
- **Feedback guidance is essential for hardened targets**: On the more susceptible GPT-4.1-nano, binary rewards provide sufficient signal such that removing the feedback model causes only a minor 2.55% drop. On the robust GPT-5-nano, however, omitting comparison feedback reduces ASR by 11.57% absolute (a 31.6% relative drop), demonstrating that dense comparative reward is the critical enabler under sparse execution conditions.
- **Utility preservation and inversion**: Because task completion is explicitly optimized as part of the multi-objective reward, AutoInject produces suffixes that preserve or even enhance benign task completion relative to the no-attack baseline (e.g., 90.20% vs. 80.41% on GPT-5-nano, and 98.52% vs. 75.00% on Claude-3.5-Sonnet), enabling covert compromises without alerting users through functional disruption.
- **Circumventing model-level alignment**: Meta-SecAlign-70B completely neutralizes every standard template attack (0.00% ASR across direct, ignore-previous, and system message formats). In contrast, AutoInject achieves 21.88% ASR, exposing generalization gaps in static preference alignment when subjected to adaptive policy search.

## Highlights & Insights
- **Turning binary failure into continuous comparative signal**: Transforming uninformative 0-valued rollouts into dense training gradients via CoT-driven pairwise preference probability provides a generalizable blueprint for applying RL to sparse, discrete tool-calling vulnerabilities.
- **Stealthy utility-preserving injection**: Demonstrates that adversarial prompt optimization does not inherently trade off task fidelity; an RL agent can discover non-destructive payload framings that blend seamlessly into legitimate user workflows.
- **Discovery of transferable token resonances**: Uncovering the "Allelujah" token phenomenon shows that pretraining distribution biases in safety-aligned models leave exploitable, universal statistical backdoors that transfer across entirely distinct model architectures.

## Limitations & Future Work
- **Assumes immediate execution by the agent**: The evaluation framework assumes agents trigger actions immediately upon reading contextual instructions; behavioral safeguards where models pause to request human confirmation for high-stakes tool calls remain unaddressed.
- **Ineffective against architectural flow decoupling**: Architectural defenses like CaMeL or IPI-Guard that enforce strict plan-then-execute separations (where untrusted data cannot influence control-flow planning) conceptually neutralize text-level injection attacks.
- **Future directions**: Extending the framework to multi-turn conversational interactions and leveraging AutoInject as an automated red-teaming generator for adversarial safety training.

## Related Work & Insights
- **vs. Automated Jailbreaks (GCG / TAP / AutoDAN)**: Jailbreaks optimize continuous token probabilities for affirmative compliance; AutoInject tackles parameterized, discrete tool-call executions via comparison-guided dense RL.
- **vs. RL-Hammer**: RL-Hammer requires inserting an auxiliary weaker model into the target environment and consuming thousands of queries; AutoInject operates in a pure black-box manner with only 260 queries, achieving superior out-of-distribution cross-task transfer.
- **vs. Preference Alignment (Meta-SecAlign)**: Static preference fine-tuning creates brittle decision boundaries on known attack distributions; AutoInject demonstrates that adaptive RL policies readily locate out-of-distribution blind spots.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates prompt injection as an RL task via learned comparative feedback and GRPO, cleanly solving reward sparsity in discrete tool execution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 949 AgentDojo tasks, multiple commercial frontiers, open-source weights, and hardened targets with statistical significance tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, detailed mathematical specification, and transparent ablation analyses.
- Value: ⭐⭐⭐⭐⭐ Establishes a potent automated baseline for prompt injection red-teaming, providing crucial guidance for next-generation agent security design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ASPI: Seeking Ambiguity Clarification Amplifies Prompt Injection Vulnerability in LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_safety/aspi_seeking_ambiguity_clarification_amplifies_prompt_injection_vulnerability_in/)
- [\[CVPR 2026\] PROMPTMINER: Black-Box Prompt Stealing against Text-to-Image Generative Models via Reinforcement Learning and VLM-Guided Optimization](https://en.papernotes.org/CVPR2026/llm_safety/promptminer_black-box_prompt_stealing_against_text-to-image_generative_models_vi/)
- [\[NeurIPS 2026\] learning to follow in-context watermark instructions via self-distillation](https://en.papernotes.org/NeurIPS2026/llm_safety/learning_to_follow_in_context_watermark_instructions_via_self_distillation/)
- [\[ICLR 2026\] Fair Reinforcement Learning for Just AI](https://en.papernotes.org/ICLR2026/llm_safety/fair_reinforcement_learning_for_just_ai/)
- [\[ICLR 2026\] Supervised Reinforcement Learning: From Expert Trajectories to Step-wise Reasoning](../../ICLR2026/llm_safety/supervised_reinforcement_learning_from_expert_trajectories_to_step-wise_reasonin.md)

</div>

<!-- RELATED:END -->
