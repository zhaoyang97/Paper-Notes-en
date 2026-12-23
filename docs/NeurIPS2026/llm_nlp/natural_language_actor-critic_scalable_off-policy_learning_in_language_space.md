---
title: >-
  [Paper Note] Natural Language Actor-Critic: Scalable Off-Policy Learning in Language Space
description: >-
  [NeurIPS 2026][llm_nlp][Actor-Critic] Natural Language Actor-Critic (NLAC) scales off-policy language RL using a generative critic trained via single-step language Bellman backups and policy refinement distillation.
tags:
  - NeurIPS 2026
  - llm_nlp
  - Reinforcement Learning
  - Actor-Critic
  - LLM Agents
  - Off-Policy Learning
date: 2026-10-26
content_hash: faa2200d084b26cb
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/natural_language_actor-critic_scalable_off-policy_learning_in_language_space/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/natural_language_actor-critic_scalable_off-policy_learning_in_language_space/) for clean math rendering, diagrams, and cross-venue search.

# Natural Language Actor-Critic: Scalable Off-Policy Learning in Language Space

**Conference**: NeurIPS 2026  
**arXiv**: [2512.04601](https://arxiv.org/abs/2512.04601)  
**Area**: LLM / NLP  
**Keywords**: Reinforcement Learning, Actor-Critic, Large Language Model Agents, Off-Policy Learning, Natural Language Value Functions  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/natural_language_actor-critic_scalable_off-policy_learning_in_language_space/](https://en.papernotes.org/NeurIPS2026/llm_nlp/natural_language_actor-critic_scalable_off-policy_learning_in_language_space/)  

## TL;DR
Natural Language Actor-Critic (NLAC) trains large language model policies via a generative natural language critic using a single-step language Bellman backup to learn compact future summaries off-policy, followed by self-refinement and distillation for scalable policy improvement without action enumeration.

## Background & Motivation
Large language model (LLM) agents deployed in multi-turn environments—ranging from strategic dialogue and autonomous web browsing to complex API and database tool calling—face significant challenges when pursuing temporally extended goals. In these long-horizon interactive decision-making scenarios, external environment rewards are inherently sparse, making credit assignment across multiple conversational or action turns notoriously difficult. Standard policy gradient methods such as PPO and GRPO depend heavily on Monte Carlo on-policy rollouts and broad stochastic exploration, often suffering from high gradient variance, poor sample efficiency, and training instabilities. While classical actor-critic frameworks mitigate these issues by learning a state-action value function to supply dense feedback and facilitate off-policy training, adapting them to LLM policies has historically yielded underwhelming results.

The fundamental bottleneck of standard actor-critic algorithms in language domains lies in the representational limit of scalar value functions. Compressing a rich, high-dimensional, combinatorial text action space into a single scalar value discards essential diagnostic context: a scalar score indicates whether an action succeeded or failed, but fails to convey *why* it failed or *how* the language policy should adjust its reasoning. Although recent paradigms like Natural Language Reinforcement Learning (NLRL) attempt to perform policy evaluation directly in textual space, they rely heavily on gathering numerous on-policy trajectories in-context and enumerating multiple candidate actions. As interaction horizons lengthen and environment dynamics grow sophisticated, in-context aggregation exceeds context windows and becomes computationally prohibitive, restricting prior NLRL methods to toy domains like gridworld navigation.

To bridge the gap between semantically impoverished scalar critics and unscalable in-context language evaluation, this paper explores temporal-difference (TD) bootstrapping directly within language space. **Core idea: train a natural language critic as a language successor model that predicts compact summaries of future rollouts via a single-step language Bellman backup off-policy, and update the policy by distilling from a self-refinement policy conditioned on rich linguistic critiques, bypassing both full-trajectory in-context aggregation and combinatorial action enumeration.**

## Method

### Overall Architecture
NLAC mirrors the classical two-phase actor-critic alternation—policy evaluation and policy improvement—while grounding both components entirely within textual semantics. During policy evaluation, rather than fitting scalar values, NLAC trains a generative language successor model $M^\pi$ that maps the current interaction history and action to a compact textual summary of the future trajectory and its terminal reward. Crucially, $M^\pi$ is optimized using a novel single-step Language Bellman Backup ($\mathcal{B}_L$), which bootstraps from the immediate transition and the successor model's own discounted future predictions, enabling pure off-policy TD learning from replay buffers. A language evaluator $E$ then aggregates future predictions to produce an interpretable linguistic critique $Q_L^\pi(s_t, a_t)$. During policy improvement, instead of attempting intractable action enumeration over token vocabularies, an LLM-driven refinement policy $\pi^r$ uses the critique to generate an improved action, which is subsequently distilled back into the base policy via standard log-likelihood training.

All roles—the base actor, the language successor model, the Bellman backup predictor, the language evaluator, and the refinement policy—are parameterized by the exact same underlying pretrained LLM using specialized prompt instructions. The end-to-end framework and data flow are illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Transition Sample<br/>(s_t, a_t, r_t, s_t+1) ∈ D"] --> B["Single-Step Language Bellman Backup<br/>Combines immediate transition with bootstrapped future"]
    B --> C["Language Successor Model & Critic Update<br/>Reverse KL divergence against target future distribution"]
    C --> D["Linguistic Critique Generation Q_L<br/>Synthesizes failure attribution and actionable guidance"]
    D --> E["Action Self-Refinement Policy π^r<br/>Conditioned on Q_L to propose improved action a_t^r"]
    E --> F["Policy Improvement via Distillation<br/>Minimizes negative log-likelihood of refined action"]
```

### Key Designs

**1. Language Successor Model and Language Bellman Backup: Scalable Off-Policy TD Learning in Text Space**
Prior textual reinforcement learning frameworks require fitting multiple full-length on-policy Monte Carlo trajectories within the LLM's context window, which quickly exhausts memory and forbids the reuse of off-policy transition data. NLAC resolves this by introducing a language successor model $M^\pi(\cdot \mid s_t, a_t)$ that probabilistically generates a compact, structured narrative of future interactions $(s, a)_{t+1:T}$ and final reward $r(s_T)$. To train this model without requiring full trajectories, the authors formulate a single-step Language Bellman Backup operator $\mathcal{B}_L$:
$$\mathcal{B}_L M^\pi(d_t \mid s_t, a_t) = \text{Pr}\Big[d_t = B\big(r(s_t, a_t), s_{t+1}, a_{t+1}, d_{t+1}\big) \ \Big|\ s_{t+1}, a_{t+1}, d_{t+1}\Big]$$
where next transition elements are drawn from environment transitions $s_{t+1}, a_{t+1} \sim P^\pi(\cdot \mid s_t, a_t)$, and $d_{t+1} \sim M^\pi(\cdot \mid s_{t+1}, a_{t+1})$ is bootstrapped from the target successor model. The combination function $B$ fuses the immediate observation with the bootstrapped future description while applying prompt-level "discounting" to emphasize immediate outcomes. The successor model is updated by minimizing the reverse KL divergence against this backup target using an exponential moving average (EMA) target network $\bar{\theta}$ to prevent model collapse, operating entirely over single-step transition tuples $(s_t, a_t, r_t, s_{t+1})$ from an offline replay buffer.

**2. Linguistic Evaluator with Successor Feature Guarantees: Granular Credit Assignment and Convergence**
Scalar reward models compress failure nuances into an uninformative number, offering zero directional cues for generative policy adaptation. In contrast, the language evaluator $E$ takes state $s_t$, action $a_t$, and $k$ sampled future summaries $d_t^{(1)}, \dots, d_t^{(k)}$ from $M^\pi$, analyzing trade-offs in-context to output a natural language critique $Q_L^\pi(s_t, a_t)$ that clearly explains why the action is suboptimal and references potential downstream failure modes. Theoretically, the paper connects the critic's internal representations $\Phi^\pi(s_t, a_t)$ directly to successor features in classical RL. Theorem 4.5 demonstrates that under mild linear reward realizability assumptions ($r(s, a) = \phi(s) \cdot w$), the learned language critic at convergence admits a monotonic mapping $g$ such that the true scalar Q-value satisfies $Q^\pi(s, a) = g(Q_L^\pi(s, a))$. This establishes a rigorous mathematical guarantee that optimizing against natural language evaluations leads to true scalar policy iteration convergence.

**3. Action Self-Refinement and Distillation: Bypassing Combinatorial Action Enumeration**
In language tasks where the action space $\mathcal{A} \subseteq \mathcal{V}^*$ is combinatorial across vocabulary tokens, standard greedy policy extraction via $\arg\max_{a'} Q_L(s, a')$ is completely intractable, while random candidate sampling suffers from severe sample sparsity. NLAC circumvents this by exploiting the intrinsic instruction-following and self-correction faculties of LLMs: it defines a refinement policy $\pi^r(a_t^r \mid s_t, a_t, Q_L^\pi(s_t, a_t))$ that consumes the base action alongside the diagnostic critique, directly producing a higher-value refined action $a_t^r$ in a single shot ($m=1$). To internalize this refinement capability into the autonomous actor, the policy improvement objective projects the refinement distribution back into the base policy via supervised distillation:
$$\mathcal{L}_2(s_t, k) = -\log \pi_\theta(a_t^r \mid s_t)$$
By treating the refined generations as targets from an expert teacher, the base policy directly internalizes high-performing strategies, eliminating the need to invoke the expensive critic or refinement prompt at test time.

### A Worked Example
To illustrate NLAC's diagnostic and self-correction capability in a realistic customer service environment ($\tau$-bench Retail):

1. **State $s_t$ & Initial Action $a_t$**: A customer requests: "I would like to exchange two items from my recent order: first the black running shoes..." According to the strict business policy, the database modification tool `modify_order` can only be invoked once per session. The base model outputs action $a_t$: prematurely executing `modify_order(item="running shoes")` to handle the first item.
2. **Language Successor Prediction $d_t$**: Successor model $M_\theta$ bootstraps future rollout: "In subsequent conversational turns, the user specifies the second item to exchange; however, because the single-call modification quota is exhausted, the agent cannot execute additional database writes, resulting in an unfulfilled customer request and zero reward ($r(s_T)=0$)."
3. **Linguistic Critique $Q_L^\pi$**: The evaluator generates a diagnostic review: "Suboptimal action: violates business constraint. The tool `modify_order` can only be invoked once during the entire interaction. Committing this call immediately prevents updating the order for the second item. The agent should first query the user for all items before issuing a single batch modification."
4. **Refined Action $a_t^r$**: Conditioned on $Q_L^\pi$, refinement policy $\pi^r$ produces an improved response: "I would be happy to help with that. To process both items together in a single update, could you please also let me know which second item you would like to exchange?"
5. **Policy Update**: Base policy weights are updated to maximize the likelihood of $a_t^r$. In subsequent interactions, the policy autonomously learns the multi-turn batching heuristic without requiring hundreds of trial-and-error exploration failures.

### Loss & Training
NLAC optimizes two joint objectives for policy evaluation and policy improvement:
1. **Critic Evaluation Loss $\mathcal{L}_1$**: Cross-entropy / reverse KL divergence between the single-step Bellman backup distribution and the parameterized successor distribution sampled from replay buffer $\mathcal{D}$:
$$\mathcal{L}_1(s_t, a_t, s_{t+1}) = D_{\text{KL}}\left(\mathcal{B}_L M_{\bar{\theta}}(\cdot \mid s_t, a_t) \parallel M_\theta(\cdot \mid s_t, a_t)\right)$$
Target network parameters are updated smoothly via EMA $\bar{\theta} \leftarrow \tau \theta + (1-\tau)\bar{\theta}$ with rate $\tau = 0.005$.
2. **Policy Improvement Loss $\mathcal{L}_2$**: Supervised distillation loss on the refined action:
$$\mathcal{L}_2(s_t, k) = -\log \pi_\theta(a_t^r \mid s_t)$$
The joint gradient step is $\theta \leftarrow \theta - \lambda_1 \nabla_\theta \mathcal{L}_1 - \lambda_2 \nabla_\theta \mathcal{L}_2$.
3. **Practical Implementation Details**:
    - **Prioritized Experience Replay (PER)**: Transitions in replay buffer $\mathcal{D}$ are sampled with probability proportional to critic error $\mathcal{L}_1(s_t, a_t, s_{t+1})^\alpha$ ($\alpha=0.1$), directing optimization effort toward states where policy actions are suboptimal or values are uncertain.
    - **Chain-of-Thought (CoT) Decontamination**: When training reasoning models that generate reasoning chains, the refinement policy's internal CoT explicitly references the critic text. An auxiliary postprocessing prompt strips references to ground-truth next states and critique text, ensuring the distilled actor internalizes genuine reasoning rather than memorizing privileged hints.

## Key Experimental Results

### Main Results
NLAC is evaluated across three diverse benchmarks: MATH500-Hard (single-step competition mathematics), 20 Questions (20Q strategic multi-turn dialogue guessing), and $\tau$-bench (complex retail and airline customer service involving API calls and strict policies). Baselines include zero-shot ReAct on GPT-5, Rejection Fine-Tuning (RFT), standard policy gradient RL (PPO, GRPO), and Natural Language RL (NLRL). Models evaluated are Qwen2.5-7B-Instruct and QwQ-32B (a reasoning-focused model). Fine-tuning methods are trained on 64 H20 GPUs for exactly 30,720 gradient steps, averaged across three runs.

| Base Model | Method / Paradigm | MATH500-Hard Acc (%) | 20Q Winrate (%) | $\tau$-bench Retail Success | $\tau$-bench Airline Success (OOD) |
|---|---|---|---|---|---|
| GPT-5 | Zero-Shot ReAct | 80.8 | 30.2 | 0.44 | 0.32 |
| **Qwen2.5-7B-Instruct** | RFT (Rejection FT) | 49.8 | 12.6 | 0.21 | 0.13 |
| Qwen2.5-7B-Instruct | PPO (Scalar Critic) | 52.3 | 17.2 | 0.31 | 0.14 |
| Qwen2.5-7B-Instruct | GRPO (Group Relative PO) | 52.5 | 18.4 | 0.32 | 0.11 |
| Qwen2.5-7B-Instruct | NLRL (In-Context Aggregation) | 53.4 | 25.8 | 0.25 | 0.16 |
| Qwen2.5-7B-Instruct | **NLAC (Ours)** | **56.2** | **26.0** | **0.42** | **0.22** |
| **QwQ-32B** | RFT (Rejection FT) | 69.4 | 22.0 | 0.35 | 0.29 |
| QwQ-32B | PPO (Scalar Critic) | **73.4** | 24.0 | 0.52 | 0.41 |
| QwQ-32B | GRPO (Group Relative PO) | 71.8 | 25.6 | 0.49 | 0.39 |
| QwQ-32B | NLRL (In-Context Aggregation) | 71.5 | 31.8 | 0.44 | 0.31 |
| QwQ-32B | **NLAC (Ours)** | **72.7** | **32.1** | **0.56** | **0.43** |

### Ablation Study
The authors ablate the two primary algorithmic pillars of NLAC:
1. **Self-Distillation**: Discards the learned language successor model and language critic; the refinement policy directly conditions on 4 sampled in-context Monte Carlo rollouts (analogous to Reflexion).
2. **NLQL (Q-Learning Variant)**: Retains the learned language critic but removes the self-refinement policy; instead, it randomly samples 4 discrete actions and distills the single action with the highest sentiment value.

| Base Model | Ablation Configuration | 20Q Winrate (%) | $\tau$-bench Retail | $\tau$-bench Airline (OOD) | Description & Impact |
|---|---|---|---|---|---|
| Qwen2.5-7B | **NLAC (Full)** | **26.0** | **0.42** | **0.22** | Full algorithm: TD successor critic + refinement distillation |
| Qwen2.5-7B | w/o Language Critic (Self-Distill) | 12.4 | 0.24 | 0.14 | Removes value learning; relies on 4 in-context rollout traces |
| Qwen2.5-7B | w/o Refinement Policy (NLQL) | 24.2 | 0.29 | 0.19 | Removes refinement; reranks 4 randomly sampled actions |
| QwQ-32B | **NLAC (Full)** | **32.1** | **0.56** | **0.43** | Full model synergy with advanced reasoning backbone |
| QwQ-32B | w/o Language Critic (Self-Distill) | 26.8 | 0.35 | 0.29 | In-context traces fail to capture long-horizon dynamics |
| QwQ-32B | w/o Refinement Policy (NLQL) | 31.4 | 0.51 | 0.36 | Discrete sampling under-explores combinatorial action space |

### Key Findings
- **Dominance in Long-Horizon, Rule-Intensive Environments**: NLAC demonstrates substantial advantages on multi-turn dialogue and tool-use tasks. On Qwen2.5-7B, NLAC improves $\tau$-bench Retail success from 0.31 (PPO) to 0.42 (+35.5% relative) and out-of-distribution Airline generalization from 0.14 to 0.22 (+57.1% relative), closely trailing zero-shot GPT-5 despite having a fraction of the parameters.
- **Single-Step Tasks Revert to Scalar Strengths**: On MATH500-Hard (a single-step problem without environmental transitions), NLAC simplifies to self-distillation guided by a generative verifier, where PPO slightly edges out NLAC on QwQ-32B (73.4% vs 72.7%). This confirms that NLAC's core structural advantage stems from long-horizon credit assignment over multi-step transitions.
- **Sample Efficiency and Convergence Speed**: Training learning curves indicate that NLAC reaches asymptotic peak performance in significantly fewer gradient steps than PPO, highlighting that dense semantic feedback acts as a strong inductive bias that guides policy optimization faster than unguided scalar rewards.
- **Failure Mode of In-Context NLRL**: NLRL collapses in complex customer service environments (achieving only 0.25 on 7B). Qualitative inspection reveals that due to context truncation and inherent instruction-tuning sycophancy, NLRL critics produce almost universally positive feedback, providing zero discriminative learning signal for policy updates.

## Highlights & Insights
- **Temporal-Difference Bootstrapping in Natural Language**: NLAC is the first method to successfully formulate a single-step Bellman backup directly over generated natural language summaries, reconciling the expressive nuance of text with the sample efficiency and off-policy scalability of TD learning.
- **Replacing Action Enumeration with Critique Refinement**: Transforming policy improvement into "critic-conditioned self-refinement plus student distillation" elegantly solves the intractable combinatorial search problem in language action spaces.
- **Universal Multi-Role Parameterization**: The actor, successor predictor, Bellman backup, evaluator, and refiner are seamlessly hosted within a single LLM backbone via prompt switching, avoiding complex multi-network infrastructure.

## Limitations & Future Work
- **Dependency on Base Model Instruction-Following**: NLAC assumes the underlying LLM possesses sufficient base reasoning to understand verbal feedback and correct its actions. For small models (<3B parameters) or models with weak reasoning foundations, self-refinement may fail to produce meaningful action improvements.
- **Catastrophic Forgetting during Long Training Runs**: Prolonged training across multiple prompt roles can degrade the model's ability to maintain distinct operational behaviors. Although stopped early or stabilized with Learning without Forgetting (LwF) auxiliary objectives, long-term stabilization across extensive epochs warrants further exploration.
- **Hierarchical Extension**: Extending language actor-critic architectures to hierarchical setups where high-level critics evaluate sub-goal formulations could enable reasoning over even longer planning horizons.

## Related Work & Insights
- **vs PPO / GRPO**: Standard policy gradient methods optimize scalar objective estimates via stochastic exploration in token space, offering zero semantic explanation when actions fail; NLAC delivers structured textual critiques that directly guide policy parameter updates through distillation.
- **vs NLRL (Feng et al., 2025)**: NLRL pioneers language-space values but relies on on-policy Monte Carlo rollouts concatenated in-context and discrete action sampling; NLAC scales via off-policy single-step Bellman backups and continuous self-refinement distillation.
- **vs Reflexion / Self-Refine**: Reflexion performs prompt-level trial-and-error at inference time assuming environment state rollbacks are permitted; NLAC trains the model offline to produce optimal single-turn decisions at deployment without backtracking.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First principled formulation of single-step language Bellman backups and successor models in RL for LLMs.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Solid coverage across math, dialogue games, and complex tool-use benchmarks with clean ablation design.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, elegant unification of RL theoretical foundations with generative language modeling.
- Value: ⭐⭐⭐⭐⭐ Provides a scalable off-policy alternative to standard scalar RL for LLM agents with immense practical utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Diffusion-State Policy Optimization for Masked Diffusion Language Models](diffusion_state_policy_optimization_for_masked_diffusion_language_models.md)
- [\[NeurIPS 2026\] On the Importance of Gating: Memorization vs. In-Context Learning in State Space Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/on_the_importance_of_gating_memorization_vs_in_context_learning_in_state_sp/)
- [\[ACL 2026\] DeCoVec: Building Decoding Space based Task Vector for Large Language Models via In-Context Learning](../../ACL2026/llm_nlp/decovec_building_decoding_space_based_task_vector_for_large_language_models_via_.md)
- [\[NeurIPS 2026\] GDSD: Reinforcement Learning as Guided Denoiser Self-Distillation for Diffusion Language Models](gdsd_reinforcement_learning_as_guided_denoiser_self-distillation_for_diffusion_l.md)
- [\[ACL 2026\] Identifying the Periodicity of Information in Natural Language](../../ACL2026/llm_nlp/identifying_the_periodicity_of_information_in_natural_language.md)

</div>

<!-- RELATED:END -->
