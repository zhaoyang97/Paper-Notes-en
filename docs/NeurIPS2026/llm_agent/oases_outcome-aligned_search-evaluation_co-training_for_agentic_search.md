---
title: >-
  [Paper Note] OASES: Outcome-Aligned Search-Evaluation Co-Training for Agentic Search
description: >-
  [NeurIPS 2026][LLM Agents][Agentic Search] OASES co-trains a shared policy for multi-turn search and intermediate state evaluation, converting answerability improvements into outcome-aligned process rewards to outperform strong RL baselines by 4.08 F1.
tags:
  - NeurIPS 2026
  - LLM Agents
  - Agentic Search
  - Reinforcement Learning
  - Process Reward
date: 2026-12-01
content_hash: 52f9a7d3c8e1b046
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/oases_outcome-aligned_search-evaluation_co-training_for_agentic_search/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/oases_outcome-aligned_search-evaluation_co-training_for_agentic_search/) for clean math rendering, diagrams, and cross-venue search.

# OASES: Outcome-Aligned Search-Evaluation Co-Training for Agentic Search

**Conference**: NeurIPS 2026  
**arXiv**: [2604.03675](https://arxiv.org/abs/2604.03675)  
**Area**: LLM Agents  
**Keywords**: Agentic Search, RLVR, Process Reward, Co-Training, Multi-hop QA  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/oases_outcome-aligned_search-evaluation_co-training_for_agentic_search/](https://en.papernotes.org/NeurIPS2026/llm_agent/oases_outcome-aligned_search-evaluation_co-training_for_agentic_search/)  

## TL;DR
Addressing the severe credit assignment dilemma in reinforcement learning for agentic search, OASES derives outcome-aligned process rewards from state-conditioned answerability improvements and co-trains a shared-parameter policy as both search agent and state evaluator, achieving a 4.08 F1 improvement over strong RL baselines.

## Background & Motivation
Large language models are rapidly advancing from one-shot text generation toward agentic problem solving, where an agent iteratively interacts with external environments over multiple steps. In knowledge-intensive domains, agentic search has emerged as a crucial paradigm, empowering language models to dynamically formulate queries, retrieve external documents, inspect intermediate evidence, and synthesize complex conclusions. Unlike standard retrieval-augmented generation (RAG), which rigidly retrieves passages in a fixed single step, agentic search adapts to information gaps that cannot be resolved through internal parametric memory alone. Reinforcement learning with verifiable rewards (RLVR)—leveraging checkable signals like Exact Match or token-level F1—has become the standard training vehicle, freeing models from curated demonstration trajectories and enabling autonomous discovery of multi-step search strategies.

However, deploying RLVR to agentic search suffers from a fundamental tension between sparse terminal feedback on the search side and unreliable intermediate signals on the evaluation side. On the search side, an agentic trajectory typically spans multi-turn reasoning, query reformulation, retrieval, and evidence synthesis, but verifiable rewards are only received after the final answer is generated. Such sparse and delayed feedback severely impairs credit assignment for intermediate search actions. Existing process-reward methods attempt to densify supervision using proxy criteria like retrieved passage similarity, heuristic format rules, or external LLM judges; nevertheless, these proxy signals measure local relevance or judge preference rather than whether the intermediate search state actually improves the downstream answer, creating an objective mismatch.

Alternative methods define process rewards through information gain, measuring changes in gold answer likelihood or perplexity. Yet, these methods face severe evaluator–policy mismatch: fixed external evaluators become stale as the search policy evolves, while forcing the policy itself to predict gold answer probabilities under partial evidence leads to artificial prefixing, answer leakage, and optimization shortcuts. These failures demonstrate that state evaluation should not be an external heuristic, but an intrinsic, trainable generation capability synchronized with the search policy. **Core idea: convert the improvement in state-conditioned answerability into outcome-aligned process rewards under the same verifiable metric, and co-train a single policy with shared parameters for both search and state evaluation, eliminating evaluator–policy mismatch.**

## Method

### Overall Architecture
The OASES pipeline consists of multi-turn search trajectory rollout, ordered information state extraction, state-conditioned evaluation answer generation, outcome-aligned process reward assignment via score telescoping, and joint optimization under PPO. Given an input question, the policy acts as a search agent to generate the main search trajectory; it then re-evaluates each accumulated search state with the same model parameters using an evaluation prompt. The stepwise improvement in answerability serves as the process reward for search decisions, and both search and evaluation trajectories are placed into a unified buffer to co-train the policy.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Multi-hop Question q"] --> B["Main Search Trajectory Sampling<br/>Interleave Reasoning and Retrieval"]
    B --> C["Extract Temporal State Sequence<br/>{s0, s1, ..., sT}"]
    C --> D["State-Conditioned Answer Generation<br/>Same Policy Generates y_t"]
    D --> E["Outcome-Aligned Scoring & Gain<br/>Compute gamma_t and State Gain"]
    E --> F["Joint Buffer Construction & PPO Update<br/>Co-Train Search and Evaluation Tasks"]
```

### Key Designs

**1. Outcome-Aligned Process Reward Assignment: Grounding Step Rewards in Verifiable Outcome Improvements**

Traditional process supervision relies on surrogate targets (e.g., lexical/embedding relevance of retrieved passages), which frequently rewards queries that retrieve superficially related but useless documents. OASES ensures that intermediate feedback strictly aligns with the final task objective: for each search state $s_t = (q, \{(c_{t'}, a_{t'}, o_{t'})\}_{t'=1}^t)$ (with $s_0 = q$ being the initial state without retrieval), the policy generates a state-conditioned answer $\tilde{y}_t$ using only the information accumulated up to step $t$. This generated answer is scored by the exact same verifiable outcome function $\mathcal{R}(\cdot, y)$ applied to the final answer:
$$
\gamma_t = \mathcal{R}(\tilde{y}_t, y), \quad \gamma_{\mathrm{out}} = \mathcal{R}(\hat{y}, y)
$$
The stepwise process reward for the $t$-th search turn is defined as the score improvement over the preceding state:
$$
r_t^{\mathrm{proc}} = \alpha (\gamma_t - \gamma_{t-1})
$$
where $\alpha \ge 0$ scales the contribution of process supervision. This formulation produces a clean telescoping property over the entire trajectory: $\sum_{t=1}^T r_t^{\mathrm{proc}} = \alpha (\gamma_T - \gamma_0)$. Search actions that discover critical bridge entities or target attributes yield positive rewards. Conversely, if a search retrieves noisy or misleading passages that degrade the state's answerability, the score difference becomes negative, penalizing the unhelpful action.

**2. Search-Evaluation Co-Training: Shared Policy Optimization to Eliminate Evaluator-Policy Mismatch**

Decoupling the evaluator from the policy—such as using a frozen checkpoint or an external LLM judge—inevitably incurs distributional mismatch as the search policy evolves during RL. OASES unifies both roles inside a single policy model $\pi_\theta$, switching behaviors purely via task-specific prompt templates:
- For the main search task, the model generates multi-turn reasoning and retrieval actions under prompt $P^{\mathrm{search}}(q)$, producing rollout $\tau^{\mathrm{search}}$ paired with token-level reward sequence $\rho^{\mathrm{search}}$ (with external `<result>` observation tokens masked out during optimization);
- For the state evaluation task, the model takes each intermediate state $s_t$ under prompt $P^{\mathrm{eval}}(s_t)$ and generates answer $\tilde{y}_t$, constructing evaluation rollouts $\mathcal{T}^{\mathrm{eval}} = \{\tau_t^{\mathrm{eval}} = (s_t, \tilde{y}_t)\}_{t=0}^T$ where terminal reward is the state answer score $\gamma_t$.

Both rollout sets are collected into a joint buffer $\mathcal{B} = \mathcal{B}^{\mathrm{search}} \cup \mathcal{B}^{\mathrm{eval}}$. Advantage estimates $\hat{A}$ and return targets $\hat{G}$ are computed across the joint buffer using GAE, and the parameters $\theta$ and critic $\phi$ are updated via standard PPO:
$$
\mathcal{L}_{\mathrm{actor}}(\theta) = -\mathbb{E}_{(x, \hat{A}) \sim \mathcal{B}} \left[ \min\left( r(\theta)\hat{A}, \mathrm{clip}(r(\theta), 1-\epsilon, 1+\epsilon)\hat{A} \right) \right]
$$
$$
\mathcal{L}_{\mathrm{critic}}(\phi) = \mathbb{E}_{(x_{<}, \hat{G}) \sim \mathcal{B}} \left[ (V_\phi(x_{<}) - \hat{G})^2 \right]
$$
This dual-task co-training establishes a mutually reinforcing cycle: the search policy provides the evaluator with realistic on-policy intermediate states, while the evolving evaluator supplies reliable, outcome-aligned process rewards tailored to the policy's current capability. At test time, only the search policy is deployed, incurring zero additional inference overhead.

### Loss & Training
The framework is implemented with verl and trained on an 8-GPU H800 node for 2 epochs on the combined HotpotQA and 2WikiMultihopQA training sets. The actor learning rate is $2 \times 10^{-7}$, the critic learning rate is $1 \times 10^{-6}$, and the mini-batch size is 32. Retrieval uses an E5 retriever over a Wikipedia passage index. Gradient checkpointing and remove-padding optimizations are enabled, and an interaction format penalty enforces structural tags. Crucially, each state-evaluation rollout generates only a brief answer (averaging 66.31 tokens), accounting for merely 14.94% of the total generated tokens per query, maintaining high training throughput.

## Key Experimental Results

### Main Results
On Qwen2.5-7B-Instruct, OASES is benchmarked against standard non-agentic models, competitive RL-based search agents, and advanced process-reward baselines across five multi-hop QA datasets:

| Category | Method | NQ (F1/EM) | HotpotQA (F1/EM) | 2Wiki (F1/EM) | Bamboogle (F1/EM) | MuSiQue (F1/EM) | Avg. F1 | Avg. EM |
|---|---|---|---|---|---|---|---|---|
| Standard | Direct LLM | 17.16 / 5.98 | 25.25 / 17.60 | 25.80 / 22.03 | 14.38 / 8.00 | 10.14 / 2.57 | 18.55 | 11.24 |
| Standard | Naive RAG | 37.26 / 18.59 | 36.69 / 27.45 | 27.06 / 21.98 | 26.87 / 16.80 | 9.32 / 3.52 | 27.44 | 17.67 |
| Agentic Search | Search-o1 | 32.43 / 15.71 | 44.86 / 34.07 | 39.69 / 32.71 | 37.56 / 27.20 | 20.11 / 11.09 | 34.93 | 24.16 |
| Agentic Search | Search-R1 | 40.98 / 20.78 | 51.24 / 39.77 | 47.10 / 39.71 | 48.43 / 36.54 | 22.50 / 12.70 | 42.05 | 29.90 |
| Agentic Search | R1-Searcher | 41.15 / 21.61 | 55.55 / 43.31 | 50.64 / 43.97 | 54.62 / 44.00 | 27.74 / 18.16 | 45.94 | 34.21 |
| Process Reward | StepSearch | 39.79 / 19.81 | 50.02 / 38.31 | 44.35 / 37.59 | 50.32 / 39.20 | 27.50 / 18.16 | 42.40 | 30.61 |
| Process Reward | ReasonRAG | 39.65 / 19.78 | 41.53 / 31.24 | 36.58 / 31.39 | 40.53 / 28.80 | 16.37 / 8.94 | 34.93 | 24.03 |
| Process Reward | TIPS | 40.38 / 20.30 | 45.98 / 35.34 | 42.95 / 36.51 | 46.20 / 36.00 | 18.59 / 10.59 | 38.82 | 27.75 |
| Process Reward | SubSearch | 41.00 / 21.00 | 54.30 / 43.04 | 51.71 / 46.15 | 51.08 / 42.40 | 23.24 / 15.06 | 44.27 | 33.53 |
| **Ours** | **OASES** | **43.62 / 22.60** | **60.62 / 47.17** | **58.14 / 50.48** | **56.99 / 48.00** | **30.73 / 19.03** | **50.02** | **37.46** |
| Improvement | vs Strongest Baseline | +2.47 / +0.99 | +5.07 / +3.86 | +6.43 / +4.33 | +2.37 / +4.00 | +2.99 / +0.87 | **+4.08** | **+3.25** |

### Ablation Study
Component and evaluator ablations across three representative benchmarks (HotpotQA, 2WikiMultihopQA, MuSiQue):

| Configuration | HotpotQA (F1 / $\Delta$) | 2Wiki (F1 / $\Delta$) | MuSiQue (F1 / $\Delta$) | Note |
|---|---|---|---|---|
| **OASES (Full Model)** | **60.62 / -** | **59.69 / -** | **30.73 / -** | Shared-parameter co-training with process rewards |
| w/o joint opt. (Policy model) | 57.16 / -3.46 | 57.81 / -1.88 | 27.46 / -3.27 | Policy evaluates without state-evaluation training |
| w/o joint opt. (Frozen Qwen-7B) | 57.65 / -2.97 | 57.93 / -1.76 | 27.88 / -2.85 | Fixed initial 7B model as static evaluator |
| w/o joint opt. (Frozen Qwen-14B) | 57.57 / -3.05 | 58.85 / -0.84 | 26.93 / -3.80 | Larger frozen 14B model as evaluator |
| w/o joint opt. (Frozen Qwen-32B) | 57.11 / -3.51 | 58.51 / -1.18 | 28.05 / -2.68 | 32B scale frozen evaluator |
| w/o joint opt. (Frozen GPT-4o) | 57.38 / -3.24 | 58.82 / -0.87 | 28.24 / -2.49 | Frontier closed-source model as evaluator |
| w/o proc. reward ($\alpha = 0$) | 58.80 / -1.82 | 58.64 / -1.05 | 27.62 / -3.11 | Co-training maintained but process reward removed |
| Base (w/o joint opt. & proc. reward) | 58.42 / -2.20 | 58.00 / -1.69 | 28.79 / -1.94 | Standard outcome-only RLVR baseline |

### Key Findings
- **Co-training is crucial and cannot be substituted by scaling external evaluators**: Ablations confirm that replacing the co-trained policy evaluator with frozen models—even as capable as GPT-4o or Qwen-32B—consistently drops performance by up to 3.51 F1. Evaluator scale cannot compensate for the lack of dynamic adaptation to the policy's evolving search behaviors.
- **Intermediate steps (Turn 1) benefit the most**: Step-wise evaluation analysis shows that while evaluation accuracy is similar at Turn 0 (scant evidence) and Turn $\ge 2$ (evidence mostly saturated), Turn 1 represents the most ambiguous yet decisive regime. Here, OASES exhibits significant evaluation gains over non-co-trained variants, providing precise intermediate credit assignment.
- **Smaller models experience outsized gains**: On smaller models such as Qwen2.5-1.5B, OASES boosts average F1 from Search-R1's 22.84 to 42.55 (+19.71 F1), demonstrating that dense outcome-aligned supervision is particularly effective when smaller base models struggle with sparse reward exploration.

## Highlights & Insights
- **Telescoping Outcome-Aligned Supervision**: Formulating the process reward as step-wise answerability differences allows intermediate feedback to telescope cleanly into the total outcome gain, resolving the objective mismatch of proxy rewards without introducing artificial surrogate heuristics.
- **Unified Dual-Role Policy**: Merging the search agent and state evaluator into a single parameter set avoids the memory and maintenance costs of a separate process reward model (PRM), turning evaluation into an adaptive, on-policy capability that disappears at test time.
- **Inherent Penalty for Misleading Search**: Qualitative analyses prove that noisy or distracting retrieval steps naturally reduce the state answerability score, yielding negative process rewards that penalize hallucinated or irrelevant query reformulations.

## Limitations & Future Work
- **Additional Training Compute**: Although evaluation rollouts are short (14.94% of generated tokens), constructing and scoring intermediate states still increases rollout collection time compared to sparse outcome RL.
- **Dependence on Verifiable Metrics**: The framework relies on checkable outcome metrics (exact match or token F1). Extending OASES to open-ended generation, creative tasks, or long-form synthesis lacking objective verification remains an open challenge.
- **Future Directions**: Investigating dynamic scheduling of the process reward weight $\alpha$ according to question difficulty or hop count, and applying OASES to multimodal agentic web browsing and code generation.

## Related Work & Insights
- **vs StepSearch / SubSearch**: These methods supervise retrieval steps via lexical or embedding similarity with subquestions or reference passages; OASES directly tests whether the accumulated evidence enables the model to solve the primary question under the task metric.
- **vs TIPS / Information-Gain Methods**: Likelihood-based methods force the model to score gold answer perplexity under incomplete contexts, which risks answer leakage and distribution shifts; OASES models intermediate evaluation as an explicit, verifiable answer generation rollout.
- **vs ReasonRAG / MCTS**: MCTS-based credit assignment demands expensive rollout tree expansions that are difficult to scale in online PPO; OASES obtains state improvements through a single forward evaluation rollout per step.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Deriving outcome-aligned process rewards from state answerability and unifying search and evaluation through co-training is elegant and highly effective]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive comparisons across five multi-hop QA benchmarks, multi-scale models, ablation variants, and step-wise case studies]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clean conceptual motivation, clear mathematical formulations, and thorough analyses of evaluator-policy dynamics]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, PRM-free training framework for multi-step agentic search with strong empirical validation]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Neglected Free Lunch from Post-training: Progress Advantage for LLM Agents](neglected_free_lunch_from_post-training_progress_advantage_for_llm_agents.md)
- [\[NeurIPS 2026\] Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization](search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and.md)
- [\[NeurIPS 2026\] Beyond Outcome Rewards: Step-Level Self-Distilled Policy Optimization for Deep Search Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/beyond_outcome_rewards_step_level_self_distilled_policy_optimization_for_deep_se/)
- [\[NeurIPS 2026\] GenEnv: Difficulty-Aligned Co-Evolution Between LLM Agents and Environment Simulators](genenv_difficulty_aligned_co_evolution_between_llm_agents_and_environment_simula.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://en.papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)

</div>

<!-- RELATED:END -->
