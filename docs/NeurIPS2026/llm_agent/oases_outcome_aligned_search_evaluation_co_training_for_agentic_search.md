---
title: >-
  [Paper Note] OASES: Outcome-Aligned Search-Evaluation Co-Training for Agentic Search
description: >-
  [NeurIPS 2026][llm_agent][agentic search / process rewards / reinforcement learning / co-training / multi-hop QA] OASES introduces an outcome-aligned search-evaluation co-training framework that derives telescoping process rewards from downstream answerability gains on intermediate search states, using a shared policy to eliminate evaluator-policy mismatch.
tags:
  - NeurIPS 2026
  - llm_agent
  - agentic search
  - process rewards
  - reinforcement learning
  - co-training
  - multi-hop QA
date: 2026-10-31
content_hash: c193a012b36faf15
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/oases_outcome_aligned_search_evaluation_co_training_for_agentic_search/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/oases_outcome_aligned_search_evaluation_co_training_for_agentic_search/) for clean math rendering, diagrams, and cross-venue search.

# OASES: Outcome-Aligned Search-Evaluation Co-Training for Agentic Search

**Conference**: NeurIPS 2026  
**arXiv**: [2604.03675](https://arxiv.org/abs/2604.03675)  
**OpenReview**: [https://openreview.net/forum?id=2604.03675](https://openreview.net/forum?id=2604.03675)  
**Code**: [https://github.com/RUC-GSAI/OASES](https://github.com/RUC-GSAI/OASES)  
**Area**: LLM Agent  
**Keywords**: agentic search, process rewards, reinforcement learning, co-training, multi-hop QA, credit assignment  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/oases_outcome_aligned_search_evaluation_co_training_for_agentic_search/](https://en.papernotes.org/NeurIPS2026/llm_agent/oases_outcome_aligned_search_evaluation_co_training_for_agentic_search/)  

## TL;DR

OASES proposes an outcome-aligned search and evaluation co-training framework that measures intermediate state answerability via verifiable outcome metrics to formulate telescoping process rewards, eliminating evaluator-policy mismatch and proxy divergence through a single shared-parameter model and outperforming strong RLVR baselines across five multi-hop QA benchmarks.

## Background & Motivation

Agentic search empowers large language models (LLMs) to solve knowledge-intensive, multi-hop question answering tasks by adaptively formulating external search queries and acquiring evidence across multiple turns. Reinforcement learning with verifiable rewards (RLVR) has become the dominant paradigm for training search agents. However, outcome-only rewards are sparse and delayed, offering limited credit assignment for intermediate search decisions along the reasoning trajectory. Prior process-reward methods attempt to densify supervision using external evaluators, heuristic rules, document similarity metrics, or likelihood-based information gain. Nevertheless, they suffer from two fundamental weaknesses: proxy rewards deviating from the final task objective, and evaluator–policy mismatch caused by static evaluators lagging behind the evolving search policy.

To address these challenges, researchers propose OASES (Outcome-Aligned Search-Evaluation Supervision), a unified framework that derives outcome-aligned process rewards and co-trains the search agent and state evaluator under a single policy. The central insight is to evaluate how well evidence accumulated at each search state supports answering the original question using the exact same verifiable outcome metric (e.g., F1 / EM), assigning the step-level gain as dense feedback. **Key Idea: Construct telescoping process rewards from downstream verifiable answerability gains, and co-train search planning and intermediate state evaluation under a shared-parameter policy to eliminate evaluator-policy mismatch without requiring external reward models.**

## Method

### Overall Architecture

The architecture of OASES is designed to resolve credit assignment in multi-turn search trajectories. Standard RLVR rewards only the final answer $\hat{y}$ with a scalar $\gamma_{\text{out}}$, providing no direct gradient guidance to intermediate reasoning $\langle\text{think}\rangle$, query generation $\langle\text{search}\rangle$, and observation integration $\langle\text{result}\rangle$.

OASES exposes the accumulated evidence along the trajectory as an ordered sequence of search states $\{s_t\}_{t=0}^T$. At each state $s_t$, the shared policy model $\pi_\theta$ is prompted as an evaluator to generate a state-conditioned answer $\tilde{y}_t$. This answer is scored against the gold answer $y$ with the verifiable reward function $\gamma_t = R(\tilde{y}_t, y)$. The score difference between consecutive states $\gamma_t - \gamma_{t-1}$ is assigned as a step-level process reward $r_t^{\text{proc}}$ to the corresponding search action. Simultaneously, evaluation rollouts are supervised by $\gamma_t$ as their terminal reward, and both rollouts are combined into a joint buffer optimized via PPO.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%\nflowchart TD
    Q["Original Question q"] --> S0["Initial State s0"]
    S0 --> Act1["Generate Thinking & Action c1, a1"]
    Act1 --> Obs1["Retrieval Observation o1"]
    Obs1 --> S1["Intermediate State s1"]
    S1 --> ActT["Multi-turn Search ct, at, ot"]
    ActT --> ST["Final State sT"]
    ST --> FinalAns["Final Answer Generation y_hat"]

    S0 -. Eval Prompt .-> Eval0["Evaluation Answer y_tilde_0"]
    S1 -. Eval Prompt .-> Eval1["Evaluation Answer y_tilde_1"]
    ST -. Eval Prompt .-> EvalT["Evaluation Answer y_tilde_T"]

    Eval0 --> Score0["State Score γ0"]
    Eval1 --> Score1["State Score γ1"]
    EvalT --> ScoreT["State Score γT"]

    Score0 & Score1 --> Diff1["Process Reward r1 = α(γ1 - γ0)"]
    Score1 & ScoreT --> DiffT["Process Reward rt = α(γt - γt-1)"]
    FinalAns --> OutReward["Outcome Reward r_out"]

    Diff1 -. Assigned to action token .-> Act1
    DiffT -. Assigned to action token .-> ActT
    OutReward -. Assigned to answer token .-> FinalAns
```

### Key Designs

**1. Generative State Answerability Evaluation & Telescoping Rewards**

Unlike prior approaches measuring information gain via language model perplexity or gold-token likelihood (which often inject artificial stopping prefixes or risk gold-answer leakage before evidence is collected), OASES frames state evaluation as an explicit conditional generation task producing $\tilde{y}_t$. Process rewards for the $t$-th turn are defined as:
$$r_t^{\text{proc}} = \alpha (\gamma_t - \gamma_{t-1}), \quad t=1,\dots,T$$
Summed over the search trajectory, intermediate terms cancel out telescopically:
$$\sum_{t=1}^T r_t^{\text{proc}} = \alpha \sum_{t=1}^T (\gamma_t - \gamma_{t-1}) = \alpha (\gamma_T - \gamma_0)$$
The full trajectory return satisfies $G^{\text{OASES}}(\tau) = \gamma_{\text{out}} + \alpha(\gamma_T - \gamma_0)$. When the final search state enables accurate answering ($\gamma_T \approx \gamma_{\text{out}}$) and $\alpha=1$, this simplifies to $2\gamma_{\text{out}} - \gamma_0$. Consequently, steps retrieving irrelevant or misleading evidence receive negative feedback ($\gamma_t < \gamma_{t-1}$), discouraging redundant or counterproductive retrieval actions without reward hacking.

**2. Shared-Parameter On-Policy Co-Training**

OASES bypasses the overhead of training an auxiliary Process Reward Model (PRM) or querying a frozen external teacher LLM. By sharing parameters $\theta$ between search and evaluation policies, the main search trajectory supplies intermediate states $s_t \sim \pi_\theta$ directly sampled from the model's current behavior distribution. Simultaneously, learning to answer from partial evidence reinforces the model's ability to judge information sufficiency. This eliminates distribution shift and evaluator degradation. At test time, only the search prompt is executed, introducing zero inference overhead.

**3. External Observation Masking & Stepwise Reward Allocation**

Environment retrieval outputs $\langle\text{result}\rangle o_t$ do not originate from the policy's generative distribution. OASES strictly masks out external observation tokens during PPO gradient computation. Process rewards $r_t^{\text{proc}}$ are positioned exactly on the token triggering the $t$-th search interaction (token index $m_t$), while the outcome reward $r^{\text{out}}$ is placed on the final answer end token $m_{\text{ans}}$:
$$\rho_k^{\text{search}} = \sum_{t=1}^T \mathbb{I}[k = m_t] r_t^{\text{proc}} + \mathbb{I}[k = m_{\text{ans}}] r^{\text{out}}$$
For evaluation rollouts $\tau_t^{\text{eval}}$, the terminal state score $\gamma_t$ is placed on the final token $m_t^{\text{eval}}$, enabling generalized advantage estimation (GAE) to propagate precise credit to search decisions and state evaluations.

### Loss Function & Training Strategy

OASES stores search trajectory rollouts $(\tau^{\text{search}}, \rho^{\text{search}})$ into $\mathcal{B}^{\text{search}}$ and evaluation rollouts $(\tau_t^{\text{eval}}, \rho^{\text{eval},t})$ into $\mathcal{B}^{\text{eval}}$, forming the joint training buffer $\mathcal{B} = \mathcal{B}^{\text{search}} \cup \mathcal{B}^{\text{eval}}$.

Generalized Advantage Estimation (GAE) computes return targets $\hat{G}$ and advantage estimates $\hat{A}$. The actor policy $\pi_\theta$ is updated via the clipped PPO objective:
$$\mathcal{L}_{\text{actor}}(\theta) = -\mathbb{E}_{(x, \hat{A}) \sim \mathcal{B}^{\text{search}} \cup \mathcal{B}^{\text{eval}}} \left[ \min\left( r(\theta)\hat{A}, \; \text{clip}(r(\theta), 1-\epsilon, 1+\epsilon)\hat{A} \right) \right]$$
where $r(\theta) = \frac{\pi_\theta(x \mid x_{<})}{\pi_{\theta_{\text{old}}}(x \mid x_{<})}$. The critic network parameters $\phi$ minimize mean squared error against returns:
$$\mathcal{L}_{\text{critic}}(\phi) = \mathbb{E}_{(x_{<}, \hat{G}) \sim \mathcal{B}^{\text{search}} \cup \mathcal{B}^{\text{eval}}} \left[ \left( V_\phi(x_{<}) - \hat{G} \right)^2 \right]$$
Training is conducted on the combined training sets of HotpotQA and 2WikiMultihopQA using the verl framework backed by vLLM. The default backbone is Qwen2.5-7B-Instruct, with Wikipedia retrieval via dense E5 embeddings.

## Key Experimental Results

### Main Results

Under Qwen2.5-7B-Instruct, OASES is benchmarked against standard LLM baselines, leading agentic search agents, and contemporary process-supervision approaches across single-hop and multi-hop datasets:

| Paradigm | Method | NQ (F1/EM) | HotpotQA (F1/EM) | 2Wiki (F1/EM) | Bamboogle (F1/EM) | MuSiQue (F1/EM) | Avg. (F1/EM) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard** | Direct LLM | 17.16 / 5.98 | 25.25 / 17.60 | 25.80 / 22.03 | 14.38 / 8.00 | 10.14 / 2.57 | 18.55 / 11.24 |
| | Naive RAG | 37.26 / 18.59 | 36.69 / 27.45 | 27.06 / 21.98 | 26.87 / 16.80 | 9.32 / 3.52 | 27.44 / 17.67 |
| **Agentic Search**| Search-o1 | 32.43 / 15.71 | 44.86 / 34.07 | 39.69 / 32.71 | 37.56 / 27.20 | 20.11 / 11.09 | 34.93 / 24.16 |
| | Search-R1 | 40.98 / 20.78 | 51.24 / 39.77 | 47.10 / 39.71 | 48.43 / 36.54 | 22.50 / 12.70 | 42.05 / 29.90 |
| | R1-Searcher | 41.15 / 21.61 | 55.55 / 43.31 | 50.64 / 43.97 | 54.62 / 44.00 | 27.74 / 18.16 | 45.94 / 34.21 |
| **Process Reward**| StepSearch | 39.79 / 19.81 | 50.02 / 38.31 | 44.35 / 37.59 | 50.32 / 39.20 | 27.50 / 18.16 | 42.40 / 30.61 |
| | ReasonRAG | 39.65 / 19.78 | 41.53 / 31.24 | 36.58 / 31.39 | 40.53 / 28.80 | 16.37 / 8.94 | 34.93 / 24.03 |
| | TIPS | 40.38 / 20.30 | 45.98 / 35.34 | 42.95 / 36.51 | 46.20 / 36.00 | 18.59 / 10.59 | 38.82 / 27.75 |
| | SubSearch | 41.00 / 21.00 | 54.30 / 43.04 | 51.71 / 46.15 | 51.08 / 42.40 | 23.24 / 15.06 | 44.27 / 33.53 |
| **Proposed** | **OASES (Ours)** | **43.62 / 22.60** | **60.62 / 47.17** | **58.14 / 50.48** | **56.99 / 48.00** | **30.73 / 19.03** | **50.02 / 37.46** |
| *Impv. vs Best* | *Absolute $\Delta$* | *+2.47 / +0.99* | *+5.07 / +3.86* | *+6.43 / +4.33* | *+2.37 / +4.00* | *+2.99 / +0.87* | *+4.08 / +3.25* |

### Ablation Studies

To investigate the roles of search–evaluation co-training and process rewards, Table 2 evaluates performance under different evaluator configurations:

| Method Variant | HotpotQA (F1 / $\Delta$) | 2Wiki (F1 / $\Delta$) | MuSiQue (F1 / $\Delta$) |
| :--- | :---: | :---: | :---: |
| **OASES (Full)** | **60.62 / -** | **59.69 / -** | **30.73 / -** |
| *w/o joint optimization:* | | | |
|  - Policy model evaluator (no eval training) | 57.16 / -3.46 | 57.81 / -1.88 | 27.46 / -3.27 |
|  - Frozen Qwen-7B evaluator | 57.65 / -2.97 | 57.93 / -1.76 | 27.88 / -2.85 |
|  - Frozen Qwen-14B evaluator | 57.57 / -3.05 | 58.85 / -0.84 | 26.93 / -3.80 |
|  - Frozen Qwen-32B evaluator | 57.11 / -3.51 | 58.51 / -1.18 | 28.05 / -2.68 |
|  - Frozen GPT-4o evaluator | 57.38 / -3.24 | 58.82 / -0.87 | 28.24 / -2.49 |
| *w/o process reward ($\alpha=0$)* | 58.80 / -1.82 | 58.64 / -1.05 | 27.62 / -3.11 |
| *w/o joint opt. & proc. reward (Base RL)* | 58.42 / -2.20 | 58.00 / -1.69 | 28.79 / -1.94 |

### Key Findings

- **Model Scale Cannot Substitute for Policy Alignment**: Employing a frozen frontier model (GPT-4o) as the state evaluator still trails OASES by 0.87 to 3.24 F1 points. This underlines that external evaluators fail to adapt to the idiosyncratic state distributions generated by the evolving search agent.
- **Search-Only Optimization Degrades State Assessment**: Using the search policy itself to evaluate states without co-training leads to evaluator forgetting; the agent over-specializes on full-trajectory answer generation and fails to properly judge partial search states.
- **High Computational Efficiency**: Intermediate evaluation rollouts generate only 14.94% extra tokens during training, and the evaluator prompt is fully deactivated at inference, yielding zero test-time latency overhead.

## Highlights & Insights

- **Causal Alignment vs. Heuristic Relevance**: Traditional retrieval process rewards heavily reward lexical overlap or high cosine similarity between queries and snippets. In multi-hop reasoning, high-similarity documents are often misleading distractors. OASES grounds process rewards strictly in downstream task metrics, ensuring that search queries are reinforced only if they tangibly enhance task answerability.
- **Symbiotic Co-Training Eliminates PRM Bottlenecks**: Training separate Process Reward Models usually demands expensive step-level annotations or massive MCTS rollout pipelines. OASES illustrates that prompting the same autoregressive policy as an evaluator and optimizing both behaviors on-policy creates a mutually beneficial cycle without additional labeled data.

## Limitations & Future Work

- **Dependence on Verifiable Downstream Ground Truths**: Formulating $\gamma_t$ currently relies on clear evaluation metrics against reference answers. Extending this to subjective or open-ended exploratory tasks without gold labels remains an open challenge.
- **Future Directions**: Exploring asynchronous multi-agent search workflows and applying telescoping feedback to long-horizon tool use and test-time compute scaling.

## Related Work & Insights

- **vs. Search-R1 / R1-Searcher**: Standard RLVR applies sparse terminal rewards that struggle to penalize exploratory detours; OASES provides fine-grained, causally grounded credit assignment for every intermediate search action.
- **vs. TIPS / StepSearch**: External process reward models suffer from severe distribution mismatch; OASES closes this gap via on-policy co-training under shared parameters.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulates telescoping process rewards grounded in state answerability and unifies search and evaluation under shared-parameter on-policy co-training.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across five multi-hop benchmarks with complete ablation and frozen-evaluator comparisons.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulations, clear motivation, and coherent methodology exposition.
- Value: ⭐⭐⭐⭐⭐ Provides an effective and lightweight paradigm for multi-step agentic search and credit assignment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization](search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and.md)
- [\[NeurIPS 2026\] Beyond Outcome Rewards: Step-Level Self-Distilled Policy Optimization for Deep Search Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/beyond_outcome_rewards_step_level_self_distilled_policy_optimization_for_deep_se/)
- [\[NeurIPS 2026\] InterLV-Search: Benchmarking Interleaved Multimodal Agentic Search](interlv_search_benchmarking_interleaved_multimodal_agentic_search.md)
- [\[NeurIPS 2026\] GenEnv: Difficulty-Aligned Co-Evolution Between LLM Agents and Environment Simulators](genenv_difficulty_aligned_co_evolution_between_llm_agents_and_environment_simula.md)
- [\[ICLR 2026\] MC-Search: Evaluating and Enhancing Multimodal Agentic Search with Structured Long Reasoning Chains](../../ICLR2026/llm_agent/mc-search_evaluating_and_enhancing_multimodal_agentic_search_with_structured_lon.md)

</div>

<!-- RELATED:END -->
