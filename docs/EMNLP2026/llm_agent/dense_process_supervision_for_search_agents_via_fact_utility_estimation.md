---
title: >-
  [Paper Note] Dense Process Supervision for Search Agents via Fact Utility Estimation
description: >-
  [EMNLP 2026][LLM Agent][Search Agent] To tackle sparse outcome rewards and credit assignment challenges in reinforcement learning for search agents, FactAgent maintains an explicit fact store, estimates the posterior utility of clustered semantic facts across group rollouts via Bayesian inference, and provides dense step-level process supervision that substantially boosts multi-hop reasoning.
tags:
  - "EMNLP 2026"
  - "LLM Agent"
  - "Search Agent"
  - "Process Supervision"
  - "Fact Utility Estimation"
  - "GRPO"
  - "Reinforcement Learning"
content_hash: 6079c9e9709d8252
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/dense_process_supervision_for_search_agents_via_fact_utility_estimation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/dense_process_supervision_for_search_agents_via_fact_utility_estimation/) for clean math rendering, diagrams, and cross-venue search.

# Dense Process Supervision for Search Agents via Fact Utility Estimation

**Conference**: EMNLP 2026  
**Paper**: https://aclanthology.org/2026.emnlp-main.1050/  
**Area**: LLM Agent  
**Keywords**: Search Agent, Process Supervision, Fact Utility Estimation, GRPO, Reinforcement Learning  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/dense_process_supervision_for_search_agents_via_fact_utility_estimation/](https://en.papernotes.org/EMNLP2026/llm_agent/dense_process_supervision_for_search_agents_via_fact_utility_estimation/)  

## TL;DR
To tackle sparse outcome rewards and credit assignment challenges in reinforcement learning for search agents, FactAgent maintains an explicit fact store, estimates the posterior utility of clustered semantic facts across group rollouts via Bayesian inference, and provides dense step-level process supervision that substantially boosts multi-hop reasoning.

## Background & Motivation
Autonomous search agents powered by Large Language Models (LLMs) have demonstrated strong potential in solving knowledge-intensive and multi-hop reasoning tasks by calling external search engines. Reinforcement learning (RL), particularly group relative policy optimization (GRPO), has emerged as the prominent training strategy to align tool use and planning behaviors. However, current search agent training predominantly relies on outcome-based rewards, where the agent receives feedback solely based on the exact match or F1 score of the final answer. Such outcome supervision is not only sparse and delayed, but critically lacks the fine granularity needed to assess intermediate decision steps.

The primary bottleneck of outcome-based supervision lies in severe credit assignment ambiguity. In a multi-turn information-seeking trajectory, arriving at a correct final answer does not imply that every retrieved document or issued query was necessary or relevant; conversely, an incorrect final response does not invalidate all preceding evidence-gathering steps. Standard ReAct frameworks concatenate the raw textual history across turns, causing the context length to expand linearly and obscuring the distinct semantic contributions of individual tool actions. Without a principled mechanism to isolate intermediate contributions, RL policies struggle to identify which actions truly drove success, often leading to redundant searches and exploratory collapse.

To overcome this credit assignment challenge without relying on expensive and potentially biased external reward models, this paper introduces FactAgent, a dense process supervision framework grounded in fact utility estimation. The core premise is that retrieved unstructured observations can be distilled into discrete semantic fact units; although individual facts are rare across sampling rollouts, clustering semantically equivalent facts allows their posterior utilities to be statistically inferred from group-level outcome signals. **Core idea: maintain reasoning history as an explicit structured fact store, infer the posterior utility of semantic fact clusters via Bayesian estimation across group rollouts, and transform these utilities into dense step-level process rewards through potential-based reward shaping with backward credit redistribution under GRPO.**

## Method

### Overall Architecture
FactAgent formulates the multi-turn search agent reasoning task as a Markov Decision Process (MDP) over an explicit fact store. Unlike standard ReAct agents that condition on growing raw interaction text, the agent at step $t$ observes only the user question $Q$, the persistent fact store $F_t$, and the most recent observation $o_t$, ensuring a virtually constant prompt length across turns. The agent's action space consists of three operations: `search` (querying the external retrieval index), `assert` (extracting structured triples from retrieved text and updating the fact store), and `answer` (producing the final concise response and terminating the trajectory). During GRPO training, trajectories within a group are sampled, asserted facts are clustered into equivalence classes, and their relative posterior utilities are computed via Bayesian inference. These utilities are transformed into dense step-wise rewards via potential-based reward shaping (PBRS) and redistributed to credit the preceding search steps, yielding action-level hybrid advantages that guide policy gradient updates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Question Q & Current State"] --> B["Explicit Working Memory: Fact Store & Action Flow"]
    B --> C["Two-Stage Semantic Fact Clustering"]
    C --> D["Bayesian Estimation of Cluster-Level Fact Utility"]
    D --> E["Potential-Based Reward Shaping & Backward Redistribution"]
    E --> F["Action-Level Hybrid Advantage GRPO Policy Update"]
```

### Key Designs

**1. Explicit Working Memory: Fact Store & Action Flow**
To alleviate the context window explosion and information dilution inherent in concatenating raw search snippets, FactAgent maintains an explicit belief state represented by a structured fact store $F_t$. At step $t$, the agent acts based on state $s_t = (Q, o_t, F_t)$. The action space is partitioned into: `search`, which retrieves a new observation $o_t$ that overwrites the previous observation in the prompt; `assert`, where the agent distills unstructured observation text into structured triples $K_t = \{(\text{Subject}, \text{Relation}, \text{Object})\}$ along with a short natural language evidence summary, executing a deterministic update $F_{t+1} = F_t \cup K_t$; and `answer`, which synthesizes the accumulated facts to output a concise answer. The authors formally prove that under the semantic sufficiency assumption, $F_t$ serves as a sufficient statistic of the full history $h_t$ for predicting future observations and rewards, guaranteeing both the Markov property and policy optimality.

**2. Two-Stage Semantic Fact Clustering**
Because language models produce diverse surface forms for the same underlying proposition, raw triple instances are extremely sparse across rollouts (most appear only once in a sampled group), precluding direct statistical estimation. FactAgent aggregates semantically equivalent facts into equivalence clusters $C_k = \{f \mid f \sim f_{\text{rep}}\}$ via a "high-recall, strict-filtering" two-stage strategy. In the first stage, cosine similarity between dense triple embeddings (using E5) is evaluated against a permissive threshold ($\sigma_{\text{sim}} = 0.95$) to capture diverse paraphrases. In the second stage, conservative symbolic rules are enforced: negation consistency (preventing contradictory assertions such as "A is B" and "A is not B" from merging), exact numeric matching (preventing differing dates or quantities from conflating), relation embedding alignment, and a bidirectional subject-object swap test (correctly grouping active and passive formulations like "A founded B" and "B was founded by A"). This ensures reliable statistical strength sharing without spurious semantic collapses.

**3. Bayesian Estimation of Cluster-Level Fact Utility**
Under the GRPO framework with small group sizes (typically $G \in [4, 16]$ rollouts per question), empirical win rates exhibit prohibitive variance. FactAgent models the latent success probability $\theta_k$ of each fact cluster $C_k$ using a conjugate Beta prior $\theta_k \sim \text{Beta}(\epsilon, \epsilon)$ with smoothing parameter $\epsilon > 0$. Given $N(C_k)$ trajectories containing cluster $C_k$ and $S(C_k)$ successful trajectories among them, the posterior mean is computed as $P(C_k) = \frac{S(C_k) + \epsilon}{N(C_k) + 2\epsilon}$. The relative utility is obtained by centering against the empirical group success rate $\bar{P}_{\text{group}}$:
$$V(C_k) = \frac{S(C_k) + \epsilon}{N(C_k) + 2\epsilon} - \frac{1}{G}\sum_{i=1}^G R(\tau_i)$$
A positive relative utility indicates that extracting facts from cluster $C_k$ is strongly correlated with task success over the group baseline, providing an intrinsic step-level advantage proxy directly from rollout statistics without any external judge.

**4. Potential-Based Reward Shaping & Backward Redistribution**
To translate static cluster utilities into step-wise dynamic feedback while preserving policy invariance, FactAgent defines a potential function over partial states: $\Phi(s_t) = \tanh\left(\sum_{C \in U_t} V(C)\right)$, where $U_t$ is the set of unique semantic clusters present in $F_t$. The bounded tanh mapping prevents reward hacking through redundant assertions. The raw step reward is $\Delta\Phi_t = \Phi(s_t) - \Phi(s_{t-1})$. Because asserted facts causally stem from preceding search actions, FactAgent redistributes this reward between the `assert` step $t$ and the causal `search` step $t'$ ($t' < t$) via attribution coefficient $\alpha \in [0, 1]$:
$$r^{\text{proc}}_{t} = (1 - \alpha) \Delta\Phi_t, \quad r^{\text{proc}}_{t'} = \alpha \Delta\Phi_t$$
By default ($\alpha = 0.2$), 80% is awarded to the assertion and 20% is back-propagated to the originating retrieval step. The redistributed process reward is combined with the normalized global outcome advantage as $A^{\text{total}}_{i, j} = A^{\text{outcome}}_i + \Omega \cdot r^{\text{proc}}_{i, j}$, driving action-level GRPO clipping updates.

### Loss & Training
The overall training objective maximizes policy performance across all trajectory actions while penalizing policy divergence via KL regularization:
$$J(\theta) = \mathbb{E}\left[\frac{1}{\sum n_i}\sum_{i=1}^G \sum_{j=1}^{n_i} L^{\text{clip}}_{i, j}(\theta) - \beta D_{\text{KL}}(\pi_\theta(\cdot \mid s_{i, j}) \parallel \pi_{\text{ref}}(\cdot \mid s_{i, j}))\right]$$
Auxiliary step-level penalties are integrated to prevent degenerate agent behaviors: -0.1 for JSON parsing format errors, -0.01 for repetitive duplicate queries, and an empty-store hard penalty that zeros out terminal rewards if the agent answers prematurely without supporting facts. Hyperparameters are set to learning rate $1\times 10^{-5}$, group rollout size $G=6$, temperature 0.7, smoothing $\epsilon=0.5$, attribution $\alpha=0.2$, aggregation weight $\Omega=0.5$, and a maximum budget of 8 interaction turns.

## Key Experimental Results

### Main Results
Evaluated on seven QA benchmarks spanning single-hop (NQ, TriviaQA, PopQA) and multi-hop (HotpotQA, 2WikiMultiHopQA, MuSiQue, Bamboogle) queries using Exact Match (EM). All methods retrieve from the local Wiki-18 corpus (except Zerosearch and ReSearch which access Google Search).

| Backbone & Method | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Weighted Avg EM |
|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-3B-Instruct** | | | | | | | | |
| Naive RAG | 34.8 | 54.4 | 38.7 | 25.5 | 22.6 | 4.7 | 8.0 | 34.4 |
| Search-R1 | 34.1 | 54.5 | 37.8 | 32.4 | 31.9 | 10.3 | 26.4 | 37.7 |
| GiGPO | 42.0 | 59.5 | 42.4 | 36.9 | 37.0 | 12.6 | **64.1** | 42.7 |
| AutoRefine | 43.6 | 59.7 | 44.7 | 40.4 | 38.0 | 16.9 | 33.6 | 44.3 |
| FactAgent (w/o RL) | 22.1 | 41.1 | 20.1 | 26.1 | 23.3 | 4.3 | 18.4 | 25.7 |
| **FactAgent (w/ RL)** | **43.9** | **60.3** | 42.3 | **42.6** | **43.1** | **16.9** | 32.8 | **45.4** |
| **Qwen2.5-7B-Instruct** | | | | | | | | |
| Naive RAG | 34.9 | 58.5 | 39.2 | 29.9 | 23.5 | 5.8 | 20.8 | 36.4 |
| Search-R1 | 39.3 | 61.0 | 39.7 | 37.0 | 41.4 | 14.6 | 36.8 | 43.2 |
| Zerosearch (Web Search) | 43.6 | 65.2 | 48.8 | 34.6 | 35.2 | 18.4 | 27.8 | 45.2 |
| GiGPO | 46.4 | 64.7 | 46.1 | 41.6 | 43.6 | 18.9 | **68.9** | 47.7 |
| ReSearch (Web Search) | 40.9 | 63.7 | 44.6 | 43.5 | 47.6 | 22.3 | 42.4 | 48.0 |
| FactAgent (w/o RL) | 33.0 | 55.1 | 36.7 | 29.2 | 23.8 | 9.1 | 20.8 | 34.9 |
| **FactAgent (w/ RL)** | 46.3 | **69.4** | 46.7 | **44.6** | **51.5** | 19.4 | 44.0 | **51.2** |

### Ablation Study
Component ablation on Qwen2.5-7B-Instruct across seven QA benchmarks (EM metric):

| Configuration Variant | Single-Hop EM | Multi-Hop EM | Overall Avg EM | Description |
|---|---|---|---|---|
| **FactAgent (Full Model)** | **55.5** | **45.8** | **51.2** | Full Bayesian clustering utility & redistribution |
| w/ EM-only clustering | 52.4 | 44.4 | 48.9 (-2.3) | String exact matching only without semantic embedding rules |
| w/o reward redistribution | 50.6 | 38.7 | 45.4 (-5.8) | Process reward credited solely to assert, no back-propagation to search |
| w/o dense process reward | 47.5 | 31.4 | 40.5 (-10.7) | Outcome-only GRPO supervision without step-level signals |

### Key Findings
- **Process supervision is decisive for multi-hop reasoning**: Eliminating dense process supervision collapses multi-hop performance from 45.8 to 31.4 EM (-14.4 points, a 31.4% relative drop), compared to an 8.0-point drop on single-hop tasks. This proves that sparse outcome signals completely fail to guide multi-step exploratory search chains.
- **Credit redistribution to search is critical**: Omitting backward reward assignment to preceding `search` actions causes a 5.8-point drop in overall EM and a 7.1-point drop on multi-hop tasks, confirming that rewarding successful factual assertions must be causally tied to the search queries that retrieved them.
- **Utility mass is highly concentrated**: Empirical analysis reveals that the top-3 ranked fact clusters account for over 93% of the total utility probability mass across benchmarks (97.3% on NQ, 93.6% on HotpotQA, 96.8% on TriviaQA). Successful agent search relies on locating a few pivotal facts rather than broadly accumulating redundant information.
- **Input context efficiency**: At turn 8, FactAgent requires approximately 1,000 input tokens compared to nearly 4,000 tokens for ReAct (a 4x context reduction). Furthermore, semantic clustering adds merely 2.75 seconds per training step, incurring negligible computational overhead.

## Strengths & Insights
- **Intrinsic process rewards without external reward models**: By framing intermediate credit assignment as Bayesian estimation over GRPO group rollouts, FactAgent derives dense, objective step-level rewards directly from terminal outcomes.
- **Causal credit redistribution**: Explicitly bridging the temporal lag between information seeking (`search`) and information distillation (`assert`) encourages the policy to emit queries that actively yield high-utility evidence.
- **Constant-size working memory**: Retaining only distilled factual triples in $F_t$ while overwriting previous observations keeps prompt lengths stable and prevents degradation across long reasoning horizons.

## Limitations & Future Work
- **Increased training GPU memory footprint**: Computing action-level policy gradient updates requires reconstructing step-wise intermediate contexts and activations, consuming more GPU memory than outcome-only GRPO.
- **Sensitivity to clustering quality and rollout diversity**: The accuracy of Bayesian posterior utility depends on the embedding model and rule calibration. In regimes with low rollout diversity, utility estimates can suffer from sample bias.
- **Static benchmark evaluation**: The framework has been validated on static Wikipedia QA benchmarks; extending FactAgent to dynamic, interactive open-web environments and complex toolsets (e.g., GAIA) remains an open direction.

## Related Work
- **vs Search-R1 / ReSearch (Outcome-Only Search Agents)**: Both rely purely on binary outcome rewards in GRPO, leading to ambiguous credit assignment in multi-step reasoning. FactAgent achieves +8.0 EM over Search-R1 on Qwen2.5-7B through explicit fact utility supervision.
- **vs GiGPO (Implicit Trajectory State Clustering)**: GiGPO clusters full intermediate agent states, which suffer from high-dimensional noise in long-context text. FactAgent clusters structured factual triples, yielding cleaner semantic equivalence and sharper credit assignment.
- **vs VinePPO (Per-Step Monte Carlo Branching)**: VinePPO requires branching rollouts at every intermediate step to estimate state values, demanding prohibitive inference budgets. FactAgent derives process rewards directly from standard group rollouts with zero branching overhead.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of structured fact distillation, Bayesian utility inference, and potential-based credit redistribution without external judges.
- Experimental Rigor: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 7 benchmarks, 2 model scales, thorough ablations, context efficiency tracking, and utility distribution analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid motivation, rigorous MDP formulation with theoretical Markov equivalence proofs, and complete implementation specifications.
- Practical Value: ⭐⭐⭐⭐⭐ Offers a highly practical and scalable paradigm for training deep research and search agents under bounded context and computation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Repurposing Synthetic Data for Fine-grained Search Agent Supervision](../../ICLR2026/llm_agent/repurposing_synthetic_data_for_fine-grained_search_agent_supervision.md)

</div>

<!-- RELATED:END -->
