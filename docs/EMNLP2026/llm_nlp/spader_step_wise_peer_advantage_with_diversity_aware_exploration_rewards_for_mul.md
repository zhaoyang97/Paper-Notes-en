---
title: >-
  [Paper Note] SPADER: Step-wise Peer Advantage with Diversity-Aware Exploration Rewards for Multi-Answer Question Answering
description: >-
  [EMNLP 2026][LLM (Other)][Multi-Answer QA] To tackle premature stopping on head entities and inaccurate credit assignment in multi-hop search for Multi-Answer QA, SPADER introduces a critic-free Step-wise Peer Advantage (SPA) mechanism alongside a dual-axis exploration reward combining horizontal information gain and vertical novelty premium, substantially boosting sustained exploration and long-tail answer recall.
tags:
  - "EMNLP 2026"
  - "LLM (Other)"
  - "Multi-Answer QA"
  - "Reinforcement Learning"
  - "Step-Level Credit Assignment"
  - "Exploration Reward"
  - "Tool-Augmented Agent"
content_hash: be4333cc79c246d2
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_nlp/spader_step_wise_peer_advantage_with_diversity_aware_exploration_rewards_for_mul/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_nlp/spader_step_wise_peer_advantage_with_diversity_aware_exploration_rewards_for_mul/) for clean math rendering, diagrams, and cross-venue search.

# SPADER: Step-wise Peer Advantage with Diversity-Aware Exploration Rewards for Multi-Answer Question Answering

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.894/)  
**Code**: [https://github.com/KhanCold/spader](https://github.com/KhanCold/spader)  
**Area**: LLM (Other)  
**Keywords**: Multi-Answer QA, Reinforcement Learning, Step-Level Credit Assignment, Exploration Reward, Tool-Augmented Agent  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_nlp/spader_step_wise_peer_advantage_with_diversity_aware_exploration_rewards_for_mul/](https://en.papernotes.org/EMNLP2026/llm_nlp/spader_step_wise_peer_advantage_with_diversity_aware_exploration_rewards_for_mul/)  

## TL;DR
To tackle premature stopping on head entities and inaccurate credit assignment in multi-hop search for Multi-Answer QA, SPADER introduces a critic-free Step-wise Peer Advantage (SPA) mechanism alongside a dual-axis exploration reward combining horizontal information gain and vertical novelty premium, substantially boosting sustained exploration and long-tail answer recall.

## Background & Motivation
With large language models increasingly deployed as autonomous agents interacting with external retrieval tools, open-domain question answering has evolved from static single-turn retrieval-augmented generation (RAG) into multi-step sequential reasoning loops. In these workflows, an agent iteratively formulates queries, inspects retrieved snippets, updates its belief state, and decides when to terminate. However, the vast majority of agentic reinforcement learning (RL) frameworks have been developed for single-answer tasks such as math word problems or factual QA. In contrast, many real-world information needs are inherently coverage-oriented, requiring systems to retrieve an exhaustive set of valid answers—a paradigm known as Multi-Answer QA. For example, answering "List global launch sites with successful orbital launches in 2021" requires an agent not to stop prematurely after gathering prominent sites like Kennedy Space Center or Jiuquan, but to continuously explore until uncovering long-tail, less salient entities like PSCA or Kourou.

In such extended exploration trajectories, existing RL algorithms face two fundamental bottlenecks. First, long-horizon search makes credit assignment notoriously difficult. Over extended interaction sequences composed of fruitful, redundant, and irrelevant queries, identifying exactly which search step meaningfully expanded answer coverage is challenging. Traditional actor-critic algorithms like PPO suffer from severe value estimation error compounding over long horizons, leading to high training instability and prohibitive compute costs. Conversely, recent critic-free algorithms like GRPO enhance optimization stability but compute only a single scalar advantage aggregated across the whole trajectory, resulting in coarse credit assignment that fails to isolate step-wise contributions. Meanwhile, step-level supervision methods rely on external process reward models (PRMs) or expensive human annotations, limiting their generalizability. Second, prevailing reward formulations are fundamentally misaligned with the coverage-oriented objective of Multi-Answer QA. Traditional F1- or accuracy-based rewards treat all correct entities equally. Once an agent retrieves a few easily accessible head entities, the marginal reward for discovering obscure entities is insufficient to offset the compounding transition and search costs, prompting the policy to converge to a premature exit.

To resolve these tensions, the core angle of attack is to ground step-wise policy feedback on parallel rollout comparisons without parameterized critics, while explicitly linking exploration rewards to entity rarity across the trajectory cohort. **Core idea: introduce a critic-free Step-wise Peer Advantage (SPA) that aligns parallel trajectories by decision steps to estimate relative advantages from peer future return distributions, coupled with a dual-axis exploration reward balancing base information gain and group-level novelty premium to drive sustained exploration of long-tail answers.**

## Method

### Overall Architecture
SPADER formulates tool-augmented Multi-Answer QA as a Markov Decision Process (MDP). At each interaction step $t$, the agent receives the query and interaction history state $s_t$, and selects an action from $\mathcal{A} = \{a_{\text{search}}, a_{\text{answer}}\}$. Executing a search action generates a query, retrieves external document passages, and transitions the agent to $s_{t+1}$ without terminating. Executing the terminal answer action emits the final entity set $E_{\text{final}}$ and transitions the trajectory into an absorbing state. During training, the policy samples a group of parallel trajectories for the same prompt. Each step is evaluated using the dual-axis exploration reward, while final predictions receive a terminal reward. Trajectories are then aligned by decision step to compute empirical future return baselines and derive step-wise peer advantages, which finally optimize the policy via a step-wise GRPO objective.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query & State<br/>Prompt + Accumulated History"] --> B["Parallel Trajectory Sampling<br/>Group of G rollouts generated"]
    B --> C["Dual-Axis Exploration Reward<br/>Info Gain + Novelty Premium - Tool Cost"]
    C --> D["Decision Step Alignment & Masking<br/>Align at step t and pad terminated rollouts"]
    D --> E["Step-wise Peer Advantage SPA<br/>Standardized empirical future return baseline"]
    E --> F["Step-wise GRPO Policy Optimization<br/>Clipped importance sampling + KL penalty"]
```

### Key Designs

**1. Dual-Axis Exploration Reward: Balancing Fundamental Utility with Rare Entity Incentives**  
Standard reward schemes treat every correct answer uniformly, giving agents no incentive to endure tool costs for long-tail discoveries. SPADER decouples the step-level search reward into two orthogonal axes: horizontal information gain ($U_{\text{gain}}$) and vertical novelty premium ($U_{\text{novelty}}$). For each newly discovered valid ground-truth entity $e \in E_{\text{new}, t}^{(i)}$ extracted from tool observations at step $t$ in trajectory $i$, the entity reward is formulated as:
$$R_{\text{ent}}(e) = \alpha \cdot U_{\text{gain}}(e) + \beta \cdot U_{\text{novelty}}(e)$$
where $U_{\text{gain}}(e) = 1$ provides a constant baseline reward for any newly retrieved valid entity. The vertical novelty premium implements a dynamic dilution penalty across the parallel rollout group $\mathcal{T}$: defining $N(e, \mathcal{T}) = \sum_{j=1}^G \mathbb{I}(e \in \tau_j)$ as the number of trajectories that retrieve entity $e$, the novelty term is set to $U_{\text{novelty}}(e) = 1 / N(e, \mathcal{T})$. When an entity is easily captured by all peer trajectories ($N \approx G$), its novelty premium vanishes, yielding only base utility $\alpha$. Conversely, when a rare long-tail entity is discovered by a single trajectory ($N = 1$), it achieves the maximum reward $\alpha + \beta$. The total step reward is normalized by the ground-truth set size $|E_{\text{GT}}|$ and penalized by a fixed tool cost $\text{Cost}(a_t)$, preventing unproductive query loops while maintaining stable gradient bounds.

**2. Step-wise Peer Advantage (SPA): Critic-Free Step-Level Credit Assignment**  
To overcome the compounding value estimation errors of critic networks and the coarseness of trajectory-level GRPO advantages, SPA introduces a step-aligned empirical baseline. For an action at step $t$ in trajectory $i$, its cumulative discounted future return is $G_t^{(i)} = \sum_{k=0}^{L_i - t} \gamma^k r_{t+k}^{(i)}$. Because trajectories under the same prompt share the identical step budget at step $t$, aligning them at the same decision step establishes a budget-conditioned reference distribution. Terminated trajectories are padded to the group maximum length $L_{\text{max}}^{(\text{Group})}$ with future returns of 0, governed by a validity mask $M_t^{(i)} = \mathbb{I}(t \le L_i)$ that cuts off invalid gradients. The step-wise advantage is calculated as:
$$\hat{A}_t^{(i)} = \frac{G_t^{(i)} - \mu_t}{\sigma_t} \cdot M_t^{(i)}$$
where $\mu_t$ and $\sigma_t$ are the empirical mean and standard deviation of future returns across the active group at step $t$. This formulation requires no parameterized critic network or external evaluator, reliably isolating the local advantage of each individual search action against peers under identical interaction budgets.

**3. Terminal Settlement and Step-Wise GRPO Optimization**  
When the agent executes the terminal action `aanswer` to output the final entity set $E_{\text{final}}^{(i)}$, a global evaluation reward is assigned: an invalid JSON format incurs a penalty of $-1$, while a valid format receives the macro $F1(E_{\text{final}}^{(i)}, E_{\text{GT}})$ score. This terminal evaluation closes the interaction loop, providing a natural stopping criterion when expected novelty gains no longer outweigh cumulative search costs. Policy updates are performed by summing clipped surrogate objectives over all active steps across the trajectory group, constrained by a KL divergence penalty relative to the reference policy to prevent policy collapse during long-horizon search.

### A Worked Example
Consider a query on municipalities located in Luzerne County, Pennsylvania (ground truth contains 75 entities spanning cities, boroughs, and townships):
- **Baseline Agent (ReAct)**: At Step 1, it queries a general list and captures 7 prominent entities (e.g., Wilkes-Barre, Pittston). Lacking incentives for further exploration, it halts immediately at Step 2 with an answer action, achieving a recall of 0.03 and F1 of 0.05.
- **SPADER Agent**:
    - *Step 1*: Launches initial search, retrieves predominantly township entities, receives base gain and diluted novelty rewards, and identifies administrative sub-types in the observation;
    - *Step 2*: Formulates targeted sub-type queries ("cities in Luzerne County", "boroughs in Luzerne County"), extracting unique entities like Conyngham, Jeddo, and Foster Township that few peers found, triggering top-tier novelty premiums;
    - *Step 3*: Executes an inventory sweep across remaining townships, expanding its accumulated valid entity pool to 42 entities despite noisier snippets;
    - *Step 4*: Recognizes diminishing information gain, stops search, and outputs 42 predicted entities, achieving an F1 of 0.24 and recall of 0.19.

### Loss & Training
The framework is implemented using Verl and SGLang on 8 NVIDIA A100 GPUs. Training is conducted on 12,000 instances (6,000 from QAMPARI, 2,000 each from Mintaka, WebQSP, and QUEST) for 1 epoch (375 steps, global batch size 32). Hyper-parameters include group size $G = 16$, discount factor $\gamma = 0.9$, KL penalty $\beta_{\text{KL}} = 0.001$, search tool cost 0.01, horizontal gain weight $\alpha = 1.0$, and vertical novelty weight $\beta = 4.0$. Optimization uses AdamW with a learning rate of $1\times 10^{-5}$ and a 0.05 linear warmup ratio.

## Key Experimental Results

### Main Results
SPADER is evaluated against prompting methods (RAG, ReAct), outcome-supervised RL (PPO, GRPO), and step-level supervision baselines (R3-RAG, StepSearch) across four Multi-Answer QA benchmarks. All results are macro-averaged Precision (P), Recall (R), and F1:

| Backbone | Method | QAMPARI (P / R / F1) | Mintaka (P / R / F1) | WebQSP (P / R / F1) | QUEST (P / R / F1) |
|---|---|---|---|---|---|
| **Llama3.1-8B** | RAG | 0.336 / 0.118 / 0.157 | 0.330 / 0.425 / 0.355 | 0.289 / 0.304 / 0.268 | 0.129 / 0.066 / 0.075 |
| | ReAct | 0.388 / 0.202 / 0.241 | 0.409 / 0.481 / 0.424 | 0.323 / 0.313 / 0.286 | 0.151 / 0.070 / 0.082 |
| | PPO | 0.353 / 0.253 / 0.268 | 0.610 / 0.595 / 0.600 | 0.325 / 0.368 / 0.329 | 0.192 / 0.108 / 0.126 |
| | GRPO | 0.233 / 0.180 / 0.187 | 0.540 / 0.527 / 0.527 | 0.349 / 0.374 / 0.352 | 0.104 / 0.052 / 0.059 |
| | R3-RAG | 0.386 / 0.290 / 0.303 | 0.617 / 0.630 / 0.607 | 0.452 / 0.413 / 0.403 | 0.169 / 0.117 / 0.121 |
| | StepSearch | 0.418 / 0.258 / 0.304 | 0.639 / 0.612 / 0.618 | 0.499 / 0.387 / 0.403 | 0.181 / 0.104 / 0.124 |
| | **SPADER (Ours)** | **0.458 / 0.340 / 0.348** | **0.642 / 0.644 / 0.625** | **0.503 / 0.453 / 0.438** | **0.194 / 0.126 / 0.131** |
| **Qwen3-8B** | RAG | 0.181 / 0.119 / 0.128 | 0.297 / 0.448 / 0.325 | 0.314 / 0.284 / 0.273 | 0.154 / 0.065 / 0.078 |
| | ReAct | 0.419 / 0.173 / 0.218 | 0.384 / 0.466 / 0.404 | 0.344 / 0.351 / 0.318 | 0.158 / 0.077 / 0.090 |
| | PPO | 0.410 / 0.256 / 0.279 | 0.573 / 0.546 / 0.550 | 0.380 / 0.340 / 0.336 | 0.176 / 0.100 / 0.109 |
| | GRPO | 0.423 / 0.182 / 0.226 | 0.528 / 0.497 / 0.504 | 0.339 / 0.290 / 0.290 | 0.167 / 0.092 / 0.104 |
| | R3-RAG | 0.417 / 0.254 / 0.276 | 0.587 / 0.559 / 0.563 | 0.385 / 0.343 / 0.338 | 0.185 / 0.105 / 0.114 |
| | StepSearch | 0.429 / 0.304 / 0.317 | 0.585 / 0.562 / 0.565 | 0.377 / 0.340 / 0.333 | 0.194 / 0.119 / 0.126 |
| | **SPADER (Ours)** | **0.474 / 0.312 / 0.343** | **0.625 / 0.626 / 0.611** | **0.423 / 0.409 / 0.388** | **0.233 / 0.109 / 0.127** |

### Ablation Study
Component-wise ablations conducted on Qwen3-8B highlight the indispensability of each module (reported in F1):

| Config | QAMPARI F1 | Mintaka F1 | WebQSP F1 | QUEST F1 | Note |
|---|---|---|---|---|---|
| **SPADER (Full)** | **0.343** | **0.611** | **0.388** | **0.127** | Full model with best overall performance |
| w/o SPA | 0.285 | 0.569 | 0.336 | 0.117 | Trajectory-level baseline only; F1 drops across all datasets |
| w/o Novelty Premium (NP) | 0.239 | 0.373 | 0.256 | 0.083 | Removes rarity scaling ($\beta=0$); severe collapse to head entities |
| w/o Info Gain (IG) | 0.266 | 0.364 | 0.359 | 0.094 | Removes base gain ($\alpha=0$); induces action drift and poor stopping |

Sensitivity analysis on the novelty weight $\beta \in \{0, 1, 4, 8\}$ (with $\alpha=1.0$) demonstrates that $\beta=0$ yields poor F1 (0.239 on QAMPARI). Performance peaks at $\beta=4$ (0.343), and slightly softens at $\beta=8$ (0.336), confirming that excessive novelty pressure can over-bias exploration toward irrelevant rare noise.

### Key Findings
- **Novelty premium is the primary driver against premature halting**: Removing the novelty premium leads to the most severe degradation across all datasets (e.g., plunging Mintaka F1 from 0.611 to 0.373), proving that standard uniform rewards cause agents to stop after head entities.
- **Novelty without base gain causes search action drift**: Dropping information gain causes search drift, where queries mutate lexically over dozens of calls without yielding new entities (e.g., 34 calls yielding only 5 entities). Both axes of the exploration reward are strictly required.
- **Balanced search efficiency and coverage**: In terms of average search calls per valid entity retrieved, GRPO is wasteful (4.44 calls/entity) with low recall; ReAct and PPO appear efficient (2.29–2.58 calls/entity) only because they terminate early on head entities; SPADER achieves a balanced 2.80 calls/entity while uncovering substantially more distinct entities over extended turns.

## Highlights & Insights
- **Critic-free step-aligned empirical advantage**: Aligning parallel rollouts strictly by interaction step budget establishes a localized baseline via Monte Carlo future returns, completely avoiding value network instability in long-horizon reasoning.
- **Cohort-frequency-derived unsupervised rarity**: Using the group frequency $N(e, \mathcal{T})$ of newly discovered entities dynamically mirrors entity discovery difficulty on the fly, eliminating the need for pre-computed entity frequency dictionaries.
- **Transferable dual-axis exploration paradigm**: The horizontal information gain plus vertical novelty dilution structure offers a general recipe for agent exploration tasks beyond QA, such as code repository navigation and multi-hop fact verification.

## Limitations & Future Work
- **Offline Wikipedia evaluation**: The experiments rely on an offline Wikipedia 2021 BM25 and dense reranker setup, which does not fully capture the latency, dynamic updates, and extreme noise of live web environments.
- **Exact-string matching reliance**: Step-level reward extraction relies on normalized exact string matching, which can produce false negatives when entities appear as acronyms, aliases, or paraphrased mentions.
- **Backbone scale constraint**: Empirical validation is focused on 8B-parameter open-source models; exploring how SPADER scales with 70B+ models or native reasoning models (e.g., o1/R1) remains an open challenge.

## Related Work & Insights
- **vs PPO / GRPO**: PPO suffers from value network divergence over long search horizons; GRPO provides only coarse trajectory-level advantages. SPADER achieves fine-grained step-level credit assignment without requiring any critic.
- **vs StepSearch / R3-RAG**: Existing step-supervision agents rely heavily on externally trained process reward models or step-level heuristics. SPADER derives adaptive step-level baselines directly from intra-group peer trajectories.
- **vs GiGPO / SALT**: Graph-based step-level RL frameworks demand strict state matching across trajectories, which is impractical in open-domain search due to noisy retrieved snippets. SPADER circumvents this by aligning strictly on decision steps.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant combination of step-aligned peer baselines and cohort-frequency novelty rewards.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough evaluation across 4 Multi-Answer benchmarks, 2 backbones, comprehensive ablations, and temporal dynamics.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorously formulated, concise, and backed by illuminating qualitative case studies.
- Value: ⭐⭐⭐⭐⭐ Provides an effective and scalable RL framework for coverage-oriented tool-augmented reasoning agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2025\] RISE: Reasoning Enhancement via Iterative Self-Exploration in Multi-hop Question Answering](../../ACL2025/llm_reasoning/rise_reasoning_enhancement_via_iterative_self-exploration_in_multi-hop_question_.md)

</div>

<!-- RELATED:END -->
