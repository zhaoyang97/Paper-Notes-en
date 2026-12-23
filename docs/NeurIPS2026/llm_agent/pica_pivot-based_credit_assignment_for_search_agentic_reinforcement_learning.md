---
title: >-
  [Paper Note] PiCA: Pivot-Based Credit Assignment for Search Agentic Reinforcement Learning
description: >-
  [NeurIPS 2026][LLM Agent][Search Agent] Introduces PiCA, a potential-based reward shaping framework that credits search agent steps via cumulative success gain, boosting multi-hop QA by up to 15.2%.
tags:
  - NeurIPS 2026
  - "LLM Agent"
  - Search Agent
  - Reinforcement Learning
  - Credit Assignment
date: 2026-10-31
content_hash: 9a7b6c5d4e3f2a1b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/pica_pivot-based_credit_assignment_for_search_agentic_reinforcement_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/pica_pivot-based_credit_assignment_for_search_agentic_reinforcement_learning/) for clean math rendering, diagrams, and cross-venue search.

# PiCA: Pivot-Based Credit Assignment for Search Agentic Reinforcement Learning

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09287](https://arxiv.org/abs/2605.09287)  
**OpenReview**: [https://openreview.net/forum?id=4CNCefRkpK](https://openreview.net/forum?id=4CNCefRkpK)  
**Code**: [https://github.com/novdream/PiCA](https://github.com/novdream/PiCA)  
**Area**: LLM Agent  
**Keywords**: Search Agent, Reinforcement Learning, Credit Assignment, Potential-Based Reward Shaping (PBRS), Multi-Hop QA  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/pica_pivot-based_credit_assignment_for_search_agentic_reinforcement_learning/](https://en.papernotes.org/NeurIPS2026/llm_agent/pica_pivot-based_credit_assignment_for_search_agentic_reinforcement_learning/)  

## TL;DR
PiCA addresses reward sparsity, isolated credit assignment, and distributional shift in search agent reinforcement learning by modeling trajectories as cumulative success gains under potential-based reward shaping, establishing new state-of-the-art results across seven QA benchmarks.

## Background & Motivation
Large Language Model (LLM)-based search agents have significantly advanced the frontier of knowledge-intensive tasks, such as multi-hop question answering and open-domain information seeking, by autonomously alternating between reasoning and calling external retrieval tools. Reinforcement learning (RL) has emerged as the dominant post-training paradigm for eliciting such adaptive search behaviors. However, in long-horizon interactions, RL agents suffer from severe credit assignment challenges: models struggle to distinguish which intermediate reasoning turns or search actions actually drive success, leading to misattributed rewards for redundant queries or flawed intermediate conclusions.

Existing search agent RL methods suffer from three core limitations: (1) Sparse rewards, where outcome-only supervision (e.g., final answer accuracy) provides uniform feedback over entire trajectories, mistakenly rewarding wrong or redundant intermediate turns; (2) Isolated credit assignment, where recent step-level rewards evaluate each turn independently in isolation, ignoring the historical trajectory dependencies inherent to knowledge-intensive Markov Decision Processes (MDPs); and (3) Distributional shift, where intermediate steps are forcibly concatenated with ground-truth data to estimate answer likelihoods, producing prompt structures absent from natural model rollouts and yielding biased feedback.

Recognizing that intermediate steps in multi-hop search are rarely fatal (agents can self-correct across turns) while acquiring key evidence marks distinct progress milestones, this work reformulates credit assignment around cumulative success progress. **Core idea: Grounded in Potential-Based Reward Shaping (PBRS), PiCA models search trajectories as history-dependent success probability growth, identifying pivot steps as information peaks to assign dense, trajectory-aware, and distribution-consistent process rewards.**

## Method

### Overall Architecture
The PiCA pipeline comprises two sequential stages: (1) training a specialized PiCA process reward model (PRM) on pivot-annotated trajectory data, and (2) performing policy optimization using Proximal Policy Optimization (PPO) guided by the frozen PiCA reward model, dynamic efficiency penalties, and verifiable task outcome rewards.

The search agent interacts with an external environment under an MDP $\mathcal{M}=(\mathcal{S}, \mathcal{A}, \mathcal{P}, r, \gamma)$. At turn $t$, state $s_t=(q, \tau_{\le t-1})$ contains query $q$ and past turns. The agent policy $\pi_\theta$ generates an action $a_t = \texttt{<think>}\texttt{<search>}$, and the search engine returns observation $o_t = \texttt{<information>}$, forming interaction turn $\tau_t = a_t \oplus o_t$. To ensure gradients propagate only through policy decisions, a token-level mask $I(y_t)=0$ isolates retrieved tokens from model-generated tokens. The frozen PiCA model computes relative success gains $g(t)$ for intermediate actions, which are integrated with step penalties and answer accuracy rewards into the PPO training objective.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query q and State s_t"] --> B["Policy Generates Action a_t<br/>&lt;think&gt; + &lt;search&gt;"]
    B --> C["Search Engine Returns<br/>Observation o_t (&lt;information&gt;)"]
    C --> D["Token Mask I(y_t)<br/>Isolate Retrieval Gradients"]
    D --> E["Relative Success Gain Estimation<br/>Compute g(t) = Δf(t) / f(t-1)"]
    E --> F["Potential-Based Reward Shaping<br/>r_t = log(1 + g(t))"]
    F --> G["Dynamic Step Efficiency Penalty<br/>Suppress Length Hacking"]
    G --> H["Integrate Outcome Reward and GAE<br/>Optimize Policy via PPO"]
```

### Key Designs

**1. Relative Success Gain Estimation: Quantifying marginal contributions to final success**

Rather than evaluating actions in isolation, PiCA formulates the search trajectory as the evolution of success probability toward a correct solution. Let $f(t) = P(l=1 \mid s_t, a_t)$ denote the probability that the final trajectory succeeds ($l=1$) given historical state $s_t$ and action $a_t$. The prior difficulty given only query $q$ is $f(0) = P(l=1 \mid q)$, and the trajectory converges deterministically to $f(T) \in \{0, 1\}$. To quantify the information gain provided by the new interaction step, PiCA defines the relative success gain $g(t)$ relative to prior turns:

$$g(t) = \frac{f(t) - f(t-1)}{f(t-1)} = \frac{\Delta f(t)}{f(t-1)}$$

Here, $g(t) > 0$ indicates a productive step advancing state knowledge toward the correct answer, whereas $g(t) < 0$ flags error accumulation or noise distraction. Success probability decomposes as a cumulative product over trajectory history $f(t) = f(0) \prod_{k=1}^t (1 + g(k))$, binding credit assignment to sequential dependencies.

**2. Potential-Based Reward Shaping: Mapping sequential probabilities to dense step rewards**

To convert evolving probabilities into a mathematically sound dense RL reward, PiCA builds on Potential-Based Reward Shaping (PBRS). Defining potential $\Phi(s_t) \equiv \log f(t)$, the shaped reward for transitioning from $s_{t-1}$ to $s_t$ satisfies $r_t \equiv R(s_{t-1}, a_{t-1}, s_t) + \gamma \Phi(s_t) - \Phi(s_{t-1})$. With zero intermediate environmental rewards ($R=0$) and discount factor $\gamma=1$, the step reward simplifies to the log relative success gain:

$$r_t = \Phi(s_t) - \Phi(s_{t-1}) = \log\left(\frac{f(t)}{f(t-1)}\right) = \log(1 + g(t))$$

Because PBRS guarantees policy invariance, this formulation provides dense turn-level feedback while ensuring the optimal policy matches that of the true underlying task objective.

**3. Dual-Level Supervision Objective: Combining explicit pivot steps with implicit outcome training**

The PiCA reward model is trained using a composite loss over dataset $\mathcal{D}$. An offline collection contains trajectories with verified pivot steps $\mathcal{D}_p$, where an action successfully provides a golden sub-query and corresponding sub-answer. Step-level explicit loss $\mathcal{L}_{\text{gold}}$ forces pivot steps to yield positive progress ($g_t > 0$):

$$\mathcal{L}_{\text{gold}} = -\sum_{L \in \mathcal{D}} \sum_{t \in \mathcal{D}_p} \log(g_t)$$

Non-pivot steps are not arbitrarily penalized (preserving room for agent self-correction); instead, trajectory outcome labels $l \in \{0, 1\}$ provide implicit supervision $\mathcal{L}_{\text{final}}$ over $f(T)$ using binary cross-entropy: $\mathcal{L}_{\text{final}} = -\log f(T)$ if $l=1$ else $-\log(1 - f(T))$. The combined objective $\mathcal{L} = \frac{1}{|\mathcal{D}|} \sum_{\mathcal{D}} (\mathcal{L}_{\text{final}} + \lambda_g \cdot \mathcal{L}_{\text{gold}})$ jointly trains the reward model.

**4. Dynamic Step Efficiency Penalty: Mitigating reward hacking in iterative search**

Unconstrained dense step rewards risk incentivizing agents to execute redundant search loops purely to accumulate positive turn rewards. To prevent reward hacking, PiCA introduces an exponential penalty when the search trajectory reaches turn $t \ge 3$:

$$r_{step, t} = \begin{cases} \text{PiCA}(s_t, a_t), & \text{if } t < 3 \\ \text{PiCA}(s_t, a_t) - \lambda \cdot \alpha^{(t-3)}, & \text{if } t \ge 3 \end{cases}$$

where $\alpha \in [1, 1.5]$ is the growth factor and $\lambda \in [0, 0.5]$ is the base penalty. This mechanism permits initial exploratory retrieval while penalizing dragging trajectories, preventing the performance collapse observed when agents exploit length hacking.

### Loss & Training
During policy optimization, the return at turn $t$ is $R_t = r_{step, t}$ for $t < T$ and $R_t = r_{step, T} + r_{\text{out}}$ at terminal turn $T$, where $r_{\text{out}}$ combines format compliance and answer F1 score. Turn advantage $A_t = R_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$ is propagated backwards using discounted cumulative advantage $\tilde{A}_t = \sum_{l=0}^{T-t} (\gamma \lambda)^l A_{t+l}$. Setting token advantage to $\tilde{A}_{(j)} = \tilde{A}_t$ for token $j$ generated in turn $t$, the policy $\pi_\theta$ is trained with masked PPO:

$$\mathcal{J}_{\text{PiCA}}(\theta) = \mathbb{E}_{q, y} \left[ \frac{1}{\sum I(y_j)} \sum_{j=1}^{|y|} I(y_j) \cdot \min\left( r_j(\theta) \tilde{A}_{(j)}, \text{clip}(r_j(\theta), 1-\epsilon, 1+\epsilon) \tilde{A}_{(j)} \right) \right]$$

with clipping ratio $\epsilon=0.2$, KL penalty coefficient $\beta=0.001$, and token mask $I(y_j)=1$ exclusively on agent-generated reasoning and search tokens.

## Key Experimental Results

### Main Results
Evaluation spans seven QA benchmarks, comprising in-domain tasks (NQ, HotpotQA) and out-of-domain multi-hop tasks (TriviaQA, PopQA, 2WikiMultiHopQA, MuSiQue, Bamboogle). Table 1 presents Exact Match (EM) scores using Qwen2.5-3B-Instruct and Qwen2.5-7B-Instruct backbones.

| Model & Method | NQ (In) | HotpotQA (In) | TriviaQA (Out) | PopQA (Out) | 2Wiki (Out) | MuSiQue (Out) | Bamboogle (Out) | Avg EM |
|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-3B** | | | | | | | | |
| RAG | 0.348 | 0.251 | 0.544 | 0.387 | 0.221 | 0.051 | 0.076 | 0.283 |
| Search-o1 | 0.238 | 0.240 | 0.472 | 0.262 | 0.207 | 0.045 | 0.316 | 0.254 |
| Search-R1 | 0.341 | 0.324 | 0.545 | 0.378 | 0.319 | 0.103 | 0.264 | 0.325 |
| ZeroSearch | 0.414 | 0.267 | 0.574 | 0.448 | 0.239 | 0.088 | 0.193 | 0.318 |
| TIPS | 0.435 | 0.314 | 0.588 | 0.428 | 0.293 | 0.087 | 0.208 | 0.336 |
| **PiCA (Ours)** | **0.426** | **0.400** | **0.612** | **0.417** | **0.408** | **0.160** | **0.347** | **0.396** |
| **Qwen2.5-7B** | | | | | | | | |
| RAG | 0.349 | 0.287 | 0.585 | 0.392 | 0.231 | 0.061 | 0.214 | 0.283 |
| Search-R1 | 0.393 | 0.370 | 0.610 | 0.397 | 0.401 | 0.146 | 0.368 | 0.385 |
| ZeroSearch | 0.436 | 0.325 | 0.618 | **0.515** | 0.309 | 0.120 | 0.267 | 0.370 |
| TIPS | 0.434 | 0.421 | 0.640 | 0.450 | **0.430** | 0.170 | 0.368 | 0.417 |
| **PiCA (Ours)** | **0.460** | **0.424** | **0.641** | 0.442 | 0.401 | **0.197** | **0.419** | **0.426** |

### Ablation Study
Table 2 details the cross-model generalization of PiCA compared to outcome-only PPO baselines, and outlines the necessity of individual reward components for stable optimization.

| Model / Reward Config | EM | EM Gain | F1 | F1 Gain | Optimization Stability / Behavior |
|---|---|---|---|---|---|
| **Model Generalization** | | | | | |
| Qwen2.5-3B-Instruct (PiCA) | 39.6 | +15.1% | 48.1 | +13.7% | Marked relative gain on lightweight agent |
| Qwen3-4B-Instruct-2507 (PiCA) | 45.0 | +6.6% | 54.3 | +4.1% | Consistent gains on stronger base models |
| Qwen2.5-7B-Instruct (PiCA) | 42.6 | +12.1% | 51.2 | +12.9% | Solid improvements on multi-hop benchmarks |
| Llama3.1-8B-Instruct (PiCA) | 40.2 | +34.0% | 48.5 | +29.1% | Exceptional transfer across model families |
| **Reward Composition (3B)** | | | | | |
| Outcome-only (w/ F1) | ~34.0 | Baseline | ~41.0 | Baseline | Slow convergence due to sparse credit assignment |
| Outcome + penalty (w/ F1 + penalty) | Fast early | Collapses @ 100 | Fast early | Collapses @ 100 | Induces length hacking, prematurely halting search |
| Full PiCA (w/ F1 + penalty + PiCA) | **39.6** | Robust | **48.1** | Robust | Balances exploration and length, preventing collapse |

### Key Findings
- **Substantial gains on multi-hop reasoning**: On the most challenging compositional reasoning benchmarks, MuSiQue (0.160 vs TIPS 0.087) and Bamboogle (0.347 vs TIPS 0.208), PiCA achieves large performance margins, confirming that history-aware credit assignment reliably reinforces crucial intermediate discovery steps.
- **Countering length hacking via dense rewards**: While step penalties accelerate early training, relying on penalties alone causes agents to truncate trajectories and collapse after 100 optimization steps. PiCA's positive progress rewards offset penalties for necessary search steps, keeping trajectory lengths stable.
- **Pivot step reward separation**: Reward distribution analysis shows that PiCA distinctly separates pivot steps from non-pivot steps (peaking at 0.8 vs 0.45). In long-horizon DeepSearch scenarios, pivot step frequency remains high even at turn 7 (82.5%), reflecting sustained re-planning capabilities.

## Highlights & Insights
- **Theoretically grounded PBRS credit assignment**: Using Potential-Based Reward Shaping to ground log relative success gains ensures that the policy's optimal solution remains strictly invariant to intermediate reward shaping.
- **Soft constraints for non-pivot steps**: By avoiding binary penalization of non-pivot steps and utilizing trajectory-level cross-entropy loss, PiCA respects the agent's ability to self-correct during multi-turn exploration.
- **Distribution-consistent process feedback**: Evaluating trajectory progress autoregressively without concatenating external ground-truth labels avoids the distributional shift common in prior dense reward models.

## Limitations & Future Work
- **Reliance on sub-query and sub-answer annotations**: Constructing pivot step training datasets requires multi-hop QA instances with explicit sub-questions and golden sub-answers (e.g., MuSiQue), limiting automated synthesis in unstructured web search tasks.
- **Computational overhead during RL training**: Executing reward model inference and multi-turn retrieval for every generated rollout incurs notable compute demands during PPO training.
- **Future directions**: Investigating self-supervised mutual information or counterfactual rollout methods to detect pivot milestones without explicit sub-question labels.

## Related Work & Insights
- **vs StepSearch**: StepSearch guides retrieval with step-wise rewards but assesses steps in isolation; PiCA evaluates marginal progress conditioned on the full historical context.
- **vs TIPS**: TIPS estimates information potential by appending answers, triggering distribution shift; PiCA preserves natural generation distributions and achieves substantial gains in complex multi-hop QA.
- **vs Search-R1**: Search-R1 relies purely on end-to-end outcome supervision; PiCA injects dense, pivot-aware guidance, improving sample efficiency and preventing path divergence.

## Rating
- Novelty: ⭐⭐⭐⭐☆ [Elegant derivation of trajectory-conditioned relative success gains through PBRS for search agents]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across seven QA benchmarks, multiple model scales (3B/4B/7B/8B), web search settings, and detailed reward dynamics]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical derivations, precise problem formulation, and complete experimental narrative]
- Value: ⭐⭐⭐⭐⭐ [Provides a solid theoretical and empirical benchmark for credit assignment in agentic search reinforcement learning]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Meta-learning three-factor plasticity rules for structured credit assignment with sparse feedback](../../NeurIPS2025/others/meta-learning_three-factor_plasticity_rules_for_structured_credit_assignment_wit.md)
- [\[NeurIPS 2026\] TriSearch: Learning to Optimize Triangulations via Bistellar Flips](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/trisearch_learning_to_optimize_triangulations_via_biste/)
- [\[NeurIPS 2026\] RoutingBench: Can Agentic Routing Analysis Scale to Production Datacenter Networks?](https://en.papernotes.org/NeurIPS2026/others/routingbench_can_agentic_routing_analysis_scale_to_production_datacenter_network/)
- [\[NeurIPS 2026\] Verifiable Environments Are LEGO Bricks: Recursive Composition for Reasoning Generalization](https://en.papernotes.org/NeurIPS2026/llm_reasoning/verifiable_environments_are_lego_bricks_recursive_composition_of_tasks_for_multi/)
- [\[CVPR 2026\] BuildingGPT: Auto-Regressive Building Wireframe Reconstruction Model with Reinforcement Learning](https://en.papernotes.org/CVPR2026/others/buildinggpt_auto-regressive_building_wireframe_reconstruction_model_with_reinfor/)

</div>

<!-- RELATED:END -->
