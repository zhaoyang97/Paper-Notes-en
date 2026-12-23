---
title: >-
  [Paper Note] SkillOrchestra: Learning to Route Agents via Skill Transfer
description: >-
  [NeurIPS 2026][LLM Agent][compound AI systems] SkillOrchestra shifts multi-turn agent orchestration away from end-to-end reinforcement learning by discovering and maintaining a reusable Skill Handbook that models fine-grained agent competencies and costs, achieving superior accuracy while cutting training costs by up to 700x and eliminating routing collapse.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "compound AI systems"
  - "agent orchestration"
  - "model routing"
  - "skill transfer"
  - "Pareto optimization"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/skillorchestra_learning_to_route_agents_via_skill_transfer/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/skillorchestra_learning_to_route_agents_via_skill_transfer/) for clean math rendering, diagrams, and cross-venue search.

# SkillOrchestra: Learning to Route Agents via Skill Transfer

**Conference**: NeurIPS 2026  
**arXiv**: [2602.19672](https://arxiv.org/abs/2602.19672)  
**OpenReview**: [https://openreview.net/forum?id=5B5fOqwuhG](https://openreview.net/forum?id=5B5fOqwuhG)  
**Code**: [https://github.com/jiayuww/SkillOrchestra](https://github.com/jiayuww/SkillOrchestra)  
**Area**: LLM Agent  
**Keywords**: compound AI systems, agent orchestration, model routing, skill transfer, Pareto optimization  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/skillorchestra_learning_to_route_agents_via_skill_transfer/](https://en.papernotes.org/NeurIPS2026/llm_agent/skillorchestra_learning_to_route_agents_via_skill_transfer/)  

## TL;DR
SkillOrchestra shifts multi-turn agent orchestration away from end-to-end reinforcement learning by discovering and maintaining a reusable Skill Handbook that models fine-grained agent competencies and costs, achieving superior accuracy while cutting training costs by up to 700x and eliminating routing collapse.

## Background & Motivation
Modern artificial intelligence systems are increasingly built as compound agents that coordinate diverse large language models (LLMs) and tools to tackle multi-step challenges such as deep research and complex reasoning. In these agentic workflows, relying on a single model cannot achieve a globally optimal balance between accuracy and token expenditure; instead, a central orchestrator must dynamically dispatch heterogeneous foundation models and specialized tools across evolving interaction states. However, existing orchestration strategies face a fundamental dilemma. Early model routing paradigms make static, input-level decisions that treat the entire query as a single decision unit, ignoring state-dependent operational shifts. Conversely, recent end-to-end reinforcement learning frameworks (such as Router-R1 and ToolOrchestra) support sequential decision-making but suffer from prohibitive data sampling overhead and poor adaptability when models or tools change.

More critically, RL-trained multi-turn orchestrators frequently suffer from what this paper identifies as "routing collapse": during policy gradient optimization, the sequential policy degenerates into repeatedly selecting a single, largest, and most expensive model (for example, Router-R1 assigns 98% of all calls to LLaMA-3.1-70B), completely subverting the premise of cost-aware multi-model collaboration. The underlying tension stems from directly entangling abstract task requirements, sequential transition dynamics, and specific agent identities within opaque neural network weights without an intermediate capability representation that explicitly characterizes what skills are required and how well each agent performs on them.

To address these limitations, this paper proposes decoupling orchestration knowledge from router parameters and structuring it as a reusable capability knowledge base. **Core idea: reframe multi-turn agent orchestration as mode-aware, skill-grounded decision making guided by an explicit Skill Handbook, which discovers fine-grained competencies from execution traces to enable balanced, cost-aware agent routing without end-to-end RL finetuning.**

## Method

### Overall Architecture
SkillOrchestra formalizes agent orchestration as a multi-turn process where a central orchestrator $\mathcal{O}$ observes the interaction state $s_t$, selects an operational mode $\psi_t \in \Psi$ (e.g., search, code, or answer), and dispatches a valid agent $A_t = (m, \mathcal{T}_A)$ comprising a foundation model $m \in \mathcal{M}$ and tool subset $\mathcal{T}_A \subseteq \mathcal{T}_{\psi_t}$. At the core of the framework lies the Skill Handbook $\mathcal{H}$, organized into three hierarchical levels: mode-level execution insights that govern high-level transitions, a registry of fine-grained skills capturing task capabilities, and agent profiles that record skill-conditioned success estimates and execution cost statistics.

At deployment, rather than directly applying an uncalibrated handbook, the system first performs Pareto validation to extract an induced subgraph $\mathcal{H}_q$ aligned with the orchestrator's reasoning capacity and budget constraints. During each interaction turn, the orchestrator executes state-conditioned mode selection followed by competence-aware agent selection grounded in Bayesian posterior estimates and cost penalties. The end-to-end pipeline is illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["User Query and Interaction State"] --> S1["Pareto-Optimal Handbook Selection<br/>aligning capacity and budget constraints"]
    S1 --> S2["Mode Selection & Skill Extraction<br/>identifying active operational modes and skills"]
    S2 --> S3["Competence-Aware Agent Routing<br/>trading off posterior success and execution cost"]
    S3 --> Out["Agent Trace & Environment Observation"]
```

### Key Designs

**1. Skill Handbook Construction via Contrastive Discovery: Abstracting Explicit Capability Intermediaries**

Unlike black-box policy optimization that updates weights via scalar rewards, SkillOrchestra captures structured diagnostics from execution trajectories. A skill is formalized as $\sigma \triangleq \langle\mathcal{D}, \mathcal{I}\rangle$, containing a natural-language description $\mathcal{D}$ and contextual applicability indicators $\mathcal{I}$. During offline discovery, the system contrasts a successful trajectory $\tau^\psi_+$ with a failed counterpart $\tau^\psi_-$ under the same mode, using an LLM-based discoverer to isolate the capability gap $\mathcal{D}_{\text{diff}}(\tau^\psi_+ \parallel \tau^\psi_-)$ into a reusable skill definition. Each agent's competence on a skill is modeled as a Beta distribution $\phi_{A,\sigma} \sim \text{Beta}(\alpha_{A,\sigma}, \beta_{A,\sigma})$ updated via conjugate Bayesian counts from execution outcomes. To avoid over-fragmentation and redundancy, the handbook undergoes periodic refinement: skills with high internal performance variance across queries are split into finer subskills, while skills with statistically indistinguishable agent competence profiles are merged.

**2. Capacity-Aware Pareto Handbook Selection: Matching Orchestrator Reasoning Boundaries**

Finer skill decompositions do not universally improve downstream performance. Distinguishing subtle subskills (such as symbolic logic verification versus numerical approximation under coding mode) imposes heavy state-inference demands on the orchestrator; lower-capacity orchestrators often misclassify active skills, leading to severe routing errors. In contrast, coarser abstractions (such as generic data processing) provide greater decision robustness for smaller models. SkillOrchestra resolves this tension by formalizing an orchestrator-specific Pareto selection on held-out validation queries $\mathcal{D}_{\text{val}}$:

$$\mathcal{H}_{\text{base}}^{(\mathcal{O})}=\operatorname*{argmax}_{\mathcal{H}\subseteq\mathcal{H}^{*}}\mathbb{E}_{q\sim\mathcal{D}_{\text{val}}}\left[R(\tau_{\mathcal{H}}(q))-\lambda\sum_{t=0}^{|\tau_{\mathcal{H}}(q)|}C(\psi_{t},A_{t})\right]$$

By evaluating complete trajectories under explicit performance-cost trade-offs, this selection produces an induced subgraph $\mathcal{H}_{\text{base}}^{(\mathcal{O})}$ that retains the optimal skill granularity and profile depth matching the target orchestrator $\mathcal{O}$.

**3. Competence-Aware Agent Routing under Cost Penalties: Mitigating Routing Collapse**

At interaction turn $t$, the orchestrator selects the operational mode $\psi_t \sim \pi_{\text{mode}}(\psi \mid s_t; \mathcal{R}_\psi)$ using mode-level metadata $\mathcal{R}_\psi$, and activates the relevant skill subset $\Sigma_t \subseteq \Sigma_{\psi_t}$. Agent routing is then computed by maximizing the posterior competence expectation over active skills while explicitly penalizing mode-conditioned execution cost:

$$A_{t}^{*}=\operatorname*{argmax}_{A\in\mathcal{A}_{\psi_{t}}}\left[\sum_{\sigma\in\Sigma_{t}}w_{t,\sigma}\frac{\alpha_{A,\sigma}}{\alpha_{A,\sigma}+\beta_{A,\sigma}}-\lambda_{c}\cdot\hat{C}_{A}(\psi_{t})\right]$$

Here $w_{t,\sigma}$ denotes normalized skill importance, $\lambda_c$ balances cost sensitivity, and $\hat{C}_A(\psi_t)$ measures average token pricing and step latency. Because cost penalties and competence estimates are explicitly evaluated per step, lighter models are selected when their competence is sufficient for simpler subskills, while expensive large models are invoked strictly when required, directly preventing policy degeneration into routing collapse.

### Loss & Training
SkillOrchestra bypasses end-to-end policy gradient optimization (e.g., PPO or GRPO) entirely. Orchestrator model parameters remain frozen, and the entire training pipeline reduces to sample-efficient knowledge abstraction:
1. **Low-Data Trajectory Gathering**: Only $k < 50$ query traces per dataset are sampled for handbook construction and validation, compared to 14,000 RL episodes required by Router-R1.
2. **Conjugate Posterior Updates**: Beta distribution parameters update additively via $\alpha_{A,\sigma}^{(t+1)} \leftarrow \alpha_{A,\sigma}^{(t)} + \mathbb{I}[\text{success}]$ and $\beta_{A,\sigma}^{(t+1)} \leftarrow \beta_{A,\sigma}^{(t)} + \mathbb{I}[\text{failure}]$ without gradient backpropagation.
3. **Pareto Subgraph Pruning**: Optimal handbook granularity is validated offline on held-out trajectories, ensuring complete decoupling between orchestration knowledge and neural weights.

## Key Experimental Results

### Main Results
In the multi-turn model routing setting (evaluating pure model dispatch across 7 General and Multi-Hop QA benchmarks, evaluated on Exact Match EM % using Qwen2.5-3B as orchestrator):

| Task Category | Benchmark | Best No-Routing (Search-R1) | Best Discriminative (RouterDC / Largest) | RL SOTA (Router-R1) | SkillOrchestra (Ours) | SkillOrchestra+ (Ours) |
|---|---|---|---|---|---|---|
| General QA | Natural Questions (NQ) | 32.8 | 30.0 | 38.8 | **54.2** | 54.8 |
| General QA | TriviaQA | 51.0 | 59.2 | 70.6 | 71.6 | **80.2** |
| General QA | PopQA | 32.4 | 36.2 | 38.4 | 42.6 | **48.8** |
| Multi-Hop QA | HotpotQA | 23.6 | 26.8 | 35.2 | 39.0 | **44.2** |
| Multi-Hop QA | 2WikiMultiHopQA | 27.8 | 27.4 | 43.4 | 48.0 | **49.6** |
| Multi-Hop QA | Musique | 9.0 | 10.8 | 13.8 | 18.2 | **20.6** |
| Multi-Hop QA | Bamboogle | 27.2 | 50.4 | 51.2 | 58.4 | **63.2** |
| **Average** | **Avg. EM across 7 QA** | 29.1 | 33.8 | 41.6 | **47.4 (+5.8)** | **51.6 (+10.0)** |

In full agent orchestration on the FRAMES benchmark (coordinating WebSearch, LocalSearch, Python sandbox execution, and answer generation over 50 turns with Qwen3-8B):

| System / Orchestrator Backbone | Orchestration Paradigm | Accuracy (%) | System Cost (USD $) | Performance-Cost Assessment |
|---|---|---|---|---|
| ToolOrchestra (Qwen3-8B) | End-to-end RL (GRPO) | 76.3 | $92.7 | Suffers from routing collapse and training burden |
| GPT-5 | Proprietary monolithic agent | 74.6 | $120.4 | Limited by tool invocation hallucinations |
| Claude Opus 4.5 | Proprietary monolithic agent | 77.9 | $758.1 | High accuracy but prohibitive invocation cost |
| Gemini 3 Pro | Proprietary monolithic agent | 78.9 | $1729.3 | Substantial cumulative cost over long contexts |
| **SkillOrchestra (Qwen3-8B)** | **Skill Handbook Orchestration (Ours)** | **84.3** | **$72.7** | **Highest accuracy (+8.0%) at lowest total cost (-21.6%)** |

### Ablation Study
Ablation analysis on 100 randomly sampled FRAMES agentic tasks evaluating the contribution of handbook components (Qwen3-8B orchestrator):

| Configuration | Skill Discovery (Disc) | Refinement (Ref) | Selection (Sel) | Fine-Grained (FG) | Accuracy (%) | Cost ($) | Ablation Takeaway |
|---|---|---|---|---|---|---|---|
| No Handbook (No HB) | No | No | No | No | 71.0 | 122.9 | Blind invocation of expensive models |
| No Refinement & Selection | Yes | No | No | Yes | 79.0 | 5.5 | Uncurated skills provide basic guidance |
| No Selection | Yes | Yes | No | Yes | 79.3 | 3.4 | Subtle skill misclassification by orchestrator |
| Coarse Skills Only (No FG) | Yes | Yes | Yes | No | 80.4 | 15.1 | Lacks specialization, causing redundant calls |
| **Full System** | **Yes** | **Yes** | **Yes** | **Yes** | **85.0** | **9.3** | **Dominates the Pareto-optimal frontier** |

### Key Findings
- **Elimination of Routing Collapse**: Router-R1 collapses to calling LLaMA-3.1-70B for 98.02% of all invocations, rendering its model pool obsolete. In contrast, SkillOrchestra distributes calls according to competence: Mixtral-8x22B (44.53%), Qwen2.5-7B (25.99%), LLaMA-3.1-70B (15.38%), and Qwen2.5-3B (11.50%), while enabling the orchestrator to resolve simple sub-steps directly.
- **700x and 300x Training Cost Reductions**: By learning from fewer than 50 traces per domain rather than massive RL exploration runs, SkillOrchestra slashes training costs by 700x versus Router-R1 and 300x versus ToolOrchestra.
- **Backbone-Agnostic Zero-Shot Transferability**: A Skill Handbook discovered on Qwen2.5-3B transfers directly to other orchestrator backbones without retraining, boosting Qwen2.5-3B (40.7% to 56.1%), Qwen2.5-7B (35.7% to 60.0%), Llama3.1-8B (35.5% to 58.0%), Mistral-7B (36.5% to 59.8%), and Mixtral-8x22B (46.5% to 61.3%).

## Highlights & Insights
- **Shifting Policy Optimization to Structured Experience Accumulation**: Instead of baking routing heuristics into model weights, SkillOrchestra externalizes capabilities into a modular handbook. Integrating a new model only requires profiling its performance against existing skills without expensive RL retraining.
- **Granularity-Capacity Alignment Principle**: More detailed skills do not necessarily produce better routing. The paper establishes that skill granularity must be matched to the orchestrator's discriminatory capacity via Pareto validation.
- **Mathematically Grounded Cost Constraints**: By accounting for actual token output length and step-level pricing within the scoring function, the framework avoids false economies where cheap per-token models run excessively long reasoning chains.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: Skill discovery relies on high-end LLM reflection (e.g., GPT-5) over execution differences; errors in diagnostic reflection can inject noisy skill definitions. Furthermore, competence profiles assume relatively stationary performance, potentially lagging behind transient tool API failures.
- **Extended Limitations**: As the registry of discovered skills expands across domains, runtime prompt overhead for handbook retrieval increases. In addition, the operational mode abstraction is currently tailored to search, code, and answer routines, requiring further validation on continuous physical control or open-world robotic domains.
- **Future Directions**: Developing dense vector retrieval for scaling to thousands of skills and incorporating streaming online Bayesian updates to adapt to real-time agent degradation.

## Related Work & Insights
- **vs Router-R1 (Zhang et al., 2025a)**: Router-R1 optimizes multi-turn routing via PPO on 14k samples but collapses to invoking a 70B model for 98% of turns; SkillOrchestra uses Bayesian competence tracking to eliminate collapse and delivers +5.8 EM gain with 700x lower training cost.
- **vs ToolOrchestra (Su et al., 2025)**: ToolOrchestra requires end-to-end GRPO finetuning for combined tool and model dispatch; SkillOrchestra keeps weights frozen, outperforming ToolOrchestra by +8.0% accuracy with 21.6% lower inference cost while transferring across backbones without retraining.
- **vs Discriminative Routers (RouteLLM, RouterDC, GraphRouter)**: Static query-level routers cannot handle intermediate state transitions or tool choices; SkillOrchestra decomposes multi-turn execution into state-aware operational modes and skill-grounded agent routing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Replaces black-box RL routing with an elegant, interpretable Skill Handbook framework]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive evaluations across 10 benchmarks analyzing routing collapse, cost, and zero-shot transfer]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous formalization, clear motivation, and strong narrative flow]
- Value: ⭐⭐⭐⭐⭐ [Highly practical paradigm for building scalable, modular, and cost-effective compound AI systems]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)
- [\[NeurIPS 2026\] Defense-as-Skill: Evolving Runtime Guard Skill for Skill-Augmented Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/defense_as_skill_evolving_runtime_guard_skill_for_skill_augmented_agents/)
- [\[NeurIPS 2026\] Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents](skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents.md)
- [\[NeurIPS 2026\] From History to State: Constant-Context Skill Learning for LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/from_history_to_state_constant_context_skill_learning_for_llm_agents/)
- [\[NeurIPS 2026\] Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries](group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries.md)

</div>

<!-- RELATED:END -->
