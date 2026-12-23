---
title: >-
  [Paper Note] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents
description: >-
  [NeurIPS 2026][LLM Agent][MemSkill] This paper proposes MemSkill, reframing static agent memory operations into a learnable and evolvable shared skill bank. With an RL-trained controller performing Top-K skill selection, a single-pass LLM executor, and an LLM designer mining hard cases to evolve skills, MemSkill achieves superior performance on long-context conversations and embodied tasks.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Agent Memory"
  - "Memory Skills"
  - "Self-Evolving Agents"
  - "Reinforcement Learning"
content_hash: 7d21776f16490f41
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/memskill_learning_and_evolving_memory_skills_for_self_evolving_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/memskill_learning_and_evolving_memory_skills_for_self_evolving_agents/) for clean math rendering, diagrams, and cross-venue search.

# MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2602.02474](https://arxiv.org/abs/2602.02474)  
**OpenReview**: [https://openreview.net/forum?id=3R1dZaZmxU](https://openreview.net/forum?id=3R1dZaZmxU)  
**Code**: [https://github.com/ViktorAxelsen/MemSkill](https://github.com/ViktorAxelsen/MemSkill)  
**Area**: LLM Agent  
**Keywords**: agent memory, memory skills, self-evolving agents, reinforcement learning, skill evolution  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/memskill_learning_and_evolving_memory_skills_for_self_evolving_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/memskill_learning_and_evolving_memory_skills_for_self_evolving_agents/)  

## TL;DR

MemSkill reframes static agent memory operations into a learnable and evolvable skill bank, where an RL controller dynamically selects relevant Top-K skills for single-pass memory updates by an LLM executor, while an LLM designer periodically analyzes hard-case failures to refine and expand skills, significantly improving conversational and embodied agent benchmarks.

## Background & Motivation

As Large Language Model (LLM) agents are increasingly deployed in longer and open-ended interactive environments, managing ever-expanding interaction traces is critical for preserving past experience and maintaining behavioural coherence. Existing agent memory systems predominantly rely on static, handcrafted operation primitives—such as basic insertion, modification, deletion, or skipping—coupled with rigid heuristic rules dictating when and how to update memory entries. Such designs bake in brittle human assumptions, struggling to adapt across diverse interaction dynamics and scaling poorly as context histories grow.

The core tension lies in the mismatch between dynamic real-world task demands and static memory procedures: while conversational dialogues require anchoring nuanced temporal references and activity progressions, embodied decision-making and tool-use environments demand tracking physical constraints, affordances, and spatial object states. Existing frameworks routinely interleave handcrafted heuristics with turn-level LLM extraction calls, which not only introduces heavy computational overhead and error accumulation across turns, but also fails to capture semantic associations spanning longer textual spans. Consequently, agents require an adaptive mechanism capable of acquiring and continuously evolving memory management routines directly from interaction signals.

This paper addresses the bottleneck by treating memory construction itself as the application of structured, reusable "memory skills." **Core idea: reframe agent memory operations into a shared, evolvable skill bank, where an RL-trained controller dynamically selects Top-K context-relevant skills for an LLM executor to construct memories in a single span-level pass, while an LLM designer periodically diagnoses hard-case failures to evolve and expand the skill set, establishing a dual closed-loop self-evolution paradigm.**

## Method

### Overall Architecture

MemSkill is designed to decouple the dual processes of learning to use memory skills and evolving the skill bank itself. To prevent entanglement between trajectory-specific interaction data and reusable meta-level management knowledge, the system maintains two separate stores: a **Trace-specific Memory Bank** that houses memories for an individual interaction history, and a **Shared Skill Bank** that retains modular, domain-agnostic memory skills accessible across all traces.

Operationally, the framework processes long interaction sequences sequentially at the span level using fixed-length token windows. For each text span, a lightweight Controller evaluates the current context alongside retrieved existing memories to score candidate skills and select an ordered Top-$K$ subset. A frozen LLM Executor then conditions on these selected skill specifications, the current span, and retrieved memories to generate structured memory updates in a single pass. During training, the controller's selection policy is optimized via reinforcement learning (PPO) driven by downstream task rewards, while challenging query-centric failures are logged into a sliding hard-case buffer for periodic review by an LLM Designer, which refines existing skills and discovers new ones.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long Interaction Trace Partitioning<br/>Fixed Token Span xt"] --> B["Adaptive Controller Top-K Skill Selection<br/>Dynamic Scoring over Span & Retrieved Memory"]
    B --> C["Skill-Conditioned Executor Single-Pass Update<br/>LLM Generates Updates to Trace Memory Bank"]
    C --> D["Downstream Task Evaluation & Reward Signal<br/>Joint Without-Replacement Top-K PPO Optimization"]
    D --> E["Hard-Case Mining & Two-Stage Skill Evolution<br/>Clustered Failures Guide Designer Skill Expansion"]
    E -->|Continuous Skill Bank Evolution| B
```

### Key Designs

**1. Adaptive Controller Top-K Skill Selection: Scalable Scoring for an Evolving Skill Bank**  
Traditional reinforcement learning agents deploy fixed-dimensional categorical action heads that immediately break whenever the action space changes size or structure. To seamlessly handle an evolving skill bank of variable size $|\mathcal{S}_t|$, the controller employs a shared dual-tower representation scheme. At each span step $t$, the context representation $h_t = f_{\theta}^{\mathrm{ctx}}([e(x_t); \bar{m}_t])$ is constructed by concatenating the fixed embedding of current text span $x_t$ with the average embedding $\bar{m}_t$ of retrieved memories $M_t$. Each candidate skill $s_i$ is mapped via its concise semantic description to $u_i = f_{\theta}^{\mathrm{skill}}(e(\mathrm{desc}(s_i)))$. A trainable scoring MLP then computes pairwise affinity scores $z_{t,i} = f_{\theta}^{\mathrm{score}}([h_t; u_i])$. The controller applies Gumbel-Top-$K$ sampling without replacement to draw an ordered subset of actions $A_t = (a_{t,1}, \dots, a_{t,K})$, allowing the policy to remain expressive, adaptive, and structurally decoupled from the total number of skills.

**2. Skill-Conditioned Executor Single-Pass Update: Span-Level Memory Consolidation**  
Conventional pipelines interleave multi-turn rule-based heuristics with repetitive LLM prompts, leading to high latency and fragmented memory stores. MemSkill replaces turn-by-turn processing with span-level consolidation executed in a single LLM call. The executor prompt simultaneously provides the current span text $x_t$, relevant retrieved memories $M_t$, and the explicit guidance specifications of the selected Top-$K$ skills. The executor synthesizes these multiple operational guidelines concurrently—resolving factual conflicts, pruning stale details, and formatting new semantic entries—to produce structured outputs that directly update the trace memory bank. This reduces redundant inference passes while preserving contextual relationships across conversational turns.

**3. Without-Replacement Top-K Joint Policy PPO: Task-Driven Policy Optimization**  
Because the controller selects an ordered set of Top-$K$ skills without replacement rather than a single discrete action, naive policy gradient formulation leads to biased policy optimization. MemSkill derives the exact joint probability distribution under sequential sampling without replacement:
$$
\pi_{\theta}(A_t \mid h_t) = \prod_{j=1}^{K} \frac{p_{\theta}(a_{t,j} \mid h_t)}{1 - \sum_{\ell < j} p_{\theta}(a_{t,\ell} \mid h_t)}
$$
This joint log-likelihood is embedded into a clipped Proximal Policy Optimization (PPO) objective with importance sampling ratios. Upon processing an entire trace, downstream task metrics (such as QA F1 scores or environment success rates) provide the terminal scalar reward $R$. Generalized Advantage Estimation (GAE) distributes credit back across the controller's span-level decisions, combined with categorical entropy regularization to prevent premature policy collapse.

**4. Hard-Case Mining & Two-Stage Skill Evolution: Closed-Loop Self-Evolution**  
To advance beyond the minimal initial four canonical operations (Insert, Update, Delete, Skip), an LLM Designer periodically audits systematic failures. The framework maintains a sliding-window buffer tracking evaluation queries paired with their predictions, ground truth, and failure counts $c(q)$, assigning each a difficulty score $d(q) = (1 - r(q)) \cdot c(q)$. Representative hard cases are sampled across semantic clusters to ensure diverse coverage. The designer then executes a two-stage evolution: first diagnosing structural deficiencies in existing memory behaviors, and second synthesizing concrete revisions or novel skill templates. To guarantee learning stability, the system tracks a smoothed tail-reward metric $\bar{r}_{\text{tail}}$ to trigger snapshot rollback if a modification regresses, while temporarily injecting a decaying logit exploration bonus $\delta_q$ over 50 steps to incentivize the controller to adopt newly introduced skills.

## Key Experimental Results

### Main Results

MemSkill is thoroughly evaluated across long-context conversational benchmarks (LoCoMo, LongMemEval), cross-distribution document-level reasoning (HotpotQA), and interactive embodied decision-making (ALFWorld). Evaluation metrics include F1 score and LLM-Judge (L-J) score for conversational tasks, alongside Success Rate (SR) and average execution steps (#Stps) for embodied tasks. The table below presents primary results using LLaMA-3.3-70B-Instruct as the backbone:

| Benchmark / Dataset | Metric | MemSkill (Ours) | Best Baseline (MemoryOS / A-MEM / CoN) | Gain / Relative Delta |
|---|---|---|---|---|
| LoCoMo (Dialogue) | F1 / L-J | **44.21** / **53.82** | 41.39 / 49.71 (A-MEM) | +2.82 F1 / +4.11 L-J |
| LongMemEval (Transfer) | F1 / L-J | **31.12** / **60.89** | 30.78 / 56.44 (CoN) | +0.34 F1 / +4.45 L-J |
| Conversational Average | L-J Avg. | **57.36** | 49.08 (CoN) | **+8.28** |
| ALFWorld Seen (Embodied) | SR / #Stps $\downarrow$ | **77.14%** / **18.91** | 75.00% / 19.15 (CoN) | +2.14% SR / -0.24 steps |
| ALFWorld Unseen (Embodied) | SR / #Stps $\downarrow$ | **83.58%** / **16.63** | 81.34% / 17.15 (Mem0) | +2.24% SR / -0.52 steps |
| ALFWorld Average | SR Avg. | **80.36%** | 77.82% (Mem0) | **+2.54%** |

In zero-shot cross-model transfer evaluations where skills learned on LLaMA are applied to Qwen3-Next-80B-A3B-Instruct without retraining, MemSkill maintains a substantial lead, scoring 54.14 on LoCoMo and 60.40 on LongMemEval (outperforming CoN's 47.51 by +12.89 points), while achieving an 81.29% average success rate on ALFWorld. In HotpotQA transfer under distribution shifts across 50, 100, and 200 concatenated documents, MemSkill consistently widens its margin over MemoryOS and A-MEM as context length increases.

### Ablation Study

To isolate the individual contributions of policy learning and skill evolution, the authors conduct systematic ablations on LoCoMo across both base models, evaluated via LLM-Judge (L-J):

| Configuration Variant | LLaMA-3.3 (L-J) | Qwen3-Next (L-J) | Mechanism & Findings |
|---|---|---|---|
| **MemSkill (Full Model)** | **53.82** | **54.14** | Complete closed-loop RL controller and designer evolution |
| **w/o Ctrl (Random Selection)** | 48.43 | 42.84 | Random skill selection degrades performance by 5.39 / 11.30 points |
| **w/o Des (Static Skills)** | 46.50 | 36.15 | Restricting to the 4 initial primitives drops score drastically by 7.32 / 17.99 points |
| **Refine-only (No New Skills)** | 47.45 | 48.88 | Polishing existing skills without expansion is insufficient for complex tasks |

In computational cost profiling on LoCoMo, span-level processing with Span Size = 512 achieves an optimal quality-efficiency frontier: it requires only 249K input tokens, 18K output tokens, and 215 LLM calls, drastically outperforming MemoryOS (1,288 calls) and A-MEM (1,548 calls) while achieving superior memory fidelity.

### Key Findings

- **Skill evolution constitutes the primary performance driver**: Ablating the designer (w/o Des) triggers the sharpest degradation (up to -17.99 points on Qwen), demonstrating that static, human-crafted primitives inherently bottleneck long-context adaptation.
- **Domain-specific memory patterns emerge automatically**: Inspection of evolved skills reveals that LoCoMo naturally derives skills focusing on relative temporal offsets and personal event timelines, whereas ALFWorld synthesizes operational skills emphasizing action preconditions, object state transitions, and spatial affordances.
- **Span-level batching amortizes runtime overhead**: Processing text at 512-token spans avoids the fine-grained fragmentation of turn-level operations, reducing API calls by over 70% without sacrificing recall accuracy.

## Highlights & Insights

- **Abstracting memory operations into an open, evolvable skill space**: Rather than treating memory updates as fixed imperative functions, MemSkill formalizes memory behaviors as modular, inspectable, and expandable natural language skills.
- **Principled without-replacement Top-K policy gradient**: By formulating the exact joint probability of Gumbel-Top-$K$ sampling within PPO, the framework provides a mathematically grounded RL recipe for subset action selection with an adaptive logit exploration boost.
- **Robust transfer across backbones and modalities**: Skills evolved on a single dialogue corpus transfer effectively to disparate model architectures (Qwen), multi-document reasoning (HotpotQA), and embodied environments without architectural tuning.

## Limitations & Future Work

- **Author-admitted limitations**: The empirical scope is centered on standard academic benchmarks; practical deployments must integrate privacy governance, data erasure guarantees, compliance auditing, and role-based memory access control.
- **In-depth observations**: The designer relies on offline batched clustering of hard cases; adapting this process to real-time streaming environments with continuous distribution drift requires more lightweight, on-the-fly reflection mechanisms.
- **Future trajectories**: Combining textual skill descriptions with parametric memory compression (e.g., latent KV-cache management) and investigating multi-agent collaborative memory skill exchange offer promising research avenues.

## Related Work & Insights

- **vs. MemoryBank / A-MEM / MemoryOS**: Prior pipelines design intricate, hand-crafted modules and fixed operational workflows; MemSkill relaxes these hard-coded assumptions by allowing memory extraction routines to evolve dynamically based on empirical task failures.
- **vs. Memory-R1 / Mem-$\alpha$**: Earlier RL-based memory approaches optimize selection policies over a fixed, closed action space; MemSkill simultaneously learns the selection policy and evolves the action space itself via hard-case reflection.
- **vs. ExpeL / SkillWeaver**: While experiential agents focus on acquiring task-level execution skills and environment actions, MemSkill operates at the meta-cognitive infrastructure layer, demonstrating that memory management routines can self-evolve similarly to tool-use skills.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Formulating memory management as an evolving skill bank is an elegant, highly original paradigm shift.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-domain evaluations, cross-model transfer, and detailed ablation/cost frontiers.
- Writing Quality: ⭐⭐⭐⭐⭐ Precise mathematical formulations, coherent motivation, and crystal-clear presentation.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational blueprint for autonomous, self-improving memory architectures in long-horizon LLM agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://en.papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[NeurIPS 2026\] SkillOpt: Executive Strategy for Self-Evolving Agent Skills](skillopt_executive_strategy_for_self-evolving_agent_skills.md)
- [\[NeurIPS 2026\] EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective.md)
- [\[ICLR 2026\] MemGen: Weaving Generative Latent Memory for Self-Evolving Agents](../../ICLR2026/llm_agent/memgen_weaving_generative_latent_memory_for_self-evolving_agents.md)

</div>

<!-- RELATED:END -->
