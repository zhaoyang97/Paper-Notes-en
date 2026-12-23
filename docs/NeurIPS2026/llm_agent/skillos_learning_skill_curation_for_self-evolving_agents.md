---
title: >-
  [Paper Note] SkillOS: Learning Skill Curation for Self-Evolving Agents
description: >-
  [NeurIPS 2026][LLM Agent][Skill Curation] SkillOS decouples self-evolving agents into a frozen executor and a trainable skill curator optimized via GRPO on grouped task streams to master OS-like skill editing.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Skill Curation
  - Self-Evolving Agents
  - Reinforcement Learning
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/skillos_learning_skill_curation_for_self-evolving_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/skillos_learning_skill_curation_for_self-evolving_agents/) for clean math rendering, diagrams, and cross-venue search.

# SkillOS: Learning Skill Curation for Self-Evolving Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06614](https://arxiv.org/abs/2605.06614)  
**OpenReview**: [https://openreview.net/forum?id=ace71RDhko](https://openreview.net/forum?id=ace71RDhko)  
**Code**: [https://github.com/google-research/google-research](https://github.com/google-research/google-research)  
**Area**: LLM Agent  
**Keywords**: Embodied Agents, Skill Curation, Self-Evolving, Reinforcement Learning, GRPO  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/skillos_learning_skill_curation_for_self-evolving_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/skillos_learning_skill_curation_for_self-evolving_agents/)  

## TL;DR
Addressing the one-off problem-solving limitation of agents in streaming tasks, SkillOS decouples the system into a frozen executor and a trainable skill curator optimized via GRPO on skill-dependent task streams, enabling autonomous, OS-like management of Markdown skill libraries.

## Background & Motivation
When deployed on streaming sequential tasks, current large language model agents operate predominantly under a one-off execution paradigm. Once a trajectory concludes, the interaction context is discarded, forcing the agent to restart exploratory reasoning from scratch for subsequent problems rather than accumulating reusable wisdom like human experts. Procedural memory—specifically in the form of modular, executable skills—offers an ideal substrate for agent lifelong self-evolution. However, distilling high-quality, generalizable lessons from complex, noisy interaction traces and continuously curating them within an external repository remains the central bottleneck.

Existing skill management approaches face a persistent dilemma. Human-curated skill repositories (such as Anthropic Skills) require immense engineering effort and fail to scale across the open-ended distribution of real-world tasks. Conversely, prompting- and heuristic-based methods (such as MemP or ReasoningBank) prescribe rigid memory manipulation rules that lack direct grounding in downstream execution outcomes, leaving them unable to adapt to what the executor actually needs. Furthermore, recent reinforcement learning attempts either restrict themselves to teaching agents how to invoke existing skills or optimize local skill insertion across short task streams, offering minimal supervision for complex, long-horizon lifecycle operations such as revising outdated workflows or purging counterproductive routines.

The fundamental tension stems from the delayed and indirect nature of curation supervision: the true utility of an extracted skill can only be evaluated through the success or failure of subsequent related tasks. **The core idea of this paper is to decouple the system into a frozen executor and a trainable skill curator, construct training instances as skill-dependent grouped task streams, and optimize the curator under GRPO with composite rewards that translate delayed downstream execution success, operation validity, semantic quality, and memory compression into dense learning signals for OS-style skill file management.**

## Method

### Overall Architecture
SkillOS tackles streaming task sequences $\mathcal{D} = \{x_1, x_2, \dots, x_T\}$ via a modular multi-agent formulation. The system comprises three principal entities: an external skill repository (SkillRepo), a frozen agent executor ($\pi_{\mathcal{L}}$), and a trainable skill curator ($\pi_{\mathcal{S}}$). At each step, the executor retrieves relevant skills from the repository via BM25 to guide task execution. Upon trajectory completion, the curator examines the execution history along with self-judged correctness and emits OS-style function calls to modify the repository via insert, update, or delete operations. The curator policy is optimized via GRPO while the executor remains frozen, ensuring cross-backbone modularity and plug-and-play adaptability.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Streaming Task Stream"] --> B["Skill-Dependent Task Grouping<br/>Two-stage construction of prerequisite-grounded task clusters"]
    B --> C["Executor Retrieval & Task Execution<br/>Frozen executor retrieves skills via BM25 and interacts"]
    C --> D["Curator Emits File Operations<br/>Inspects trajectory to invoke Insert/Update/Delete"]
    D --> E["SkillRepo State Evolution<br/>Maintains Markdown files with YAML frontmatter"]
    E -->|Closed-loop downstream evaluation| C
    E --> F["Composite Reward Feedback & GRPO<br/>Multi-objective rewards optimize curator policy"]
```

### Key Designs

**1. Skill-Dependent Task Grouping: Grounding Long-Term Utility in Sequential Task Streams**

The primary hurdle in learning skill curation is severe signal sparsity: if successive tasks share no underlying structure, skills derived from past interactions will never be exercised by subsequent queries. To ensure curation decisions receive immediate empirical feedback in genuine downstream environments, SkillOS introduces a two-stage task grouping pipeline. In the first stage, tasks are annotated with latent attribute tuples $Z_i = (T_i, S_i, C_i, R_i, P_i)$ spanning topics, required skills, underlying mathematical concepts, heuristic strategies, and common pitfalls. In the second stage, candidate successors are filtered through soft-Jaccard semantic matching ($\text{SJ}_{\tau}$) and dependency gates requiring shared foundational concepts and reasoning machinery ($m_{\tau}(C_s, C_t) \ge \kappa_C$ and $m_{\tau}(R_s, R_t) + m_{\tau}(P_s, P_t) \ge 1$), paired with a progression check guaranteeing new conceptual coverage and non-decreasing difficulty. By grouping interrelated tasks into coherent streams $G = (x_1, \dots, x_{|G|})$, skills synthesized on earlier instances are directly evaluated by their downstream utility on subsequent problems.

**2. OS-Style File I/O Curation Interface: Structured Markdown for Interpretable and Composable Skills**

SkillOS structures the skill repository as a collection of standardized Markdown files conforming to the Anthropic SKILL.md specification. Each skill encapsulates two components: YAML frontmatter specifying the skill identifier and activation conditions, and Markdown instructions outlining procedural workflows, operational constraints, and recovery heuristics. Rather than updating neural weights, the curator $\pi_{\mathcal{S}}$ manipulates the repository through structured tool calls: `insert_skill` crystallizes newly discovered successful patterns into modular entries; `update_skill` refines boundary conditions or appends error-recovery branches to existing files; and `delete_skill` purges redundant or misleading items. This file-system abstraction converts unrestricted context management into discrete, auditable operating-system actions, preventing context bloat and catastrophic memory degradation.

**3. Multi-Objective Composite Reward Attribution: Decoupling Task Success from Curation Quality**

Relying solely on final task outcomes provides an overly coarse signal that often drives the curator toward degenerate verbatim trajectory memorization. SkillOS addresses credit assignment by combining four decoupled reward terms into a composite scalar:
$$r = r^{\text{task}} + \lambda_f r^{\text{fc}} + \lambda_u r^{\text{cnt}} + \lambda_c r^{\text{comp}}$$
Specifically, the task outcome reward $r^{\text{task}} = \frac{1}{|G|-1} \sum_{i=2}^{|G|} \mathbbm{1}(\xi_i)$ evaluates average downstream success starting from the second task, discarding the uninformative first step where the repository is empty and isolating genuine skill transfer. The function call reward $r^{\text{fc}}$ penalizes syntactically invalid operations, enforcing strict adherence to API specifications. The content quality reward $r^{\text{cnt}}$ leverages an external LLM judge (Qwen3-32B) to assess whether curated skills are semantically coherent and generalizable. Finally, the compression reward $r^{\text{comp}} = \frac{1}{|G|} \sum_{i=1}^{|G|} \left(1 - \frac{|\mathcal{S}_i|}{|\chi_i|}\right)$ penalizes repository expansion relative to trajectory context length, strongly discouraging raw trace regurgitation and compelling the curator to distill compact, reusable abstractions.

### A Worked Example
Consider the ALFWorld embodied task "examine a CD under the desklamp." With an initially empty SkillRepo, the frozen executor explores containers indiscriminately due to a lack of grounded relational priors, exhausting its action budget and failing.
The skill curator $\pi_{\mathcal{S}}$ inspects the failed trajectory and invokes `insert_skill` to register `lamp_under_search.md`, whose YAML triggers whenever an instruction refers to searching beneath illumination fixtures, specifying in prose that the agent should first locate the table surface near the lamp before searching enclosed bins.
In a subsequent related task ("examine the watch under the desklamp"), the executor retrieves this skill via BM25, bypasses extraneous drawers, and successfully inspects the target in 4 steps. The curator then issues `update_skill` to broaden the rule into a generalized "illumination-associated search protocol," demonstrating an autonomous transition from local error patching to abstract meta-strategy synthesis.

### Loss & Training
The curator is trained using Grouped Reward Policy Optimization (GRPO). For each task group $G$, the curator policy $\pi_{\mathcal{S}}$ generates $N$ independent rollout sequences of curation decisions. Within each rollout, the frozen executor interacts with the environment conditioned on the evolving skill repository $\mathcal{S}_i$. Advantages are calculated across rollouts as $A^n = r^n - \frac{1}{N} \sum_{n'=1}^N r^{n'}$, and the policy parameters are optimized via a clipped surrogate objective:
$$\mathcal{L} = \mathbb{E}_n \left[ \min\left(\rho^n A^n, \text{clip}(\rho^n, 1-\epsilon, 1+\epsilon) A^n\right) \right]$$
where $\rho^n = \frac{\pi_{\mathcal{S}}(c^n \mid \chi)}{\pi_{\theta_{\text{old}}}(c^n \mid \chi)}$ represents the importance sampling ratio. The KL divergence penalty is omitted to encourage broad exploratory behavior over the combinatorial space of file operations. Both curator and executor are initialized with Qwen3-8B and trained across 16 NVIDIA H100 GPUs using the verl reinforcement learning framework.

## Key Experimental Results

### Main Results
Evaluation spans multi-turn interactive environments (ALFWorld and WebShop) alongside challenging single-turn mathematical and scientific reasoning benchmarks (AIME24, AIME25, GPQA-Diamond), measuring both effectiveness (Success Rate SR / Accuracy Acc) and efficiency (Execution Steps / Token Cost).

| Benchmark / Setting | Metric | No Memory | Prev. SOTA (ReasoningBank) | SkillOS (Ours) | Relative Gain / Impact |
|---|---|---|---|---|---|
| ALFWorld (Executor: Qwen3-8B) | Avg. Success Rate (SR ↑) | 47.9% | 55.7% | **61.2%** | +5.5% abs. gain / -1.2 steps |
| ALFWorld (Executor: Qwen3-8B) | Interaction Steps (Steps ↓) | 21.1 | 20.1 | **18.9** | -6.0% interaction cost |
| ALFWorld (Executor: Qwen3-32B) | Avg. Success Rate (SR ↑) | 54.5% | 61.4% | **68.6%** | +7.2% abs. gain |
| ALFWorld (Executor: Gemini-2.5-Pro) | Avg. Success Rate (SR ↑) | 66.4% | 71.4% | **80.2%** | +8.8% abs. gain |
| WebShop (Executor: Qwen3-8B) | SR ↑ / Avg. Score ↑ | 9.8% / 33.3 | 11.4% / 35.4 | **16.5% / 40.6** | +5.1% SR / +5.2 score |
| WebShop (Executor: Gemini-2.5-Pro) | SR ↑ / Avg. Score ↑ | 38.4% / 48.6 | 40.2% / 50.8 | **41.3% / 56.0** | +1.1% SR / +5.2 score |
| Mathematical & Scientific Reasoning (Qwen3-8B) | Avg. Acc ↑ (AIME+GPQA) | 69.6% | 69.6% | **73.8%** | +4.2% abs. gain |
| Mathematical & Scientific Reasoning (Gemini-2.5-Pro) | Avg. Acc ↑ (AIME+GPQA) | 81.8% | 83.5% | **88.6%** | +5.1% abs. gain |

### Ablation Study
Ablation experiments conducted on ALFWorld using Qwen3-8B for both curator and executor isolate the impact of individual reward components and task stream grouping:

| Configuration | Avg. SR ↑ | Steps ↓ | Analysis & Insight |
|---|---|---|---|
| SkillOS (Full Framework) | **61.2%** | **18.9** | Optimal effectiveness and execution efficiency |
| w/o Content Quality Reward ($r^{\text{cnt}}$) | 58.6% | 20.1 | -2.6% drop; intermediate semantic regularization is vital in pipelined setups |
| w/o Compression Reward ($r^{\text{comp}}$) | 60.0% | 19.3 | -1.2% drop; verbose files increase retrieval noise and context burden |
| w/o Task Grouping (Random Streams) | 57.3% | 20.6 | **-3.9% severe drop**; prerequisite dependencies are crucial for long-term learning |

### Key Findings
- **Task grouping is the foundational enabler for curation credit assignment**: Ablating dependency-guided grouping causes the steepest performance collapse (-3.9%), proving that long-horizon curation policies cannot be learned from random task streams where skills have zero probability of being exercised downstream.
- **Trained lightweight curators outperform zero-shot frontier models**: The 8B SkillOS curator consistently outperforms the SkillOS-gemini baseline (which uses Gemini-2.5-Pro directly as the curator) across executor scales (e.g., 61.2% vs. 50.7% on ALFWorld with Qwen3-8B). This demonstrates that general reasoning scale does not substitute for executor-grounded curation alignment.
- **Curator behavior autonomously shifts from accumulation to consolidation**: Rollout analysis across training steps reveals that while `insert` accounts for >80% of operations initially, `update` steadily increases to become the dominant action in later stages, accompanied by a rising `delete` rate. Skills evolve from superficial tips to actionable failure-handling workflows and branching strategies.

## Highlights & Insights
- **Formulating memory evolution as operating-system file management**: Representing skills as standardized Markdown files with YAML headers and restricting manipulation to `insert`, `update`, and `delete` converts memory adaptation into a transparent, fully auditable discrete control problem.
- **Executor-decoupled architecture enables cross-backbone transfer**: By training only the curator while holding the executor frozen, SkillOS achieves strong generalizability—an 8B curator trained alongside an 8B executor transfers seamlessly to Qwen3-32B, Gemini-2.5-Pro, and Gemini-3.1-Flash-Lite without retraining.
- **Prerequisite task grouping overcomes sparse delayed rewards in streaming RL**: By organizing tasks into dependency-linked clusters with explicit difficulty progression, SkillOS provides dense environmental feedback within each training rollout, offering an effective blueprint for continual agent learning.

## Limitations & Future Work
- **Static keyword-based skill retrieval**: The current implementation relies on top-$k$ BM25 matching, which lacks the capacity for dynamic query reformulation or multi-step agentic search over larger memory stores.
- **Flat repository structure**: Skills are organized as flat Markdown collections, lacking support for hierarchical invocation where high-level macro-skills programmatically invoke sub-skills.
- **Single-agent isolation**: Memory curation is currently framed as a private, single-agent process; extending SkillRepo to multi-agent collaborative environments requires novel conflict-arbitration and credit-assignment mechanisms.

## Related Work & Insights
- **vs ReasoningBank**: ReasoningBank extracts insights from historical trajectories using fixed heuristic prompting without pruning mechanisms; SkillOS trains a curator via RL to execute full lifecycle management (insert, update, delete), keeping the repository concise and operationally grounded.
- **vs MemP**: MemP implements procedural memory maintenance via hand-engineered rules; SkillOS replaces manual heuristics with end-to-end policy optimization driven by downstream task rewards.
- **vs SkillRL / D2Skill**: Prior skill-oriented RL works optimize how agents invoke pre-existing skills; SkillOS focuses orthogonally on how to autonomously discover, author, and refine the skill library itself from scratch.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates agent skill curation as an OS-like file I/O reinforcement learning problem, bypassing heuristic rule-based bottlenecks.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation covering embodied control, web agents, and olympiad-level reasoning across both open and proprietary backbones.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear conceptual exposition, robust mathematical formulation, and insightful behavioral analysis.
- Value: ⭐⭐⭐⭐⭐ Provides an efficient, modular, and deployable recipe for building self-evolving autonomous agents that learn continuously from experience.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](memskill_learning_and_evolving_memory_skills_for_self_evolving_agents.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://en.papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[NeurIPS 2026\] Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents](skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents.md)
- [\[NeurIPS 2026\] Defense-as-Skill: Evolving Runtime Guard Skill for Skill-Augmented Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/defense_as_skill_evolving_runtime_guard_skill_for_skill_augmented_agents/)
- [\[NeurIPS 2026\] SkillOrchestra: Learning to Route Agents via Skill Transfer](skillorchestra_learning_to_route_agents_via_skill_transfer.md)

</div>

<!-- RELATED:END -->
