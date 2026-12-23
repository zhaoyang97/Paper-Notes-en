---
title: >-
  [Paper Note] Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries
description: >-
  [NeurIPS 2026][Others][Skill Retrieval] Introduces GoSkills, an inference-time group-structured skill retrieval framework that exposes role-labeled execution contracts to agents.
tags:
  - NeurIPS 2026
  - Others
  - Skill Retrieval
  - LLM Agent
  - Execution Contract
date: 2026-10-30
content_hash: d910f0186796a3d0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries/) for clean math rendering, diagrams, and cross-venue search.

# Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06978](https://arxiv.org/abs/2605.06978)  
**Code**: [https://anonymous.4open.science/r/Group-of-Skills-E861](https://anonymous.4open.science/r/Group-of-Skills-E861)  
**Area**: LLM Agent  
**Keywords**: Agent skill libraries, Skill retrieval, Group-structured retrieval, Execution contract, Coverage debt  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries/](https://en.papernotes.org/NeurIPS2026/llm_agent/group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries/)  

## TL;DR
GoSkills is an inference-time group-structured skill retrieval method that replaces flat atomic skill lists or implicit dependency bundles with role-labeled execution contracts, achieving substantial gains in task success and execution efficiency under strict context budgets.

## Background & Motivation
Skill-augmented large language model (LLM) agents increasingly rely on expansive external skill libraries containing reusable procedural snippets, tool wrappers, verifiers, and task conventions. As these libraries scale to thousands of items, prepending the entire repository into the prompt becomes prohibitively expensive. Flat dense vector retrieval is computationally lightweight but frequently misses functionally essential dependencies; conversely, recent graph-based retrievers leverage structural topology to improve recall, yet typically return unstructured atomic skills or hydrated dependency bundles whose internal execution roles remain completely implicit.

The core tension lies in the gap between recall and usability: **retrieving relevant skills is fundamentally not the same as presenting directly executable context to the downstream agent**. In verifier-sensitive programming and multi-turn interactive environments, presenting an unstructured bundle leaves the agent with the burden of inferring the execution entry point, distinguishing primary tools from auxiliary parsers or formatters, auditing whether visible task constraints (such as output schemas or public unit tests) are satisfied, and steering clear of negative pitfalls. This lack of role-oriented context organization forces the agent into prolonged trial-and-error cycles during runtime.

GoSkills shifts the decision unit of retrieval: instead of scoring atomic skills or assembling bundles post-hoc, it constructs bounded, anchor-centered skill groups offline and formulates inference-time retrieval around anchor selection, support expansion, and bounded payload exposure. **The core idea is to transform the agent-facing retrieval object from a flat atomic list into a role-labeled execution contract, using group-graph expansion and coverage-safe backfill to render a compact, directly actionable context under strict prompt budgets.**

## Method

### Overall Architecture
GoSkills is a purely inference-time retrieval and contextualization framework that operates without altering downstream agent weights, skill implementations, or execution environments. The workflow is divided into an offline group-mining stage and an online context-generation stage. Offline, the system identifies anchor-centered local groups within a typed skill graph and constructs a group graph. Online, it extracts a deterministic schema from the task query, activates candidate groups, selects a primary anchor group, greedily expands support groups across positive group edges, bottlenecks the resulting plan to a bounded set of atomic skill payloads, and formats the output into a deterministic execution contract.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Query + Optional Seed Retrieval"] --> B["Stage 1: Schema Extraction & Group Activation<br/>Extract visible constraints and activate candidate groups"]
    B --> C["Stage 2: Anchor Selection & Group Expansion<br/>Identify anchor group and greedily expand via group graph"]
    C --> D["Stage 3: Bottlenecking & Coverage Backfill<br/>Cap payloads and safely backfill uncovered high-confidence debt"]
    D --> E["Stage 4: Execution Contract Rendering<br/>Deterministically format Start/Support/Check/Avoid fields"]
    E --> F["Downstream Agent Execution"]
```

### Key Designs

**1. Offline Anchor Group Mining and Typed Group Graph: Elevating atomic connectivity to reusable role structures**

Prior graph retrievers navigate multi-hop atomic connections at inference time, lacking explicit role definitions between adjacent tools. GoSkills visits each skill in the library $\mathcal{S}$ as a potential lead skill $s_g^{\mathrm{lead}}$ and enumerates bounded groups $g$ with at most two support members $M_g$ within its typed one-hop neighborhood. Deterministic heuristic rules assign intra-group roles: lead skills become Anchors; dependency predecessors become Prerequisites; workflow predecessors become Preprocessors or Setup utilities; artifact/output neighbors become Formatters or Parsers; visible-check neighbors become Checkers; and alternative edges become Fallbacks. Furthermore, GoSkills constructs a typed group graph $\mathcal{H} = (\mathcal{G}, E_{\mathcal{G}}, \rho_{\mathcal{G}}, \omega)$ with edges labeled as support, artifact, visible-check, or incompatible, transforming low-level skill topology into a high-level retrieval substrate.

**2. Hierarchical Multi-Stage Scoring and Support Expansion: Transitioning from point matching to coordinated context planning**

Upon receiving a task query $q$, GoSkills extracts a query schema $\psi(q)$ capturing core goals, technology anchors, operations, artifacts, constraints, and visible checks. To rank candidate groups, select marginal support, and bottleneck final payloads, GoSkills applies three decoupled linear scoring functions with fixed weights:
$$U_{\mathrm{grp}}(g,q) = \boldsymbol{\beta}^{\top}\mathbf{x}(g,q) + \lambda_{\pi}\pi_g$$
$$U_{\mathrm{sup}}(g \mid \mathcal{P}, q) = \boldsymbol{\eta}^{\top}\mathbf{z}(g, \mathcal{P}, q)$$
$$U_{\mathrm{bot}}(s \mid B, \mathcal{P}, q) = \boldsymbol{\gamma}^{\top}\mathbf{h}(s, B, \mathcal{P}, q)$$
The feature vectors account for seed relevance, facet coverage, anchor matching, visible-check support, graph connectivity, redundancy penalties, negative applicability, and token cost. The system first selects the primary anchor group $g_a$ using $U_{\mathrm{grp}}$ augmented by explicit anchor matching, establishing the central execution entry point. Starting from $\mathcal{P}_0 = \langle g_a, \emptyset \rangle$, it greedily incorporates support groups from candidate shortlists and positive group-graph neighbors $\mathcal{N}_{\mathcal{H}}^{+}(\mathcal{P}, q)$ based on marginal utility $U_{\mathrm{sup}}$, capping the group plan at three groups.

**3. Payload Bottlenecking and Coverage-Safe Backfill: Enforcing budget limits while ensuring constraint closure**

Exposing all members of selected groups would cause prompt bloat. GoSkills therefore treats group structures strictly as internal planning scaffolds and exposes only a bounded atomic skill set $B(q)$ subject to a context budget $\tau$ (default budget is at most 4 atomic skills). Lead skills from the group plan are inserted first, followed by top-scoring support skills ranked by $U_{\mathrm{bot}}$. Crucially, to prevent task-critical requirements from being dropped during bottlenecking, GoSkills audits the uncovered coverage debt against high-confidence visible facets $\mathcal{F}_{\mathrm{high}}(q)$:
$$D(q, B) = \mathcal{F}_{\mathrm{high}}(q) \setminus \bigcup_{s \in B} F_s$$
If visible constraints (such as exact output file formats, deterministic unit tests, or named APIs) remain uncovered, an iterative backfill loop selects up to two compatible candidate skills from the activated universe to resolve the debt. Any remaining debt is transparently passed to the contract rather than silently ignored.

**4. Deterministic Execution Contract Rendering: Standardizing interaction to remove cognitive overhead**

Rather than outputting raw code snippets, GoSkills renders a fixed-format execution contract $C(q) = \langle C_{\mathrm{start}}, C_{\mathrm{support}}, C_{\mathrm{check}}, C_{\mathrm{avoid}}, B(q), D(q, B) \rangle$:
- `Start` designates the primary anchor skill and justifies its role as the execution entry point;
- `Support` lists auxiliary skills and specifies their operational roles (e.g., prerequisite, parser, formatter);
- `Check` states the visible output formats, deterministic assertions, and public verification criteria;
- `Avoid` flags negative-applicability warnings and common misinterpretations;
- `Skills` includes the hydrated payloads of the bottlenecked atomic skills;
- `Debt` explicitly alerts the agent to any high-confidence visible requirements left uncovered.
By providing explicit operational guidance, the contract relieves the downstream agent from the cognitive burden of organizing retrieved skills from scratch.

### A Worked Example
Consider an invoice auditing task from SkillsBench:
1. **Schema Extraction**: The system identifies fuzzy entity matching as the technical anchor, structured tabular/JSON parsing as required artifacts, and invoice ID consistency checks as visible constraints.
2. **Group Activation & Anchor Selection**: Seed retrieval returns `fuzzy-match`, `pdf-reading`, and `regex-tool`. The group pool activates an anchor group centered on `fuzzy-match` with `pdf-reading` as an intra-group support member; this group is selected as the primary anchor $g_a$ (`Start`).
3. **Support Expansion & Bottlenecking**: Traversing the group graph, GoSkills expands a support group containing `xlsx`. Under the 4-skill payload budget, generic regex tools are discarded while core domain tools are retained.
4. **Contract Output**: The deterministic contract instructs the agent to use `fuzzy-match` as the entry point, employ `pdf-reading` and `xlsx` for document extraction and record tracking, verify public fields under `Check`, and heed `Avoid` guidance warning against treating string mismatches alone as evidence of fraud. Downstream execution proceeds directly along the validated trajectory without exploratory trial-and-error.

## Key Experimental Results

### Main Results
GoSkills was evaluated on SkillsBench (technical skill selection with deterministic verifiers) and ALFWorld (multi-turn embodied decision-making) across 6 representative LLM backbones: Gemini 3 Pro, MiniMax M2.7, GPT-5.4, Claude Sonnet 4.5, Qwen 3.5, and Kimi K2.5. All experiments report averages over three independent runs.

| Model Backbone | Retrieval Method | SkillsBench Reward (%) | SkillsBench Input Tokens | SkillsBench Runtime (s) | ALFWorld Reward (%) | ALFWorld Runtime (s) |
|---|---|---|---|---|---|---|
| **GPT-5.4** | No Skills | 18.6 | 612,870 | 748.4 | 85.7 | 91.5 |
| | Vanilla Skills | 28.4 | 832,786 | 686.8 | 89.3 | 83.3 |
| | Vector Skills | 25.0 | 569,353 | 742.1 | 92.9 | 57.0 |
| | Graph of Skills | 36.4 | 380,199 | 603.7 | 93.6 | 65.0 |
| | **GoSkills (Ours)** | **48.9** | 694,825 | **352.9** | **95.3** | **38.2** |
| **Claude Sonnet 4.5** | No Skills | 20.8 | 712,460 | 605.4 | 84.7 | 82.4 |
| | Vanilla Skills | 29.6 | 905,420 | 641.5 | 91.4 | 78.9 |
| | Vector Skills | 26.2 | 610,730 | 707.2 | 94.3 | 55.8 |
| | Graph of Skills | 38.7 | 421,884 | 571.9 | 94.6 | 62.7 |
| | **GoSkills (Ours)** | **46.8** | 714,360 | **347.6** | **96.4** | **39.5** |
| **Gemini 3 Pro** | No Skills | 14.8 | 724,306 | 431.6 | 82.1 | 60.9 |
| | Vanilla Skills | 25.0 | 967,791 | 465.8 | 89.3 | 53.2 |
| | Vector Skills | 19.3 | 894,640 | 357.3 | 93.6 | 37.8 |
| | Graph of Skills | 31.0 | 864,577 | 366.2 | 95.0 | 42.6 |
| | **GoSkills (Ours)** | **38.6** | 881,492 | **327.9** | **97.9** | 49.2 |

### Ablation Study
On SkillsBench using GPT-5.4 as the backbone, the authors conducted comprehensive component ablations alongside a contract-matched control (`Graph of Skills + GoSkills Contract`), which keeps the exact skill payloads of Graph of Skills while rendering them through the GoSkills contract template.

| Variant | Reward (%) | Input Tokens | Runtime (s) | Must-hit Rate | Note |
|---|---|---|---|---|---|
| **GoSkills (Full model)** | **48.9** | 694,825 | **352.9** | **1.00** | Full group retrieval, bottlenecking, and contract |
| Graph of Skills | 36.4 | 380,199 | 603.7 | 0.84 | Standard dependency graph diffusion baseline |
| Graph of Skills + GoSkills Contract | 41.2 | 534,079 | 516.2 | 0.84 | Formatted baseline demonstrating gains beyond prompting |
| w/o Anchor Selection | 40.6 | 438,720 | 421.4 | 0.82 | Missing entry point impairs execution flow |
| w/o Group Expansion | 41.8 | 516,390 | 396.7 | 0.78 | Loss of complementary support groups |
| w/o Group Graph | 40.2 | 552,713 | 439.1 | 0.88 | Inability to transition across group structures |
| w/o Role Labels | 44.3 | 681,240 | 436.2 | 1.00 | Flat skills without operational guidance |
| w/o Coverage Backfill | 42.1 | 627,510 | 374.6 | 0.73 | Critical facets dropped; Must-hit plunges to 0.73 |
| w/o Avoid Field | 46.2 | 692,880 | 381.5 | 1.00 | Omitting negative warnings invites avoidable errors |
| Retrieved Skills Only | 38.7 | 492,640 | 468.9 | 0.76 | Flat presentation without group planning or contract |

### Key Findings
- **Substantial Runtime Reductions Despite Structured Prompt Overhead**: Although GoSkills incurs higher prompt token counts than Graph of Skills due to the structured contract fields (e.g., 694k vs 380k on GPT-5.4), agent execution time decreases dramatically (352.9s vs 603.7s). This indicates that explicit entry-point labeling and role assignment drastically reduce wandering and trial-and-error during execution.
- **Coverage Debt Backfill is Indispensable for Strict Verification**: In retrieval-gate testing across 40 annotated visible-requirement items, GoSkills achieved a 100% pass rate (Must-hit = 1.00) while exposing an average of only 2.9 to 3.1 skills. Removing coverage backfill causes Must-hit to plummet from 1.00 to 0.73, leading to a 6.8% drop in task reward.
- **Robust Scalability Over Library Size**: When the skill repository scales from 200 to 2,000 skills, flat semantic retrieval suffers severe degradation due to distractor noise, and full-library prompting becomes prohibitively expensive. GoSkills maintains consistent high reward and stable runtime through group-level activation and bounded expansion.

## Highlights & Insights
- **Paradigm Shift in Skill Retrieval Units**: Instead of treating individual tools as independent retrieval targets or bundling them after retrieval, GoSkills establishes anchor-centered groups as primary retrieval primitives, directly mapping retrieval onto execution topology.
- **Explicit Coverage Debt Tracking**: Tracking uncovered high-confidence requirements as debt and attempting bounded, safe backfills provides a principled mechanism for managing context constraints without silently dropping task-critical verifiers.
- **Portable Interface Design**: The deterministic contract schema (Start / Support / Check / Avoid / Skills / Debt) acts as a clean, model-agnostic middleware layer between skill retrieval engines and arbitrary agent architectures.

## Limitations & Future Work
- **Reliance on Visible Pre-execution Context**: GoSkills depends on extractable requirements in task prompts and well-formed skill metadata. It exhibits reduced effectiveness in underspecified tasks where critical constraints emerge only through multi-turn dynamic interaction.
- **Lack of Runtime Adaptive Repair**: The framework is strictly static prior to execution; it does not perform parameter binding, dynamic tool retry, or runtime graph restructuring. If an essential capability is disconnected in the offline graph, the system can only report debt.
- **Future Directions**: Integrating runtime execution traces and verifier failure feedback into the group graph's edge weights to enable self-evolving group planning during execution.

## Related Work & Insights
- **vs Graph of Skills (Li et al., 2026a)**: Graph of Skills employs random walks and diffusion over atomic nodes to assemble flat bundles; GoSkills pre-builds anchor-centered groups and delivers structured contracts, drastically reducing agent runtime and trial-and-error overhead.
- **vs ToolLLM / Gorilla (Qin et al., 2024; Patil et al., 2024)**: Traditional tool retrievers focus on individual API semantic alignment; GoSkills targets multi-skill operational workflows, verifying constraints, dependencies, and negative guidelines.
- **vs GRASP (Xia et al., 2026)**: GRASP focuses on runtime graph-structured skill composition and error repair; GoSkills optimizes pre-execution context structuring and contract generation, presenting clear potential for synergistic combination.

## Rating
- Novelty: ⭐⭐⭐⭐ [Shifts skill retrieval from flat atomic lists to anchor-centered groups and structured execution contracts]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across 6 state-of-the-art LLMs on both technical code and embodied interaction benchmarks]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical formulations, exhaustive pseudo-code, and transparent ablation design]
- Value: ⭐⭐⭐⭐⭐ [Directly resolves context bloat and execution trial-and-error in skill-augmented agents with high practical applicability]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] From Raw Experience to Skill Consumption: A Systematic Study of Model-Generated Agent Skills](from_raw_experience_to_skill_consumption_a_systematic_study_of_model_generated_a.md)
- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://en.papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[NeurIPS 2026\] Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents](skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents.md)
- [\[NeurIPS 2026\] SkillGen: Verified Inference-Time Agent Skill Synthesis](skillgen_verified_inference-time_agent_skill_synthesis.md)

</div>

<!-- RELATED:END -->
