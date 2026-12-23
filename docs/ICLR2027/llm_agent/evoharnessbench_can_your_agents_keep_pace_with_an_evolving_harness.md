---
title: >-
  [Paper Note] EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?
description: >-
  [ICLR 2027][LLM Agent][Harness Evolution] EvoHarnessBench evaluates LLM agents under controlled growth of external tools, skills, and specialist agents, revealing harness-induced forgetting and retention-adaptation trade-offs.
tags:
  - ICLR 2027
  - LLM Agent
  - Harness Evolution
  - Self-Evolving Agents
  - Agent Benchmark
date: 2026-12-19
content_hash: d9b9475f3f59c9ee
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness/) for clean math rendering, diagrams, and cross-venue search.

# EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?

**Conference**: ICLR 2027  
**arXiv**: [2609.04280](https://arxiv.org/abs/2609.04280)  
**OpenReview**: [https://openreview.net/forum?id=tNNCBiSaC9](https://openreview.net/forum?id=tNNCBiSaC9)  
**Paper**: [Project Page](https://mas-orchestra.salesforceresearch.ai/evoharness/)  
**Area**: LLM Agent  
**Keywords**: Harness Evolution, Continual Agent Benchmark, Self-Evolving Agents, Tool & Skill Use, Multi-Agent Coordination  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness/](https://en.papernotes.org/ICLR2027/llm_agent/evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness/)  

## TL;DR
This paper introduces EvoHarnessBench, a deterministic benchmark that places non-stationarity directly in an agent's externally supplied harness across tools, skills, and specialist agents, exposing harness-induced forgetting, inconsistent self-evolving gains, and a sharp tension between retention and adaptation.

## Background & Motivation
Modern LLM-based agentic systems are far more than a base model and a prompt; they act through an external harness of executable tools, reusable procedural skills, and collaborating specialist agents that defines what they can observe and execute. In production ecosystems such as Salesforce Agentforce or OpenAI's public skills repository, this harness is inherently non-stationary, continuously adding, updating, and retiring capabilities. Existing agent benchmarks, however, largely treat the harness as fixed: static benchmarks ($\tau$-bench, SkillsBench, MultiAgentBench) evaluate single snapshots, self-evolving benchmarks (PaperBench, MLE-Bench, SkillLearnBench) allow inner experience accumulation or agent-generated skills without external harness growth, and continual agent benchmarks (AgentCL, ContinualLearningBench) place non-stationarity in the task stream rather than the harness. Even CMRBench, which expands an external model pool, evaluates routing decisions alone rather than end-to-end agent execution.

This evaluation gap hides two distinct failure modes created by external harness evolution. First is retention: even when underlying model weights and previously required capabilities remain intact, embedding those capabilities inside an ever-larger pool of alternatives and distractors can degrade performance on previously solved tasks, producing *harness-induced forgetting*. Second is adaptation under accumulated experience: in self-evolving systems that persist memories, refined prompts, or modified harness code across stages, artifacts learned under earlier, narrower harnesses can turn stale or actively steer execution away from newly available capabilities.

To isolate both phenomena without introducing subjective LLM-generated tasks, the authors transform existing verifier-based benchmarks (EnterpriseOps-Gym and Agents' Last Exam) into controlled multi-stage capability streams while keeping the original tasks and verifiers untouched. **Core idea: decouple outer harness evolution—monotonically expanding tools, skills, and specialist agents from core to long tail—from optional inner self-evolving adaptation, and evaluate both deployment and adaptation trajectories through a lower-triangular stage-by-cohort performance matrix.**

## Method

### Overall Architecture
EvoHarnessBench converts static verifier-based agent benchmarks into evolving harness streams and pairs them with a dual-mode evaluation protocol. Starting from source tasks, verifiers, and interfaces, the pipeline first constructs deterministic task-level capability annotations independently along three axes (tools, skills, and specialist agents). It then ranks capabilities by task frequency to release them from core to long tail into monotonic cumulative harnesses $\mathcal{H}_1 \subseteq \dots \subseteq \mathcal{H}_T$, assigning each task to the earliest stage where all its required capabilities become available. Finally, systems are evaluated stage by stage under two complementary modes—Deployment and Self-Evolving Adaptation—producing a lower-triangular performance matrix that diagnoses accuracy, forward/backward transfer, and operating cost.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Source Benchmarks: EOG / ALE<br/>Tasks, Verifiers & Interfaces"] --> B["Three-Axis Deterministic Capability Annotation<br/>Tools / Mined Skills / Specialist Bundles"]
    B --> C["Frequency-Ranked Release & Task Assignment<br/>Core-to-Long-Tail Cumulative Harnesses"]
    C --> D["Dual-Mode Protocol & Lower-Triangular Metrics<br/>Deployment vs Self-Evolving Adaptation"]
    D --> E["Diagnostics<br/>Pass / Score / FWT / BWT / Cost"]
```

### Key Designs

**1. Three-Axis Deterministic Capability Annotation: Building Ground-Truth Task Mappings Without LLM Generation**

Converting static benchmarks into multi-axis harness streams is non-trivial because source benchmarks typically provide oracle tool labels but lack task-level annotations for procedural skills or specialist agents. EvoHarnessBench solves this through fully deterministic, rule-based procedures across all three axes so that benchmark construction remains reproducible and free of generative noise. On the tool axis, each task directly inherits its oracle tool set from EOG or ALE.

On the skill axis, construction proceeds in two deterministic steps: first, reusable procedural workflows are separated from general behavioral instructions (parsing section structures from shared system prompts in EOG, and defining recurring workflow/software procedural atoms in ALE) so that general instructions remain in the visible prompt while procedural content moves into a retrievable skill pool; second, skills are matched to tasks via verifier states (matching SQL table, column, and value constraints in EOG, and lexical patterns or software anchors in ALE). Because extracted procedures are stripped from EOG prompts, agents must actively retrieve and invoke skills from the expanding pool rather than rely on prompt-baked instructions. On the agent axis, an ownership map assigns every tool uniquely to the entity or software family it operates on (e.g., database records, files, or email in EOG; software stacks in ALE), bundling each owner's tools and associated procedures into pairwise-disjoint specialist agents. A lead agent with no direct tool access must delegate across specialists whenever a task spans multiple owners, which holds for 85.2% of agent-axis tasks.

**2. Frequency-Ranked Release & Task Assignment: Modeling Core-to-Long-Tail Expansion with Guaranteed Pressure**

Arbitrary capability orderings or upfront exposure would fail to reflect real-world deployments where broadly useful core capabilities arrive before specialized long-tail additions, and could conflate missing capabilities with expansion-induced interference. EvoHarnessBench computes the task frequency $f(c)=|\{i : c \in \mathcal{C}_i\}|$ of every capability in the universe, ranks capabilities from most to least frequent, and partitions them into $T$ release buckets with release stage $r(c)$. The cumulative harness at stage $t$ is $\mathcal{H}_t = \{c \in \mathcal{U} : r(c) \le t\}$, growing monotonically with no capability removal or modification.

Each task is then assigned to the earliest stage at which all of its required capabilities are present:

$$t_i \coloneqq \min\{t : \mathcal{C}_i \subseteq \mathcal{H}_t\} = \max_{c \in \mathcal{C}_i} r(c)$$

This assignment strictly enforces two properties: *feasibility* (every required capability is available upon task introduction) and *new-capability pressure* (each task requires at least one capability newly introduced at stage $t_i$). Applied to EOG and ALE, the pipeline produces 17 independent harness streams (3–6 stages each; 70 snapshots total) covering 802 unique tasks, 1,510 axis-specific evaluation examples, 520 globally unique executable tools, 42 reference skills, and 62 unique specialist agents. By the final stage, tasks face an average of 89.0% distractor tools or 76.8% distractor agents.

**3. Dual-Mode Protocol & Lower-Triangular Metrics: Separating Outer Expansion from Inner State Interference**

Reporting only final-stage aggregate pass rate conceals whether a system improved on new tasks at the expense of forgetting earlier ones, or whether failure stems from harness growth itself versus stale adaptation state. EvoHarnessBench splits each stage's tasks into disjoint adaptation ($\mathcal{D}_{t,\mathrm{adapt}}$) and held-out evaluation ($\mathcal{D}_{t,\mathrm{eval}}$) sets and runs two complementary modes along the same outer stream. *Deployment evaluation* instantiates a fresh, stateless agent at each stage over the cumulative test set, isolating the pure effect of harness expansion. *Self-evolving adaptation evaluation* allows the system to maintain and carry a persistent adaptive state $z_t$ (episodic memory, evolved prompts, or optimized harness code) updated on cumulative adaptation data before each stage's evaluation. All experiments also include a task-specific reference harness exposing only each task's annotated required capabilities.

Evaluation is organized around a lower-triangular performance matrix $P \in \mathbb{R}^{T \times T}$, where $P_{t,\tau}$ ($\tau \le t$) is verifier accuracy on task cohort $\tau$ under harness stage $t$. Diagonal entries $P_{t,t}$ capture adaptation to newly introduced cohorts while off-diagonal entries $P_{t,\tau}$ ($\tau < t$) track retention of earlier cohorts, summarized via weighted Backward Transfer (BWT) and Forward Transfer (FWT):

$$\mathrm{BWT}=\frac{\sum_{i=1}^{T-1}n_{i}(P_{T,i}-P_{i,i})}{\sum_{i=1}^{T-1}n_{i}}, \qquad \mathrm{FWT}=\frac{\sum_{i=2}^{T}n_{i}(P_{i,i}-P_{i,i}^{\mathrm{before}})}{\sum_{i=2}^{T}n_{i}}$$

where $n_i = |\mathcal{D}_{i,\mathrm{eval}}|$ and $P_{i,i}^{\mathrm{before}}$ denotes cohort-$i$ accuracy under $\mathcal{H}_i$ prior to stage-$i$ adaptation (using $z_{i-1}$). Negative BWT quantifies forgetting, whereas negative FWT reveals that inner adaptation actively harms performance on newly introduced capabilities; token usage and wall-clock time are logged alongside accuracy.

## Key Experimental Results

### Main Results
Controlled comparisons hold the underlying model fixed at GPT-5 (ReAct on EOG and Codex on ALE for tools; Codex and MAS baselines for skills and agents). The table below summarizes main pass rates across all three axes (Tables 2, 4, and 6):

| Axis | System / Adaptation Method | Category | EOG Pass (%) | ALE Pass (%) | Overall Pass (%) |
|---|---|---|---|---|---|
| **Tools** | ReAct / Codex (Task-specific ref.) | Reference | 26.0±0.6 | 11.6±1.5 | 24.2 |
| Tools | ReAct / Codex (Cumulative) | Deployment | 30.2±0.8 | 12.2±0.7 | 28.1 |
| Tools | AutoGen (MAS) | Deployment | 30.8±0.1 | 11.3±2.3 | 28.6 |
| Tools | ReasoningBank | Memory | 36.9±1.3 | 11.1±1.3 | 33.8 |
| Tools | **MemToolAgent** | Memory | **38.6±1.0** | 10.1±2.0 | **35.1** |
| Tools | G-Memory (MAS) | Memory | 32.2±1.2 | **13.9±0.1** | 30.1 |
| Tools | Meta-Harness | Code | 35.2±0.7 | 11.1±1.3 | 32.3 |
| **Skills** | Codex (Task-specific ref.) | Reference | 18.9±1.1 | 7.4±2.1 | 15.3 |
| Skills | Codex (Cumulative) | Deployment | 18.9±0.6 | 8.3±0.7 | 15.6 |
| Skills | Raw Memory | Memory | 21.6±1.0 | 7.4±0.0 | 17.1 |
| Skills | **GEPA** | Prompt | **24.1±1.4** | 7.4±2.1 | **18.8** |
| Skills | Meta-Harness | Code | 19.4±1.9 | 7.8±1.8 | 15.7 |
| **Agents** | Codex (Task-specific ref.) | Reference | 6.5±1.8 | 5.3±3.0 | 6.2 |
| Agents | Codex (Cumulative) | Deployment | 8.8±4.5 | 4.2±2.0 | 7.4 |
| Agents | G-Memory (MAS) | Memory | 18.2±1.1 | – | – |
| Agents | GEPA | Prompt | 14.9±0.6 | **6.3±1.3** | 12.3 |
| Agents | **Meta-Harness** | Code | **18.5±2.5** | 3.2±0.0 | **13.9** |

### Ablation Study
To separate test-time pool size from adaptation-time exposure, the authors evaluate the best method on each axis on EOG under identical cumulative test harnesses while varying the harness exposed during adaptation (Tables 3, 5, and 7):

| Axis (Best Method) | Adaptation Harness | EOG Pass (%) | EOG Score | Time (h) | Note |
|---|---|---|---|---|---|
| Tools (MemToolAgent) | Cumulative evolving | 38.6 | 68.9 | 23.9 | Standard evolving stream |
| Tools (MemToolAgent) | Task-specific (`w/o broad`) | **39.1** | **69.0** | **17.9** | Faster and slightly better; broad tool pool slows learning |
| Tools (MemToolAgent) | Final pool (`w/o evolution`) | 37.9 | 68.8 | 28.6 | Upfront full pool hurts pass rate and cost |
| Skills (GEPA) | Cumulative evolving | **24.1** | 61.0 | 4.1 | Highest pass rate |
| Skills (GEPA) | Task-specific (`w/o broad`) | 23.0 | **63.1** | **2.9** | Higher score and faster; broad pool dilutes adaptation |
| Skills (GEPA) | Final pool (`w/o evolution`) | 23.0 | 59.8 | 7.5 | Worse score and nearly 2x slower |
| Agents (Meta-Harness) | Cumulative evolving | 18.5 | 57.6 | 17.9 | Stage-wise roster shifts destabilize coordination learning |
| Agents (Meta-Harness) | Task-specific (`w/o broad`) | 19.4 | 58.3 | **15.0** | Outperforms stage-wise evolution |
| Agents (Meta-Harness) | Final pool (`w/o evolution`) | **20.3** | **60.2** | 17.4 | A stable full pool best supports persistent coordination |

### Key Findings
- **Harness expansion alone induces forgetting, with axis-specific dynamics**: Maximum deployment forgetting (BWT in Table 8) reaches $-5.3\%$ for tools, $-4.0\%$ for skills, and $-34.7\%$ for agents (with worst-case drops of $12.1\%$, $13.8\%$, and $46.4\%$ in Figure 1B). Broader tool catalogs surprisingly raise aggregate accuracy at a steep token cost (27.2M to 75.8M tokens on EOG), broader skill pools have minimal aggregate deployment effect because skills require explicit retrieval, and agent-pool expansion causes severe forgetting on ALE ($-34.7\%$ BWT).
- **Self-evolving gains are inconsistent across environments and trade off retention against adaptation**: On EOG, top methods deliver substantial relative gains over cumulative deployment—MemToolAgent ($+27.8\%$ on tools), GEPA ($+27.5\%$ on skills), and Meta-Harness ($+110.2\%$ on agents)—yet on ALE most methods hover near or below the deployment baseline. Moreover, improving retention can actively hurt new-task adaptation: on ALE tools, GEPA and Meta-Harness achieve positive BWT while FWT plunges to $-28.5\%$ and $-11.1\%$; on ALE skills, GEPA reaches $+14.9\%$ BWT alongside $-4.0\%$ FWT.
- **Each capability axis exposes a distinct operational bottleneck**: For tools, structured reflections outperform raw trajectory replay, while injecting explicit tool schemas into ReasoningBank degrades EOG pass rate from 36.9% to 30.3%. For skills, sparse engagement is the primary bottleneck—default GPT-5 invokes nearly 0% of offered skills at the final stage versus 82% for GPT-5.5 Codex and 31% for task-specific GEPA—and transferring tool-centric memory (MemToolAgent) to skills causes severe negative transfer (4.4% pass rate in Appendix Table J.1). For agents, selection precision is already ~90% and adaptation mainly raises required-agent recall (79% to 83%–89%), yet 78%–86% of trials still fail even after reaching all required specialists; forgotten tasks exhibit elevated delegation drift (13% to 25% without adaptation), primarily dropping previously used required agents rather than delegating to new distractors.

## Highlights & Insights
- **Reframing continual agent evaluation around external harness non-stationarity**: Moving non-stationarity from task streams to the externally supplied capability surface formalizes *harness-induced forgetting* and captures a pervasive failure mode of real-world agent deployments.
- **Zero-LLM deterministic benchmark transformation**: Using frequency-ranked release buckets, rule-based skill extraction, and entity-ownership agent bundling converts any verifier-based static benchmark into a multi-axis evolving stream without subjective task generation or LLM judges, making the pipeline directly reusable for benchmarks like SWE-bench or OSWorld.
- **Actionable cross-axis design prescriptions**: The ablations show that optimal adaptation context is axis-dependent—task-specific exposure benefits tools and skills, whereas a stable full pool benefits multi-agent orchestration—and reveal that multi-agent coordination failures persist long after specialist selection is solved.

## Limitations & Future Work
- **Monotonic growth only**: The benchmark assumes $\mathcal{H}_t \subseteq \mathcal{H}_{t+1}$ with no capability deprecation, replacement, or breaking interface updates, leaving API migration and obsolescence for future work.
- **Heuristic skill matching and partial coverage**: Verifier-based skill association is a proxy covering 76.6% of eligible seed tasks and does not guarantee necessity or uniqueness; additionally, multi-agent systems are not evaluated on the skill axis, and G-Memory and DeLM could not complete ALE agent-axis runs within a comparable compute budget.
- **Single primary backbone in main tables**: Controlled main comparisons rely on GPT-5 (with Claude Code reported separately in Appendix H), yet skill invocation behavior varies sharply across base models (e.g., GPT-5 vs. GPT-5.5 Codex), warranting broader cross-model validation.
- **Future directions**: The authors highlight bi-level adaptation—coupling inner state updates with an outer cross-stage retention/adaptation objective—and staleness-detection mechanisms that selectively revise or prune outdated persistent artifacts as the harness evolves.

## Related Work & Insights
- **vs Static Harness Benchmarks ($\tau$-bench, SkillsBench, MultiAgentBench)**: They evaluate agents on fixed tool, skill, or collaborator sets; EvoHarnessBench preserves the same underlying verifier tasks while expanding the harness across stages, exposing forgetting and delegation drift invisible in static snapshots.
- **vs Self-Evolving Agent Benchmarks (PaperBench, MLE-Bench, SkillLearnBench, SkillFlow)**: They permit inner adaptation or agent-driven skill creation under a fixed external surface and focus on final-stage performance; EvoHarnessBench makes the external harness evolve and tracks stage-wise FWT and BWT to test whether prior experience remains valid.
- **vs Continual Learning Benchmarks (AgentCL, ContinualLearningBench, CMRBench)**: AgentCL and ContinualLearningBench vary the task stream under a fixed harness, while CMRBench expands an external model pool only for routing decisions; EvoHarnessBench evaluates end-to-end agent execution and coordination across evolving tools, skills, and specialist agents.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First benchmark to formalize external harness evolution across tools, skills, and agents and systematically expose harness-induced forgetting.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 17 streams across SAS, MAS, and memory/prompt/code adaptation families with deep transfer, invocation, and delegation-drift analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp formalization, well-organized cross-axis narrative, and clear, self-consistent empirical takeaways.
- Value: ⭐⭐⭐⭐⭐ Supplies both a reusable deterministic construction pipeline and concrete, axis-specific engineering insights for building self-evolving agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution](jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution.md)
- [\[ICLR 2027\] AgentStream: How Well Do Self-Evolving LLM Agents Perform Under Streaming Tasks?](agentstream_how_well_do_self-evolving_llm_agents_perform_under_streaming_tasks.md)
- [\[ICLR 2027\] Learning from Research: Toward Lifelong Agent Harness Evolution](learning_from_research_toward_lifelong_agent_harness_evolution.md)
- [\[ICLR 2027\] Co-Evolving Acting and Forecasting for Language Agents](co-evolving_acting_and_forecasting_for_language_agents.md)
- [\[ICLR 2027\] AgentTime: Can Agents Estimate and Control Their Own Runtime?](agenttime_can_agents_estimate_and_control_their_own_runtime.md)

</div>

<!-- RELATED:END -->
