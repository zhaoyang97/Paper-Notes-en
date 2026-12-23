---
title: >-
  [Paper Note] Improving the Efficiency of Language Agent Teams with Adaptive Task Graphs
description: >-
  [NeurIPS 2026][Others][Language Agent Teams] Introduces LATTE, an adaptive coordination framework where LLM agent teams collaboratively maintain an evolving task graph, cutting token usage and runtime while boosting accuracy.
tags:
  - NeurIPS 2026
  - Others
  - Language Agent Teams
  - Adaptive Task Graphs
  - Multi-Agent Systems
date: 2026-10-30
content_hash: 19c762943c515170
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/improving_the_efficiency_of_language_agent_teams_with_adaptive_task_graphs/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/improving_the_efficiency_of_language_agent_teams_with_adaptive_task_graphs/) for clean math rendering, diagrams, and cross-venue search.

# Improving the Efficiency of Language Agent Teams with Adaptive Task Graphs

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06320](https://arxiv.org/abs/2605.06320)  
**OpenReview**: [https://openreview.net/forum?id=sjSjyEGmnu](https://openreview.net/forum?id=sjSjyEGmnu)  
**Code**: [https://github.com/emieczkowski/latte](https://github.com/emieczkowski/latte)  
**Area**: LLM Agent  
**Keywords**: Language Agent Teams, Adaptive Task Graphs, Multi-Agent Collaboration, Dynamic Scheduling, Fault Tolerance  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/improving_the_efficiency_of_language_agent_teams_with_adaptive_task_graphs/](https://en.papernotes.org/NeurIPS2026/llm_agent/improving_the_efficiency_of_language_agent_teams_with_adaptive_task_graphs/)  

## TL;DR
Addressing the dichotomy between rigid static pipelines and chaotic decentralized agent groups, this paper introduces LATTE, a distributed-systems-inspired orchestration framework where LLM teams collaboratively maintain an evolving task graph via formal mutation operators, dramatically cutting token usage and wall-clock latency while boosting task accuracy and system interpretability.

## Background & Motivation
Multi-agent systems powered by large language models have exhibited remarkable potential in tackling sophisticated, multi-step challenges spanning software engineering, exploratory data analysis, and scientific workflows. However, existing multi-agent architectures have fundamentally coalesced around two extreme paradigms, each carrying severe intrinsic trade-offs. On one end of the spectrum, rigid pipeline-based frameworks such as MetaGPT and ChatDev impose static, predetermined roles and waterfall task decompositions before execution even commences. When agents encounter unpredictable environmental feedback, latent tool failures, or evolving implementation requirements during runtime, these static structures lack the plasticity needed to reorganize dependencies. Consequently, early-stage hallucinations or faulty upstream assumptions propagate unchecked down the pipeline, leading to systemic failures.

Conversely, unstructured, fully decentralized agent swarms provide maximum exploratory flexibility but frequently devolve into coordination chaos. Lacking an explicit shared ground truth and dependency-tracking scaffolding, independent agents frequently suffer from concurrent write hazards, overwrite each other's code, produce redundant work, and erroneously declare victory prematurely. Furthermore, when tasks demand sequential reasoning, unconstrained peer-to-peer broadcasting inundates agent context windows with irrelevant noise, accelerating context collapse and driving up token costs. This tension highlights a fundamental dilemma in multi-agent system design: coordination structure is essential to maintain consistency, yet hard-coded, over-specified architectures stifle the dynamic adaptability that gives modern language models their problem-solving power.

To resolve this conflict, the authors draw inspiration from distributed computing protocols—specifically dynamic task graphs and work-stealing scheduling—to formulate multi-agent coordination as an online, agent-driven graph maintenance protocol. **Core idea: formalize language agent collaboration around an evolving directed acyclic task graph, enabling a two-tier hybrid model where workers propose local task discoveries and an orchestrator serializes graph mutations to achieve maximal parallelism and robust fault tolerance.**

## Method

### Overall Architecture
LATTE (Language Agent Teams for Task Evolution) orchestrates a team of agents consisting of a Lead ($\ell$) and multiple Workers ($\mathcal{W}$). The entire collaboration centers around a shared dynamic coordination graph $G_t = (V_t, E_t, \lambda_t)$ at round $t$. Nodes $v \in V_t$ represent individual subtasks, directed edges $(u, v) \in E_t$ encode completion dependencies (subtask $v$ cannot begin until predecessor $u$ is finished), and a status mapping $\lambda_t: V_t \to (\mathcal{A} \cup \{\bot\}) \times S$ tracks ownership and lifecycle status across five discrete states: `pending`, `assigned`, `in_progress`, `done`, and `verified`.

The execution protocol proceeds in two phases: an initial Phase 0 planning stage where the Lead ingests the high-level prompt and seeds an initial skeleton graph $G_0$, followed by Phase 1 iterative dynamic execution. In each round, the framework computes the "frontier" $F_t$ of immediately executable tasks with satisfied dependencies. Idle Workers autonomously claim ready tasks or receive assignments from the Lead. As Workers execute their subtasks, they can propose structural additions via graph mutation operators upon encountering unexpected complexities, while the Lead monitors heartbeats to release stragglers and selectively inject verification nodes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Description τ & Environment"] --> B["Lead Initial Graph Planning<br/>Seed Skeleton G0"]
    B --> C["Frontier Identification & Concurrency<br/>Compute Ready Queue Ft"]
    C --> D["Worker Self-Scheduling & Execution<br/>Autonomous Claim or Lead Assign"]
    D --> E["Dynamic Graph Mutation Proposals<br/>Discover Subtasks / Signal Complete"]
    E --> F["Heartbeat Monitoring & Fault Recovery<br/>Release Stragglers / Verify High-Risk Nodes"]
    F -->|Remaining Nodes in Graph| C
    F -->|All Nodes Verified & Done| G["Synthesize & Output Final Artifact GT"]
```

### Key Designs

**1. Formal Graph Mutation Operators: Invariant-Preserving Operations for Agent Coordination**

Unlike traditional multi-agent frameworks where communication contracts rely entirely on implicit, fuzzy natural language prompts, LATTE establishes seven formal graph mutation operators with rigorous preconditions and postconditions. These operators strictly delineate authority between local execution and global coordination while preserving the Directed Acyclic Graph (DAG) invariant. Workers, restricted to their local execution traces, possess the rights to propose new nodes via `Discover(v, deps)` and signal milestone completion via `Complete(v)`. Conversely, operators with graph-wide consequences—including assigning tasks `Assign(v, w)`, reallocating stalled nodes `Release(v)`, force-completing nodes `Close(v)`, and inserting quality checks `Verify(v)`—are exclusively controlled by the Lead. Preconditions prevent cycle generation (e.g., `Discover` requires $\text{deps} \subseteq V_t$ and acyclicity verification), ensuring that runtime modifications never corrupt the topological execution order.

**2. Frontier-Driven Self-Scheduling: Maximizing Parallelism via Decentralized Work Claiming**

At each round $t$, the orchestrator dynamically identifies the frontier set $F_t$, which defines the queue of immediately actionable tasks:
$$F_t := \{v \in V_t \mid \text{status}(v) = \texttt{pending} \ \land \ \forall (u, v) \in E_t, \text{status}(u) = \texttt{done}\}$$
Instead of bottlenecking the Lead with dispatching every single atomic subtask, LATTE implements a work-stealing principle from parallel supercomputing: idle Workers proactively inspect $F_t$ and invoke `Claim(v)` directly. When multiple Workers attempt to claim the same frontier node simultaneously, a lightweight FIFO serialization resolves contention, granting ownership to the first claimant while prompting others to re-evaluate remaining frontier items. This mechanism scales Worker deployment to $\min(|F_t|, |\mathcal{W}|)$, achieving the theoretical upper bound of parallelism allowable under the current dependency graph without incurring centralized dispatch latency.

**3. Probabilistic Meta-Reasoning and Scoped Context Windows: Decoupling Proposal from Evaluation**

The paper provides a Bayesian meta-reasoning interpretation of task graph evolution, modeling coordination as posterior inference over the combinatorial space of valid DAG structures: $P(G_t \mid D_t) \propto P(D_t \mid G_t) P(G_t)$, where $D_t$ represents the cumulative execution history. Because a single agent cannot feasibly digest the global trace history without suffering severe "lost-in-the-middle" context degradation, LATTE adopts a Metropolis-Hastings-inspired division of labor. Each Worker $w_i$ observes only its local execution trace $d_t^{(i)}$ and samples a local structural modification proposal $g_t^{(i)\prime} \sim Q(\cdot \mid g_t^{(i)}, d_t^{(i)})$. The Lead, shielded from full code implementations and internal Worker chatter, evaluates the candidate union graph against global structural goals. This strict context scoping (Workers capped at 20 recent messages, the Lead capped at 10) prevents memory overload and curbs token inflation while sustaining coherent collective deliberation.

**4. Adaptive Heartbeat Monitoring and Emergent Verification: Mitigating Stragglers and Halting Cascading Failures**

To address the vulnerability of multi-agent chains to hung processes or infinite retry loops, LATTE implements an automated heartbeat threshold ($H=4$). If an assigned Worker fails to emit any substantive action across 4 consecutive rounds, the orchestrator alerts the Lead to a potential stall. The Lead can immediately trigger `Release(v)`, resetting the node to `pending` and detaching the stalled agent, allowing an idle teammate to pick up the task. In addition, rather than mandating uniform, cost-prohibitive review steps across all subtasks, the Lead selectively invokes `Verify(v)` on high-uncertainty or critical-path nodes. Invoking `Verify` splices an explicit review node $v_{\text{ver}}$ ahead of downstream dependents, dynamically adjusting quality control intensity to the empirical difficulty of the task.

### A Worked Example
Consider a representative Debugging task in a signal-processing repository:
1. **Planning**: The Lead analyzes the repo failure logs and uses `Discover` to initialize $G_0$ with three independent audit nodes: `filter_test`, `fft_core`, and `matrix_norm`.
2. **Concurrent Claim**: Idle Workers Dev1 and Dev2 inspect frontier $F_0$ and concurrently issue `Claim(filter_test)` and `Claim(fft_core)`, respectively. Both are granted ownership and execute unit tests in parallel.
3. **Dynamic Discovery**: While debugging `filter_test`, Dev1 discovers that normalization silently underflows when processing zero-padded signals. Instead of marking the task done, Dev1 emits `<discover_task id="fix-underflow" dependencies="filter_test">` to declare a newly revealed downstream fix.
4. **Straggler Handling**: Dev2 encounters an intractable numerical issue in `fft_core` and produces no successful actions for 4 rounds. The heartbeat mechanism triggers an alert; the Lead issues `Release(fft_core)`. Dev3, having just finished its own assigned task, claims `fft_core`, applies a vectorization patch, and runs tests to green. All dependencies resolve, leading to full suite pass and successful termination.

## Key Experimental Results

### Main Results
LATTE was evaluated across three newly constructed collaborative benchmarks: Exploratory Data Analysis (opaque HR dataset with 3 planted latent ground truths), Repository Debugging (8 planted numerical bugs in a signal processing library), and Library Extension (completing 2 existing classes and building 6 modular text processing utilities). Teams consisted of 5 agents (1 Lead + 4 Workers or 5 peers) evaluated across two base LLMs (Claude Sonnet 4-6 and GPT-5.2) over 300 total experimental runs.

| Coordination Architecture | Aggregate Accuracy (%) | Aggregate Tokens (K) | Wall-clock Time (min) | Overwrites (per trial) | Concurrent Writes (per trial) |
|---|---|---|---|---|---|
| **LATTE (Ours)** | **80 ± 4** | **148 ± 14** | **3.5 ± 0.3** | **4.3** | **1.0** |
| Leader-Worker Hierarchy | 70 ± 5 | 379 ± 51 | 5.9 ± 0.6 | 22.8 | 8.5 |
| Decentralized Peer Team | 74 ± 4 | 419 ± 47 | 3.7 ± 0.3 | 35.4 | 11.5 |
| Static Task Graph (Ablation) | 58 ± 5 | 297 ± 40 | 6.0 ± 0.6 | - | - |
| MetaGPT (Rigid SOP Pipeline) | 34 ± 7 | 397 ± 59 | 11.5 ± 1.2 | - | - |

Breaking down task-specific performance: LATTE achieved 96 ± 1% accuracy in Data Analysis (outperforming MetaGPT's 75%), 100 ± 0% in Debugging (matching Decentralized while beating Static Graph's 44% and MetaGPT's 32%), and 40 ± 2% in Library Extension (surpassing Decentralized's 27% and Leader-Worker's 23%).

### Ablation Study & Micro-Coordination Quality
To analyze how dynamic graph operations impact coordination efficiency and execution health, the authors compared LATTE against static graphs and unstructured architectures across micro-coordination telemetry:

| Metric / Evaluation Dimension | LATTE (Dynamic Graph) | Static Task Graph (Frozen $G_0$) | Improvement / Phenomenon Observed |
|---|---|---|---|
| Mean Node Completion Time (s) | **39.2** | 75.6 | 48.1% faster execution per node ($p < 0.01$) |
| 95th Percentile Straggler Latency (s) | **130** | 294 | 2.3× reduction in worst-case tail delays |
| Initial Seed Graph Size (nodes) | 3.8 ± 2.0 | 8.3 ± 1.8 | Nimble initial planning (14.5s vs 16.7s) |
| Lead Active Rounds (%) | 30.8% | 14.8% | Dynamic re-planning yields 6 fewer Worker rounds |
| Worker Idle Round Suppression (%) | **48.7%** idle | 0% (always active) | Suppresses redundant compute when work is unavailable |
| Wasted Discarded Output (chars/trial) | **5,236** | 45,436 (L-W) / 78,062 (Dec.) | 88.5%–93.3% reduction in abandoned, conflicting code |
| Inter-Agent Messages (count/trial) | **20.4** | 31.4 (L-W) / 34.8 (Dec.) | 35%–41% fewer communication round-trips |

### Key Findings
- **Dynamic Graph Expansion Reflects Genuine Discovery**: In LATTE runs, `Discover` emerged as the single most frequently invoked operator. Teams routinely expanded task topologies well beyond the initial $G_0$, demonstrating that rigid upfront planning is structurally ill-suited for exploratory, real-world tasks.
- **Selective Verification Scaled Naturally with Problem Hardness**: Leads triggered `Verify` in 19% of trials, clustering almost entirely in challenging trials that required an average of 18.1 rounds to resolve, whereas simpler trials completing in 8.1 rounds had zero verification interventions.
- **Radical Reduction in Multi-Agent Code Clashes**: In decentralized teams, unconstrained edits led to an average of 35.4 file overwrites and 11.5 concurrent write collisions per trial, producing over 78,000 discarded characters. LATTE reduced concurrent write conflicts down to 1.0 per trial through explicit dependency-aware task boundaries.

## Highlights & Insights
- **Bridging Distributed Systems Principles to LLM Coordination**: Translating task graph invariants, work-stealing, and heartbeat monitoring into agent execution protocols provides an elegant middle ground between rigid pipelines and uncontrolled chatrooms.
- **Frontier-Gated Compute Conservation**: By calculating $F_t$ and only waking agents with genuine work on the frontier, LATTE keeps agents suppressed for 48.7% of rounds, drastically slashing API costs without bottlenecking progress.
- **Externalized, Auditable Coordination State**: Because every collaboration event translates into a discrete graph mutation, multi-agent reasoning paths, deadlocks, and stragglers become transparently inspectable on the task graph, resolving the notorious "black box" diagnostic challenge of multi-agent systems.

## Limitations & Future Work
- **Initial Graph Planning Overhead**: For trivial or short tasks where a single agent could resolve the query in one pass, seeding the graph and managing operators incurs latency that may offset parallel gains.
- **Dependency on Clearly Partitionable Tasks**: The empirical validation centers heavily on code modification and data analysis where subtask boundaries and tests are relatively clean; adapting discrete graph operators to ambiguous, highly interwoven creative tasks remains open.
- **Static Team Size**: The current evaluation fixed team size to $N=5$ to align with MetaGPT; dynamically expanding or shrinking the pool of agents based on frontier depth is a natural next step.

## Related Work & Insights
- **vs MetaGPT / ChatDev**: While MetaGPT relies on fixed, irreversible functional roles (Product Manager, Architect, QA) operating over a sequential SOP, LATTE allows agents to discover and insert new dependencies on the fly, avoiding catastrophic downstream failure when upfront assumptions break down.
- **vs Decentralized Teams**: Unstructured multi-agent teams suffer from explosive context accumulation, redundant message ping-pong, and file clashing; LATTE enforces a shared source of truth that serializes mutations while preserving parallel execution.
- **vs Static Task Graph Schedulers (HEFT / NABBIT)**: Classic distributed schedulers assume task DAGs and processing costs are fully known in advance. LATTE pioneered natural language agent coordination where the graph itself is dynamically populated, explored, and pruned at runtime.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates multi-agent coordination as an evolving DAG with formal invariant-preserving operators, grounded in a Bayesian meta-reasoning perspective.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates accuracy, token consumption, latency, and comprehensive micro-coordination telemetry (overwrites, collisions, wasted characters) across 300 multi-model trials.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear, mathematically rigorous, with clean conceptual analogies linking distributed systems to LLM teams.
- Value: ⭐⭐⭐⭐⭐ Delivers an actionable, open-source orchestration blueprint that drastically reduces multi-agent API costs and synchronization bugs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MAGE: Multi-Agent Self-Evolution with Co-Evolutionary Knowledge Graphs](https://en.papernotes.org/NeurIPS2026/llm_agent/mage_multi_agent_self_evolution_with_co_evolutionary_knowledge_graphs/)
- [\[NeurIPS 2026\] Mstar: Every Task Deserves Its Own Memory Harness](mstar_every_task_deserves_its_own_memory_harness.md)
- [\[NeurIPS 2026\] LensDesigner: A Self-Improving Agent for Optical Lens Design](https://en.papernotes.org/NeurIPS2026/llm_agent/lensdesigner_a_self_improving_agent_for_optical_lens_design/)
- [\[ACL 2026\] AdaRubric: Task-Adaptive Rubrics for Reliable LLM Agent Evaluation and Reward Learning](../../ACL2026/llm_agent/adarubric_task-adaptive_rubrics_for_reliable_llm_agent_evaluation_and_reward_lea.md)
- [\[NeurIPS 2026\] Conformal Agent Error Attribution](conformal_agent_error_attribution.md)

</div>

<!-- RELATED:END -->
