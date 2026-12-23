---
title: >-
  [Paper Note] Scaling Multi-Agent Intelligence with Substrate-Centric Coordination
description: >-
  [ICLR 2027][LLM Agent][Multi-Agent Systems] ScaleMAS introduces a substrate-centric coordination datastore with bounded citation-weighted retrieval, enabling LLM multi-agent systems to scale up to 128 agents with lower compute and high fault tolerance.
tags:
  - ICLR 2027
  - LLM Agent
  - Multi-Agent Systems
  - Substrate-Centric Coordination
  - Citation-Weighted Retrieval
date: 2026-12-19
content_hash: 2286e0d1fcc4b9cf
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/scaling_multi-agent_intelligence_with_substrate-centric_coordination/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/scaling_multi-agent_intelligence_with_substrate-centric_coordination/) for clean math rendering, diagrams, and cross-venue search.

# Scaling Multi-Agent Intelligence with Substrate-Centric Coordination

**Conference**: ICLR 2027  
**arXiv**: [2610.16120](https://arxiv.org/abs/2610.16120)  
**OpenReview**: [https://openreview.net/forum?id=70D4hbURD3](https://openreview.net/forum?id=70D4hbURD3)  
**Area**: LLM Agent  
**Keywords**: Multi-Agent Systems, Substrate-Centric Coordination, Citation-Weighted Retrieval, Asynchronous Communication, Scalability  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/scaling_multi-agent_intelligence_with_substrate-centric_coordination/](https://en.papernotes.org/ICLR2027/llm_agent/scaling_multi-agent_intelligence_with_substrate-centric_coordination/)  

## TL;DR
This paper introduces ScaleMAS, a substrate-centric coordination framework where asynchronous LLM agents interact through an append-only datastore of linked messages with bounded, citation-weighted retrieval, outperforming agent-centric and blackboard baselines at lower compute while scaling up to 128 agents and tolerating mid-run failures.

## Background & Motivation
Scaling a group of cooperative LLM agents should ideally amplify collective intelligence, yet empirical studies routinely report superlinear inference compute, diminishing returns, or even negative gains compared to a single agent under the same budget. The authors diagnose three failure modes that worsen as group size $N$ grows: first, reading burden scales with the group because all-to-all message passing (such as Multi-Agent Debate) and central coordinators (such as AOrchestra) route every peer's or sub-agent's output into a reader's context, risking context overflow; second, useful information is diluted by a growing volume of intermediate work of unknown quality; third, individual agent failures become routine at scale, yet fixed workflows (such as MetaGPT and ChatDev) and single-coordinator hubs break easily when any member stalls or crashes.

These failures share a common root in agent-centric design, where coordination topology is hardwired into agent prompts, fixed roles, or messaging loops. Recent blackboard-style systems attempt to externalize coordination into a shared context (e.g., DeLM) or shared filesystem, which relieves single-point fragility by decoupling peers. However, a shared context still grows linearly with group size, and a shared filesystem bounds neither context intake nor provides any quality signal over a rising pile of files—leaving the first two bottlenecks unresolved.

The authors draw inspiration from a working precedent at the scale of billions of readers and writers: the Web. Search bounds attention by returning a small set of relevant hits, while hyperlinks support on-demand lineage traversal and supply an emergent importance signal (as in PageRank). **Core idea: move multi-agent coordination out of the agents and into a task-agnostic shared substrate (ScaleMAS), where asynchronous agents interact solely through three bounded operations—publish, search, and visit—over a linked message datastore ranked by lexical relevance plus peer citation weight.**

## Method

### Overall Architecture
ScaleMAS consists of three components: an append-only message datastore, three read/write operations exposed as tools, and deterministic rules governing writes and retrieval ranking. All $N$ agents run the exact same harness and prompt with no assigned roles, no peer-to-peer addressing, and no central orchestrator. Each agent retains its benchmark-specific tools (e.g., web search, Lean compiler, shell) alongside `publish`, `search`, and `visit`, operating asynchronously until it submits a final answer backed by an inspectable evidence chain.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["N Asynchronous LLM Agents<br/>No fixed roles, invoke task tools"] -->|Write intermediate work| B["Deterministic Provenance Rules on Write<br/>Verify ref existence & rationale explanation"]
    B -->|Accepted| C["Append-Only Message Datastore with Reference DAG<br/>Sequential IDs, immutable persistence"]
    B -.->|Rejected| A
    C -->|Peer citation update & global decay| D["Peer-Citation and Decay-Weighted Retrieval<br/>s_m + normalized BM25"]
    A -->|Query by text or fetch by ID| E["Decoupled Asynchronous Read-Write Interface<br/>publish / search / visit (at most k items)"]
    D -->|Return top-k messages & bidirectional links| E
    E -->|Bounded context intake| A
    A -->|Assemble evidence chain| F["Submit Final Answer / Code Patch"]
```

### Key Designs

**1. Deterministic Provenance Rules on Write: turning casual mentions into auditable dependencies**

In a shared store, hallucinated references or ungrounded citations would mislead readers and corrupt any link-based quality signal. ScaleMAS enforces two deterministic checks before `publish` accepts a message: every reference must name an already existing message or a resource exposed by the task's own tools, and the rationale field must explicitly name every reference and state what it contributed (e.g., ruling out a route or supplying a bound). Any message violating either rule is rejected with the offending reference named, and nothing is written. Requiring no LLM judge, these two lightweight rules guarantee that references always point backward in time and that every link represents a verifiable dependency.

**2. Append-Only Message Datastore with Reference DAG: persisting progress and decoupling membership**

To prevent lost work when agents crash and to keep historical references stable, the datastore $D$ is an append-only sequence of immutable messages. Each message records one unit of completed work as four fields: a sub-task description $u$ phrased in the present perfect with search-friendly wording, the resulting artifact $a$, a concise rationale $r$, and a set $R$ of up to 32 references (with $u$ and $a$ jointly capped at 256 or 1,024 tokens depending on the benchmark). Because messages receive sequential addresses and can only cite earlier entries, references form a directed acyclic graph (DAG) growing strictly at its newest end. Crucially, the substrate never displays a message's author or citation weight, forcing readers to judge content by its text and lineage; because messages outlive their producers, failed agents lose only unpublished local context and returning or newly joined agents can catch up immediately.

**3. Peer-Citation and Decay-Weighted Retrieval: curating quality without a central judge**

As a group scales, the datastore accumulates dead ends, wrong hypotheses, and partial leads, causing purely lexical retrieval (such as BM25 alone) to drown in noisy or redundant text. Inspired by PageRank, ScaleMAS maintains a dynamic citation weight $s_m \in [0, 1)$ for each message: every new message starts at $s_0 = 0$; whenever a later message cites $m$ (counted once per citing message), its weight moves a fraction $\alpha$ of the way toward 1; and at every group step, all weights decay by a factor $\gamma$ (set to $\alpha = 0.3, \gamma = 0.98$; citations to external task resources carry no weight):

$$s_m \leftarrow s_m + \alpha(1 - s_m), \qquad s_m \leftarrow \gamma s_m$$

During retrieval, only messages with a positive lexical relevance score are considered, and candidates are ranked by summing citation weight and normalized BM25 relevance (breaking ties in favor of earlier messages):

$$\mathrm{score}(q, m) = s_m + \frac{\mathrm{Rel}(q, m)}{\max_{m' \in D} \mathrm{Rel}(q, m')}$$

By restricting ranking to lexically matching messages, citation weight reorders relevant candidates without surfacing unrelated ones, allowing heavily reused evidence to rise naturally while abandoned leads fade over time.

**4. Decoupled Asynchronous Read-Write Interface: keeping per-read context strictly bounded**

To break the linear growth of reading burden with group size, ScaleMAS shifts from sender-driven push to reader-driven pull via two complementary read operations. When an agent does not yet know which entries matter, `search(q)` queries by free text and returns at most $k = 8$ top-ranked messages; when a search hit or reference list already points to specific entries, `visit(m_1, \dots, m_j)` fetches up to $k = 8$ named messages directly. Both operations return the four message fields along with its outgoing references and up to 8 most recent incoming citations (`referenced by`), enabling bidirectional traversal of the DAG. Regardless of whether 8 or 128 agents are writing, every read adds at most $k$ length-bounded messages to an agent's context, so intake scales only with how often the agent chooses to read.

### A Worked Example
A logged run from Contradiction Audit x8 (Docker documentation) illustrates how asynchronous agents coordinate across hundreds of steps without ever addressing one another:
1. At step 2, Agent 0 reads snippet 128 (stating that the installer shrank from 960 MB to 400 MB) and calls `publish` to record this fact as `Message 0` before moving on to other parts of the corpus.
2. At step 218, Agent 3 reads the edited snippet 121 (claiming the installer shrank from 960 MB to 720 MB), queries `search` with that sentence, and receives `Message 0` at rank 1.
3. Agent 3 opens snippet 128 to verify the original claim and publishes `Message 230` citing `Message 0` and both snippets, quoting the conflicting sentences verbatim in its rationale.
4. Later, Agents 1 and 2 run related searches and receive `Message 230` at ranks 5 and 6—entries that would have fallen outside the top 8 without citation weight. Three of the four agents correctly report this cross-file contradiction, whereas a single agent misses it entirely.

## Key Experimental Results

### Main Results
The authors evaluate ScaleMAS across four diverse agentic benchmarks: search-intensive **BrowseComp-Plus** (100 questions), reasoning-intensive **FATE** (Lean 4 theorem proving; 100 problems each for FATE-M and FATE-H), multi-step repository repair **SWE-bench Verified** (100 instances), and a newly constructed **Contradiction Audit** benchmark (16 open-source documentation corpora totaling 12,240 files, each injected with 20 natural, non-trivial factual contradictions; x4 = 160 snippets, x8 = 320 snippets). Performance is measured as Pass@N on the three third-party benchmarks and average fraction of contradictions found on Contradiction Audit, with identical harnesses, action budgets, and history summarization across all methods.

| Dataset (Backbone) | Group Size / Compute | Ours (ScaleMAS) | Parallel ReAct | MAD | DeLM | Key Takeaway |
|---|---|---|---|---|---|---|
| BrowseComp-Plus (Qwen3.5-9B) | $N=1 \to 16$ | 38.1% $\to$ 65.3% | Below Ours at all $N$ | 28%–32% | 26.0% ($N=16$) | At ~20M tokens/ex, 8 ScaleMAS (60.0%) far beats 16 DeLM (26.0%) |
| FATE-M (Qwen3.5-9B) | $N=1 \to 16$ | 24.0% $\to$ 56.0% | Below Ours at all $N$ | Declines after $N=32$ | $N=128 < N=8$ | Levels off just below 60% up to $N=128$ |
| SWE-bench Verified (Qwen3.5-9B) | Matched 80.0% score | 80.0% ($N=4$, 15.3M) | 80.0% ($N=8$, 28.3M) | — | — | Matches 8-agent ReAct accuracy with roughly half the tokens |
| Contradiction Audit x4 (Qwen3.5-9B) | $N=1 \to 16 \to 128$ | 4.1% $\to$ 29.4% $\to$ 50.9% | Below Ours at all $N$ | $\le$ 7% | $\le$ 7% | Improves at every doubling; MAD and DeLM stall below 7% |
| BrowseComp-Plus (Claude-5-Sonnet) | ~3.5M tokens/ex | 79.8% ($N=8$) | 72.0% ($N=4$) | 73.0% ($N=8$) | — | Leads all baselines at matched inference compute |
| Contradiction Audit x8 (Claude-5-Sonnet) | $N=1 \to 8$ | 10.6% $\to$ 57.5% | — | — | — | Lead widens steadily as group size increases |

(Note: main scaling curves are plotted as performance vs. log compute; the table summarizes exact figures reported in the text. Coordinator-based AOrchestra also trails ScaleMAS at matched compute.)

### Ablation Study
**1. Cross-Agent Communication Ablation (4 Qwen3.5-9B agents, Table 2)**

| Config | BrowseComp-Plus (%) | FATE-M (%) | SWE-bench Verified (%) | Contradiction Audit x4 (%) | Note |
|---|---|---|---|---|---|
| ScaleMAS (full model) | **55.1** | **42.0** | **80.0** | **10.0** | Full shared substrate |
| Private substrate | 46.8 | 38.0 | 71.6 | 6.6 | Partitioned by author; no cross-agent reading |
| w/o substrate (ReAct) | 38.0 | 36.0 | 68.0 | 8.1 | Independent ReAct agents without datastore |

**2. Citation Weight Ablation in Search Ranking (8 Qwen3.5-9B agents, Section 3.5)**

| Config | BrowseComp-Plus (%) | Contradiction Audit x4 (%) | FATE-M (%) | Note |
|---|---|---|---|---|
| Standard (BM25 + citation weight) | **60.0** | **23.1** | **49.0** (2.7M tokens) | Highest accuracy and lower token usage |
| BM25 only (w/o citation weight) | 40.8 | 9.7 | 42.0 (5.7M tokens) | Large drops; >2x tokens read on FATE-M |
| Random over matching messages | Comparable to BM25 | Comparable to BM25 | Comparable to BM25 | Lexical relevance alone barely beats random at $N=8$ |

### Key Findings
- **Citation weight drives search quality at scale**: Removing citation weight at $N=8$ drops accuracy by 19.2 points on BrowseComp-Plus and cuts Contradiction Audit x4 from 23.1% to 9.7%, while pure BM25 performs no better than random ordering over matching messages—confirming that lexical overlap alone cannot filter growing shared noise.
- **Peer citations curate genuine evidence and enable emergent division of labor**: Across BrowseComp-Plus runs, the fraction of messages lying on a correct answer's evidence chain increases monotonically from 29% in the bottom citation quintile to 85% in the top quintile, and messages naming gold evidence documents receive roughly twice as many peer citations as other source-citing messages. Moreover, the share of correct answers citing a peer's message that names a gold document never opened by the submitter grows from 9% ($N=2$) to 24% ($N=8$).
- **Larger groups reduce per-agent turns**: Mean turns per agent drop as group size grows (e.g., on BrowseComp-Plus from 304 to 205 with Qwen3.5-9B and from 150 to 94 with Claude-5-Sonnet), saving external task-tool calls while shifting effort toward datastore searches as agents reuse peer findings instead of rediscovering them.
- **Strong resilience to permanent failures and dynamic dropout**: On Contradiction Audit x4, adding one permanently failing agent to 7 healthy agents preserves the exact 19.4% score of 7 healthy agents alone, whereas DeLM collapses below 1%. Under independent per-step dropout $p$, 8 ScaleMAS agents still solve 22.0% of FATE-M problems even at $p=0.8$ (vs. 2.0% for 1 agent), whereas coordinator-based AOrchestra loses over half its score already at $p=0.2$.

## Highlights & Insights
- **Reader-controlled pull replaces sender-driven push**: Rather than compressing messages or pruning edges within a push topology, ScaleMAS hands context budget control to the reader via a fixed top-$k$ cap—a direct, broadly reusable transfer of Web-scale information access to LLM multi-agent harnesses.
- **Minimal deterministic rules elicit six emergent coordination behaviors**: With zero role prompts, learned routers, or LLM judges, three simple substrate rules spontaneously produce relay, correction, citation-based selection, lemma-level proof division, cross-agent matching, and adoption across diverse tasks.
- **Contradiction Audit fills a real gap in multi-agent scaling evaluation**: By keeping 20 high-quality injected contradictions fixed while padding distractors to $40n$ snippets, it isolates information dilution and cross-agent synthesis without changing task semantics.

## Limitations & Future Work
- **Inference-time only without coordination training**: As the authors note, ScaleMAS is currently applied purely at inference time on off-the-shelf models; training agents via RL or trajectory fine-tuning to write better search-oriented `sub_task` fields and choose optimal publish/search timing remains open.
- **Pass@N evaluation leaves final answer selection orthogonal**: On the three third-party benchmarks, Pass@N credits the group whenever any agent succeeds; while comparing against Parallel ReAct isolates coordination gains, real-world deployment still requires a reliable consensus or answer-selection layer.
- **Lexical BM25 retrieval and static decay limits**: Because BM25 rewards exact term overlap (requiring prompt instructions to use exact wording), semantically equivalent findings phrased differently may be missed; combining dense/hybrid retrieval, adaptive decay $\gamma$, and stress-testing echo-chamber risks beyond 128 agents are natural next steps.

## Related Work & Insights
- **vs Multi-Agent Debate (MAD) & Topology Optimization (e.g., G-Designer, GPTSwarm)**: These agent-centric methods decide who sends to whom, but context intake is still dictated by senders along graph edges and swells with connectivity; ScaleMAS decouples writers from readers and caps every read at $k$ messages.
- **vs Coordinator-Based Orchestration (e.g., AOrchestra, Magentic-One)**: Central coordinators provide explicit decomposition but funnel all sub-results into one bottleneck context and suffer severe single-point failure (losing >50% accuracy at $p=0.2$ dropout); ScaleMAS trades explicit central control for high fault tolerance and emergent self-coordination.
- **vs Blackboard Shared Context / Filesystems (e.g., DeLM, CORAL)**: Prior LLM blackboards decouple peers but still suffer from unbounded shared contexts or unranked file piles; ScaleMAS effectively equips the blackboard with a hyperlinked, PageRank-style search engine to solve both reading burden and information dilution.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Bringing Web-style bounded search and peer-citation ranking into an agent coordination substrate is remarkably clean and directly resolves the three core scaling bottlenecks.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans four diverse benchmarks, two LLM backbones, scaling up to 128 agents, failure/dropout stress tests, dual ablations, and eight detailed case studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, restrained and crystal-clear method exposition, and unusually informative appendices with benchmark construction and logged trajectories.
- Value: ⭐⭐⭐⭐⭐ Provides a general, harness-agnostic, training-free blueprint for scaling multi-agent intelligence alongside a controllable new benchmark (Contradiction Audit).

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution](jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution.md)
- [\[ICLR 2027\] Prompted Identity Degrades Cooperation in Multi-Agent LLM Systems](prompted_identity_degrades_cooperation_in_multi-agent_llm_systems.md)
- [\[NeurIPS 2026\] Economy of Minds: Emerging Multi-Agent Intelligence with Economic Interactions](../../NeurIPS2026/llm_agent/economy_of_minds_emerging_multi_agent_intelligence_with_economic_interactions.md)
- [\[ACL 2025\] METAL: A Multi-Agent Framework for Chart Generation with Test-Time Scaling](../../ACL2025/llm_agent/metal_a_multi-agent_framework_for_chart_generation_with_test-time_scaling.md)
- [\[ICLR 2027\] MetaExp: Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling](metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en.md)

</div>

<!-- RELATED:END -->
