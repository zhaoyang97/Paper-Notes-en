---
title: >-
  [Paper Note] GroupMemBench: Benchmarking LLM Agent Memory in Multi-Party Conversations
description: >-
  [NeurIPS 2026][LLM Agent][Agent Memory] Addressing the limitation of existing agent memory systems tailored exclusively to dyadic single-user settings, this paper introduces GroupMemBench, the first multi-party long-term conversation memory benchmark, showing that leading memory systems collapse under group dynamics and are even outperformed by bare BM25 retrieval.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Agent Memory"
  - "Multi-Party Conversation"
  - "Belief Tracking"
  - "Theory-of-Mind Lexical Drift"
  - "Adversarial Benchmarking"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/groupmembench_benchmarking_llm_agent_memory_in_multi-party_conversations/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/groupmembench_benchmarking_llm_agent_memory_in_multi-party_conversations/) for clean math rendering, diagrams, and cross-venue search.

# GroupMemBench: Benchmarking LLM Agent Memory in Multi-Party Conversations

**Conference**: NeurIPS 2026  
**arXiv**: [2605.14498](https://arxiv.org/abs/2605.14498)  
**Code**: [https://github.com/microsoft/GroupMemBench](https://github.com/microsoft/GroupMemBench)  
**Area**: LLM Agent  
**Keywords**: Agent Memory, Multi-Party Conversation, Belief Tracking, Theory-of-Mind Lexical Drift, Adversarial Benchmarking  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/groupmembench_benchmarking_llm_agent_memory_in_multi-party_conversations/](https://en.papernotes.org/NeurIPS2026/llm_agent/groupmembench_benchmarking_llm_agent_memory_in_multi-party_conversations/)  

## TL;DR
Addressing the limitation of existing agent memory systems tailored exclusively to dyadic single-user settings, this paper introduces GroupMemBench, the first multi-party long-term conversation memory benchmark, showing that leading memory systems collapse under group dynamics and are even outperformed by bare BM25 retrieval.

## Background & Motivation
Large Language Model (LLM) agents are increasingly expanding from one-on-one personal assistants to team-wide workplace collaborators deployed in enterprise communication environments (such as Slack and Microsoft Teams channels). To sustain effective assistance over extended interaction horizons, agents heavily depend on long-term memory architectures that extract, consolidate, and retrieve relevant facts from historical interactions. However, contemporary agent memory architectures (such as MemGPT, Mem0, A-Mem, HippoRAG, and Hindsight) as well as existing evaluation benchmarks (including LoCoMo, LongMemEval, and MemoryBench) are almost exclusively anchored in dyadic single-user settings—presuming flat, alternating question-answer timelines where every observation originates from and pertains to a single user.

When deployed into realistic multi-party conversations, this fundamental oversimplification triggers systemic failure. Transitioning to group memory introduces three qualitatively distinct dimensions: (i) Group dynamics featuring multi-branch reply threads, concurrent debates, and cross-project topics that cannot be reduced to a concatenated single-user stream; (ii) Speaker-grounded belief tracking, where speaker identity forms an intrinsic semantic component of each statement, requiring agents to maintain coexisting, sometimes conflicting beliefs across users and resolve queries conditioned on the specific asking user; and (iii) Audience-adapted language governed by human Theory of Mind (ToM), where speakers adapt terminology to their peers (e.g., "token" denoting an NLP subword to a data scientist but an authentication credential to a systems engineer), causing severe cross-role lexical shifts.

Prior benchmarks failed to measure these phenomena because their dialogues lack speaker-bound references and multi-party structures. **The core idea of this paper is to decouple group conversation synthesis into a typed knowledge graph traversal with controlled realism perturbations, paired with a Solve-Judge-Refine adversarial query pipeline that binds questions to specific askers across six orthogonal dimensions, exposing the structural and semantic failure modes of agent memory.**

## Method

### Overall Architecture
The GroupMemBench construction pipeline comprises two tightly integrated phases: graph-guided multi-party dialogue synthesis with controllable reply topologies, and asker-conditioned adversarial query generation. The pipeline first plans conversational trajectories over a four-level structural backbone graph, realizing realistic, noisy multi-user conversations via LLMs. It then anchors queries to documented decision changes and entities, generating questions for specific askers and refining them through an automated solver-judge loop to ensure rigorous empirical difficulty.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Graph Modeling & Persona Initialization<br/>Domain / Topic / Phase / User Schema"] --> B["Path-Based Context Sampling<br/>Channel Post / Thread Reply / Cross-Project"]
    B --> C["Perturbed Dialogue Synthesis & Phase Memory<br/>Injecting Noise / Disagreement / Decision Flips"]
    C --> D["Anchor Selection & Query Generation<br/>Binding Asker Identity Across 6 Dimensions"]
    D --> E["Solve-Judge-Refine Validation Loop<br/>Iterative Adversarial Hardening"]
    E --> F["Benchmark Release & System Evaluation<br/>Cross-System Accuracy & Ingestion Cost Trade-off"]
```

### Key Designs

**1. Typed Knowledge Graph and Path-Based Context Sampling: Decoupling Topology from Generation**
Monolithic prompt-based generation inevitably degenerates into repetitive chitchat or off-topic drift over long horizons. To enforce structural realism, the environment is modeled as a directed graph $\mathcal{G}$ with four backbone node types: Domains (projects), Topics, Phases (temporally bounded sub-problems), and Users. Each user is endowed with a persona $\mathcal{C}_u$ comprising role, expertise, and disjointly sampled tone and style; each phase defines concrete status progression schemas (Risks, Milestones, or Work Items). Messages are produced by sampling three distinct graph traversal paths with mixture weights $(0.2, 0.6, 0.2)$:
- **Channel Post** ($d\to\tau\to\phi\to u$): Guided by a post-need score to initiate new sub-threads in nascent phases;
- **Threaded Reply** ($d\to\tau\to\phi\to m\to u$): Guided by phase-heat scores and a preferential attachment weight combining reply count, recency decay, and post-over-reply bias to build deep conversation trees;
- **Cross-Project Bridge** ($u\to\phi\to\tau\to d\xrightarrow{\text{rel.}} d'\to\tau'\to\phi'\to u'$): Walking shared domain categories to connect matching roles across sibling projects for cross-team consultations.

**2. Realism Perturbations and Rolling Phase-Memory Ledgers: Preventing Paraphrase Loops**
Real-world workplace conversations are messy and non-monotonic. The synthesis policy layer injects four stochastic realism perturbations: $\sim$5% subtle factual errors or stale noise messages, $\sim$25% substantive disagreement replies, $\sim$20% stylistic imperfections (typos, sentence fragments, and ultra-short 1–6 word replies), and $\sim$5% deliberate mid-phase decision reversals (e.g., rescheduling a finalized deadline), which are recorded as ground-truth metadata. To maintain thematic progression across long phases, the system enumerates 6 sub-issues upon phase initialization and updates a rolling ledger every 8 messages summarizing Decided items, Open questions, and Pending commitments.

**3. Asker-Bound Six-Dimensional Adversarial Queries and Solve-Judge-Refine Loop: Enforcing Real Hardness**
The evaluation evaluates memory-grounded question answering conditioned on the querying user $u_q$: $a = f_{\text{ans}}(q, u_q, \mathcal{M}_T)$. Crucially, the gold answer may differ for identical questions $q$ when asked by different users. The benchmark spans six orthogonal dimensions:
- **Multi-Hop Reasoning**: Chaining evidence across disjoint threads via indirect pivot references;
- **Knowledge Update**: Anchoring on decision changes to verify whether the agent prefers the latest consensus over superseded facts;
- **Term Ambiguity**: Asking questions in the asker's role-specific terminology while supporting evidence uses another role's phrasing, probing cross-ToM alignment;
- **User-Implicit Reasoning**: Resolving first-person references ("my pending task") grounded in user-specific histories;
- **Temporal Reasoning**: Combining relative temporal expressions with message timestamps;
- **Abstention**: Correctly refusing queries addressing unmentioned facts rather than hallucinating.
To guarantee benchmark rigor, candidate queries undergo an automated Solve-Judge-Refine loop: a baseline retrieval agent attempts the question; if it succeeds, the query is iteratively refined to increase difficulty, and only queries that defeat the baseline solver are accepted.

## Key Experimental Results

### Main Results
All baselines were standardized using gpt-4o-mini during memory ingestion and evaluated with GPT-5 as both the query answering agent and judge. The corpus spans four enterprise domains (Technology, Finance, Healthcare, Manufacturing) totaling 120,000 messages (30,000 per domain), evaluating standard RAG baselines alongside leading agent memory systems.

| Method / Paradigm | Multi-Hop (%) | Update (%) | Ambiguity (%) | Implicit (%) | Temporal (%) | Abstention (%) | Average (%) |
|---|---|---|---|---|---|---|---|
| **BM25 Baseline** | 40.11 | 25.23 | 14.15 | 40.82 | 54.94 | 77.98 | 43.22 |
| **text-embedding-3-large** | 36.26 | 23.36 | 21.70 | 46.94 | 32.72 | 75.23 | 38.04 |
| **GraphRAG** | 12.09 | 14.02 | 19.81 | 14.29 | 05.56 | 66.97 | 20.56 |
| **Mem0** | 21.98 | 04.67 | 11.32 | 20.41 | 16.67 | **82.57** | 25.73 |
| **MemGPT** | 22.53 | 17.76 | 20.75 | 28.57 | 12.42 | 77.98 | 28.15 |
| **A-Mem** | 35.16 | 22.43 | 26.42 | **46.94** | 23.46 | 67.89 | 35.10 |
| **HippoRAG** | 39.56 | **27.10** | 30.19 | 42.86 | 29.63 | 75.23 | 39.72 |
| **Hindsight** | **42.31** | 17.76 | **37.74** | 40.82 | **54.94** | 77.06 | **46.01** |

### Ablation & Efficiency Trade-off
The authors conducted a rigorous cost-performance analysis across all four domains, measuring ingestion API costs (USD) and on-disk storage footprints (GB):

| Method | Ingestion Cost / Domain (USD) | Storage (GB) | Average Accuracy (%) | Pareto Status |
|---|---|---|---|---|
| **BM25** | **0.00** | Minimal | 43.22 | Pareto-optimal (zero cost, high retrievability) |
| **MemGPT** | 0.43 | 0.69 | 28.15 | Cheap embedding ingest, capped accuracy (22–35%) |
| **Mem0** | 18.41 | 0.99 | 25.73 | Strictly dominated by HippoRAG & BM25 |
| **A-Mem** | 26.13 | 6.60 | 35.10 | High cost & storage, strictly dominated |
| **GraphRAG** | 12.51 | 3.00 | 20.56 | Trails HippoRAG by 14–25 points; dominated |
| **HippoRAG** | 8.64 | 5.76 | 39.72 | Pareto-optimal (entity-centric graph efficiency) |
| **Hindsight** | 32.10 | 4.25 | **46.01** | Pareto-optimal (top accuracy, but at 3.7× HippoRAG cost) |

### Key Findings
- **Memory ingestion erases multi-party conversation structure**: No system crosses 50% on Multi-Hop reasoning. Strikingly, a raw BM25 baseline with zero semantic processing during ingestion (43.22%) outperforms four out of the five agent memory systems (Mem0, MemGPT, A-Mem, HippoRAG). Active fact extraction designed for dyadic dialog aggressively strips out cross-speaker conversational context.
- **Unconditioned memory causes knowledge updates to collapse**: In Knowledge Update—where consensus dynamically shifts through multi-party debates—no system exceeds 28% accuracy. Mem0 plummets to 4.67% because its ingestion logic appends new atomic facts without speaker-conditioned overwriting or reconciliation.
- **Lexical shifts present an insurmountable representation barrier**: When isolating retrieval quality by evaluating $P(\text{correct} \mid \text{gold retrieved})$, Term Ambiguity remains below 40% across virtually all baselines. Even when the supporting message is successfully retrieved into context, agents fail to bridge cross-role ToM vocabulary gaps.

## Highlights & Insights
- **Challenging prevailing agent memory assumptions**: The paper provides decisive empirical evidence that active ingestion pipelines (summaries, atomic notes, graphs) built for single-user scenarios cause severe negative transfer in group environments.
- **Principled graph traversal for high-fidelity chat synthesis**: Combining preferential attachment, recency decay, and stochastic perturbation (disagreement, typos, decision flips) allows fully synthetic dialogues to tightly match authentic workplace communications across six G-Eval dimensions.
- **Adversarial generation via Solve-Judge-Refine**: Embedding automated difficulty verification directly within benchmark generation ensures sustained headroom and prevents premature saturation by frontier models.

## Limitations & Future Work
- **Scope limited to English text workplace interactions**: Does not currently encompass multimodal elements commonly shared in team channels (screenshots, architecture diagrams, attachments, audio snippets) or multilingual code-switching.
- **Static question-answering evaluation**: Memory is audited retrospectively via QA rather than through interactive, live multi-party dialogues where an agent must proactively intervene or selectively withhold responses.
- **Future Directions**: Developing native graph-structured memory systems that treat speaker identities and reply hierarchies as first-class indexing keys, coupled with bidirectional ToM alignment modules during ingestion.

## Related Work & Insights
- **vs Dyadic Long-Term Memory Benchmarks (LoCoMo, LongMemEval, MemoryBench)**: Prior benchmarks evaluate flat sequential chats with a single anonymous user; GroupMemBench introduces complex graph reply hierarchies, cross-project bridges, and asker-conditioned answers.
- **vs EverMemBench**: While EverMemBench included multiple speakers, its participants were homogeneous chat personas lacking role-specific Theory-of-Mind adaptations and adversarial speaker-conditioned querying.
- **vs Standard Agent Memory Systems (Mem0, MemGPT, HippoRAG)**: Existing frameworks treat `user_id` merely as a partition namespace rather than a semantic conditioning key; GroupMemBench establishes that group memory requires unified "speaker-belief-context" modeling.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first formal benchmark and evaluation taxonomy for multi-party agent memory, pioneering a critical new frontier.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ 120,000 messages across 4 enterprise domains, 6 adversarial dimensions, 8 baselines, paired with rigorous recall-versus-reasoning and cost-efficiency trade-off analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing decomposing the core challenge into three crisp sub-questions (Q1/Q2/Q3), supported by dense, illuminating empirical findings.
- Value: ⭐⭐⭐⭐⭐ Essential foundation for engineering the next generation of enterprise copilots, multi-agent workspaces, and group collaboration assistants.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective.md)
- [\[NeurIPS 2026\] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](memskill_learning_and_evolving_memory_skills_for_self_evolving_agents.md)
- [\[NeurIPS 2026\] Personalize-then-Store: Benchmarking and Learning Personalized Memory for Long-Horizon Agents](personalize-then-store_benchmarking_and_learning_personalized_memory_for_long-ho.md)
- [\[NeurIPS 2026\] Multi-Head Recurrent Memory Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/multi_head_recurrent_memory_agents/)
- [\[NeurIPS 2026\] BioXArena: Benchmarking LLM Agents on Multi-Modal Biomedical Machine Learning Tasks](bioxarena_benchmarking_llm_agents_on_multi-modal_biomedical_machine_learning_tas.md)

</div>

<!-- RELATED:END -->
