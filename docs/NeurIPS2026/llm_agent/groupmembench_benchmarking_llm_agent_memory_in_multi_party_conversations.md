---
title: >-
  [Paper Note] GroupMemBench: Benchmarking LLM Agent Memory in Multi-Party Conversations
description: >-
  [NeurIPS 2026][LLM Agent][agent memory] Addressing the limitation of existing LLM agent memory systems designed solely for dyadic single-user settings, this paper introduces GroupMemBench, the first multi-party conversation benchmark evaluating long-term group memory, exposing a severe collapse in existing systems under multi-user structures and Theory-of-Mind lexical shifts (reaching only 46.0% average accuracy).
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "agent memory"
  - "multi-party conversation"
  - "group dynamics"
  - "theory of mind"
  - "benchmark"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/groupmembench_benchmarking_llm_agent_memory_in_multi_party_conversations/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/groupmembench_benchmarking_llm_agent_memory_in_multi_party_conversations/) for clean math rendering, diagrams, and cross-venue search.

# GroupMemBench: Benchmarking LLM Agent Memory in Multi-Party Conversations

**Conference**: NeurIPS 2026  
**arXiv**: [2605.14498](https://arxiv.org/abs/2605.14498)  
**Code**: [https://github.com/Jingbo-Y/GroupMemBench](https://github.com/Jingbo-Y/GroupMemBench)  
**Area**: LLM Agent  
**Keywords**: agent memory, multi-party conversation, group dynamics, theory of mind, benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/groupmembench_benchmarking_llm_agent_memory_in_multi_party_conversations/](https://en.papernotes.org/NeurIPS2026/llm_agent/groupmembench_benchmarking_llm_agent_memory_in_multi_party_conversations/)  

## TL;DR
Addressing the limitation of existing LLM agent memory systems designed solely for dyadic single-user settings, this paper introduces GroupMemBench, the first multi-party conversation benchmark evaluating long-term group memory, exposing a severe collapse in existing systems under multi-user structures and Theory-of-Mind lexical shifts (reaching only 46.0% average accuracy).

## Background & Motivation
Large Language Model (LLM)-powered agents are increasingly deployed as personal assistants and workplace collaborators, where their long-term efficacy hinges on memory mechanisms capable of extracting, consolidating, and retrieving relevant facts across lengthy dialogues (e.g., MemGPT, Mem0, HippoRAG, Hindsight). However, prevailing memory architectures and standardized benchmarks (such as LoCoMo, LongMemEval, and MemoryBench) are almost exclusively built around dyadic, single-user interactions. In realistic team workspaces like Slack channels or Microsoft Teams project threads, agents must continually operate in multi-party settings, engaging with multiple users who simultaneously interact with the agent and with each other.

Transitioning from a single-user setting to multi-party conversations introduces three critical dimensions that flat dialogue histories fail to capture. First is **group dynamics**: multi-party interactions cannot be reduced to a sequence of one-on-one chats, as they encompass complex thread branching, multi-user replies, collaborative consensus-building, and evolving decision changes. Second is **speaker-grounded belief tracking**: the author's identity is an intrinsic component of the utterance's semantic payload; identical statements from different speakers warrant distinct memory updates, and the querying user's specific role, preferences, and permissions dictate the ground-truth answer. Third is **audience-adapted language driven by Theory of Mind (ToM)**: human speakers naturally adapt their terminology based on their audience's background (for instance, an engineer referring to "PPO" while a manager discusses "alignment," or "token" denoting an authentication credential in systems versus a subword unit in NLP), creating substantial surface lexical shifts across roles that severely degrade dense retrieval.

Prior benchmarks overlook these multi-party dimensions, and existing memory systems typically treat `user_id` as an isolated storage namespace or overwrite conflicting assertions rather than maintaining coexisting beliefs. **The core idea of this paper is to build GroupMemBench, an end-to-end framework combining graph-grounded multi-party conversation synthesis with an adversarial Solve-Judge-Refine query generation pipeline, systematically stress-testing agent memory systems across group dynamics, speaker-grounded tracking, and audience-adapted language shifts.**

## Method

### Overall Architecture
GroupMemBench consists of two tightly coupled pipelines: a **Graph-Grounded Conversation Synthesis Pipeline** that generates coherent, structured multi-party conversations across diverse projects, and an **Adversarial Query Construction Pipeline** operating under a Solve-Judge-Refine loop to enforce genuine difficulty.

In the dialogue synthesis phase, topological progression is decoupled from message rendering. A dynamic knowledge graph tracks domains, topics, phases, users, and message nodes, guiding traversal path sampling across channel posts, threaded replies, and cross-project interactions. In the query generation phase, questions across six orthogonal dimensions explicitly condition on the asking user $u_q$ as a first-class citizen, ensuring that the ground-truth answer directly depends on the asker's identity and conversational context.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment Setup<br/>Domain / Topic / Phase / User Persona Graph"] --> B["1. Graph-Guided Path Sampling & Situational Context Assembly<br/>Channel Posts / Threaded Replies / Cross-Project Bridges"]
    B --> C["2. Realism Perturbation Injection & ToM Message Generation<br/>Noise / Disagreements / Style Jitter / Decision Changes"]
    C --> D["3. Asker Binding & Six-Dimensional Query Design<br/>Conditioning Answers on Asker Identity u_q"]
    D --> E["4. Solve-Judge-Refine Adversarial Loop<br/>Iterative Attack Against Retrieval Baselines"]
    E --> F["GroupMemBench Evaluation Benchmark<br/>123 Topics / 120K Turns / 2.7M Tokens"]
```

### Key Designs

**1. Graph-Guided Path Sampling & Situational Context Assembly: Decoupling Dialogue Topology from Text Generation**
To prevent long-horizon synthetic conversations from devolving into repetitive loops while preserving authentic multi-threaded channel structures, the environment is formalized as a dynamic directed graph $\mathcal{G}=(\mathcal{V}, \mathcal{E})$. Nodes encompass domains $d$, topics $\tau$, phases $\phi$, users $u$, and dynamically instantiated messages $m$. Each phase carries status goals, start/target dates, and owners; each user has a persona profile with distinct tone, style, and expertise descriptors. For every message, the generator samples one of three graph traversal paths according to mixture weights $(p_{\text{post}}, p_{\text{reply}}, p_{\text{cross}}) = (0.20, 0.60, 0.20)$.

For threaded reply generation, parent message selection balances preferential attachment, linear recency decay, and a post-over-reply bias:
$$w(m) = (1+r_m)^{1.3} \cdot \mathbb{1}[r_m < 4 \lor 0.35] \cdot \max\left(0.15,\, 1 - \frac{a_m}{20}\right) \cdot (2.0 \text{ if } m \text{ is a post else } 1.0)$$
where $r_m$ denotes the current reply count of message $m$, and $a_m$ is its message age. Coupled with a rolling phase-memory ledger (tracking Decided items, Open Questions, and Pending Commitments every 8 messages), this mechanism guarantees continuous task progression and natural conversation pacing.

**2. Realism Perturbation Injection & ToM Message Generation: Simulating Authentic Team Cognitive Friction**
To ensure the corpus does not present an unrealistically pristine environment, the generation policy introduces four stochastic perturbation classes: (1) **subtle noise messages** (~5% rate), injecting minor factual errors, stale information, or off-topic remarks; (2) **disagreement turns** (~25% of replies), challenging assumptions, raising feasibility concerns, or proposing counter-evidence; (3) **stylistic imperfections** (~20% rate), introducing typos, sentence fragments, and ultra-short replies (1–6 words); and (4) **decision changes** (~5% of eligible phases), explicitly reversing previously agreed-upon technical decisions or deadlines mid-phase and documenting the shift as ground truth. Conditioned on Theory of Mind personas, participants adopt role-specific vocabulary tailored to their audience, establishing authentic lexical hurdles.

**3. Asker Binding & Six-Dimensional Query Design: Elevating Asker Identity to a First-Class Input**
Unlike conventional memory benchmarks evaluated via $a = f_{\text{ans}}(q, \mathcal{M})$, GroupMemBench formalizes the objective as $a = f_{\text{ans}}(q, u_q, \mathcal{M}_T)$, binding each question to a specific user $u_q$. The benchmark evaluates six distinct capabilities:
- **Multi-Hop Reasoning**: Chaining evidence scattered across distant messages and threads linked via indirect pivot statements.
- **Knowledge Update**: Probing dynamic consensus shifts anchored to explicit decision changes, requiring the system to retrieve updated facts over obsolete ones.
- **Term Ambiguity**: Formulating questions in the asker's role vocabulary while ground-truth evidence resides in another role's distinct terminology.
- **User-Implicit Reasoning**: Using first-person references ("What did I suggest..."), forcing the agent to resolve the query against the asker's specific historical persona.
- **Temporal Reasoning**: Combining relative time markers ("by EOD this Friday") with absolute message timestamps to reason over project schedules.
- **Abstention**: Asking about unmentioned facts to test resistance to hallucination and proper refusal calibration.

**4. Solve-Judge-Refine Adversarial Loop: Grounding Benchmark Hardness in Empirical Failure**
To ensure queries present genuine challenges rather than trivially solvable lookups, candidate questions undergo a four-stage adversarial filter:
- *Anchor Selection*: Filtering candidate messages containing target entities and verifying concrete answerability.
- *Initial Composition*: Proposing candidate questions and gold references based on anchor evidence.
- *Solve-Judge-Refine*: Running a competitive retrieval-based agent solver against the drafted question, evaluated by a GPT-5 judge. If the solver succeeds, the prompt is iteratively refined to introduce distractors and greater reasoning hops. A question is accepted only when the retrieval baseline empirically fails.
- *Output Generation*: Recording the finalized question, gold answer, asker ID, and ground-truth evidence trace.

## Key Experimental Results

### Main Results
Eight baseline systems spanning both passive RAG methods (BM25, dense retrieval, GraphRAG) and active agent memory architectures (Mem0, MemGPT, A-Mem, HippoRAG, Hindsight) were evaluated across all four domains (Technology, Finance, Healthcare, Manufacturing). Ingestion used `gpt-4o-mini`, answering used `GPT-5`, and dense retrieval utilized `text-embedding-3-large`.

| Paradigm | Method | Multi-Hop | Update | Ambiguity | Implicit | Temporal | Abstention | Average |
|---|---|---|---|---|---|---|---|---|
| RAG Baselines | BM25 | 40.11 | 25.23 | 14.15 | 40.82 | 54.94 | 77.98 | 43.22 |
| RAG Baselines | text-embedding-3-large | 36.26 | 23.36 | 21.70 | 46.94 | 32.72 | 75.23 | 38.04 |
| RAG Baselines | GraphRAG | 12.09 | 14.02 | 19.81 | 14.29 | 05.56 | 66.97 | 20.56 |
| Agent Memory Systems | Mem0 | 21.98 | 04.67 | 11.32 | 20.41 | 16.67 | 82.57 | 25.73 |
| Agent Memory Systems | MemGPT | 22.53 | 17.76 | 20.75 | 28.57 | 12.42 | 77.98 | 28.15 |
| Agent Memory Systems | A-Mem | 35.16 | 22.43 | 26.42 | 46.94 | 23.46 | 67.89 | 35.10 |
| Agent Memory Systems | HippoRAG | 39.56 | 27.10 | 30.19 | 42.86 | 29.63 | 75.23 | 39.72 |
| Agent Memory Systems | Hindsight | **42.31** | 17.76 | **37.74** | 40.82 | **54.94** | 77.06 | **46.01** |

### Ablation Study & Efficiency Trade-offs
The table below reports per-domain average ingestion cost (LLM and embedding API calls) and on-disk storage footprints across the four benchmark domains.

| System | Ingestion Cost (USD/Domain) | On-Disk Storage (GB) | Pareto Efficiency Status | Key Characteristic |
|---|---|---|---|---|
| MemGPT | 0.43 | 0.69 | Low-cost boundary | Pure embedding store; cheap but accuracy is capped at 28.15% |
| HippoRAG | 8.64 | 5.76 | Pareto frontier | Entity-centric graph retrieval yields strong performance-to-cost ratio |
| A-Mem | 26.13 | 6.60 | Pareto dominated | Cost reaches $26.13/domain but accuracy lags behind HippoRAG |
| Mem0 | 18.41 | 0.99 | Pareto dominated | Atomic fact extraction collapses on knowledge updates (4.67%) |
| Hindsight | 32.10 | 4.25 | High-accuracy boundary | Note reflection achieves top accuracy (46.01%) at steep computational cost |
| GraphRAG | 12.51 | 3.00 | Severely lagging | Community summarization loses fine-grained conversational facts (20.56%) |

### Key Findings
- **Memory ingestion discards vital multi-party topological features**: A basic BM25 baseline with zero semantic processing during ingestion achieves 43.22% average accuracy, outperforming four of the five specialized agent memory systems (Mem0, MemGPT, A-Mem, HippoRAG). Current systems compress turns into isolated atomic facts, obliterating the threaded links and speaker contexts necessary for multi-party reasoning.
- **Retrieval constitutes the primary failure mode over reasoning**: Error attribution reveals that across all baselines, retrieval failures account for 41%–79% of incorrect responses, whereas reasoning failures (given the gold message) account for only 7%–24%. Once the relevant message is placed in the prompt context, modern LLMs reliably synthesize correct answers.
- **Term ambiguity remains an unsolved representational barrier**: In conditional accuracy evaluations factoring out retriever quality ($P(\text{correct} \mid \text{gold retrieved})$), temporal questions are effectively solved, whereas term ambiguity remains below 40% across nearly all models. Even when the supporting evidence is successfully retrieved, agents struggle to bridge lexical shifts induced by role-specific Theory of Mind.

## Highlights & Insights
- **Paradigm shift beyond single-user dyadic memory**: Demonstrates that treating `user_id` as an isolated storage partition fails in collaborative environments, establishing group dynamics, belief tracking, and audience adaptation as three foundational pillars of multi-party memory.
- **Graph-grounded structural synthesis**: Decouples graph walk path sampling (channel posts, replies, cross-project bridges) from language generation, effectively overcoming the repetitive drift and lack of structure typical of long-horizon LLM dialogues.
- **Adversarial Solve-Judge-Refine verification**: Avoids trivial retrieval by admitting only queries that empirical search proves challenging against strong baselines, guaranteeing high discrimination power.

## Limitations & Future Work
- **Omission of workplace permissions and privacy**: The benchmark assumes all channel interactions are transparent to the agent, omitting private direct messaging, role-based access control (RBAC), and confidential context boundaries.
- **Text-only communication setting**: Real workplace collaboration involves multi-modal artifacts such as shared documents, code snippets, issue tracker URLs, and architectural diagrams, which are not currently simulated.
- **Absence of a native multi-party memory solution**: While establishing the benchmark and diagnosing systemic failure modes, the paper does not propose a novel memory architecture explicitly designed to address multi-party structure preservation and speaker-conditioned retrieval.

## Related Work & Insights
- **vs. LoCoMo / LongMemEval / MemoryBench**: Existing benchmarks exclusively evaluate dyadic interactions between a single user and an assistant, failing to test multi-speaker attribution, conflicting viewpoint resolution, or cross-role lexical mapping.
- **vs. EverMemBench**: While EverMemBench evaluates multi-party dialogue, its speakers are homogeneous chat participants without role-based personas or audience-adapted language, leaving agents unprobed on Theory-of-Mind shifts and user-implicit reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first formal benchmark and problem formulation for LLM agent memory in multi-party conversations.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 4 domains, 120,000 dialogue turns, 8 competitive baselines, and comprehensive failure-mode attribution.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured with clear mathematical definitions, intuitive visualizations, and thorough appendix documentation.
- Value: ⭐⭐⭐⭐⭐ Provides a vital diagnostic benchmark guiding the design of next-generation collaborative enterprise agents and multi-user memory architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](evomembench_benchmarking_agent_memory_from_a_self_evolving_perspective.md)
- [\[NeurIPS 2026\] Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents](harness_the_memory_a_holistic_evaluation_of_memory_substrates_in_memory_agents.md)
- [\[NeurIPS 2026\] LITMUS: Benchmarking Behavioral Jailbreaks of LLM Agents in Real OS Environments](litmus_benchmarking_behavioral_jailbreaks_of_llm_agents_in_real_os_environm.md)
- [\[NeurIPS 2026\] Personalize-then-Store: Benchmarking and Learning Personalized Memory for Long-Horizon Agents](personalize-then-store_benchmarking_and_learning_personalized_memory_for_long-ho.md)
- [\[NeurIPS 2026\] Multi-Head Recurrent Memory Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/multi_head_recurrent_memory_agents/)

</div>

<!-- RELATED:END -->
