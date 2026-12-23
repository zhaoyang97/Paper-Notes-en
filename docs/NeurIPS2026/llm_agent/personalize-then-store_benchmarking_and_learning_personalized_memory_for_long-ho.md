---
title: >-
  [Paper Note] Personalize-then-Store: Benchmarking and Learning Personalized Memory for Long-Horizon Agents
description: >-
  [NeurIPS 2026][Others][Agent Memory] Benchmarks personalized agent memory systems via PerMem-Bench and demonstrates that session-level storage gating improves long-horizon memory retention under fixed budgets.
tags:
  - NeurIPS 2026
  - Others
  - Agent Memory
  - Personalized Memory
  - Storage Gating
date: 2026-10-31
content_hash: 260525535neurips
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/personalize-then-store_benchmarking_and_learning_personalized_memory_for_long-ho/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/personalize-then-store_benchmarking_and_learning_personalized_memory_for_long-ho/) for clean math rendering, diagrams, and cross-venue search.

# Personalize-then-Store: Benchmarking and Learning Personalized Memory for Long-Horizon Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.25535](https://arxiv.org/abs/2605.25535)  
**OpenReview**: [https://openreview.net/forum?id=3wV4ePxWe2](https://openreview.net/forum?id=3wV4ePxWe2)  
**Code**: [https://github.com/yeonjun-in/PerMemBench](https://github.com/yeonjun-in/PerMemBench)  
**Area**: Others  
**Keywords**: Agent Memory Systems, Personalized Memory, Storage Gating, Long-Horizon Interactions, Evaluation Benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/personalize-then-store_benchmarking_and_learning_personalized_memory_for_long-ho/](https://en.papernotes.org/NeurIPS2026/llm_agent/personalize-then-store_benchmarking_and_learning_personalized_memory_for_long-ho/)  

## TL;DR
This paper introduces PerMem-Bench, the first personalized memory benchmark capturing multi-year, multi-domain interactions with dynamic user persona shifts, alongside a session-level storage gating framework that selectively skips transient sessions to boost long-term memory retention under constrained budgets.

## Background & Motivation
As large language model (LLM) agents are increasingly deployed in real-world personal and professional environments, users interact with them across diverse domains over extended periods spanning weeks, months, or even years. Because LLMs lack native cross-session persistent state, external memory architectures (such as Mem0, Memory-R1, MemGPT, and A-mem) have become indispensable for sustaining coherent long-horizon dialogues. However, existing memory systems universally adopt static, "one-size-fits-all" storage policies that apply uniform extraction and update criteria to all users, implicitly presuming that "worth-storing" contexts are homogeneous across individuals.

This universal paradigm contradicts a fundamental reality: users exhibit pronounced behavioral heterogeneity in their agent utilization across different domains. For instance, for Alice, recipe advice represents an ongoing culinary journey demanding consistent context preservation, while travel planning consists of isolated, transactional inquiries. Conversely, Bob treats travel planning as a high-stakes, memory-intensive project for honeymoon preparation, whereas his recipe queries are purely transient. Under a one-size-fits-all policy, an agent inevitably expends limited memory capacity on transient interactions, leading to the premature eviction of critical contexts required for genuine long-horizon projects. Furthermore, existing benchmarks (such as LoCoMo, HalluMem, PersonaMem, and LongMemEval) suffer from severe limitations: they either restrict dialogues to single casual domains or limit user profiling to static demographic traits, entirely missing behavioral differences in agent use patterns.

To resolve this critical limitation, memory systems must transition from uniform retention toward user-adaptive management: inferring each individual's distinct "worth-storing" contexts from their history and selectively recording them. **Core idea: introduce PerMem-Bench, the first benchmark capturing multi-year, multi-domain dialogues across heterogeneous personas, and propose session-level storage gating to selectively bypass memory operations for transient interactions, concentrating limited memory budgets on long-horizon tasks.**

## Method

### Overall Architecture
The framework encompasses two integrated pillars: the automated PerMem-Bench generation pipeline and the plug-and-play session-level storage gating paradigm. In the benchmark construction phase, user profiles are assigned across 20 canonical domains to build structured life skeletons and integrated multi-year timelines, which are subsequently synthesized into rich dialogues via an isolated dual-simulator architecture. At runtime, any underlying memory system (such as Mem0, Memory-R1, or RMM) is wrapped with a storage gating module that inspects incoming sessions and determines whether to perform memory operations or bypass them entirely.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Interaction Session<br/>Current dialogue and historical context"] --> B["User Profiling & Life Skeleton<br/>Participation a / Frequency f / Necessity m"]
    B --> C["Session-level Storage Gating<br/>Greedy / Context-aware / Structure-aware"]
    C -->|Classified as Transient| D["Bypass Storage Operations<br/>Preserve limited memory capacity"]
    C -->|Classified as Long-horizon| E["Extract and Store Memory<br/>Write project state to Memory Bank"]
    E --> F["Dynamic Retention & Lifecycle Management<br/>Recency eviction / Maximize Retention Rate"]
```

### Key Designs

**1. Heterogeneous Agent Use Profiling and Life Skeleton Synthesis: Decoupling Domain Identity from Memory Necessity**

Prior evaluations implicitly treat memory necessity as an intrinsic property of a domain rather than a user-specific choice. To reflect real-world diversity, this work curates a taxonomy of 20 domains based on Nemotron-Persona-USA and assigns each persona $p$ and domain $d$ a metadata triplet $\mathcal{M}_{p,d} = (a_{p,d}, f_{p,d}, m_{p,d})$, denoting domain participation, frequency, and memory necessity ($m_{p,d} \in \{0, 1\}$). Crucially, $m_{p,d}$ is dictated entirely by user intent rather than the domain itself. For memory-required domains ($m_{p,d} = 1$), the pipeline generates a life skeleton structured as interconnected projects consisting of multiple event sessions, annotated with gold-standard reference memories: persistent user traits (`user_profile`) and project milestones (`ongoing_state`). Conversely, transient domains ($m_{p,d} = 0$) generate standalone, disconnected events without reference memories, anchoring ground-truth personalization.

**2. Longitudinal Behavioral Shift Modeling: Simulating Dynamic Profile Transitions**

User interests are rarely static over extended horizons; career transitions, completed goals, or lifestyle shifts prompt major changes in agent use. To capture this reality, the authors extend the static benchmark (PerMem-Benchs) into a dynamic counterpart (PerMem-Benchd). At the conclusion of the initial phase, a deterministic transition protocol demotes an active memory-required domain to transient status (signifying project completion) while introducing new longitudinal and transient domains from the unselected pool. An LLM synthesizes a plausible overarching life event narrative that justifies these shifts simultaneously, stitching the subsequent skeleton onto the timeline to produce continuous trajectories spanning 25 to 32 months. This design provides the first empirical testbed for evaluating whether memory gating can detect and adapt to behavioral drift.

**3. Dual-Simulator Dialogue Generation and Session-Level Storage Gating: Zero-Intervention Realism and Adaptive Filtering**

To produce high-fidelity conversations without artificial fact-dumping, dialogue generation employs strictly decoupled simulators. The user simulator is supplied with event goals and reference memories framed as background traits or emergent decisions, guided by turn-level check prompts to surface facts organically. The agent simulator has no access to the skeleton or reference memories, relying solely on parametric knowledge and its dynamic memory bank. In deployment, session-level storage gating acts as an external filter evaluating three contextual depths: Greedy (examining only current session surface text), Context-aware (incorporating a sliding window of recent session summaries), and Structure-aware (maintaining a persistent structural note that clusters sessions into projects and isolates). By modeling relational dependencies, the Structure-aware approach approximates domain-level pattern discovery and allows retroactive reassignment of earlier ambiguous sessions.

### Loss & Training
The evaluation targets inference-time memory retention and gating classification accuracy without retraining the underlying LLM backbones. Memory performance is quantified via the Memory Retention Rate (RR), which computes the fraction of time that a reference memory $r \in \mathcal{R}$ remains present in the memory bank $\mathcal{M}_t$ over its designated lifespan $[t_{\text{start}}(r), T_{\text{target}}(r)]$:

$$RR = \frac{\sum_{r \in \mathcal{R}} \sum_{t=t_{\text{start}}(r)}^{T_{\text{target}}(r)} \mathbb{I}(r \in \mathcal{M}_t)}{\sum_{r \in \mathcal{R}} \left(T_{\text{target}}(r) - t_{\text{start}}(r) + 1\right)}$$

To circumvent the prohibitive computational cost of querying LLM judges across every session, the inner sum is approximated by uniformly sampling $K = 20$ checkpoints including the initial and terminal sessions:

$$\sum_{t=t_{\text{start}}(r)}^{T_{\text{target}}(r)} \mathbb{I}(r \in \mathcal{M}_t) \approx \frac{|S(r)|}{K} \sum_{t \in \hat{S}(r)} \mathbb{I}(r \in \mathcal{M}_t)$$

The indicator $\mathbb{I}(r \in \mathcal{M}_t)$ is adjudicated by gpt-5-nano performing binary semantic verification over the top-10 retrieved entries from $\mathcal{M}_t$ using $r$ as the query.

## Key Experimental Results

### Main Results
The table below presents the session-level gating classification performance across PerMem-Benchs and PerMem-Benchd, reporting F1 score, False Negative Rate (FNR), and False Positive Rate (FPR):

| Backbone Model | Gating Method | PerMem-Benchs F1 (↑) | FNR (↓) | FPR (↓) | PerMem-Benchd F1 (↑) | FNR (↓) | FPR (↓) |
|---|---|---|---|---|---|---|---|
| Qwen3-14B | Greedy | 0.660 | 0.457 | 0.117 | 0.657 | 0.444 | 0.178 |
| Qwen3-14B | Context-aware | 0.434 | 0.715 | 0.008 | 0.477 | 0.665 | 0.071 |
| Qwen3-14B | Structure-aware | **0.844** | 0.115 | 0.280 | **0.805** | 0.110 | 0.461 |
| gpt-5-mini | Greedy | 0.733 | 0.301 | 0.259 | 0.715 | 0.287 | 0.378 |
| gpt-5-mini | Context-aware | 0.751 | 0.287 | 0.211 | 0.733 | 0.261 | 0.375 |
| gpt-5-mini | Structure-aware | **0.795** | 0.018 | 0.652 | **0.784** | 0.010 | 0.782 |

### Ablation Study
The core benchmark statistics across 20 personas for both static and dynamic configurations are summarized below:

| Metric | PerMem-Benchs Min | Max | Avg | PerMem-Benchd Min | Max | Avg |
|---|---|---|---|---|---|---|
| # Sessions | 26 | 78 | 54 | 62 | 148 | 104 |
| Timeline (months) | 15 | 20 | 17 | 25 | 32 | 28 |
| Total Tokens | 126K | 522K | 314K | 340K | 1M | 634K |
| Avg. Tokens / Session | 3.9K | 7.7K | 5.8K | 3.6K | 8.1K | 6.1K |
| # Reference Memories | 38 | 72 | 53 | 78 | 146 | 97 |

### Key Findings
- **Relational modeling infers domain patterns but suffers from transition inertia**: Structure-aware gating achieves an F1 score of up to 0.844 on PerMem-Benchs, significantly outperforming purely session-level methods. However, when a longitudinal domain shifts to transient status, Structure-aware predictions collapse immediately post-shift due to over-reliance on pre-established project clusters. Conversely, Greedy maintains invariant accuracy across transitions.
- **Oracle gating delivers massive retention gains under tight budgets**: Across Mem0, Memory-R1, and RMM, perfect knowledge of user patterns (Oracle) yields substantial retention improvements over the universal baseline. This gain is most pronounced under tighter memory budgets (e.g., 100 to 200 entries), where saving capacity from transient noise is critical.
- **Current gating accuracy remains an active bottleneck**: In practice, Greedy and Context-aware methods underperform the universal policy due to high FNR (evicting necessary sessions), while Structure-aware yields only modest improvements. Closing the gap between current baselines and Oracle represents the primary frontier for personalized memory research.

## Highlights & Insights
- **From Universal to Personalized Memory**: Shifting the memory design paradigm from uniform extraction to personalized storage gating provides a principled solution to memory pollution in long-horizon interactions.
- **Automated Long-Horizon Simulation Pipeline**: Combining lifestyle profiling, life skeleton integration, and dual-simulator generation creates a high-fidelity synthetic benchmark spanning multi-year horizons with zero manual labor.
- **Structural vs. Local Reasoning Trade-off**: The empirical findings illuminate a core trade-off: structural reasoning excels at identifying multi-session projects in stationary settings, whereas local reasoning offers greater resilience against sudden behavioral shifts.

## Limitations & Future Work
- **Cohort Scale**: The benchmark currently features 20 users; scaling the automated pipeline to hundreds of diverse personas is needed to cover edge behavioral distributions.
- **Coarse Behavioral Profiling**: Agent use patterns are modeled primarily through binary participation and necessity flags, omitting fine-grained task-level variations and mixed-intent sessions.
- **Storage-Only Personalization**: The current gating framework operates solely at the write stage, lacking personalized retroactive deletion or consolidation mechanisms to prune obsolete memories.

## Related Work & Insights
- **vs Mem0 / Memory-R1 / RMM**: Prior memory systems focus on internal extraction, graph indexing, or RL-driven updates under universal assumptions. Session-level storage gating acts as an orthogonal meta-controller that boosts their resource efficiency.
- **vs LoCoMo / LongMemEval / AMemGym**: Existing memory benchmarks evaluate factual recall in single-domain casual chat or rely purely on static user traits. PerMem-Bench addresses the neglected dimension of cross-domain behavioral heterogeneity over multi-year timelines.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the personalized memory problem and introduces session-level storage gating.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous multi-year simulation, meta-evaluation with human and LLM judges, and detailed multi-budget analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear framing, crisp terminology, and cohesive logical progression.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational benchmark and reference framework for long-horizon personal AI agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] RL-Guided Temporal Localization for Dual-Channel Retrieval in Long-Horizon Agent Memory](https://en.papernotes.org/NeurIPS2026/llm_agent/rl-guided_temporal_localization_for_dual-channel_retrieval_in_long-horizon_agent/)
- [\[NeurIPS 2026\] Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents](harness_the_memory_a_holistic_evaluation_of_memory_substrates_in_memory_agents.md)
- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] LPS-Bench: Benchmarking Safety Awareness of Computer-Use Agents in Long-Horizon Planning under Benign and Adversarial Scenarios](lps_bench_benchmarking_safety_awareness_of_computer_use_agents_in_long_hori.md)
- [\[NeurIPS 2026\] Beyond Suspicious Steps: Ontological Trust in Long-Horizon Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/beyond_suspicious_steps_ontological_trust_in_long_horizon_agents/)

</div>

<!-- RELATED:END -->
