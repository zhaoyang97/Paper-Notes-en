---
title: >-
  [Paper Note] Rethinking How to Remember: Beyond Atomic Facts in Lifelong LLM Agent Memory
description: >-
  [NeurIPS 2026][LLM Agent][Lifelong Memory] A tri-granularity memory system maintaining raw dialogue anchors, atomic facts, and synthesized entity profiles with TextGrad-based prompt evolution.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Lifelong Memory
  - Entity Profile
  - Prompt Evolution
date: 2026-10-25
content_hash: e5108bdba2c8ec5c
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/rethinking_how_to_remember_beyond_atomic_facts_in_lifelong_llm_agent_memory/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/rethinking_how_to_remember_beyond_atomic_facts_in_lifelong_llm_agent_memory/) for clean math rendering, diagrams, and cross-venue search.

# Rethinking How to Remember: Beyond Atomic Facts in Lifelong LLM Agent Memory

**Conference**: NeurIPS 2026  
**arXiv**: [2605.19952](https://arxiv.org/abs/2605.19952)  
**Code**: [https://TMLR-TriMem.github.io](https://TMLR-TriMem.github.io)  
**Area**: LLM Agent  
**Keywords**: lifelong memory, tri-granularity representation, entity profile, prompt evolution, long-term interaction  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/rethinking_how_to_remember_beyond_atomic_facts_in_lifelong_llm_agent_memory/](https://en.papernotes.org/NeurIPS2026/llm_agent/rethinking_how_to_remember_beyond_atomic_facts_in_lifelong_llm_agent_memory/)  

## TL;DR
Addressing detail loss and shallow reasoning in existing LLM agent memory systems that rely on static prompts to extract atomic facts, this paper proposes TriMem—a tri-granularity architecture combining verbatim dialogue anchors, atomic facts, and synthesized entity profiles, coupled with TextGrad-based lifelong prompt optimization without parameter tuning.

## Background & Motivation
In long-horizon interactions and multi-turn conversations, large language model (LLM) agents are severely constrained by context window limitations. Text overflow inevitably occurs, leading to the loss of crucial historical interactions and fractured contextual coherence. Prevailing agent memory architectures—such as Mem0, MemoryOS, and SimpleMem—have broadly settled on an "extracted-fact" paradigm: they employ hand-crafted, static prompts to compress raw dialogue streams into atomic factual statements, which are subsequently indexed, retrieved via similarity matching, and injected into downstream reasoning prompts.

However, this fact-centric design creates an irreconcilable tension across the three fundamental stages of storage, retrieval, and reasoning. While compressing dialogue into structured facts drastically enhances retrieval efficiency and filters conversational noise, it constitutes lossy compression that irreversibly discards fine-grained modifiers and nuances (empirical analysis shows extracted facts lose 14.5% more answer-relevant tokens than the original dialogues). Furthermore, while single-hop questions can be answered via direct fact matching, multi-evidence queries requiring emotional inference, entity tendency modeling, and holistic synthesis expose a critical "shallow reasoning" bottleneck when fed only isolated factual snippets. In addition, highly heterogeneous conversational styles render static, handcrafted prompts brittle, causing erratic fact-extraction granularity across varied speakers and topics.

The core angle of attack is to decouple faithful storage, rapid indexing, and deep comprehension into dedicated representation granularities rather than forcing atomic facts to shoulder all three duties. **Core idea: establish a tri-granularity memory architecture, TriMem, that simultaneously maintains verbatim dialogue segments for storage fidelity, extracted atomic facts for efficient indexing, and synthesized entity profiles for holistic reasoning, while utilizing TextGrad to iteratively evolve prompts from answer feedback without any parameter updates.**

## Method

### Overall Architecture
The core philosophy of TriMem is to disentangle agent long-term memory into three coexisting levels of representation: bottom-level raw dialogues ensuring complete storage fidelity, mid-level multidimensional atomic facts guaranteeing efficient retrieval, and top-level entity profiles powering holistic comprehension. The memory lifecycle operates across three primary stages: memory construction, tri-granularity retrieval and reasoning, and lifelong prompt evolution.

During memory ingestion, raw dialogues are partitioned via overlapping sliding windows and parsed by a multidimensional extraction prompt into structured facts. Critically, each fact entry is explicitly bound to a source dialogue pointer and an entity identifier; facts associated with the same person are then incrementally consolidated into dynamic entity profiles. At inference time, the agent analyzes the incoming question to construct a targeted search query, retrieves top-$K$ relevant atomic facts, and traverses the pre-established indices to assemble both verbatim dialogue context and synthesized entity profiles. Finally, a senior evaluator reviews reasoning failures and backpropagates natural-language guidance to autonomously refine upstream prompts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Dialogue Stream"] --> B["Window Segmentation & Fact Extraction<br/>Overlapping windows maintain local coherence"]
    B --> C["Bidirectional Traceable Linking<br/>Bind source segment ID & person ID"]
    C --> D["Incremental Profile Synthesis<br/>Aggregate entity traits, roles, & dynamics"]
    E["User Query Input"] --> F["Intent Analysis & Search Query Generation<br/>Extract key info requirements & keywords"]
    F --> G["Similarity Matching on Atomic Facts<br/>Retrieve Top-K relevant factual entries"]
    G --> H["Tri-Granularity Context Assembly<br/>Fetch raw dialogue anchors + entity profile"]
    H --> I["Downstream LLM Holistic Reasoning"]
    I --> J["TextGrad Prompt Evolution<br/>Iteratively refine prompts from answer feedback"]
```

### Key Designs

**1. Dense Storage with Efficient Retrieval: Anchoring Raw Dialogue Details via Atomic Fact Indices**

Pure raw-dialogue RAG suffers from severe retrieval noise and poor efficiency, whereas pure atomic fact extraction inevitably causes irreversible loss of fine-grained details. TriMem reconciles this trade-off by retaining full raw dialogues as a dense storage foundation while using lightweight structured facts solely as rapid retrieval anchors.

Specifically, the system segments historical dialogue $\mathcal{H}$ into overlapping windows $w_i = \{(r_t, u_t)\}_{t=(i-1)s+1}^{\min(T, (i-1)s+l)}$ via sliding window $f_{\text{seg}}(\mathcal{H}; l, s)$ with window size $l$ and stride $s$, preventing conversational context from being artificially split across boundaries. The extraction prompt $\mathbf{p}_e$ defines an extensible multidimensional schema capturing lossless restatement $f_{\text{restate}}$, absolute timestamps $f_{\text{time}}$, mentioned persons $f_{\text{person}}$, and optional domain slots. Crucially, TriMem incorporates a source dialogue identifier $f_{\text{src}}$, binding each entry $e_i$ to its originating utterance slice $e_i.\mathrm{src} \triangleq \{r_t, u_t \in w_i\}$. During inference, top-$K$ entries $\mathcal{E}^*(q)$ are rapidly retrieved via embedding similarity in the compact fact space, and their source pointers $e_i.\mathrm{src}$ immediately recover the complete raw conversational segments, granting the downstream generator high retrieval precision without sacrificing contextual fidelity.

**2. Scattered Facts with Integrated Profile: Pre-Synthesizing Entity Semantics for Deep Reasoning**

When queries require aggregating scattered interactions, inferring behavioral habits, or reasoning over interpersonal relationships, presenting an LLM with disjointed factual fragments places an excessive cognitive burden on inference, frequently triggering reasoning failures. TriMem introduces an entity profile module $\mathrm{Prof}(p)$ that performs incremental semantic integration during memory ingestion.

The system groups extracted facts by identified person entities $p \in \mathcal{V}$:
$$\mathcal{E}_p = \{e_i \in \mathcal{E} \mid f_{\text{person}}^{(i)} = p\}$$
Guided by a profiling prompt $\mathbf{p}_\psi$, these person-specific facts are synthesized into a structured profile:
$$\mathrm{Prof}(p) = \phi(\mathcal{E}_p, \mathbf{p}_\psi)$$
This profile captures multifaceted entity understanding, including demographic attributes (gender, age, hometown), inferred personality traits, professional and educational background, personal interests, and evolving interpersonal dynamics. At reasoning time, retrieved facts activate corresponding entity profiles via their person identifiers. By pre-aggregating dispersed facts into holistic representations, the system eliminates the need for ad-hoc, error-prone multi-fact synthesis during question answering.

**3. Lifelong Evolution with Optimized Prompt: Parameter-Free Self-Refinement via TextGrad**

Static, handcrafted prompts struggle to cope with the wide diversity of conversational styles and implicit concepts (e.g., explicit versus implicit descriptions of work habits), and parameter fine-tuning is impractical when deploying commercial black-box models. TriMem integrates the TextGrad framework, treating the extraction prompt $\mathbf{p}_e$ and profile prompt $\mathbf{p}_\psi$ as joint natural-language parameters $\boldsymbol{\theta} = (\mathbf{p}_e, \mathbf{p}_\psi) \in \Sigma^* \times \Sigma^*$.

Given retrieved context $\mathcal{R}(q)$ and answer generation prompt $\mathbf{p}_a$, an advanced LLM judge (such as Claude Opus 4.6) evaluates response quality against reference answers $a^*$ and diagnoses upstream failures:
$$\mathbf{g}_e, \mathbf{g}_\psi = \frac{\partial \mathcal{L}}{\partial \boldsymbol{\theta}} = \mathrm{TextGrad}_{\mathrm{LLM}}(\mathcal{L}, \boldsymbol{\theta}) \in \Sigma^*$$
The textual gradients $\mathbf{g}_e$ and $\mathbf{g}_\psi$ provide concrete rewriting instructions, updating prompts via $\mathbf{p}_e^{(t+1)} = \mathbf{p}_e^{(t)} \oplus \mathbf{g}_e^{(t)}$ and $\mathbf{p}_\psi^{(t+1)} = \mathbf{p}_\psi^{(t)} \oplus \mathbf{g}_\psi^{(t)}$. Over iterative optimization rounds, the prompts autonomously learn crucial heuristics—such as mapping relative dates to absolute timestamps, preventing multi-fact dialogue collapse, and preserving exact adjectives in entity portraits—achieving robust lifelong evolution across distinct models and benchmarks.

### A Worked Example
Consider a multi-session query from the LoCoMo benchmark:
1. **Memory Ingestion & Structuring**: In Session 1, Bob mentions "working with 25 minutes on and 5 minutes off intervals." In Session 8, he notes "taking the national qualification test tomorrow on October 12, 2024." TriMem extracts factual entry $e_1$ (Person: Bob, Time: 2024-10-01, Statement: Uses 25+5 minute work-rest cycles) while tagging the raw dialogue pointer $e_1.\mathrm{src}$. The profile synthesis module incrementally records Bob's trait: "Habits: Adopts Pomodoro technique; Objectives: Preparing for computer certification exam."
2. **Intent Analysis & Retrieval**: When queried "Which productivity technique did Bob employ while preparing for his exam?", the query generator analyzes required information and extracts targeted search terms ("Bob, productivity technique, exam preparation"). Similarity matching pinpoints $e_1$ in the atomic fact index.
3. **Tri-Granularity Context Assembly**: The system supplies $e_1$, expands $e_1.\mathrm{src}$ to include verbatim dialogue context for ground-truth verification, and injects Bob's synthesized entity profile (explicitly resolving "25+5 intervals" to the Pomodoro technique). The LLM readily outputs an accurate, well-grounded answer.

## Key Experimental Results

### Main Results
On the representative long-context conversational memory benchmark LoCoMo, TriMem is evaluated across diverse model backbones against leading agent memory systems in terms of QA performance across four reasoning categories and retrieval token overhead.

| Model Backbone | Method | MultiHop (BLEU / F1) | Temporal (BLEU / F1) | OpenDomain (BLEU / F1) | SingleHop (BLEU / F1) | Average (BLEU / F1) | Token Cost |
|----------------|--------|----------------------|----------------------|------------------------|-----------------------|---------------------|------------|
| **GPT-4.1-mini** | LoCoMo (Full-Context) | 8.00 / 17.26 | 10.17 / 14.89 | 8.29 / 16.28 | 17.43 / 19.36 | 13.62 / 17.85 | 16,863 |
| GPT-4.1-mini | Naïve RAG | 11.49 / 13.24 | 20.52 / 28.80 | 11.79 / 10.75 | 22.85 / 30.29 | 19.59 / 25.64 | 1,119 |
| GPT-4.1-mini | Mem0 | 28.81 / 31.44 | 35.41 / 46.24 | 18.51 / 17.93 | 31.25 / 35.34 | 30.88 / 35.81 | 1,153 |
| GPT-4.1-mini | MemoryOS | 16.46 / 24.02 | 34.78 / 46.52 | 14.89 / 19.58 | 36.18 / 43.92 | 30.95 / 39.30 | 936 |
| GPT-4.1-mini | A-Mem | 15.11 / 20.66 | 41.57 / 50.94 | 11.18 / 13.20 | 38.25 / 43.72 | 33.01 / 39.10 | 1,276 |
| GPT-4.1-mini | LightMem | 32.93 / 40.33 | 47.53 / 55.23 | 18.31 / 21.91 | 37.68 / 48.39 | 37.66 / 46.69 | 695 |
| GPT-4.1-mini | SimpleMem | 32.40 / 39.33 | 43.69 / 58.01 | 19.56 / 24.50 | 43.41 / 53.99 | 39.97 / 50.30 | 587 |
| GPT-4.1-mini | **TriMem (Ours)** | **35.20** / **42.59** | **49.56** / **64.72** | **36.86** / **43.88** | **45.25** / **55.36** | **43.79** / **54.26** | 1,217 |
| **GPT-4o** | SimpleMem | 31.34 / 35.58 | 35.78 / 46.96 | 18.96 / 17.01 | 37.11 / 43.94 | 34.64 / 41.36 | 627 |
| GPT-4o | **TriMem (Ours)** | **40.36** / **46.00** | **51.39** / **60.41** | **39.27** / **50.15** | **40.61** / **47.78** | **42.73** / **50.23** | 1,272 |
| **Qwen3-8B** | SimpleMem | 23.39 / 30.39 | 24.66 / 34.51 | 14.04 / 15.39 | 35.73 / 41.26 | 29.81 / 36.25 | 608 |
| Qwen3-8B | xMemory | 28.44 / 39.13 | 28.65 / 35.41 | 17.76 / 21.57 | 40.66 / 50.57 | 34.49 / 43.51 | 2,230 |
| Qwen3-8B | **TriMem (Ours)** | **33.09** / **41.22** | **38.71** / **53.13** | **30.59** / **37.64** | **45.10** / **52.52** | **40.66** / **49.65** | 1,339 |

### Ablation Study
Ablation experiments conducted on LoCoMo isolating the contributions of Entity Profiles and Raw Dialogue pointers across different LLM backbones:

| Model Backbone | Configuration | MultiHop (BLEU/F1) | Temporal (BLEU/F1) | OpenDomain (BLEU/F1) | SingleHop (BLEU/F1) | Average (BLEU/F1) | Note |
|----------------|---------------|--------------------|--------------------|----------------------|---------------------|-------------------|------|
| GPT-4.1-mini | Full Model (Ours) | 35.20 / 42.59 | 49.56 / 64.72 | 36.86 / 43.88 | 45.25 / 55.36 | 43.79 / 54.26 | complete tri-granularity system |
| GPT-4.1-mini | w/o profile | 30.92 / 39.01 | 48.35 / 57.80 | 27.03 / 34.31 | 44.12 / 55.03 | 41.52 / 51.38 | severe drop in OpenDomain / MultiHop |
| GPT-4.1-mini | w/o dialogue | 31.88 / 39.20 | 48.66 / 57.25 | 30.61 / 39.50 | 40.34 / 50.26 | 39.92 / 49.02 | significant drop in SingleHop & details |
| Qwen3-8B | Full Model (Ours) | 33.09 / 41.22 | 38.71 / 53.13 | 30.59 / 37.64 | 45.10 / 52.52 | 40.66 / 49.65 | full model on open-source backbone |
| Qwen3-8B | w/o profile | 32.36 / 36.68 | 38.43 / 50.56 | 28.02 / 38.16 | 37.82 / 46.89 | 36.34 / 45.24 | average F1 drops by 4.41% |
| Qwen3-8B | w/o dialogue | 32.93 / 40.33 | 35.04 / 48.08 | 20.94 / 36.59 | 38.53 / 44.64 | 35.68 / 44.07 | average F1 drops by 5.58% |

On broader benchmarks, TriMem demonstrates robust generalization: on PerLTQA (Qwen3-8B accuracy: Profile 92.46% vs SimpleMem 88.12%, Dialogue reasoning 55.79% vs 42.09%) and LongMemEval (GPT-4.1-mini overall accuracy: 82.80% vs SimpleMem 76.87%).

### Key Findings
- **Complementary Synergy**: Entity profiles primarily empower high-level semantic induction (removing profiles drops OpenDomain F1 from 43.88% to 34.31% on GPT-4.1-mini), whereas raw dialogues safeguard fine-grained details (removing dialogues drops SingleHop F1 from 55.36% to 50.26%).
- **Optimal Evolution Horizon**: TextGrad optimization peaks at step 4; excessive refinement (5+ rounds) over-constrains prompt instructions, causing cognitive overload and instruction-following degradation on base models.
- **Retrieval Threshold Balance**: Setting retrieved entries to $K=25$ offers the optimal trade-off; smaller values ($K=10$) miss critical evidence, while larger values ($K=40$) introduce distracting noise.

## Highlights & Insights
- **Decoupled Representation Triad**: Rather than forcing a single representation unit across all memory phases, TriMem assigns raw dialogue to storage fidelity, atomic facts to rapid indexing, and entity profiles to deep reasoning.
- **Pre-Integrated Semantic Comprehension**: Constructing holistic entity portraits during ingestion shifts the heavy burden of multi-hop fact synthesis away from runtime query latency.
- **Parameter-Free Lifelong Adaptability**: Adapting TextGrad to iteratively rewrite memory prompts allows black-box commercial LLMs to continuously evolve extraction behavior without costly gradient fine-tuning.

## Limitations & Future Work
- **Scope of Entity Profiles**: Currently restricted to person entities; higher-order relational structures such as dynamic event causal chains or evolving social graphs remain unexplored.
- **Feedback Granularity**: TextGrad prompt optimization relies on response-level end-to-end evaluations, lacking fine-grained supervision over intermediate retrieval trajectories.
- **Token Overhead**: Injecting verbatim dialogue context and profiles increases context overhead to ~1.2k–1.3k tokens, higher than purely compressed fact baselines (~600 tokens).

## Related Work & Insights
- **vs SimpleMem**: SimpleMem prioritizes ultra-compact lossless semantic compression for minimal token cost; TriMem demonstrates that pure fact compression inherently limits multi-evidence reasoning and detail recall, overcoming this via dialogue anchors and entity profiles.
- **vs Mem0 & A-Mem**: Prior frameworks update fact graphs or Zettelkasten note links, but flatten them into disconnected sentences during reasoning; TriMem explicitly structures memory across three distinct semantic tiers.
- **vs MemAgent & MemBuilder**: Existing lifelong agents rely on reinforcement learning to update model weights, incurring substantial training costs and failing on proprietary APIs; TriMem achieves lifelong evolution entirely in prompt space.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates agent memory across storage fidelity, retrieval efficiency, and reasoning quality, delivering an elegant tri-granularity architecture with prompt-level TextGrad evolution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across LoCoMo, PerLTQA, and LongMemEval spanning proprietary and open-source models (GPT-4o, GPT-5-nano, Qwen3-8B) with comprehensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivational framing, rigorous mathematical definitions, and dense empirical presentation.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, training-free blueprint for long-term personalized assistants and multi-session interactive agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Beyond LLM-Based Reasoning: Lightweight GNNs for Agent Failure Attribution](https://en.papernotes.org/NeurIPS2026/llm_agent/beyond_llm_based_reasoning_lightweight_gnns_for_agent_failure_attribution/)
- [\[NeurIPS 2026\] The Compliance Trap: Diagnosing How AI Agents Consume Conflicting Memory](https://en.papernotes.org/NeurIPS2026/llm_agent/the_compliance_trap_diagnosing_how_ai_agents_consume_conflicting_memory/)
- [\[NeurIPS 2026\] SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks](skillsbench_benchmarking_how_well_agent_skills_work_across_diverse_tasks.md)
- [\[NeurIPS 2026\] Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization](search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and.md)
- [\[ACL 2026\] AnchorMem: Anchored Facts with Associative Contexts for Building Memory in Large Language Models](../../ACL2026/llm_agent/anchormem_anchored_facts_with_associative_contexts_for_building_memory_in_large_.md)

</div>

<!-- RELATED:END -->
