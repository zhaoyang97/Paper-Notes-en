---
title: >-
  [Paper Note] Agentic Persona Control and Task State Tracking for Realistic User Simulation
description: >-
  [NeurIPS 2025 (Workshop on SEA)][Dialogue Systems][Multi-agent framework] A three-agent collaborative framework for realistic user simulation is proposed, comprising a User Agent (coordination), a State Tracking Agent (structured task state), and a Message Attributes Generation Agent (behavior attribute control conditioned on persona and state). On a restaurant ordering scenario, the framework achieves a 102.6% improvement in composite realism score (CRRS)…
tags:
  - "NeurIPS 2025 (Workshop on SEA)"
  - "LLM (Other)"
  - "Multi-agent framework"
  - "user simulation"
  - "persona control"
  - "state tracking"
  - "restaurant ordering"
date: 2026-05-08
content_hash: d76343d0e5d97ba4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2025/llm_nlp/agentic_persona_control_and_task_state_tracking_for_realistic_user_simulation_in/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2025/llm_nlp/agentic_persona_control_and_task_state_tracking_for_realistic_user_simulation_in/) for clean math rendering, diagrams, and cross-venue search.

# Agentic Persona Control and Task State Tracking for Realistic User Simulation

**Conference**: NeurIPS 2025 (Workshop on SEA)
**arXiv**: [2601.15290](https://arxiv.org/abs/2601.15290)  
**Code**: None  
**Area**: LLM (Other)  
**Keywords**: Multi-agent framework, user simulation, persona control, state tracking, restaurant ordering  
**Web**: [https://en.papernotes.org/NeurIPS2025/llm_nlp/agentic_persona_control_and_task_state_tracking_for_realistic_user_simulation_in/](https://en.papernotes.org/NeurIPS2025/llm_nlp/agentic_persona_control_and_task_state_tracking_for_realistic_user_simulation_in/)  

## TL;DR
A three-agent collaborative framework for realistic user simulation is proposed, comprising a User Agent (coordination), a State Tracking Agent (structured task state), and a Message Attributes Generation Agent (behavior attribute control conditioned on persona and state). On a restaurant ordering scenario, the framework achieves a 102.6% improvement in composite realism score (CRRS), +19.9% in persona adherence, and +284.5% in behavioral variability. A core finding is that behavior control without state awareness yields BVS = 0 (completely rigid behavior).

## Background & Motivation

**Background**: Conversational AI systems require large-scale testing. LLM-driven user simulation is a viable alternative to human testing, yet single-model approaches struggle to balance persona consistency, task accuracy, and behavioral naturalness simultaneously.

**Limitations of Prior Work**: (a) A single LLM bears the concurrent responsibilities of state tracking, behavior modeling, and response generation, causing persona drift due to role overload; (b) static test sets fail to capture the dynamics of multi-turn dialogue; (c) decision traces lack interpretability.

**Key Challenge**: Simulation must simultaneously satisfy three mutually constraining objectives — strict persona adherence (consistency), accurate task completion (state tracking), and natural behavioral variation (diversity).

**Goal**: By decomposing responsibilities across specialized agents, each agent is made responsible for one core dimension, enabling high-quality user simulation through collaboration.

**Key Insight**: An analogy to human cognition — working memory (State Tracking Agent monitors progress), behavioral planning (MAG Agent determines *how* to respond based on persona and state), and language generation (User Agent synthesizes the final response).

**Core Idea**: Three specialized agents are each responsible for "progress tracking / behavior decision / response generation," collaborating through structured protocols to realize interpretable, controllable, and realistic user simulation.

## Method

### Overall Architecture
In each dialogue turn, the User Agent receives the system message, sequentially invokes the State Tracking Agent and the MAG Agent, and then synthesizes both outputs to generate a response. The termination condition is: $\mathcal{T}_{current} \supseteq \mathcal{T}_{target}$.

### Key Designs

1. **State Tracking Agent**:

    - **Function**: Maintains a structured task state — confirmed items vs. target state.
    - **Mechanism**: Operates on a structured list via add/remove/clear tools; extracts confirmed task items from the input message each turn and updates the state accordingly.
    - **Design Motivation**: Decouples state tracking from natural language reasoning; uses structured data representation to prevent forgetting or hallucination.

2. **Message Attributes Generation Agent**:

    - **Function**: Dynamically determines behavioral attributes (mood\_tone / task\_execution\_style / exploration\_style / task\_completion\_status) conditioned on persona and current progress.
    - **Mechanism**: Conditioned on persona biography and current state: $a_t = f_{msgAttrGen}(p_{bio}, s_t)$.
    - **Design Motivation**: Makes the decision of "how to respond" explicit, rendering every response traceable. Core finding: behavior control without state awareness (Config4) yields BVS = 0 — completely rigid behavior.

3. **Protocol Constraints**:

    - Strict sequential invocation: State Tracking → MAG.
    - Monotonic state updates (only explicit additions/deletions, no implicit modifications).
    - Persona boundary constraints.

### Loss & Training
No training is required — the system is a ready-to-use agent built on GPT-4o (implemented with Pydantic AI).

## Key Experimental Results

### Main Results (60 test cases × 5 configurations)

| Configuration | PAS | BVS | TRA | DEI | CRRS |
|---|---|---|---|---|---|
| Config1 (Single LLM baseline) | 0.589 | 0.218 | 0.608 | 0.000 | 0.404 |
| Config2 (User Agent only) | 0.585 | 0.485 | 0.582 | 0.200 | 0.487 |
| Config3 (+ ST Agent) | 0.554 | 0.689 | **0.785** | 0.498 | 0.651 |
| Config4 (+ MAG Agent) | **0.661** | 0.000 | 0.602 | 0.432 | 0.462 |
| **Config5 (Full system)** | 0.706 | **0.839** | **0.785** | **0.994** | **0.818** |

### Statistical Significance

| Metric | p-value | Gain |
|---|---|---|
| PAS | 0.0037** | +19.9% |
| BVS | 0.0000*** | +284.5% |
| TRA | 0.0047** | +29.1% |
| CRRS | 0.0000*** | **+102.6%** |

### Key Findings
- **Behavioral diversity requires state awareness**: Config4 (MAG without ST) yields BVS = 0 — without task progress variation, persona degenerates into a fixed template.
- **ST independently determines task accuracy**: TRA is identical between Config3 and Config5 (0.785).
- **Synergistic effect exceeds the sum of individual components**: Config5 > Config3 + Config4.
- Token overhead doubles (14,789 vs. 6,618) but remains acceptable.

## Highlights & Insights
- **"Behavioral diversity requires state awareness"** is a profound insight from cognitive science — human behavioral variation is a response to situational progress, not a random process.
- **Near-perfect interpretability** (DEI = 0.994): every decision is traceable to persona and state.
- The evaluation metric system (5 complementary metrics) is a noteworthy methodological contribution.

## Limitations & Future Work
- Only a single restaurant ordering scenario is evaluated; cross-domain generalization is unknown.
- The scale is limited — 20 personas and 60 test cases.
- Computational overhead doubles (+124% tokens, +356% latency).
- No direct comparison against human simulators is provided.
- The behavioral attribute space is fixed (4 dimensions × limited values), insufficient to capture more complex human behaviors.
- Only English is supported.

## Related Work & Insights
- **vs. Park et al. (Generative Agents)**: Uses memory and reflection to simulate an open world. This paper focuses more narrowly on task-oriented dialogue, replacing implicit memory with explicit state tracking.
- **vs. Single LLM simulation**: A single LLM struggles to simultaneously maintain persona and track state. This paper resolves this via responsibility decomposition.

## Rating
- Novelty: ⭐⭐⭐⭐ The three-agent user simulation architecture is novel; the finding that "behavior requires state awareness" is valuable.
- Experimental Thoroughness: ⭐⭐⭐⭐ Complete ablation across 5 configurations with statistical significance validation.
- Writing Quality: ⭐⭐⭐⭐ Method and evaluation design are detailed and rigorous.
- Value: ⭐⭐⭐⭐ Offers a practical contribution to the methodology of conversational AI testing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] ReacTOD: Bounded Neuro-Symbolic Agentic NLU for Zero-Shot Dialogue State Tracking](../../ACL2026/llm_nlp/reactod_bounded_neuro-symbolic_agentic_nlu_for_zero-shot_dialogue_state_tracking.md)
- [\[ACL 2026\] SPASM: Stable Persona-driven Agent Simulation for Multi-turn Dialogue Generation](../../ACL2026/llm_agent/spasm_stable_persona-driven_agent_simulation_for_multi-turn_dialogue_generation.md)
- [\[NeurIPS 2025\] KL Penalty Control via Perturbation for Direct Preference Optimization](kl_penalty_control_via_perturbation_for_direct_preference_optimization.md)
- [\[ACL 2025\] Exploring Persona Sentiment Sensitivity in Personalized Dialogue Generation](../../ACL2025/llm_nlp/persona_sentiment_dialogue.md)
- [\[NeurIPS 2025\] AC-LoRA: (Almost) Training-Free Access Control-Aware Multi-Modal LLMs](aclora_almost_trainingfree_access_controlaware_multimodal_ll.md)

</div>

<!-- RELATED:END -->
