---
title: >-
  [Paper Note] MultiSessionCollab: Learning User Preferences with Memory to Improve Long-Term Collaboration
description: >-
  [EMNLP 2026][LLM Agent][Long-term Collaboration Memory] MultiSessionCollab proposes a multi-session human-AI collaboration benchmark and a user-centric preference memory architecture trained with GRPO on user behavioral enforcement signals, boosting task success and reducing cognitive friction over time.
tags:
  - EMNLP 2026
  - LLM Agent
  - Long-Term Memory
  - Preference Learning
  - Reinforcement Learning
date: 2026-11-08
content_hash: 60e43bfeeab53b32
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/multisessioncollab_learning_user_preferences_with_memory_to_improve_long_term_co/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/multisessioncollab_learning_user_preferences_with_memory_to_improve_long_term_co/) for clean math rendering, diagrams, and cross-venue search.

# MultiSessionCollab: Learning User Preferences with Memory to Improve Long-Term Collaboration

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.124/)  
**Code**: [https://github.com/Shuhaibm/multisessioncollab](https://github.com/Shuhaibm/multisessioncollab)  
**Area**: LLM Agent  
**Keywords**: long-term memory, user preference learning, multi-session collaboration, reinforcement learning, GRPO  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/multisessioncollab_learning_user_preferences_with_memory_to_improve_long_term_co/](https://en.papernotes.org/EMNLP2026/llm_agent/multisessioncollab_learning_user_preferences_with_memory_to_improve_long_term_co/)  

## TL;DR
This paper introduces MultiSessionCollab, a multi-session collaborative problem-solving benchmark and a user-centric long-term memory architecture that leverages user preference enforcement signals to train agents via GRPO, significantly enhancing multi-session task success rates while reducing user interaction effort.

## Background & Motivation
In repeated collaborative engagements between humans and AI agents, users naturally expect agents to progressively adapt to their individualized communication styles, cognitive preferences, and problem-solving habits. In realistic collaborative settings such as tutoring, coding, and mathematical reasoning, users exhibit distinct interaction preferences—such as requesting concise responses without pleasantries, expecting high-level intuition before concrete derivations, or requiring explicit trade-off analyses across multiple viable solutions. Without persistent memory across sessions, users are burdened with repeatedly restating and enforcing their preferred interaction styles, causing substantial cognitive friction and eroding the quality of long-term human-AI partnerships.

Existing evaluations of conversational memory systems suffer from a pronounced misalignment with collaborative needs. Prevailing benchmarks like MemGPT, MemoryBank, and LongMemEval primarily evaluate factual recall and question answering—testing whether an agent can retrieve static statements from earlier dialogues. While accurate recall is necessary, it does not assess whether an agent can recognize actionable preference signals from conversational feedback and proactively leverage them to improve downstream problem-solving dynamics. Furthermore, naively concatenating full multi-session interaction histories into context windows is not only prohibitively expensive in compute, but also degrades reasoning performance due to attention dispersion and the "lost in the middle" phenomenon.

To overcome these fundamental hurdles, this paper focuses on building a user-centric long-term collaborative memory system capable of learning from conversational friction across multiple sessions. **Core Idea: Introduce a multi-session collaborative benchmark where task progress is strictly contingent on preference adherence, equip agents with session-level reflection and dynamic persistent memory, and optimize reflection generation via GRPO reinforcement learning driven by user preference enforcement behavior.**

## Method

### Overall Architecture
MultiSessionCollab evaluates collaborative agents across sequential multi-turn problem-solving sessions with realistic user simulators parameterized by Persona Hub profiles and psychology-grounded interaction preferences. Across 20 consecutive sessions per user on complex reasoning tasks, the user maintains a private draft answer that only advances when the agent's responses are both substantively helpful and aligned with their interaction preferences; otherwise, the user enforces their preferences. At the end of each session, the agent analyzes the dialogue to produce structured reflections that update its persistent memory. During subsequent sessions, the persistent memory and a turn-level dynamic retrieval agent actively steer the agent's responses toward personalized alignment.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Session Collaboration<br/>Problem description and clarifying Q&A"] --> B["Dynamic Draft and Preference Enforcement<br/>Enforce violations / advance draft on alignment"]
    B --> C["Session-Level Reflection and Persistent Memory<br/>Cross-session synthesis + turn-level retrieval"]
    C --> D["Behavior-Signal Driven GRPO Training<br/>Coverage and format reward against enforcement subset ε"]
    D --> E["Optimized Personalized Collaborative Agent<br/>Reduced user effort / higher task success"]
```

### Key Designs

**1. Dynamic Draft and Preference Enforcement: Grounding Task Progression in Preference Adherence**

Prior conversational benchmarks disentangle task accuracy from preference compliance, obscuring the cognitive friction introduced when agents communicate in mismatched styles. MultiSessionCollab couples these dimensions via a private draft answer mechanism. The user simulator initializes each session with an unrevealed draft answer `"I don't know"`. The user updates this working draft only when the agent provides accurate, problem-solving progress that simultaneously satisfies all assigned interaction preferences. When an agent violates a preference (e.g., omitting high-level intuition, omitting alternative options, or providing verbose filler), the user simulator immediately halts task progression, refrains from updating its draft, and issues an explicit enforcement utterance (e.g., `"Can you avoid unnecessary narration and get directly to the point?"`). This design guarantees that preference adherence directly dictates task completion, while providing an objective behavioral metric of User Effort quantified by the frequency of enforcement actions.

**2. Session-Level Reflection and Persistent Memory: Synthesizing Actionable Guidelines from Interaction History**

Standard vector-based memory mechanisms (such as Mem0) store disjoint factual snippets that fail to capture generalizable interaction patterns. The proposed architecture employs a dual-tier memory system. First, **Session-Level Reflection** triggers post-session: the agent reviews the full interaction trajectory to identify explicit user corrections, the context in which they arose, and concrete strategies that satisfied the user, synthesizing these insights into concise, structured `agent_notes`. Second, **Persistent Memory with Dynamic Retrieval** operationalizes these notes during subsequent sessions: the compiled notes are seeded into the agent's system prompt at session initiation, while a dedicated lightweight preprocessing agent examines the active dialogue context at each conversational turn to retrieve the most contextually relevant preference rules. This structure compresses multi-session histories from an average of 21,748 tokens down to a compact 216 tokens (~100× reduction), bypassing long-context degradation while preserving sharp behavioral adaptation.

**3. Behavior-Signal Driven GRPO Training: Eliminating Reflection Hallucinations via Reinforcement Learning**

Off-the-shelf small and mid-sized language models (e.g., 7B/8B parameter models) frequently struggle with metacognitive reflection, hallucinating unstated preferences or omitting key user corrections, which can paradoxically cause memory-augmented agents to underperform stateless baselines. To resolve this, MultiSessionCollab derives intrinsic supervision from user simulator behavior to power Group Relative Policy Optimization (GRPO). For a conversation $C = \{(u_1, a_1), \dots, (u_n, a_n)\}$, the system extracts the subset of user enforcement utterances $\mathcal{E} = \{e_1, \dots, e_k\} \subset \{u_1, \dots, u_n\}$. The policy model samples $n$ candidate reflections $\{r_1, \dots, r_n\}$, which an LLM-judge scores across completeness/coverage, actionability, grounding (no hallucinations), and clarity (0–3 scale) relative to $\mathcal{E}$, yielding a coverage reward $R_{\text{coverage}}(r, \mathcal{E})$. Combined with a structured format reward $R_{\text{format}}(r)$ rewarding reasoning traces, the overall objective is:

$$R(r, \mathcal{E}) = R_{\text{coverage}}(r, \mathcal{E}) + R_{\text{format}}(r)$$

By optimizing the policy $\pi_\theta$ using GRPO, the agent learns to reliably filter interaction logs into faithful, actionable memory notes without requiring expensive manual annotations.

### Loss & Training
Training proceeds in two stages: First, supervised fine-tuning (SFT) initializes the reflection policy using 10,000 multi-session conversations and corresponding gold reflections generated by Llama-3.3-70B-Instruct across disjoint users and tasks (cutoff length 32,768, learning rate $1 \times 10^{-6}$, 4 epochs). Second, GRPO fine-tuning using VERL optimizes the reflection policy over 200 steps with batch size 64, rollout group size $n=8$, KL penalty coefficient 0.003, max prompt length 2,048, and response length 1,024.

## Key Experimental Results

### Main Results
The benchmark is evaluated on 100 diverse user profiles across five distinct reasoning datasets: MATH-500, MATH-Hard, LogiQA, MMLU, and MedQA, spanning 20 sequential sessions per user (10,000 total sessions per agent). The core metrics include Task Success (TS %, user's final draft accuracy ↑), User Effort (UE, average preference enforcements per session ↓), and Conversation Length (Len, total turns per session ↓).

| Model & Configuration | Task Success (TS %) ↑ | User Effort (UE) ↓ | Conversation Length (Len) ↓ |
|---|---|---|---|
| Qwen-2.5-7B Baseline | 36.21 | 2.67 | 14.81 |
| + Memory Architecture (Ours) | 35.18 (-1.03) | 2.62 (-0.05) | 14.70 (-0.11) |
| + GRPO Training | **39.64 (+3.43)** | **2.01 (-0.66)** | **14.02 (-0.79)** |
| Llama-3.1-8B Baseline | 34.04 | 2.63 | 15.65 |
| + Memory Architecture (Ours) | 35.51 (+1.47) | 2.11 (-0.52) | 14.91 (-0.74) |
| + GRPO Training | **36.75 (+2.71)** | **1.85 (-0.78)** | **14.36 (-0.45)** |
| gpt-oss-20b Baseline | 42.35 | 3.00 | 15.42 |
| + Memory Architecture (Ours) | **45.47 (+3.12)** | **2.65 (-0.35)** | **14.17 (-1.25)** |
| Llama-3.3-70B Baseline | 41.78 | 2.98 | 15.96 |
| + Memory Architecture (Ours) | **46.38 (+4.60)** | **1.96 (-1.02)** | **14.53 (-1.43)** |

### Ablation & Memory Architecture Comparison
A comprehensive comparison on Llama-3.3-70B benchmarks the proposed memory against Mem0 and progressive environment ablations across all five tasks.

| Setting / Memory Mechanism | Task Success (TS %) ↑ | User Effort (UE) ↓ | Conversation Length (Len) ↓ | Key Characteristics & Notes |
|---|---|---|---|---|
| Llama-3.3-70B Baseline (No Memory) | 41.78 | 2.98 | 15.96 | Zero cross-session retention |
| + Mem0 (Vector DB Memory) | 43.27 (+1.49) | 2.19 (-0.79) | 15.06 (-0.90) | Stores factual Q&A snippets; misses meta-interaction rules |
| + Proposed Memory (Ours) | **46.38 (+4.60)** | **1.96 (-1.02)** | **14.53 (-1.43)** | Structured reflection + turn-level dynamic retrieval |
| Environment S1: Direct Problem-Solving | 65.65 (Avg) | - | 2.00 | Direct answering without user interaction overhead |
| Environment S2: Multi-Turn Interaction | 62.26 (Avg) | - | 12.39 | Interaction without user preferences; shows Q&A friction |
| Environment S3: Users with Preferences | 41.78 (Avg) | 2.98 | 15.96 | Standard MultiSessionCollab environment without memory |
| Environment S4: Oracle User Preferences | 46.32 (Avg) | 1.61 | 14.20 | System prompt seeded with ground-truth preference text |
| Environment S5: Learned Memory (Ours) | **46.38 (Avg)** | **1.96** | **14.53** | **Learned entirely from interaction; matches Oracle** |

### Key Findings
- **Learned Interaction Notes Match or Exceed Oracle Specifications**: Strikingly, an agent starting with zero prior knowledge and learning preferences through multi-session interactions (S5, 46.38% TS) matches and occasionally outperforms the Oracle agent provided with ground-truth preference text (S4, 46.32% TS). Qualitative examination shows that the Oracle provides abstract guidelines, whereas interaction-derived memories capture contextual application rules, operational formatting examples, and effective solution strategies.
- **Reflection Quality Dictates Memory Utility**: On Qwen-2.5-7B, uncalibrated reflections caused a 1.03% dip in task success. Equipping the model with GRPO training rectified reflection hallucinations and converted this into a +3.43% net gain, underscoring that reflection policy alignment is vital for smaller models.
- **Full History Context Causes Catastrophic Degradation**: Feeding full conversation histories (averaging ~21,700 tokens) directly into Llama-3.3-70B reduced task success on MedQA by 1.79% (dropping from 45.84% to 44.05%) while requiring 17 hours on 8×H100s per run, confirming that compact memory abstraction is far superior to raw context stuffing.
- **Early-Session Trajectory Shows Steepest Learning**: Across all 20 sessions, gains in task success ($\Delta \text{TS}$) and drops in user effort ($\Delta \text{UE}$) occur most rapidly during the first 5 sessions before stabilizing smoothly over the remaining 15 sessions.

## Highlights & Insights
- **Behavioral Enforcement as Weak RL Supervision**: Transforming natural user friction (enforcement utterances $\mathcal{E}$) into training rewards avoids synthetic annotation overhead and directly aligns the reflection policy with user preferences.
- **Shift from Fact Retrieval to Pragmatic Adaptation**: The paper fundamentally reframes agent memory from passive semantic knowledge graphs toward active human-agent coordination and cognitive load reduction.
- **Empirical Validation with Real-World Users**: A 19-participant IRB-exempt user study spanning coding, math, and writing confirmed that memory-augmented agents cut median conversation lengths from 8–10 turns down to 4–6 turns and significantly boosted user trust and satisfaction.

## Limitations & Future Work
- **Simulator Behavioral Fidelity**: The benchmark's reliance on Llama-3.3-70B for user simulation poses challenges in highly complex environments such as advanced software engineering, where the simulator occasionally exhibits drift in consistent enforcement.
- **Cross-Domain Generalization**: Human study participants noted that preferences acquired in specialized domains (e.g., camelCase in coding) struggled to generalize seamlessly when transitioning to disparate domains (e.g., creative writing).
- **Implicit Preference Elicitation**: The current benchmark assumes explicit verbal enforcement; extending the framework to infer implicit behavioral signals (e.g., pauses, tone shifts, manual code edits) represents an important next step.

## Related Work & Insights
- **vs Mem0 / MemGPT**: While Mem0 and MemGPT optimize for factual recall in conversational question answering, MultiSessionCollab optimizes for interaction style, procedural scaffolding, and user cognitive satisfaction across collaborative tasks.
- **vs CollabLLM / Sweet-RL**: CollabLLM trains agents to ask clarifying questions within isolated single-session dialogues; MultiSessionCollab establishes cross-session persistence so that clarified user needs are permanently retained without frustrating repetition.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering framing of long-term collaborative preference learning with behavioral-feedback RL]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [10,000 rigorous simulated multi-turn sessions across 5 benchmarks plus a 19-person human study]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally structured, rigorous problem formulation, and insightful ablation analyses]
- Value: ⭐⭐⭐⭐⭐ [Crucial blueprint for production-grade personalized AI assistants, programming companions, and intelligent tutors]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] From Retrieval to Reconstruction: Constructing Evolvable Cognitive Memory for Long-Term Dialogue](from_retrieval_to_reconstruction_constructing_evolving_memory_graphs_fo.md)
- [\[ICLR 2026\] Seeing, Listening, Remembering, and Reasoning: A Multimodal Agent with Long-Term Memory](../../ICLR2026/llm_agent/seeing_listening_remembering_and_reasoning_a_multimodal_agent_with_long-term_mem.md)

</div>

<!-- RELATED:END -->
