---
title: >-
  [Paper Note] When Stored Evidence Stops Being Usable: Scale-Conditioned Evaluation of Agent Memory
description: >-
  [NeurIPS 2026][Agent Memory Evaluation] This paper introduces a scale-conditioned evaluation protocol for agent memory under evidence-preserving growth, diagnosing memory usability through four trajectory-level metrics: budget-compliant reliability (Pass@B), tail memory-call burden (P90R), failure-regime decomposition, and usable-scale boundary.
tags:
  - "NeurIPS 2026"
  - "Agent Memory Evaluation"
  - "Scale-Conditioned Evaluation"
  - "Evidence-Preserving Scaling"
  - "Interaction Burden"
  - "Failure Regime Decomposition"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/when_stored_evidence_stops_being_usable_scale-conditioned_evaluation_of_agent_me/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/when_stored_evidence_stops_being_usable_scale-conditioned_evaluation_of_agent_me/) for clean math rendering, diagrams, and cross-venue search.

# When Stored Evidence Stops Being Usable: Scale-Conditioned Evaluation of Agent Memory

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07313](https://arxiv.org/abs/2605.07313)  
**OpenReview**: [https://openreview.net/forum?id=LXvDQgan2w](https://openreview.net/forum?id=LXvDQgan2w)  
**Area**: LLM Agent  
**Keywords**: Agent Memory Evaluation, Scale-Conditioned Evaluation, Evidence-Preserving Scaling, Interaction Burden, Failure Regime Decomposition  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/when_stored_evidence_stops_being_usable_scale-conditioned_evaluation_of_agent_me/](https://en.papernotes.org/NeurIPS2026/llm_agent/when_stored_evidence_stops_being_usable_scale-conditioned_evaluation_of_agent_me/)  

## TL;DR
This paper introduces a scale-conditioned evaluation protocol for agent memory under evidence-preserving growth, diagnosing memory usability through four trajectory-level metrics: budget-compliant reliability (Pass@B), tail memory-call burden (P90R), failure-regime decomposition, and usable-scale boundary.

## Background & Motivation
LLM agents leverage external memory systems to maintain context, persist information across sessions, and support long-horizon interactions. However, prior evaluation frameworks assess agent memory primarily using fixed snapshots, measuring standard retrieval recall or end-to-end question-answering accuracy. In practical lifelong deployments, agents continuously accumulate observations and conversation histories. A static snapshot score fails to reveal whether and when stored evidence stops being usable as irrelevant accessible history scales, nor does it discern whether subsequent performance drops stem from retrieval ranking degradation, excessive agent-memory interaction loops, or answer synthesis failure.

The core tension lies in the fact that scaling memory history is not merely a backend storage capacity expansion; it fundamentally alters the inference-time interaction and control burden experienced by the agent. When confronted with vast historical contexts, different memory interface topologies exhibit divergent failure modes: single-pass interfaces often return degraded context within budget, leading to incorrect responses, whereas multi-hop graph traversals or iterative retrieval loops frequently become trapped in excessive search-and-verify cycles, quickly exhausting finite interaction budgets. Merely asserting memory scalability through a monolithic endpoint accuracy masks the systemic vulnerabilities arising from the coupling between agent capability and interface design.

This paper tackles the challenge by decoupling memory storage capacity from agent-facing interaction burden, operationalizing memory scalability as a joint property governed by the agent model, memory interface, scale range, and call budget. **Core idea: under an evidence-preserving scaling protocol where task-relevant evidence is held fixed while irrelevant sessions are incrementally injected, evaluate agent-memory interaction trajectories using budget-compliant reliability, tail retrieval-call quantiles, failure-regime decomposition into budget exhaustion and wrong-within-budget errors, and usable-scale breakdown boundaries.**

## Method

### Overall Architecture
For each evaluation query $q$, the protocol fixes the human-annotated task-relevant evidence sessions $E(q)$ and constructs a scale ladder of accessible histories $\mathcal{H}^{(s)}(q)$ by injecting irrelevant sessions. The evaluated agent $A$ interacts with memory interface $\mathcal{M}$ under a stated retrieval-call budget $B$. The protocol records the full trajectory $\tau$, evaluates answer correctness $C(\tau)$ via an endpoint LLM judge, and derives multi-dimensional trajectory diagnostics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Query q & Gold Evidence E(q)"] --> SC["Evidence-Preserving Scale Ladder Construction<br/>Keep E(q) fixed and inject irrelevant sessions"]
    SC --> TR["Agent-Memory Interaction Trajectory Logging<br/>Record external retrieval calls τ=(o1,a1,...,oT,aT)"]
    TR --> BD["Budget-Compliant Reliability Assessment<br/>Compute Pass@B: C(τ)=1 and R(τ)≤B"]
    BD --> FD["Tail Interaction Burden & Failure Decomposition<br/>Measure P90R and decompose into p_exh & p_wrong"]
    FD --> SB["Usable-Scale Boundary Determination<br/>Identify first scale s* falling below threshold α"]
    SB --> Out["Scale-Conditioned Diagnostic Report & Profile"]
```

### Key Designs

**1. Evidence-preserving scale ladder construction: isolating retrieval control difficulty**

Standard long-context evaluations often alter task difficulty or dilute answer clarity when extending history. In contrast, this protocol enforces strict evidence preservation. For any query $q$ with gold answer $y(q)$ and annotated evidence session set $E(q)$, the accessible history family $\{\mathcal{H}^{(s)}(q)\}_{s \in \mathcal{S}}$ satisfies $E(q) \subseteq \mathcal{H}^{(s)}(q)$ across all scale levels $s$, with $E(q)$ remaining invariant while the added history $\mathcal{H}^{(s)}(q) \setminus E(q)$ consists solely of irrelevant sessions. The discrete scale ladder $\mathcal{S}=\{s_0, s_1, s_2, s_3, s_4\}$ injects $N_{\mathrm{irr}} \in \{0, 100, 200, 300, 400\}$ irrelevant sessions, expanding the average per-query history from 4.2K tokens ($s_0$) to 1.03M tokens ($s_4$). This guarantees task solvability across scales and isolates the empirical performance drop strictly to the agent's burden of locating, selecting, verifying, and using stored evidence through the interface.

**2. Budget-compliant reliability and tail interaction burden quantification: grounding in deployment constraints**

In production agent deployments, issuing repeated memory API calls incurs high latency and execution cost; unbounded retrieval loops to artificially boost recall are practically unfeasible. Let the agent-issued memory API call count be $R(\tau) := \sum_{t=1}^T \mathbf{1}[a_t \in \mathcal{A}_{\mathrm{ext}}(\mathcal{M})]$, and let $C(\tau) \in \{0, 1\}$ denote final-answer correctness. The protocol defines budget-compliant reliability $\mathrm{Pass@B}$:

$$\mathrm{Pass@B}(A, \mathcal{M}, s) := \mathbb{E}_{q \sim \mathcal{D}, \tau}\left[ \mathbf{1}[C(\tau)=1 \wedge R(\tau) \leq B] \right]$$

A rollout succeeds only if the final answer is correct and the memory-call count does not exceed budget $B$ (primary evaluations fix $B_0=2$). To capture heavy retrieve-and-verify loops triggered by distractor sessions, the protocol measures tail interaction burden via the 90th percentile of the retrieval-call distribution, $\mathrm{P90R}(A, \mathcal{M}, s) := \inf \{ r \in \mathbb{N}_0 : P_{A, \mathcal{M}, s}(R(\tau) \leq r) \geq 0.9 \}$. Tracking the 90th percentile rather than the median is essential because control degradation initially concentrates in hard tail queries where median calls remain deceptively low.

**3. Failure-regime decomposition and usable-scale boundary: localizing root causes of memory breakdown**

A decline in $\mathrm{Pass@B}$ can stem from two distinct phenomena: an agent exceeding the allowed interaction budget, or an agent producing an incorrect answer despite respecting the budget. The protocol formally decomposes total failure probability into budget-induced trajectories ($p_{\mathrm{exh}}$) and within-budget errors ($p_{\mathrm{wrong}}$):

$$p_{\mathrm{exh}} := \Pr_{q, \tau}[R(\tau) > B], \quad p_{\mathrm{wrong}} := \Pr_{q, \tau}[C(\tau) = 0 \wedge R(\tau) \leq B]$$

This operational decomposition contrasts flat interfaces (e.g., OpenClaw), planar search interfaces (e.g., Mem0, MemOS-Tree), and hierarchical graph interfaces (e.g., HippoRAG, LiCoMemory). Furthermore, the protocol defines the usable-scale boundary $s_\alpha^*(A, \mathcal{M}; B)$ as the first evaluated scale where reliability drops below threshold $\alpha$ (defaulting to 0.7), reported in terms of added irrelevant sessions $N_{\mathrm{irr}}(s_j)$, or $>400$ if reliability is sustained. This boundary provides an auditable operational benchmark for comparing memory architectures under explicit budget and scale constraints.

### A Worked Example
Consider a complex multi-session query from LongMemEval evaluated at scale $s_4$ (+400 irrelevant sessions, ~1.03M tokens), under call budget $B_0=2$:
1. **Setup & Inputs**: The query asks for medical medication advice based on a clinic session from two weeks ago. The task evidence consists of 1 specific session buried in 400 injected distractor sessions.
2. **LiCoMemory + Qwen3-8B Trajectory**: Interacting with LiCoMemory's hierarchical Cognigraph, Qwen3-8B retrieves disease symptom entities on call 1. However, due to weak stopping criteria and context distraction, it initiates repeated retrieval reformulations and traverses irrelevant relations. On call 3, $R(\tau) = 3 > 2$, triggering a budget-induced failure ($p_{\mathrm{exh}}$), even if the final synthesized answer is factually correct.
3. **LiCoMemory + Qwen3-235B Trajectory**: The stronger Qwen3-235B accurately retrieves the critical evidence entity on call 1, verifies sufficient evidence, and immediately terminates retrieval to produce the final answer. With $R(\tau) = 1 \leq 2$ and a correct response, it achieves a budget-compliant success ($\mathrm{Pass@B_0}$).

## Key Experimental Results

### Main Results
Evaluated on LongMemEval (2,000 queries across 5 scales, yielding 10,000 rollouts per model-memory pair) under primary budget $B_0=2$ and threshold $\alpha=0.7$:

| Agent Model | Memory System | Pass@B0 (s0, %) | Pass@B0 (s4, %) | Drop (pp) | P90R (@s4) | Breakdown Onset s*0.7 (irr. sessions) |
|---|---|---|---|---|---|---|
| Qwen3-8B | HippoRAG | 78.2 ± 1.9 | 58.2 ± 2.3 | ↓ 20.0 | 1 | 100 |
| Qwen3-8B | LiCoMemory | 53.5 ± 2.2 | 52.2 ± 2.3 | ↓ 1.3 | 5 | 0 |
| Qwen3-32B | HippoRAG | 82.6 ± 1.7 | 63.5 ± 2.1 | ↓ 19.1 | 1 | 100 |
| Qwen3-32B | LiCoMemory | 78.6 ± 1.9 | 78.5 ± 1.9 | ↓ 0.1 | 4 | > 400 |
| Qwen3-235B | HippoRAG | 84.8 ± 1.6 | 68.8 ± 2.0 | ↓ 16.0 | 1 | 300 |
| Qwen3-235B | LiCoMemory | 81.4 ± 1.7 | 80.1 ± 1.7 | ↓ 1.3 | 2 | > 400 |

### Ablation & Failure Regime Decomposition
The table below decomposes failure modes across Flat, Planar, and Hierarchical interfaces at baseline $s_0$ and maximum scale $s_4$ (+400 irrelevant sessions) under $B_0=2$:

| Agent Model | Interface Type | Memory System | Budget Non-compliant p_exh (s0 / s4, %) | Wrong-within-budget p_wrong (s0 / s4, %) | Primary Failure Mechanism |
|---|---|---|---|---|---|
| Qwen3-8B | Flat | OpenClaw | 0.0 / 0.0 | 42.0 / 54.5 | Evidence synthesis & context noise |
| Qwen3-8B | Flat | MemOS-text | 2.6 / 0.4 | 45.8 / 97.2 | Retrieval precision collapse |
| Qwen3-8B | Planar | Mem0 | 4.2 / 1.4 | 52.2 / 85.6 | Premature stopping & wrong memory |
| Qwen3-8B | Planar | MemOS-Tree | 23.0 / 30.2 | 36.0 / 68.2 | Unstable tree traversal |
| Qwen3-8B | Hierarchical | HippoRAG | 0.0 / 0.0 | 21.8 / 41.8 | Graph propagation dilution |
| Qwen3-8B | Hierarchical | LiCoMemory | 37.2 / 38.6 | 9.3 / 9.2 | High multi-hop control burden |
| Qwen3-32B | Flat | OpenClaw | 0.0 / 0.0 | 36.5 / 42.0 | Context noise within budget |
| Qwen3-32B | Planar | Mem0 | 46.0 / 83.6 | 16.4 / 9.4 | Severe retrieve-verify looping |
| Qwen3-32B | Hierarchical | HippoRAG | 0.0 / 0.0 | 17.4 / 36.5 | Retrieval competition under scale |
| Qwen3-32B | Hierarchical | LiCoMemory | 15.4 / 15.7 | 6.0 / 5.8 | Controlled multi-hop retrieval |
| Qwen3-235B | Planar | Mem0 | 46.0 / 79.2 | 30.8 / 4.0 | Persistent verification loop |
| Qwen3-235B | Hierarchical | LiCoMemory | 1.9 / 2.0 | 16.8 / 17.9 | High precision & stopping control |

### Key Findings
- **Identical reliability drops conceal starkly divergent failure regimes**: HippoRAG operates as a single-pass graph retriever, maintaining $p_{\mathrm{exh}} = 0$ throughout, with degradation driven purely by within-budget erroneous answers ($p_{\mathrm{wrong}}$ rises from 21.8% to 41.8% on Qwen3-8B) as distractor nodes dilute propagation. Conversely, LiCoMemory with Qwen3-8B maintains very low within-budget error ($p_{\mathrm{wrong}} \approx 9\%$), but suffers from a 38.6% budget exhaustion rate due to uncontrolled multi-hop loops.
- **Model scale mitigates control burden on specific interfaces only**: Scaling from Qwen3-8B to Qwen3-235B on LiCoMemory dramatically reduces budget exhaustion from 38.6% to 2.0% and compresses tail calls from P90R=5 to 2. However, on the iterative planar interface Mem0, larger models exhibit heightened verification tendencies, driving $p_{\mathrm{exh}}$ up to ~80%, showing that scaling model parameters alone does not inherently fix stopping instability.
- **Benchmark-dependent interaction burden**: On the LoCoMo multi-session conversation benchmark, HippoRAG experiences a smaller drop (2.1 pp for Qwen3-8B) compared to LongMemEval, confirming that while burden magnitude varies across task styles, the diagnostic decomposition consistently illuminates agent behavior.

## Highlights & Insights
- **Reframing memory scalability from storage volume to interaction trajectory**: Shifting the evaluation paradigm from static snapshot capacity to dynamic, budget-constrained agent-memory interactions demonstrates that storing information does not guarantee usable retrieval.
- **Actionable operational failure decomposition ($p_{\mathrm{exh}}$ vs $p_{\mathrm{wrong}}$)**: Enables memory system designers to pinpoint bottlenecks directly—high $p_{\mathrm{exh}}$ mandates better stopping policies or streamlined interfaces, whereas high $p_{\mathrm{wrong}}$ calls for enhanced reranking and evidence distillation.
- **Strict parity across memory interfaces**: By enforcing parity over accessible history, retrieval-call budgets, and returned evidence unit counts (top-k=12), the protocol provides a controlled, fair interface audit.

## Limitations & Future Work
- **Post-hoc budget evaluation rather than online hard truncation**: Rollouts in the benchmark run to completion and are evaluated post-hoc; investigating online hard stops and adaptive fallback behavior represents a valuable next step.
- **Omission of dynamic lifecycle updates and memory contradictions**: The scale ladder injects static distractor sessions, leaving out dynamic memory evolution such as updating obsolete facts, memory eviction, and adversarial memory poisoning.
- **Reliance on LLM-as-Judge for endpoint grading**: While the judge is isolated from internal retrieval trajectory details to prevent bias, correctness labels remain subject to the alignment fidelity of the judge model.

## Related Work & Insights
- **vs LongMemEval (Wu et al., 2024)**: LongMemEval introduced evidence-preserving distractors but evaluated only static accuracy; this work advances it into a trajectory-level evaluation protocol with explicit call budgets, tail quantiles, and failure decompositions.
- **vs MemOS (Li et al., 2025) / LightMem (Fang et al., 2025)**: While system works design novel operating systems or lightweight architectures, this work provides an external audit lens that reveals distinct stopping and control behaviors across interfaces.
- **vs MemoryArena (He et al., 2026)**: MemoryArena evaluates multi-session task dependencies; this protocol isolates scale-induced retrieval and verification burdens under fixed evidence, establishing a standardized reporting framework.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Pioneers scale-conditioned trajectory evaluation and failure-regime decomposition for agent memory.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive audit across 3 model scales, 6 diverse memory systems, and tens of thousands of trajectories.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous formal definitions, clean presentation of metrics, and insightful empirical analysis.
- Value: ⭐⭐⭐⭐⭐ Establishes a much-needed diagnostic reporting standard for scalable agent memory research and deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Political Neutrality as Balanced Approval: A Large-Scale Human Evaluation of AI Responses](https://en.papernotes.org/NeurIPS2026/llm_evaluation/political_neutrality_as_balanced_approval_a_large-scale_human_evaluation_of_ai_r/)
- [\[NeurIPS 2026\] ScaLe-INR: Scale and Learn Implicit Neural Representations](https://en.papernotes.org/NeurIPS2026/generative_models/scale_inr_scale_and_learn_implicit_neural_representations/)
- [\[NeurIPS 2026\] SIEVES: Selective Prediction Generalizes through Visual Evidence Scoring](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/sieves_selective_prediction_generalizes_through_visual_evidence_scoring/)
- [\[NeurIPS 2026\] When and How to Canonize: a Generalization Perspective](https://en.papernotes.org/NeurIPS2026/learning_theory/when_and_how_to_canonize_a_generalization_perspective/)
- [\[NeurIPS 2026\] Neural-DISCO: Source-Conditioned Counterfactual Editing of Neural Population Activity](https://en.papernotes.org/NeurIPS2026/computational_biology/neural_disco_source_conditioned_counterfactual_editing_of_neural_popula/)

</div>

<!-- RELATED:END -->
