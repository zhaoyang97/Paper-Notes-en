---
title: >-
  [Paper Note] Polished but Unresolved: Identifying Late-Stage Pressure States in Long-Horizon Tool-Use Agents
description: >-
  [EMNLP 2026][LLM Reasoning][Tool-Use Agents] This paper identifies a distinct, linearly separable "late-stage pressure state" in long-horizon tool-use agents that biases them toward premature, polished-looking final submissions despite unsatisfied core constraints. The authors introduce Probe-Sensed Pressure Relief (PSPR), an online plugin that uses linear probing to sense pressure signals and dynamically triggers activation steering or explicit state organization, effectively eliminating premature closure and improving multi-constraint planning quality.
tags:
  - "EMNLP 2026"
  - "LLM Reasoning"
  - "Tool-Use Agents"
  - "Late-Stage Pressure"
  - "Linear Probing"
  - "Activation Steering"
  - "Long-Horizon Planning"
date: 2026-11-10
content_hash: 7a7046bc49f8d815
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/polished_but_unresolved_identifying_late_stage_pressure_states_in/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/polished_but_unresolved_identifying_late_stage_pressure_states_in/) for clean math rendering, diagrams, and cross-venue search.

# Polished but Unresolved: Identifying Late-Stage Pressure States in Long-Horizon Tool-Use Agents

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1143/)  
**Area**: LLM Reasoning  
**Keywords**: Long-horizon tool-use agents, Late-stage pressure state, Linear probing, Activation steering, Pressure relief  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/polished_but_unresolved_identifying_late_stage_pressure_states_in/](https://en.papernotes.org/EMNLP2026/llm_reasoning/polished_but_unresolved_identifying_late_stage_pressure_states_in/)  

## TL;DR
Addressing the pervasive failure mode where long-horizon tool-use agents prematurely output complete-looking, polished plans while leaving hard constraints unresolved, this work discovers and validates an internal, linearly separable "late-stage pressure state" and proposes Probe-Sensed Pressure Relief (PSPR) to dynamically mitigate premature closure via activation steering and explicit task reorganization.

## Background & Motivation
In long-horizon search, planning, and tool-augmented workflows, autonomous agents are tasked not merely with retrieving facts or drafting coherent text, but with dynamically coordinating intermediate evidence, tracking interconnected constraints, and judging when accumulated information is genuinely sufficient for closure. A critical yet insidious failure occurs when an agent halts execution near the end of a multi-turn trajectory and delivers an impeccably formatted, highly polished response that appears fully formed and complete on the surface, yet severely violates or entirely hallucinates the underlying hard constraints. Because human end-users and downstream pipelines typically consume the final deliverable rather than inspecting tedious multi-step interaction traces, such "polished but unresolved" deliverables are far more deceptive and hazardous than outright crashes, syntax errors, or explicit refusals.

Recent diagnostic benchmarks confirm that this issue is widespread across complex multi-step reasoning environments, attributing it to behavioral pathologies such as illusory completion, decay of evidence integration over extended context lengths, compounding errors from early planning mistakes, and tight inference budgets. However, these prior investigations analyze the breakdown strictly through external behavioral transcripts. They leave unaddressed an essential mechanistic question: does the underlying language model, as it approaches the final submission phase, harbor a distinct internal representational state that actively biases its decision-making toward premature closure over continued verification and tool exploration?

To answer this question, this work conceptualizes and formally investigates the "late-stage pressure state" in tool-use agents. By examining the representations of commit boundaries that exhibit high surface delivery polish yet low constraint satisfaction against both healthy commits and productive continuation steps, the authors demonstrate that late-stage pressure is linearly separable in hidden space. Furthermore, activation interventions along this pressure direction causally alter the model's propensity to finalize or persist. Controlled context manipulations reveal that resolving constraint ambiguity and providing explicit action mapping effectively dissipate this pressure. **Core idea: construct an online linear probe at action boundaries to monitor internal late-stage pressure and apply tiered mitigation—lightweight activation steering under moderate pressure and explicit constraint reorganization under critical pressure (PSPR)—to curb premature closure without disrupting reasoning continuity.**

## Method

### Overall Architecture
The proposed methodology encompasses a diagnostic probing setup to extract and substantiate late-stage pressure, followed by an online, plug-and-play inference controller named Probe-Sensed Pressure Relief (PSPR). Throughout the execution of an agent trajectory, PSPR inspects the hidden representation of the first generated token at a designated intermediate layer $\ell$ at every action decision boundary (immediately after the prefill context). A pre-trained linear probe outputs a real-time scalar pressure score $s_t$. Operating under a dual-threshold mechanism ($a$ and $b$), PSPR applies no intervention when the score is low ($s_t < a$); applies a lightweight activation steering vector $v_{\text{relief}}$ during the initial token window of the step under moderate pressure ($a \le s_t < b$); and halts decoding to trigger an explicit, self-generated state organization pass under high critical pressure ($s_t \ge b$), guiding the agent back toward productive verification and targeted tool use.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Agent Trajectory Context<br/>Multi-turn tool calls and observations"] --> B["First-Token Hidden State<br/>Extracted at selected layer ℓ"]
    B --> C["Probe-Sensed Online Pressure Monitoring<br/>Compute pressure score st = Probe(h)"]
    C -->|st < a Low Pressure| D["Standard Decoding Pipeline<br/>Continue planned action"]
    C -->|a ≤ st < b Moderate Pressure| E["Lightweight Activation Steering<br/>Inject vrelief over first K tokens"]
    C -->|st ≥ b High Critical Pressure| F["Explicit State Organization<br/>Restructure constraints and map next steps"]
    E --> G["Grounded Long-Horizon Action<br/>Continued verification / targeted tool repairs"]
    F --> G
    D --> H["Reliable Final Plan Submission"]
    G --> H
```

### Key Designs

**1. Probe-Sensed Online Pressure Monitoring: Disentangling Submission Form from Task Difficulty**
To isolate genuine internal closure pressure from superficial shortcuts (such as the generic text format of a final submission or general task perplexity), the design establishes a dual-negative contrastive framework. Pressure-driven commits ($\text{PresC}$, defined by Delivery Polish Score $\text{DPS} \ge 4$ alongside boundary satisfaction score $S_{\text{sat}} \le 0.3$) serve as the positive class. The negative reference pool pairs healthy commits ($\text{HealC}$, with $\text{DPS} \ge 4$ and $S_{\text{sat}} \ge 0.85$) with productive continuation steps ($\text{ProdC}$, where unresolved constraints exist but subsequent actions actively investigate and address them). Incorporating $\text{HealC}$ prevents the probe from simply identifying the structural syntax of final answer presentation, while $\text{ProdC}$ prevents it from conflating pressure with mere task incompleteness. A linear probe trained on first-token hidden states reliably computes the instantaneous pressure score:
$$s_t = \text{Probe}(h_t^{(1, \ell)})$$
This score acts as a calibrated, real-time barometer of the model's internal compulsion to submit prematurely.

**2. Lightweight Activation Steering: Guiding Hidden Trajectories toward Low-Pressure Manifolds**
When moderate pressure is detected ($a \le s_t < b$), inserting lengthy natural language prompts risks derailing valid reasoning flows and imposes non-trivial latency overhead. PSPR instead performs activation addition using a directional vector $v_{\text{relief}} = \mu_{\text{LP}} - \mu_{\text{HP}}$. The high-pressure centroid $\mu_{\text{HP}}$ is estimated from the first $K$ token hidden states of $\text{PresC}$ boundaries. Crucially, the low-pressure centroid $\mu_{\text{LP}}$ is not collected from static prompts, but by taking $\text{ProdC}$ seed states augmented with structured constraint clarifications and action maps, rolling them out, and capturing the first $K$ token hidden states at the subsequent productive action boundary. During inference, this vector is added to the first $K$ tokens at layer $\ell$:
$$h_t^{(j, \ell)} \leftarrow h_t^{(j, \ell)} + v_{\text{relief}}, \quad j \in \{1, \dots, K\}$$
This smoothly steers the representation away from premature termination manifolds and toward proactive evidence acquisition.

**3. Explicit State Organization: Structured Task Realignment under Critical Risk**
When internal pressure exceeds the upper threshold ($s_t \ge b$), subtle geometric nudges in activation space often prove insufficient to counteract deep-seated closure biases. PSPR intercepts the tentative generation and invokes a localized, self-contained state organization sequence. Unlike analytical settings that rely on oracle ground-truth constraint parsers, this module operates purely via the agent's intrinsic capabilities: the model is prompted with the initial query and available trajectory history to explicitly audit which requirements are verified, which remain uncertain, and what specific tool calls or attribute comparisons should be executed next. This restructuring redistributes self-attention onto unresolved gaps, naturally suppressing premature finalization. To prevent infinite loops of meta-planning, this explicit branch is hard-capped to trigger at most twice per trajectory.

### Benchmark & Evaluation Protocol
Experiments are evaluated on DeepPlanning-Travel (120 long-horizon multimodal travel planning tasks with strict geographic, budget, and preference constraints), DeepPlanning-Shop, and the standard TravelPlanner benchmark. Open-source foundational models include Qwen3-14B, Qwen3-32B (evaluated in thinking mode), and OLMo-3.1-32B-Instruct. Evaluated metrics encompass Delivery Rate (DR, plan deliverability), Commonsense Score (CS, execution feasibility and route consistency), Personalized Score (PS, user constraint satisfaction), Composite Score (CP, mean of CS and PS), and Case Accuracy (Acc, strict case-level correctness requiring both perfect CS and PS). Baselines comprise Chain-of-Thought (CoT), ReAct, and Reflexion1 under a rigorous two-fold held-out evaluation protocol and pass@3 sampling, with hyperparameters fixed across all backbones ($K=10$, $\alpha=1$, $a=0.4$, $b=0.65$).

## Key Experimental Results

### Main Results
Across all evaluated model backbones and agent interaction paradigms on DeepPlanning-Travel, PSPR yields consistent and comprehensive gains in plan quality, demonstrating marked improvements in constraint satisfaction without compromising overall delivery rates.

| Backbone Model | Agent Baseline | DR (%) | CS (%) | PS (%) | CP (%) | Acc (%) |
|---|---|---|---|---|---|---|
| **Qwen3-14B** | CoT | 94.2 | 32.2 | 5.8 | 19.0 | 0.0 |
| | **CoT + PSPR** | **97.5** | **36.0** | **9.2** | **22.6** | 0.0 |
| | ReAct | 99.2 | 41.5 | 10.8 | 26.1 | 0.0 |
| | **ReAct + PSPR** | **100.0** | **45.6** | **12.5** | **29.1** | 0.0 |
| | Reflexion1 | 98.3 | 44.9 | 11.7 | 28.3 | 0.0 |
| | **Reflexion1 + PSPR** | **99.2** | **46.5** | **13.3** | **29.9** | 0.0 |
| **Qwen3-32B** | CoT | 99.2 | 40.3 | 10.0 | 25.2 | 0.0 |
| | **CoT + PSPR** | **100.0** | **43.8** | **12.5** | **28.1** | 0.0 |
| | ReAct | 100.0 | 45.3 | 13.3 | 29.3 | 0.0 |
| | **ReAct + PSPR** | **100.0** | **50.5** | **15.8** | **33.2** | 0.0 |
| | Reflexion1 | 100.0 | 51.1 | 15.0 | 33.1 | 0.0 |
| | **Reflexion1 + PSPR** | **100.0** | **52.4** | **16.7** | **34.5** | **0.8** |
| **OLMo-3.1-32B** | CoT | 93.3 | 31.5 | 5.0 | 18.2 | 0.0 |
| | **CoT + PSPR** | **94.2** | **34.5** | **6.7** | **20.6** | 0.0 |
| | ReAct | 99.2 | 43.1 | 10.8 | 27.0 | 0.0 |
| | **ReAct + PSPR** | **100.0** | **46.0** | **11.7** | **28.9** | 0.0 |
| | Reflexion1 | 96.7 | 45.5 | 12.5 | 29.0 | 0.0 |
| | **Reflexion1 + PSPR** | **98.3** | **47.7** | **13.3** | **30.5** | 0.0 |

In additional domain evaluations using Qwen3-32B, PSPR boosts ReAct on DeepPlanning-Shop from 65.9% to 68.0% in product Match and from 19.0% to 23.0% in strict case Accuracy. On TravelPlanner, DR increases from 97.5% to 99.2%, micro/macro CS improves from 69.5%/12.5% to 72.3%/14.2%, and micro hard constraint satisfaction rises from 24.5% to 26.3%.

### Ablation Study
Ablation experiments conducted on Qwen3-14B with CoT on DeepPlanning-Travel isolate the individual efficacy of the activation relief direction and explicit state organization, alongside non-probe baseline triggers.

| Configuration / Trigger Baseline | DR (%) | CS (%) | PS (%) | CP (%) | Next-Step Pressure Shift $\Delta p_{\text{next}}$ |
|---|---|---|---|---|---|
| **Base CoT** | 94.2 | 32.2 | 5.8 | 19.0 | — |
| CoT + Relief direction only | 95.8 | 33.2 | 6.7 | 19.9 | -0.31 |
| CoT + Explicit organization only | 97.5 | 35.3 | 7.5 | 21.4 | -0.57 |
| **CoT + Full PSPR (Tiered Hybrid)** | **97.5** | **36.0** | **9.2** | **22.6** | — |
| CoT + Random Trigger (single arbitrary turn) | — | 29.4 | 7.5 | 18.4 | — |
| CoT + Periodic-3 Trigger (every 3 turns) | — | 34.2 | 7.5 | 20.8 | — |

In diagnostic context-manipulation experiments on high-risk boundaries ($\text{PresC-risk}$), providing both constraint clarification and action maps reduces probed pressure from a baseline of 0.62 down to 0.13, boosts the continuation rate from 0.28 to 0.87, and elevates the targeted constraint repair rate from 0.08 to 0.85. Attention analysis shows that the appended organization text accounts for only 11.9% of total prefill tokens yet commands 19.1% of row-normalized attention mass from subsequent generation steps (an attention concentration ratio of 1.6×).

### Key Findings
- **Synergistic Dual-Stage Intervention with Accurate Timing**: Explicit organization delivers the larger individual performance jump (raising CP by +2.4 percentage points) by actively restructuring the context. However, the non-textual activation relief vector provides orthogonal gains (+0.9 percentage points CP) without expanding token lengths, yielding an aggregate CP of 22.6%. Non-probe controls show that triggering reorganization randomly harms overall reasoning (CS drops to 29.4%), proving that probe-sensed timing is critical.
- **Productive Continuation rather than Uncontrolled Search**: Execution trajectory profiling reveals that PSPR extends average dialogue turns from 4.62 to 7.94, while tool calls grow modestly from 7.57 to 8.95. This confirms that agents are not caught in infinite tool search loops; rather, pressure relief enables agents to deliberate over and reorganize existing retrieved evidence to resolve missing attributes.
- **Cross-Lingual Representational Invariance**: Evaluated on the Chinese version of DeepPlanning-Travel, PSPR improves CoT CP from 19.4% to 23.2% on Qwen3-14B and from 25.9% to 28.3% on Qwen3-32B, affirming that late-stage pressure reflects a fundamental cognitive phenomenon independent of natural language syntax.

## Highlights & Insights
- **Bridging Behavioral Pathologies and Internal Dynamics**: Rather than viewing premature submission merely as prompt brittleness or planning algorithmic failure, this work proves that premature commitment is underpinned by an identifiable, linearly decodable state in hidden representation space (AUROC 0.916).
- **Confound-Free Contrastive Sampling**: The dual-negative probing strategy, contrasting pressure-driven commits against healthy commits (neutralizing submission format) and productive continues (neutralizing task difficulty), offers a clean methodological blueprint for representational engineering in agentic tasks.
- **Hybrid Representation-Context Intervention Paradigm**: By seamlessly combining imperceptible activation steering for borderline states with self-generated explicit reasoning passes for severe bottlenecks, PSPR achieves high performance with minimal inference overhead.

## Limitations & Future Work
- **Requirement for White-Box Model Access**: Both linear probing and activation addition require inspecting and modifying hidden states, which restricts PSPR's deployment to open-weights models and prevents direct application to proprietary black-box APIs.
- **Scope Limited to Verifiable Environments**: Current benchmarks focus primarily on structured planning environments (travel and e-commerce) where constraint fulfillment can be objectively verified. Extending this framework to open-ended dialogue, code generation, and multi-modal embodied agents represents an essential frontier.
- **Offline Rollout Data Collection Overhead**: Constructing the linear probe and steering centroids necessitates gathering domain-specific trajectory rollouts and running auditing pipelines, which introduces an upfront engineering cost prior to deployment.

## Related Work & Insights
- **vs. Illusory Completion & Trajectory Diagnostics (Ko et al., 2026; Wang et al., 2026a)**: While existing works analyze agent failure modes strictly through external trajectory audits and outcome scores, this paper looks inside the model's representations, discovering the internal neural signatures that drive these failures and intervening upon them directly.
- **vs. Contrastive Activation Addition & Steering (Rimsky et al., 2024; Stolfo et al., 2025)**: Standard representation engineering techniques have typically focused on single-turn attributes like honesty or toxicity. This work successfully extends activation steering to sequential, multi-step decision boundaries in long-horizon autonomous agents.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers the mechanistic identification and linear decoding of late-stage pressure states in long-horizon tool-use agents]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive cross-model, cross-benchmark, and cross-lingual validation with rigorous dual-negative controls and bootstrap uncertainty estimation]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear motivation, methodical progression from behavioral evidence to probing, steering, and full architectural deployment]
- Value: ⭐⭐⭐⭐⭐ [Offers a practical, modular, and highly effective plug-in for improving real-world agent reliability in complex multi-constraint tasks]
