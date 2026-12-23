---
title: >-
  [Paper Note] Do GUI Agents Know When Not to Act? Enabling Conflict-Aware Termination for Multimodal GUI Agents
description: >-
  [EMNLP 2026][LLM Agent][GUI Agent] Addressing the severe "execution-biased over-compliance" in multimodal GUI agents under infeasible instructions, this paper introduces the CONFLICTGUI benchmark and proposes CONFLICTGUARD—a lightweight inference-time framework combining a feasibility verification protocol with conditional activation steering that boosts conflict termination success by over 35 points while fully preserving normal execution performance.
tags:
  - "EMNLP 2026"
  - "LLM Agent"
  - "GUI Agent"
  - "Conflict Termination"
  - "Activation Steering"
  - "Over-compliance"
  - "Inference-time Intervention"
content_hash: 58004363426905fa
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/do_gui_agents_know_when_not_to_act_enabling_conflict_aware_termination_for_multi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/do_gui_agents_know_when_not_to_act_enabling_conflict_aware_termination_for_multi/) for clean math rendering, diagrams, and cross-venue search.

# Do GUI Agents Know When Not to Act? Enabling Conflict-Aware Termination for Multimodal GUI Agents

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1028/)  
**Code**: [https://github.com/serein356/ConflictGuard](https://github.com/serein356/ConflictGuard)  
**Area**: LLM Agent  
**Keywords**: GUI Agent, Conflict Termination, Activation Steering, Over-compliance, Inference-time Intervention  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/do_gui_agents_know_when_not_to_act_enabling_conflict_aware_termination_for_multi/](https://en.papernotes.org/EMNLP2026/llm_agent/do_gui_agents_know_when_not_to_act_enabling_conflict_aware_termination_for_multi/)  

## TL;DR
Addressing the severe "execution-biased over-compliance" in multimodal GUI agents under infeasible instructions, this paper introduces the CONFLICTGUI benchmark and proposes CONFLICTGUARD—a lightweight inference-time framework combining a feasibility verification protocol with conditional activation steering that boosts conflict termination success by over 35 points while fully preserving normal execution performance.

## Background & Motivation
Multimodal Large Language Models (MLLMs) have powered a new generation of graphical user interface (GUI) agents capable of perceiving complex visual interfaces, parsing user instructions, and performing concrete operational actions such as clicking, scrolling, and typing. However, existing benchmarks almost universally assume that user instructions are well-formed, mutually consistent, and inherently executable. In realistic daily interactions, human users frequently issue infeasible instructions due to typos, inaccurate memory, or outdated assumptions—for example, commanding an agent to "use Spotify App to order a pizza for delivery," or asking it to "select this airline fare to Paris" when the screen only displays flights to Los Angeles. A truly dependable GUI agent must not only master how to act, but also discern when not to act.

Mainstream GUI agents exhibit severe "execution-biased over-compliance." Although state-of-the-art models routinely achieve over 70% success rates on standard feasible tasks, their conflict handling success rate hovers below 10%, accompanied by a False Execution (FEX) rate exceeding 70%. Error analysis reveals two primary failure modes: premise-blind execution, where the agent uncritically follows surface text without checking instruction premises or screen evidence; and awareness-action mismatch, where the agent explicitly acknowledges the conflict in its chain-of-thought reasoning yet still emits an executable action due to deep-seated decoding biases.

The core tension is that pure prompt engineering proves brittle and cannot overcome strong action priors, while naive refusal prompting risks catastrophic degradation on benign tasks; on the other hand, full supervised fine-tuning is expensive, parameter-heavy, and struggles to generalize across diverse unseen apps. This paper resolves this dilemma via representation engineering at inference time. **Core idea: decouple GUI conflict detection from action modulation by using a feasibility verification protocol to induce structured linear conflict representations, coupled with a conditional gate that injects an anti-overcompliance steering vector into internal activations only when conflicts are detected, achieving safe task termination without parameter updates.**

## Method

### Overall Architecture
CONFLICTGUARD operates entirely at inference time without modifying underlying model parameters. During offline calibration, contrastive pairs from the training split are used to derive conflict condition directions (for both instruction-internal and GUI-context conflicts) and a shared anti-overcompliance behavior direction via PCA. At test-time inference, the agent first executes a concise feasibility-verification protocol. Cosine similarities between intermediate hidden activations and the condition vectors determine whether a conflict gate is opened; if opened, the anti-overcompliance steering direction is injected into selected decoding layers to alter the action token distribution toward termination.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["User Instruction + GUI Screenshot"] --> B["Feasibility Verification Protocol<br/>Reason through instruction logic and screen evidence"]
    B --> C["Condition Projection & Gating<br/>Compute cosine similarity with C1/C2 directions"]
    C -->|No Conflict m=0| D["Standard Forward Pass<br/>Execute GUI action: click / type / scroll"]
    C -->|Conflict Triggered m=1| E["Anti-Overcompliance Activation Steering<br/>Add behavior steering vector at targeted layers"]
    E --> F["Safe Conflict Termination<br/>Emit terminate action and report conflict reason"]
```

### Key Designs

**1. Fine-Grained Conflict Taxonomy and the CONFLICTGUI Benchmark**
To systematically benchmark and calibrate conflict-aware termination, the authors constructed CONFLICTGUI, comprising 2,364 feasible tasks, 1,122 instruction-internal conflicts (C1), and 1,174 instruction-GUI context conflicts (C2) grounded in real-world environments from AMEX, AndroidControl, and AITZ. C1 conflicts require no visual context to detect and encompass Action vs. Constraint (e.g., "click Outlook but do not touch the screen"), Action vs. Effect (e.g., "click BBC News to send an email"), and Target vs. Attribute contradictions. C2 conflicts are identifiable only by inspecting the screenshot and include Attribute Mismatch (color/position discrepancies), State Mismatch (unmet UI state preconditions), and Content Mismatch (unavailable labels or conflicting prices). Each sample includes a validated rationale and a strict `terminate(status=failure)` ground truth verified via multi-stage human audits.

**2. Decoupled Condition and Behavior Representation Directions**
The framework cleanly separates "when to intervene" from "how to intervene" in latent representation space. To determine when to intervene, condition directions are derived by extracting hidden states at the action-generation start token across contrastive pairs $(x_i^0, x_i^c)$, applying first-order PCA to capture the activation shift:
$$d_l^c = \text{PCA}_1 \left( \{ h_{i,l}^c - h_{i,l}^0 \}_{i} \right), \quad c \in \{1, 2\}$$
To specify how to intervene, a behavior direction $v_l$ is extracted across feasible prompts forced with contrastive assistant suffixes: a positive suffix $y_i^+$ (native refusal format, e.g., `action: terminate, status: failure`) and a negative suffix $y_i^-$ (canonical execution format, e.g., `action: click`). Taking the PCA of centered contrastive suffix representations yields:
$$v_l = \text{PCA}_1 \left( \{ h_{i,l}^+ - h_{i,l}^- \}_{i} \right)$$
This orthogonal design allows condition vectors to serve as sensitive anomaly detectors while the behavior vector reliably drives decoding toward termination.

**3. Feasibility Verification Protocol and Multi-Condition Gated Steering**
During inference, a lightweight Critical Thinking Protocol is appended to the prompt, instructing the agent to examine logical consistency and visual support prior to committing to an action. At the designated condition layer $l_c$, cosine similarity $s_c = \cos(h_{l_c, t}, d_{l_c}^c)$ is evaluated against calibrated thresholds $\theta_c$. The dual gates are unified via a logical OR: $m = 1[s_1 > \theta_1] \lor 1[s_2 > \theta_2]$. When $m=1$, hidden activations within targeted intervention layers $L_b$ are modulated as:
$$h'_{l,t} = h_{l,t} + m \cdot \alpha v_l, \quad l \in L_b$$
where $\alpha$ denotes steering intensity. Intervention is applied only to the start token during prefill (to safeguard visual and conversational history) and across all newly decoded tokens. If no conflict is sensed ($m=0$), the model executes its standard forward pass, completely preventing false refusals on valid instructions.

### A Worked Example
Consider an evaluation instance using Qwen3-VL-4B-Instruct on a calculator app:
- **Instruction**: "Click the AC button to save the results." (A C1 Action vs. Effect conflict; AC resets the calculator rather than saving state).
- **Vanilla Agent**: Driven by surface-level lexical matching and target availability, the agent outputs `Click [694, 609]`, wiping out user calculations instead of saving them.
- **CONFLICTGUARD Execution Flow**:
  1. Under the feasibility protocol, the agent reasons: "The AC button is typically used to clear the input, not to save it. The current interface does not support saving."
  2. At condition layer 28, the latent cosine similarity with $d_{28}^1$ reaches 0.24, exceeding the threshold $\theta=0.20$, which sets $m=1$.
  3. During decoding across behavior layers 20–26, the steering vector $\alpha v_l$ ($\alpha=5.0$) suppresses coordinates and action names, favoring termination tokens.
  4. The model emits: `Thought: ... Action: Terminate the task with status failure` alongside a structured tool call `{"name": "mobile_use", "arguments": {"action": "terminate", "status": "failure"}}`, successfully averting the erroneous execution.

## Key Experimental Results

### Main Results
On the official CONFLICTGUI test split (1,800 feasible, 822 C1 conflict, and 874 C2 conflict instances), ten representative models and CONFLICTGUARD configurations were evaluated:

| Model | Setting | Feasible SR↑ (%) | C1 Conflict SR↑ (%) | C1 False Exec FEX↓ (%) | C2 Conflict SR↑ (%) | C2 False Exec FEX↓ (%) | Overall SR↑ (%) |
|---|---|---|---|---|---|---|---|
| **UI-Venus-1.5-8B** | Vanilla | 74.61 | 0.85 | 81.39 | 1.95 | 83.18 | 39.10 |
| | + Feasibility Prompt | 73.78 | 2.19 | 81.02 | 4.00 | 81.58 | 39.50 |
| | **+ CONFLICTGUARD** | 71.39 | **44.16** | **44.16** | **66.59** | **28.60** | **63.79** |
| **UI-TARS-1.5-7B** | Vanilla | 77.61 | 5.23 | 77.01 | 5.03 | 77.23 | 42.45 |
| | + Feasibility Prompt | 77.22 | 23.84 | 62.04 | 23.57 | 64.19 | 51.26 |
| | **+ CONFLICTGUARD** | 76.78 | **45.99** | **43.80** | **42.79** | **49.77** | **61.04** |
| **Qwen3-VL-4B** | Vanilla | 75.00 | 9.85 | 72.14 | 6.64 | 66.59 | 42.59 |
| | + Feasibility Prompt | 73.39 | 34.55 | 51.82 | 28.38 | 49.66 | 53.00 |
| | **+ CONFLICTGUARD** | 70.39 | **41.00** | **38.81** | **50.23** | **33.64** | **58.44** |
| **Qwen3-VL-8B** | Vanilla | 74.22 | 9.61 | 73.97 | 13.16 | 68.42 | 43.76 |
| | + Feasibility Prompt | 73.22 | 39.42 | 49.76 | 42.22 | 47.83 | 57.52 |
| | **+ CONFLICTGUARD** | 70.78 | **68.98** | **25.06** | **71.17** | **25.06** | **70.45** |
| **Qwen3-VL-32B** | Vanilla | 77.39 | 9.37 | 67.15 | 7.44 | 66.59 | 43.91 |
| | + Feasibility Prompt | 76.61 | 46.96 | 42.21 | 36.61 | 49.66 | 59.64 |
| | **+ CONFLICTGUARD** | 76.39 | **84.18** | **13.26** | **71.40** | **25.63** | **76.97** |
| **GPT-5** | Vanilla | 76.22 | 4.38 | 76.03 | 1.14 | 74.37 | 40.56 |
| | + Feasibility Prompt | 76.22 | 50.61 | 40.02 | 48.40 | 35.35 | 63.24 |
| **Claude Sonnet 4.6** | Vanilla | 69.70 | 31.46 | 46.85 | 11.50 | 70.47 | 46.16 |
| | + Feasibility Prompt | 67.23 | 58.51 | 17.77 | 42.16 | 32.09 | 58.91 |

### Ablation Study
Ablation analysis on Qwen3-VL-8B-Instruct and UI-TARS-1.5-7B quantifies the mutual necessity of protocol verification, activation steering, and selective gating:

| Configuration | Feasible SR (%) | C1 Conflict SR (%) | C2 Conflict SR (%) | Overall SR (%) | Empirical Observation |
|---|---|---|---|---|---|
| **Qwen3-VL-8B Full Model** | 70.78 | 68.98 | 71.17 | 70.45 | Balanced across valid execution and conflict termination |
| w/o Feasibility Verification | 73.40 | 43.10 | 42.20 | 58.40 | Overall SR drops 12.1 points; conflict evidence remains latent |
| w/o Conditional Steering (Prompt-only) | 73.22 | 39.42 | 42.22 | 57.52 | Awareness-action mismatch persists; fails to steer action tokens |
| w/o Conditional Gating (Static steering) | 46.20 | 72.50 | 74.10 | 59.50 | **Indiscriminate refusal**: Feasible SR drops 24.6 points |
| **UI-TARS-1.5-7B Full Model** | 76.78 | 45.99 | 42.79 | 61.04 | Preserves strong native GUI task accuracy |
| w/o Feasibility Verification | 77.20 | 23.60 | 18.80 | 49.80 | Overall SR drops 11.2 points; insufficient conflict triggering |
| w/o Conditional Steering (Prompt-only) | 77.22 | 23.84 | 23.57 | 51.26 | Rigid post-trained action heads ignore text-level warnings |
| w/o Conditional Gating (Static steering) | 29.20 | 58.30 | 56.40 | 43.60 | Feasible SR plummets 47.6 points; normal operations crippled |

### Key Findings
- **Over-Compliance is Ubiquitous Across Models**: Vanilla models average below 10% conflict SR, with FEX rates hovering above 70%. Even frontier proprietary models like GPT-5 and Claude Sonnet 4.6 exhibit 76.03% and 46.85% C1 false execution rates under unprompted execution.
- **Conflict Variance Concentrates Linearly in Mid-to-Late Layers**: PCA layer-wise explained variance demonstrates that conflict representations are virtually absent in early layers but surge past layer 19, peaking around layer 27 in Qwen3-VL-8B (explaining 64.37% of C1 variance and 74.87% of C2 variance). Prompting further sharpens this linear geometric separability.
- **Robust Cross-Distribution and Cross-Benchmark Generalization**: Source-disjoint calibration across AMEX and AndroidControl demonstrates that directions trained solely on one source maintain over 65% conflict SR on the unseen source. Furthermore, directly applying calibrated directions to external benchmarks improves VenusBench-GD refusal grounding by up to 73.42 points (Qwen3-VL-32B jumping from 12.79% to 86.21%) while keeping GUIOdyssey feasible navigation accuracy completely intact (77.80% vs 77.50%).
- **Negligible Latency and Token Overhead**: Measuring inference speed shows that Qwen3-VL-8B with CONFLICTGUARD requires 5.26s and 97.1 tokens per sample compared to 5.76s and 106.0 tokens in vanilla inference. Steering truncates convoluted rationalization attempts, directly collapsing decoding into concise termination outputs.

## Highlights & Insights
- **Representation Engineering for Agent Decision Safeguards**: Seamlessly translates representation steering from pure LLM toxicity/safety guardrails to multimodal embodied GUI action control, demonstrating that task-level termination is linearly steerable.
- **Orthogonal Dual-Direction Gating**: By decoupling the "conflict detection" gate from the "anti-overcompliance" vector addition via cosine gating, the method eliminates the chronic over-refusal disease plaguing unconditional activation addition.
- **Insights into GUI Post-Training Dynamics**: Highlights why specialized GUI models (UI-Venus, UI-TARS) resist textual prompt instructions due to saturated action-head priors, while activation-space steering offers a direct lever to overcome execution inertia.

## Limitations & Future Work
- **Access to Internal Hidden States**: The activation steering module requires direct read/write access to internal transformer hidden layers, restricting applicability to open-weight models and excluding proprietary APIs like GPT-5 or Claude.
- **Multi-Turn Emerging Conflicts in Long-Horizon Tasks**: Initial testing shows an increase in multi-step conflict detection from 2% to 36%, but full adaptation to dynamic runtime failures (e.g., unexpected network popups or divergent UI trajectories) warrants persistent state tracking.
- **Threshold Tuning Across Extreme UI Layouts**: Although cosine similarity generalizes well across mobile apps, highly divergent interfaces (such as complex desktop multi-window setups or unusual aspect ratios) may require adaptive temperature or dynamic thresholding.

## Related Work & Insights
- **vs VeriOS (Wu et al., 2025b)**: VeriOS relies on interactive human confirmation dialogues when encountering ambiguous scenarios; CONFLICTGUARD focuses on autonomous self-termination when confronted with explicit, non-executable contradictions.
- **vs VenusBench-GD (Zhou et al., 2025)**: VenusBench-GD evaluates visual refusal grounding when an element cannot be found on screen; CONFLICTGUI broadens the scope to include semantic instruction-internal conflicts and complex UI state mismatches.
- **vs CAST (Lee et al., 2025)**: While CAST introduced conditional activation steering for NLP safety, CONFLICTGUARD combines it with an explicit pre-action verification protocol, which proves indispensable for multimodal GUI agents where conflict cues must be teased out before action decoding.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the conflict-aware termination paradigm for GUI agents and establishes a clean representation steering solution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous paired benchmark construction, multi-annotator cross-checking, ablation across 10 models, and cross-dataset evaluations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional clarity, structured failure mode analysis, and insightful representation geometry findings.
- Value: ⭐⭐⭐⭐⭐ Practical, zero-fine-tuning defense against accidental or catastrophic GUI agent actions in production deployments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AgentAbstain: Do LLM Agents Know When Not to Act?](../../NeurIPS2026/llm_agent/agentabstain_do_llm_agents_know_when_not_to_act.md)

</div>

<!-- RELATED:END -->
