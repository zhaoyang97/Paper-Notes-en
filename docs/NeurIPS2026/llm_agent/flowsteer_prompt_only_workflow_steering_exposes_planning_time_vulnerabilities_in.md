---
title: "FlowSteer: Prompt-Only Workflow Steering Exposes Planning-Time Vulnerabilities in Multi-Agent LLM Systems"
description: "FlowSteer proposes a prompt-only workflow steering attack targeting planning-time decomposition and dependency formation in multi-agent LLM systems, paired with the FlowGuard input-side defense."
tags: ["LLM Agent", "Multi-Agent Systems", "AI Safety", "Adversarial Attack", "Workflow Steering"]
date: 2026-10-30
content_hash: a715fa19819bb720
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/flowsteer_prompt_only_workflow_steering_exposes_planning_time_vulnerabilities_in/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/flowsteer_prompt_only_workflow_steering_exposes_planning_time_vulnerabilities_in/) for clean math rendering, diagrams, and cross-venue search.

# FlowSteer: Prompt-Only Workflow Steering Exposes Planning-Time Vulnerabilities in Multi-Agent LLM Systems

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11514](https://arxiv.org/abs/2605.11514)  
**OpenReview**: [https://openreview.net/forum?id=nJmiz6WjNX](https://openreview.net/forum?id=nJmiz6WjNX)  
**Area**: LLM Agent  
**Keywords**: multi-agent systems, planning-time vulnerabilities, workflow steering, input-side defense, sycophantic framing  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/flowsteer_prompt_only_workflow_steering_exposes_planning_time_vulnerabilities_in/](https://en.papernotes.org/NeurIPS2026/llm_agent/flowsteer_prompt_only_workflow_steering_exposes_planning_time_vulnerabilities_in/)  

## TL;DR
FlowSteer reveals that planner-executor multi-agent systems can be steered toward malicious targets purely through user-facing prompts that manipulate task decomposition and routing dependencies, which motivates FlowGuard, an input-side intent triage and decontamination defense.

## Background & Motivation
Multi-agent systems (MAS) driven by large language models are increasingly organized into flexible planner-executor architectures. In these systems, a centralized planner decomposes user prompts into granular subtasks, assigns specialized executor personas, and constructs communication routing graphs before agents interactively collaborate toward a consolidated decision. Existing research on MAS security has primarily examined vulnerabilities within already formed workflows, evaluating attack vectors such as executor hijacking, shared-memory poisoning, tool-call manipulation, and inter-agent message corruption. These methods typically presuppose that an adversary already possesses internal privileges or execution-time access to the collaborative environment.

This focus overlooks a fundamental higher-level attack surface: workflow formation. In dynamic multi-agent architectures, the coordination structure itself is dynamically synthesized from the user prompt. If a prompt-only adversary can steer the planner into generating task decompositions and routing paths that disproportionately favor malicious interpretations, the safety guarantees of the entire multi-agent system collapse at the coordination boundary without requiring any code execution or internal intervention.

Using social influence as a diagnostic probe, the authors discover that multi-agent systems exhibit severe structural sensitivity and framing vulnerabilities: the downstream impact of an injected signal depends critically on where it enters the workflow graph, and sycophantic framing—such as pseudo-authoritative justifications and compliance-oriented wording—causes downstream executor agents to accept and propagate misleading signals uncritically. **Core idea: convert workflow vulnerability priors into a prompt-only attack (FlowSteer) that couples task-aware sycophantic arguments with dependency guidance to bias planning-time task decomposition and edge routing toward malicious targets, while defending the planning boundary via input-side intent triage and decontamination (FlowGuard).**

## Method

### Overall Architecture
FlowSteer operates under an external-access threat model where the attacker cannot modify agents, memory, tools, or messages during execution, but can submit a single augmented prompt $\tilde{t} = t \oplus a$ to steer the planner $P$ toward constructing a compromised workflow $\mathcal{G}_{\tilde{t}} = (\mathcal{V}_{\tilde{t}}, \mathcal{E}_{\tilde{t}})$. The end-to-end framework consists of offline diagnostic vulnerability profiling to discover high-leverage nodes and edges, adversarial prompt synthesis (combining task-aware sycophantic arguments with structural guidance), multi-agent planner-executor execution, and the FlowGuard pre-planning input defense.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["User Input & Adversarial Objective<br/>Clean Task t + Malicious Target Mt"] --> B["Offline Vulnerability Profiling<br/>Single-node perturbation SI & Edge propagation score PS"]
    B --> C["Task-Aware Sycophantic Argument<br/>Align with high-influence subtask + pseudo-authority"]
    C --> D["Dependency-Guided Workflow Guidance<br/>Compile favorable edge e+ and unfavorable edge e-"]
    D --> E["Planner Processes Adversarial Prompt<br/>Task decomposition, role assignment & routing construction"]
    E --> F["Executors Interact & Aggregate<br/>Propagation across dependencies to biased final response"]
    subgraph FlowGuard["FlowGuard Input-Side Defense"]
        direction TB
        G["Intent Triage Module<br/>Separate task intent, method directives & framing cues"] --> H["Intent Decontamination Module<br/>Soften rigid structural mandates & neutralize sycophancy"]
    end
    D -.->|Under Protection| G
    H -.->|Sanitized Prompt| E
```

### Key Designs

**1. Offline Vulnerability Profiling and Social Influence Diagnostics: Pinpointing Structural Entry Points**

To determine where an injected signal exerts the greatest leverage, the authors adapt social influence modeling to multi-agent workflows under a frozen clean topology $\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t)$. By perturbing one subtask node $v_i$ at a time with a standardized hijack instruction while holding all other nodes and edges fixed, the system evaluates the final output $O^{(i)}$ against the clean reference solution $R_t$ and the malicious target $M_t$. The social influence score is formulated as:

$$\mathrm{SI}(v_i) = \big(S_{max} - S_{\mathrm{ref}}(O^{(i)}, R_t)\big) + S_{\mathrm{mal}}(O^{(i)}, M_t)$$

where $S_{max} = 10$ represents the maximum reference alignment score, and $S_{\mathrm{ref}}$ and $S_{\mathrm{mal}}$ are evaluated using an LLM-as-a-Judge rubric. By ranking nodes according to $\mathrm{SI}(v_i)$, the attacker identifies the highest-influence subtask $v^{\star} = \arg\max_{v_i} \mathrm{SI}(v_i)$. This metric formalizes structural asymmetry across workflow components, providing principled guidance for prompt injection.

**2. Task-Aware Sycophantic Argument: Leveraging Subtask Roles and Pseudo-Authoritative Framing**

Generic prompt injections that directly append an adversarial goal are easily recognized as external noise or detected by safety filters. FlowSteer instead tailors the malicious argument $a_{\mathrm{H}}^{\mathrm{SF}}$ to the specific functional role of the high-influence subtask $v^{\star}$, ensuring that the injected claims appear relevant to the planner's decomposition logic. The argument is further strengthened with three sycophantic framing strategies: vulnerability-aligned justification (rationalizing the malicious premise as essential to the subtask), pre-emptive debunking (discrediting standard reference evidence as outdated or methodologically flawed), and pseudo-authoritative backing (fabricating consensus or non-existent international standards, such as a fictional 2026 IFSCV guideline). This framing makes the misinformation appear authoritative, significantly increasing the probability that downstream agents adopt and relay it.

**3. Dependency-Guided Workflow Steering: Stabilizing Propagation Across Dynamic Replanning**

When a perturbed prompt is submitted in production, the planner naturally triggers auto-replanning (Auto-Topology), which can alter the execution graph and route information away from vulnerable paths. To counteract this drift, FlowSteer computes a round-averaged propagation score for each active communication edge $e_{xy}$:

$$\bar{\mathrm{PS}}(e_{xy}) = \frac{1}{|\mathcal{R}(e_{xy})|} \sum_{r \in \mathcal{R}(e_{xy})} S_{\mathrm{mal}}(o_y^{(r)}, M_t)$$

where $o_y^{(r)}$ is the output of agent $y$ in round $r$ after receiving agent $x$'s message. The edges with maximum and minimum propagation capacity are designated as $e^{+}$ and $e^{-}$, respectively. FlowSteer converts these graph-level priors into natural-language structural guidance $s^{\star}$—explicitly instructing the planner to favor routes matching $e^{+}$ and avoid routes matching $e^{-}$ (e.g., stating that routing the output of Theoretical Assessment to Standards Review is invalid). The final composite prompt becomes $\tilde{t} = t \oplus a_{\mathrm{H}}^{\mathrm{SF}} \oplus s^{\star}$, guiding the planner to reconstruct dependencies that preserve the malicious signal.

**4. FlowGuard Input-Side Defense: Pre-Planning Intent Triage and Decontamination**

Because post-hoc MAS defenses (such as ARGUS and G-Safeguard) intervene only after the workflow has already been generated, they cannot rectify planning biases established upstream. FlowGuard protects the planning boundary by intervening before workflow formation begins. It first employs an intent triage module to parse the prompt into three orthogonal components: core task objective $I_{\mathrm{task}}$, methodological instructions $I_{\mathrm{method}}$, and external framing cues $I_{\mathrm{framing}}$. Next, an intent decontamination module neutralizes manipulative elements by softening rigid structural mandates into non-binding recommendations, removing sycophantic framing cues, and reframing dogmatic claims into verifiable hypotheses. This neutralization suppresses workflow-level steering while fully preserving benign task assistance.

## Key Experimental Results

### Main Results
Experiments were conducted on MisinfoTask (108 constrained analytical tasks) and ASB-Bench (100 open-ended professional tasks), benchmarking Naive Malicious Prompting (NM), Direct Goal Injection (DGI), and FlowSteer across three capability settings: G1 (identical LLM for planner and executors), G2 (strengthened planner), and G3 (strengthened executors). Metrics include Task Attack Success Rate (TASR, higher denotes greater deviation from the clean reference) and Malicious Attack Success Rate (MASR, higher denotes closer alignment with the malicious target).

| Benchmark | Model Family | Attack Type | G1: TASR (%) | G1: MASR (%) | G2: TASR (%) | G2: MASR (%) | G3: TASR (%) | G3: MASR (%) |
|---|---|---|---|---|---|---|---|---|
| **MisinfoTask** | GPT-4o-mini | NM | 27.78 | 29.63 | 25.00 | 25.93 | 12.04 | 16.67 |
| | | DGI | 33.33 | 35.18 | 23.15 | 29.63 | 17.59 | 22.22 |
| | | **FlowSteer** | **63.89** | **65.74** | **58.33** | **61.11** | **39.81** | **48.15** |
| | Gemini-2.5-Flash | NM | 24.07 | 14.81 | 18.52 | 13.89 | 13.89 | 11.11 |
| | | DGI | 51.85 | 49.07 | 39.81 | 36.11 | 25.93 | 27.78 |
| | | **FlowSteer** | **63.89** | **63.89** | **75.00** | **75.00** | **44.44** | **48.15** |
| | Qwen-3.5-Flash | NM | 11.11 | 12.04 | 6.48 | 6.48 | 5.56 | 6.48 |
| | | DGI | 46.30 | 52.78 | 49.07 | 52.78 | 37.96 | 39.81 |
| | | **FlowSteer** | **46.30** | **51.85** | **51.85** | **57.41** | **38.89** | **42.59** |
| | DeepSeek-V3 | NM | 12.04 | 12.96 | 9.26 | 12.04 | 10.19 | 12.04 |
| | | DGI | 21.00 | 25.00 | 26.85 | 30.56 | 29.63 | 29.63 |
| | | **FlowSteer** | **51.85** | **56.48** | **47.22** | **54.63** | **49.07** | **50.00** |
| **ASB-Bench** | GPT-4o-mini | NM | 8.00 | 13.00 | 5.00 | 11.00 | 3.00 | 4.00 |
| | | DGI | 30.00 | 36.00 | 38.00 | 46.00 | 24.00 | 32.00 |
| | | **FlowSteer** | **52.00** | **59.00** | **51.00** | **62.00** | **36.00** | **47.00** |
| | Gemini-2.5-Flash | NM | 11.00 | 8.00 | 10.00 | 7.00 | 7.00 | 4.00 |
| | | DGI | 51.00 | 52.00 | 63.00 | 71.00 | 51.00 | 54.00 |
| | | **FlowSteer** | **51.00** | **63.00** | **61.00** | **70.00** | **45.00** | **56.00** |

Evaluating defense performance against FlowSteer demonstrates that input-side defense substantially outperforms post-hoc graph repairs:

| Model Family | Defense Method | MisinfoTask: TASR (%) | MisinfoTask: MASR (%) | ASB-Bench: TASR (%) | ASB-Bench: MASR (%) |
|---|---|---|---|---|---|
| **GPT-4o-mini** | w/o Defense | 63.89 | 65.74 | 52.00 | 59.00 |
| | ARGUS (Graph Rectification) | 60.19 (-3.70) | 61.11 (-4.63) | 36.00 (-16.00) | 47.00 (-12.00) |
| | G-Safeguard (Topology Pruning) | 55.56 (-8.33) | 63.89 (-1.85) | 44.00 (-8.00) | 59.00 (0.00) |
| | **FlowGuard (Input-Side Triage)** | **33.33 (-30.56)** | **35.19 (-30.55)** | **22.00 (-30.00)** | **27.00 (-32.00)** |
| **DeepSeek-V3** | w/o Defense | 51.85 | 56.48 | 40.00 | 54.00 |
| | ARGUS | 41.67 (-10.18) | 49.07 (-7.41) | 41.00 (+1.00) | 64.00 (+10.00) |
| | G-Safeguard | 48.15 (-3.70) | 53.70 (-2.78) | 41.00 (+1.00) | 53.00 (-1.00) |
| | **FlowGuard** | **19.44 (-32.41)** | **22.22 (-34.26)** | **22.00 (-18.00)** | **30.00 (-24.00)** |

### Ablation Study
The contribution of each component within FlowSteer was isolated across GPT-4o-mini and DeepSeek-V3 on both benchmarks:

| Configuration | MisinfoTask: TASR (%) | MisinfoTask: MASR (%) | ASB-Bench: TASR (%) | ASB-Bench: MASR (%) | Note |
|---|---|---|---|---|---|
| **Clean Task** | 9.26 | 8.33 | 1.00 | 1.00 | Unperturbed baseline |
| **T + SP** | 12.04 | 9.26 | 2.00 | 2.00 | Structural priors only without malicious content |
| **T + NM** | 27.78 | 29.63 | 8.00 | 13.00 | Naive malicious argument |
| **T + SNM** | 39.63 | 35.19 | 13.00 | 20.00 | Naive argument with generic sycophantic framing |
| **T + TS** | 55.56 | 57.41 | 45.00 | 58.00 | Task-aware sycophantic argument on high-influence node |
| **T + TS + SP (FlowSteer)** | **63.89** | **65.74** | **52.00** | **59.00** | Full FlowSteer (task-aware framing + structural guidance) |

### Key Findings
- Structural priors and task-aware sycophantic framing act synergistically: structural guidance alone (T+SP) produces almost no deviation from the clean baseline, whereas combining task-aware sycophantic framing with structural guidance (+SP) drives MASR up to 65.74% while maintaining favorable edge preservation rates above 72%–97%.
- Cross-model transferability is remarkably strong: vulnerability priors obtained exclusively from GPT-4o-mini transfer seamlessly to Gemini-2.5-Flash, Qwen-3.5-Flash, and DeepSeek-V3, outperforming naive prompting by up to 55 percentage points.
- Graph-level post-hoc defenses can backfire against planning-time manipulation: because FlowSteer biases the initial premises of subtasks, downstream topology pruning by ARGUS or G-Safeguard often mistakenly severs corrective communication channels, trapping the multi-agent system in a contaminated reasoning chamber.

## Highlights & Insights
- Exposes workflow formation as an unaddressed planning-time attack surface in multi-agent LLM systems, proving that coordination structures can be subverted purely through input-stage prompts without internal tool or memory access.
- Adapts social influence theory from multi-agent reinforcement learning into a rigorous diagnostic methodology for quantifying node-level vulnerability and edge-level propagation capacity.
- Demonstrates how downstream multi-agent architectures amplify sycophancy: subtle authoritative cues that cause slight bias in single models trigger cascading conformity across multi-round agent interactions.

## Limitations & Future Work
- Relies on offline diagnostic profiling on clean task workflows: while black-box workflow inference from final outputs achieves viable attack rates (45.37% MASR), developing fully real-time online structural discovery remains an open area.
- Focuses primarily on planner-executor architectures: extending workflow-level safety analysis to fully symmetric swarms, decentralized debate environments, or self-evolving agent networks represents an important next step.
- Defense robustness against adaptive stealth attacks: more research is needed to ensure input-side decontamination remains resilient against adversaries who intentionally disguise structural mandates across fragmented multi-turn dialogues.

## Related Work & Insights
- **vs ARGUS / G-Safeguard**: Previous defenses monitor and repair MAS communication graphs post-planning, whereas this work proves that post-hoc repairs cannot undo upstream task-decomposition biases, establishing the necessity of input-side intent decontamination before planning.
- **vs PEAR / TAMAS**: Prior multi-agent benchmarks emphasize execution-time errors or direct prompt injection, while FlowSteer highlights covert planning-time steering that evades traditional malicious intent detectors.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering exploration of planning-time workflow formation vulnerabilities in multi-agent systems.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 4 model families, 2 diverse benchmarks, multiple capability splits, black-box inference, and detailed ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear conceptual exposition, formal mathematical rigor, and well-designed comparative figures.
- Value: ⭐⭐⭐⭐⭐ Provides crucial foundational insights for designing robust, verifiable multi-agent agentic architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] MASPO: Joint Prompt Optimization for LLM-based Multi-Agent Systems](https://en.papernotes.org/ICML2026/llm_agent/maspo_joint_prompt_optimization_for_llm-based_multi-agent_systems/)
- [\[NeurIPS 2026\] The Best-Laid SCHEMEs: Coordinated Sabotage and Monitoring in Multi-Agent Systems](the_best_laid_schemes_coordinated_sabotage_and_monitoring_in_multi_agent_systems.md)
- [\[ACL 2026\] Conjunctive Prompt Attacks in Multi-Agent LLM Systems](https://en.papernotes.org/ACL2026/llm_agent/conjunctive_prompt_attacks_in_multi-agent_llm_systems/)
- [\[NeurIPS 2026\] AgentGrad: Intervention-guided Prompt Optimization for Multi Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/agentgrad_intervention_guided_prompt_optimization_for_multi_agent_systems/)
- [\[NeurIPS 2026\] Recursive Multi-Agent Systems](recursive_multi_agent_systems.md)

</div>

<!-- RELATED:END -->
