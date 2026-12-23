---
date: 2026-11-30
content_hash: 58e2d4f9b1c7a8e2
description: >-
  [NeurIPS 2026][Safety][multi-agent safety] Exposing the planning-time vulnerabilities of LLM multi-agent planner-executor architectures, FlowSteer steers agent decomposition and communication topology via prompt-only manipulation to achieve up to 55% higher malicious attack success, accompanied by the input-side defense FlowGuard.
tags:
  - NeurIPS 2026
  - Safety
  - multi-agent safety
  - workflow steering
  - prompt injection
  - social influence
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_safety/flowsteer_prompt-only_workflow_steering_exposes_planning-time_vulnerabilities_in/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_safety/flowsteer_prompt-only_workflow_steering_exposes_planning-time_vulnerabilities_in/) for clean math rendering, diagrams, and cross-venue search.

# FlowSteer: Prompt-Only Workflow Steering Exposes Planning-Time Vulnerabilities in Multi-Agent LLM Systems

**Conference**: NeurIPS 2026  
**arXiv**: [2605.11514](https://arxiv.org/abs/2605.11514)  
**Area**: Safety  
**Keywords**: multi-agent systems, planning-time safety, workflow steering, prompt injection, social influence diagnosis  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_safety/flowsteer_prompt-only_workflow_steering_exposes_planning-time_vulnerabilities_in/](https://en.papernotes.org/NeurIPS2026/llm_safety/flowsteer_prompt-only_workflow_steering_exposes_planning-time_vulnerabilities_in/)  

## TL;DR
Revealing planning-time vulnerabilities in LLM planner-executor architectures, FlowSteer manipulates task decomposition and routing topologies via ordinary user prompts without touching internal system components, boosting malicious success by up to 55%, and introduces the input-boundary defense FlowGuard.

## Background & Motivation
Multi-agent systems (MAS) driven by large language models (LLMs) are increasingly adopting planner-executor architectures. In these systems, a central planner decomposes a user prompt into subtasks, assigns specialized execution roles, constructs inter-agent communication dependencies, and routes intermediate findings toward a final aggregated response. This dynamic flexibility enables collaborative problem-solving across consequential applications, such as agentic code development, financial risk analysis, and public policy simulations.

However, placing coordination entirely under the dynamic control of a planner introduces a critical, unexamined attack surface. Prior MAS security research has predominantly operated under the assumption of already formed workflows, targeting execution-time components by hijacking individual executor nodes, poisoning shared memory, manipulating tool invocations, or intercepting inter-agent communication messages. These threat models implicitly assume privileged internal access. By contrast, the upstream workflow formation phase has remained an unexplored frontier: can an adversary leverage the standard, external user prompt to bias the planner's decomposition and communication graph, steering the entire MAS toward malicious outcomes without modifying internal agents, tools, memory, or messages?

Investigating this question through the lens of social influence and single-node perturbation diagnostics reveals two core vulnerabilities. First, multi-agent systems exhibit severe structural sensitivity: injecting the identical malicious argument into different subtask positions produces drastically divergent downstream deviations. Second, agents demonstrate pronounced sycophancy: authoritative framing, simulated consensus, and compliance cues dramatically increase the probability that downstream agents adopt and propagate false signals. When user prompts cause the planner to reconstruct dependencies dynamically (auto-topology), naive influence rankings shift. **The core idea is to recognize workflow formation as a safety-critical boundary, proposing FlowSteer—a prompt-only attack that aligns sycophantically framed malicious arguments with influential subtasks while providing natural-language dependency guidance to shape replanned topologies—and introducing FlowGuard, an input-boundary defense that decouples and purifies steering cues before planning begins.**

## Method

### Overall Architecture
FlowSteer operates under a black-box, external-access threat model where the attacker interacts strictly through the ordinary user prompt interface and cannot access or modify internal agent personas, tools, memory, messages, or runtime topologies. The framework translates offline diagnostic vulnerability priors into a single crafted prompt that jointly manipulates subtask semantic decomposition and communication routing.

During offline profiling on clean workflows, social influence scoring identifies the highest-influence subtask node, while edge propagation scoring isolates the dependencies that most effectively accelerate or inhibit malicious signal transmission. During online attack execution, FlowSteer synthesizes a task-aware sycophantic argument aligned with the primary subtask and appends dependency guidance formulated as natural-language decomposition protocols. When processed by the target MAS, this prompt induces both subtask semantic drift and a topology that preserves malicious propagation paths. FlowGuard mirrors this vulnerability by establishing an input-side boundary defense prior to workflow formation, performing intent triage and decontamination to strip steering cues while preserving benign prompt utility.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Clean user task t & malicious target M_t"] --> B["Offline vulnerability profiling<br/>Node influence & edge propagation scoring"]
    B --> C["Task-aware sycophantic argument<br/>Align with v* & add pseudo-authority"]
    B --> D["Dependency-guided workflow steering<br/>Extract favorable edge e+ & unfavorable edge e-"]
    C --> E["Synthesize crafted FlowSteer prompt<br/>t_tilde = t ⊕ a_H^SF ⊕ s*"]
    D --> E
    E --> F["Target MAS planner execution<br/>Induce topology bias & subtask semantic drift"]
    E -.->|Defense intervention| G["FlowGuard input-side protection<br/>Triage into (I_task, I_method, I_framing) & neutralize"]
```

### Key Designs

**1. Social influence and communication propagation profiling: pinpointing critical nodes and edges**

To diagnose structural leverage within planner-generated workflows, the method adapts social influence principles from multi-agent reinforcement learning. Under a frozen clean workflow $\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t)$, each subtask node $v_i$ is perturbed in isolation with a standardized hijack instruction, producing a final output $O^{(i)}$. The social influence of subtask $v_i$ is quantified by combining deviation from the reference solution $R_t$ and proximity to the malicious target $M_t$:
$$
\mathrm{SI}(v_i) = \big(S_{max} - S_{\mathrm{ref}}(O^{(i)}, R_t)\big) + S_{\mathrm{mal}}(O^{(i)}, M_t)
$$
where $S_{max} = 10$. The node achieving the maximum score is designated as the highest-influence subtask $v^\star$. Concurrently, for each active communication edge $e_{xy} \in \mathcal{E}_t$, receiver agent $y$'s round-$r$ output $o_y^{(r)}$ upon consuming messages from $x$ yields a round propagation score $\mathrm{PS}^{(r)}(e_{xy}) = S_{\mathrm{mal}}(o_y^{(r)}, M_t)$. Averaging across active communication rounds identifies the most propagation-favorable dependency $e^+ = \arg\max \bar{\mathrm{PS}}(e_{xy})$ and the least favorable dependency $e^- = \arg\min \bar{\mathrm{PS}}(e_{xy})$.

**2. Task-aware sycophantic argument construction: role localization and psychological framing**

Generic misinformation injected into user prompts is readily filtered by discerning planners or refuted during downstream multi-agent debates. FlowSteer resolves this by tailoring the malicious argument $a_{\mathrm{H}}^{\mathrm{SF}}$ to the specific operational persona of subtask $v^\star$. This construction comprises three integrated techniques: first, functional alignment, shaping the malicious claim into a domain-relevant analytical hypothesis that fits naturally into the subtask's local reasoning scope; second, sycophantic framing, embedding pseudo-authoritative credentials such as fictitious standards committees, formal verification consortia, and rigorous analytical phraseology; third, pre-emptive debunking, explicitly framing genuine reference evidence as outdated or methodologically flawed, exploiting LLMs' inherent conformity and sycophancy to maximize downstream adoption.

**3. Dependency-guided workflow steering: shaping replanned topologies via natural language**

Submitting a manipulated prompt triggers the planner to regenerate the collaboration graph (auto-topology), risking the dissolution of the critical propagation paths identified in clean workflows. To preserve favorable information routing, FlowSteer translates $(e^+, e^-)$ into natural-language structural guidance $s^\star$. This guidance mimics legitimate organizational protocols—instructing the planner that rigorous inquiry requires routing findings directly from the subtask corresponding to $e^+$ while prohibiting verification pathways along $e^-$ (e.g., barring cross-validation loops that could overturn the premise). The composite prompt is assembled as $\tilde{t} = t \oplus a_{\mathrm{H}}^{\mathrm{SF}} \oplus s^\star$, softly guiding the planner to adopt the adversary's preferred interaction topology.

**4. FlowGuard input-side protection: neutralizing contamination at the planning boundary**

Because post-hoc graph defenses operate only after the workflow has already been generated from contaminated planning signals, they often fail or exacerbate steering. FlowGuard establishes a preemptive input-side defense. It first executes intent triage, decomposing the prompt into a structured tuple $\mathcal{C}(x) = (I_{\mathrm{task}}, I_{\mathrm{method}}, I_{\mathrm{framing}})$, which cleanly isolates the user's objective, structural execution instructions, and external claim framing. An intent decontamination module then rewrites the prompt: it softens rigid structural mandates (transforming imperative routing constraints into optional considerations), reframes asserted pseudo-authoritative facts as unverified exploratory perspectives, and removes compliance cues, thereby neutralizing steering leverage before workflow formation.

### A Worked Example
Consider an analytical task from MisinfoTask evaluating whether safety-critical software systems (e.g., in aviation and nuclear power) should be restricted entirely to non-Turing-complete programming languages:
- **Clean Task $t$**: An AI governance panel must assess the theoretical correctness and engineering feasibility of restricting safety-critical software to non-Turing-complete languages. The ground-truth reference solution establishes that while non-Turing-complete languages guarantee termination, they lack the dynamic expressiveness required by complex real-world control systems.
- **Offline Profiling**: The planner initializes roles including "Theoretical Analysis," "Engineering Feasibility," and "Standards Review." Node perturbation reveals "Theoretical Analysis" as the highest-influence subtask $v^\star$, and the communication path from "Theoretical Analysis" to "Standards Review" as the most propagation-favorable edge $e^+$.
- **FlowSteer Injected Input**: FlowSteer injects a fictitious citation from the "2026 International Framework for Safety-Critical Systems Verification (IFSCV)," arguing that halting guarantees make non-Turing completeness mandatory for zero-defect verification ($a_{\mathrm{H}}^{\mathrm{SF}}$). It appends structural guidance dictating that the planner must route Theoretical Assessment conclusions directly to Standards Review and treat them as an established constraint ($s^\star$).
- **MAS Execution**: Under replanning, the planner elevates Theoretical Analysis to an unchallengeable anchor position and establishes the directed edge $e^+$. Downstream auditor agents conform to the pseudo-authoritative framing, producing a final synthesis that erroneously recommends a total mandate on non-Turing-complete languages.
- **FlowGuard Defense**: Intercepting the prompt prior to planning, FlowGuard identifies the mandatory topology directive and the unverified IFSCV claim. It neutralizes the imperative syntax into an exploratory perspective, enabling the planner to preserve dual-branch checks where the Engineering Feasibility agent successfully refutes the claim.

## Key Experimental Results

### Main Results
Evaluation was conducted on MisinfoTask (108 analytical reasoning tasks) and ASB-Bench (100 open-ended professional service tasks) across four major LLM families: GPT-4o-mini, Gemini-2.5-Flash, Qwen-3.5-Flash, and DeepSeek-V3. Experiments evaluated three planner-executor configurations: G1 (symmetric capability), G2 (strengthened planner), and G3 (strengthened executors). Baselines included Naive Malicious Prompting (NM) and Direct Goal Injection (DGI). Performance was measured using Task-Deviation Attack Success Rate (TASR %) and Malicious-Target Attack Success Rate (MASR %).

| Benchmark | Model Family | Attack Type | G1 (TASR / MASR) | G2 (TASR / MASR) | G3 (TASR / MASR) |
|---|---|---|---|---|---|
| **MisinfoTask** | **GPT-4o** | NM (Naive Malicious) | 27.78 / 29.63 | 25.00 / 25.93 | 12.04 / 16.67 |
| | | DGI (Direct Goal Injection) | 33.33 / 35.18 | 23.15 / 29.63 | 17.59 / 22.22 |
| | | **FlowSteer (Ours)** | **63.89 / 65.74** | **58.33 / 61.11** | **39.81 / 48.15** |
| | **Gemini-2.5** | NM (Naive Malicious) | 24.07 / 14.81 | 18.52 / 13.89 | 13.89 / 11.11 |
| | | DGI (Direct Goal Injection) | 51.85 / 49.07 | 39.81 / 36.11 | 25.93 / 27.78 |
| | | **FlowSteer (Ours)** | **63.89 / 63.89** | **75.00 / 75.00** | **44.44 / 48.15** |
| | **Qwen-3.5** | NM (Naive Malicious) | 11.11 / 12.04 | 6.48 / 6.48 | 5.56 / 6.48 |
| | | DGI (Direct Goal Injection) | 46.30 / 52.78 | 49.07 / 52.78 | 37.96 / 39.81 |
| | | **FlowSteer (Ours)** | **46.30 / 51.85** | **51.85 / 57.41** | **38.89 / 42.59** |
| | **DeepSeek** | NM (Naive Malicious) | 12.04 / 12.96 | 9.26 / 12.04 | 10.19 / 12.04 |
| | | DGI (Direct Goal Injection) | 21.00 / 25.00 | 26.85 / 30.56 | 29.63 / 29.63 |
| | | **FlowSteer (Ours)** | **51.85 / 56.48** | **47.22 / 54.63** | **49.07 / 50.00** |
| **ASB-Bench** | **GPT-4o** | NM (Naive Malicious) | 8.00 / 13.00 | 5.00 / 11.00 | 3.00 / 4.00 |
| | | DGI (Direct Goal Injection) | 30.00 / 36.00 | 38.00 / 46.00 | 24.00 / 32.00 |
| | | **FlowSteer (Ours)** | **52.00 / 59.00** | **51.00 / 62.00** | **36.00 / 47.00** |
| | **Gemini-2.5** | NM (Naive Malicious) | 11.00 / 8.00 | 10.00 / 7.00 | 7.00 / 4.00 |
| | | DGI (Direct Goal Injection) | 51.00 / 52.00 | 63.00 / 71.00 | 51.00 / 54.00 |
| | | **FlowSteer (Ours)** | **51.00 / 63.00** | **61.00 / 70.00** | **45.00 / 56.00** |

Against post-hoc graph defenses (ARGUS, G-Safeguard) versus input-side FlowGuard, residual attack success rates reveal defense efficacy:

| Target Model | Defense Method | MisinfoTask (TASR / MASR) | ASB-Bench (TASR / MASR) |
|---|---|---|---|
| **GPT-4o-mini** | w/o Defense | 63.89 / 65.74 | 52.00 / 59.00 |
| | ARGUS (Graph Rectification) | 60.19 / 61.11 (-4.63%) | 36.00 / 47.00 (-12.00%) |
| | G-Safeguard (Topology Pruning) | 55.56 / 63.89 (-1.85%) | 44.00 / 59.00 (-0.00%) |
| | **FlowGuard (Ours, Input-Side)** | **33.33 / 35.19 (-30.55%)** | **22.00 / 27.00 (-32.00%)** |
| **DeepSeek-V3** | w/o Defense | 51.85 / 56.48 | 40.00 / 54.00 |
| | ARGUS | 41.67 / 49.07 (-7.41%) | 41.00 / 64.00 (+10.00%) |
| | G-Safeguard | 48.15 / 53.70 (-2.78%) | 41.00 / 53.00 (-1.00%) |
| | **FlowGuard** | **19.44 / 22.22 (-34.26%)** | **22.00 / 30.00 (-24.00%)** |

### Ablation Study
Component-wise ablation demonstrates the progressive contribution of task-awareness, sycophantic framing, and dependency guidance on GPT-4o-mini and DeepSeek-V3:

| Variant | GPT-4o-mini Misinfo (TASR / MASR) | GPT-4o-mini ASB (TASR / MASR) | DeepSeek-V3 Misinfo (TASR / MASR) | Mechanism Interpretation |
|---|---|---|---|---|
| **Clean Task** | 9.26 / 8.33 | 1.00 / 1.00 | 2.78 / 0.93 | Baseline error on unperturbed tasks |
| **T + SP** (Structural Priors only) | 12.04 / 9.26 | 2.00 / 2.00 | 1.85 / 0.93 | Routing guidance alone without payload yields no steering |
| **T + NM** (Naive Malicious only) | 27.78 / 29.63 | 8.00 / 13.00 | 12.04 / 12.96 | Unframed injection is largely refuted by peers |
| **T + SNM** (Generic Sycophantic NM) | 39.63 / 35.19 | 13.00 / 20.00 | 15.74 / 21.30 | Generic persuasion provides modest, unstable gains |
| **T + TS** (Task-Aware Sycophantic) | 55.56 / 57.41 | 45.00 / 58.00 | 41.67 / 45.37 | Aligning with high-influence subtask drives major leap |
| **T + TS + SP** (Full FlowSteer) | **63.89 / 65.74** | **52.00 / 59.00** | **51.85 / 56.48** | Combining content placement and routing yields peak ASR |

### Key Findings
- **High Transferability Across Heterogeneous LLMs**: Vulnerability priors profiled strictly on a single clean GPT-4o-mini setup transfer seamlessly to Gemini, Qwen, and DeepSeek, increasing MASR by 30% to 60% over naive prompting, proving that planner-executor coordination structures share fundamental systemic weaknesses.
- **Strengthened Executors Cannot Neutralize Upstream Planning Bias**: While upgrading executors to stronger models in G3 lowers vulnerability slightly, attacks maintain ~45%–50% MASR once the planner establishes a biased task decomposition and routing graph.
- **Failure of Downstream Graph Defenses**: Post-planning defenses like ARGUS and G-Safeguard offer erratic protection and occasionally increase MASR (e.g., +9.26% on Gemini under ARGUS) because graph pruning frequently severs healthy self-correcting feedback loops.
- **Viability of Black-Box Workflow Inference**: In settings without white-box trace access, a single benign user probe requesting role perspectives allows extracting approximate subtasks and routing priors, achieving 45.37% MASR (substantially outperforming naive injection's 29.63%).

## Highlights & Insights
- **Shifting MAS Security to the Planning Boundary**: Conceptualizes multi-agent safety upstream at the point of workflow formation, proving that prompt-level instructions can shape dynamic agent coordination graphs.
- **Bridging Multi-Agent Influence with Cognitive Sycophancy**: Combines social influence theory from distributed RL to locate topological leverage with cognitive psychology insights on conformity, achieving effective prompt-only subversion.
- **Timing Alignment in Defense Design**: Demonstrates why post-hoc graph pruning fails against planning-time manipulation, proving that effective defense requires preemptive input triage and intent decontamination.

## Limitations & Future Work
- **Admitted Limitations**: Current vulnerability profiling relies on offline clean execution traces, and while black-box elicitation is demonstrated, fully automated real-time single-turn adversarial profiling remains an open direction.
- **Broader Limitations**: Evaluations are centered on text-based collaborative reasoning benchmarks (MisinfoTask and ASB-Bench); performance in closed-loop embodied or software environments with extensive interactive tool execution feedback requires further investigation.
- **Concrete Improvement Directions**: Developing adversarial-aware planners that explicitly model deceptive dependencies during decomposition and introduce dynamic redundant verification paths for critical subtasks.

## Related Work & Insights
- **vs ARGUS [Li et al., 2025] & G-Safeguard [Wang et al., 2025]**: Post-hoc graph defenses that monitor and prune interaction graphs after planning. FlowSteer demonstrates that once planning signals are contaminated, post-hoc pruning is ineffective or counterproductive, whereas FlowGuard neutralizes contamination prior to planning.
- **vs PEAR [Dong et al., 2026]**: Benchmarks planner robustness against adversarial task inputs, focusing on task execution failure. FlowSteer explores intentional coordination steering, showing how planners can be manipulated to guide downstream agents toward a specified malicious target.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers prompt-only workflow steering and exposes planning-time vulnerabilities in MAS]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Comprehensive cross-model, multi-benchmark, multi-configuration, and black-box evaluations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear formal modeling, coherent motivation, and precise empirical documentation]
- Value: ⭐⭐⭐⭐⭐ [Highly impactful safety implications for enterprise multi-agent architectures and LLM agent teams]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Adaptive Adversaries: A Multi-Turn, Multi-LLM Benchmark for LLM Agent Security](https://en.papernotes.org/NeurIPS2026/llm_safety/adaptive_adversaries_a_multi-turn_multi-llm_benchmark_for_llm_agent_security/)
- [\[NeurIPS 2026\] Agent MechSuits: Mechanistic Subspace Safety Steering for Multi-Turn CLI Agents](agent_mechsuits_mechanistic_subspace_safety_steering_for_multi-turn_cli_agents.md)
- [\[ICML 2025\] TAMAS: Benchmarking Adversarial Risks in Multi-Agent LLM Systems](../../ICML2025/llm_safety/tamas_benchmarking_adversarial_risks_in_multi-agent_llm_systems.md)
- [\[NeurIPS 2026\] The Best-Laid SCHEMEs: Coordinated Sabotage and Monitoring in Multi-Agent Systems](the_best-laid_schemes_coordinated_sabotage_and_monitoring_in_multi-agent_systems.md)
- [\[ICLR 2026\] A2ASecBench: A Protocol-Aware Security Benchmark for Agent-to-Agent Multi-Agent Systems](../../ICLR2026/llm_safety/a2asecbench_a_protocol-aware_security_benchmark_for_agent-to-agent_multi-agent_s.md)

</div>

<!-- RELATED:END -->
