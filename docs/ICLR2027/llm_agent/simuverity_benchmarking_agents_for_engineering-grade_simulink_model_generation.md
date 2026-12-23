---
title: >-
  [Paper Note] SimuVerity: Benchmarking Agents for Engineering-Grade Simulink Model Generation
description: >-
  [ICLR 2027][LLM Agent][Simulink Model Generation] A 101-task cross-domain native-simulation benchmark and six-dimensional hierarchical evaluation framework showing that frontier agents score at most 42.86 on engineering-grade Simulink model generation.
tags:
  - ICLR 2027
  - LLM Agent
  - Simulink Model Generation
  - Agent Benchmark
  - Native Simulation Evaluation
date: 2026-12-19
content_hash: 35e7631b50565142
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/simuverity_benchmarking_agents_for_engineering-grade_simulink_model_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/simuverity_benchmarking_agents_for_engineering-grade_simulink_model_generation/) for clean math rendering, diagrams, and cross-venue search.

# SimuVerity: Benchmarking Agents for Engineering-Grade Simulink Model Generation

**Conference**: ICLR 2027  
**arXiv**: [2610.02304](https://arxiv.org/abs/2610.02304)  
**OpenReview**: [https://openreview.net/forum?id=ecmL77OzWO](https://openreview.net/forum?id=ecmL77OzWO)  
**Code**: [https://github.com/SimuVerity/SimuVerity](https://github.com/SimuVerity/SimuVerity)  
**Area**: LLM Agent  
**Keywords**: Simulink Model Generation, LLM Agent Evaluation, Native Simulation Verification, Multidimensional Engineering Assessment, MATLAB MCP  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/simuverity_benchmarking_agents_for_engineering-grade_simulink_model_generation/](https://en.papernotes.org/ICLR2027/llm_agent/simuverity_benchmarking_agents_for_engineering-grade_simulink_model_generation/)  

## TL;DR
This paper introduces SimuVerity, a 101-task cross-domain benchmark for engineering-grade Simulink model generation that uses four families of native simulation scenarios and a hierarchical three-gate, six-dimensional evaluator, revealing that the best frontier agent scores only 42.86 and depends critically on native simulation feedback.

## Background & Motivation
Simulink is a core Model-Based Design environment for dynamical system modeling, control design, and verification across industrial engineering. With native MATLAB/Simulink tool interfaces such as the MATLAB MCP Server, LLM-based agents can now translate natural-language requirements into executable `.slx` models, run simulations, and iteratively refine their implementations. In real engineering practice, however, producing a file that opens and runs is only a baseline requirement; a model must satisfy strict accuracy, physical mechanism, robustness, and transient response criteria across prescribed operating conditions.

Existing Simulink benchmarks do not directly evaluate this requirement-level compliance. Prior suites such as SLGPT, SimuGen, and SimuBench rely mainly on artifact delivery, basic execution, or structural and functional similarity to a single reference model. Execution checks fail to distinguish trivial shells from genuine engineering implementations, while reference-similarity scoring penalizes valid alternative architectures and overlooks defective models that happen to mirror the reference topology. Automotive benchmarks like ASWE-Bench introduce boundary and time-series tests, but remain confined to single-domain control logic.

Now that agents can interact directly with native MATLAB/Simulink runtimes, evaluating candidates strictly through requirement-grounded simulation evidence across diverse physical domains becomes feasible. **Core idea: construct an observable executable-system profile for each task from native reference runs to jointly ground the public engineering specification and four families of native simulation scenarios, then adjudicate candidate `.slx` models through three prerequisite gates and a bottleneck-sensitive six-dimensional score.**

## Method

### Overall Architecture
SimuVerity frames text-to-executable Simulink generation as a build-to-specification task: given a natural-language engineering specification without test thresholds or reference implementations, an agent must deliver a complete native `.slx` model in an isolated MATLAB/Simulink workspace, with unrestricted block choices and subsystem hierarchy. The pipeline extracts an executable-system profile from each curated reference system to generate aligned prompts and four families of task-specific native simulation tests, then applies three prerequisite gates followed by six-dimensional scoring and failure diagnosis.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Reference Systems<br/>10 Domains, 101 Tasks"] --> B["Executable-System Profiling & Spec<br/>Ground Interfaces, Physics & Prompts"]
    B --> C["Isolated Agent Modeling<br/>Deliver Native .slx Artifact"]
    C --> D["Four Native Simulation Families<br/>Envelope, Fault, Temporal, Causal"]
    D --> E["Three Prerequisite Gates<br/>Delivery -> Execution -> Qualification G"]
    E -->|Fail| F["Score 0 & Gate Failure Diagnosis"]
    E -->|Pass All| G["Six-Dimensional Scoring & Diagnosis<br/>Weighted Geometric Mean of A/Q/M/C/R/D"]
```

### Key Designs

**1. Executable-System Profiling & Spec: decoupling requirement compliance from a single reference topology**

Using a reference diagram directly as ground truth either leaks structural bias or leaves specifications ambiguous. SimuVerity collects and reconstructs 101 reproducible reference systems across ten near-balanced engineering domains (9–11 tasks each: power electronics & control, mechanical, robotics, thermal, fluid, automotive, battery, aerospace, communication, and biomedical), resolving dependencies and exposing control and observation signals. Domain experts execute each reference system under a unified protocol to build an executable-system profile documenting system boundaries, interfaces, physical mechanisms, control relations, operating ranges, and dynamics.

Both the public prompt and the independent evaluator are derived from this same profile, ensuring interface and requirement consistency while withholding test scenarios, thresholds, and scoring logic from agents. During evaluation, outbound network access is blocked and MATLAB example directories and reference paths are removed to prevent retrieval shortcuts.

**2. Four Native Simulation Families: probing envelopes, compound faults, transients, and causal integrity**

A single nominal run cannot expose boundary failures, disturbance sensitivity, or open-loop shortcuts such as replayed trajectories. SimuVerity translates each task specification into an executable test suite totaling 595 formal scenarios across four complementary families: operating-envelope scenarios (205) test nominal operation, boundaries, parameter/load shifts, and disturbances; interaction and fault scenarios (189) test joint inputs, compound conditions, fault injection, and state transitions; temporal-process scenarios (79) test startup, transients, settling, event ordering, and recovery; and mechanism and causal-check scenarios (122) verify that required physical paths, feedback loops, and signal provenance are genuinely active. Every scenario loads, updates, compiles, and simulates the candidate natively in MATLAB/Simulink R2025a.

**3. Three Prerequisite Gates: separating executable shells from qualified engineering implementations**

To keep non-functional models out of performance aggregation, the evaluator applies three sequential gates to candidate $x$: artifact delivery $r_t^{\mathrm{del}}$ checks for the required `.slx` file; native executability $r_t^{\mathrm{exe}}$ checks loading, diagram updating, compilation, and simulation; and the engineering-qualification gate $r_t^G$ checks delivered, executable models against expert-defined task requirements—verifying that required functional roles exist, essential signal paths are connected, and valid evaluation evidence is emitted under the output contract. Together they form the gate factor $\Gamma_t(r_t^{\mathrm{del}}, r_t^{\mathrm{exe}}, r_t^G)$, assigning zero to any candidate that fails a gate and cleanly separating qualification failures from post-qualification deficits.

**4. Six-Dimensional Scoring & Diagnosis: preventing critical weaknesses from being masked by easy conditions**

Qualified candidates are scored on a 0–100 scale across six dimensions $\mathbf{v}_t = (v_t^A, v_t^Q, v_t^M, v_t^C, v_t^R, v_t^D)$: objective accuracy (A, 101 applicable tasks), output quality (Q, 101), mechanistic fidelity (M, 93), control and causal integrity (C, 35), operating-domain robustness (R, 101), and dynamic response and recovery (D, 98). A task-specific many-to-many relation $\mathcal{R}_t \subseteq \mathcal{S}_t \times \mathcal{K}_t \times \mathcal{P}$ maps observed quantities under each scenario to dimensions. Quantities are normalized to $[0,1]$ utilities, aggregated per dimension (using worst-condition or bottleneck-sensitive rules where required), and combined via a task-weighted geometric mean:

$$S_t(x) = \Gamma_t\left(r_t^{\mathrm{del}}, r_t^{\mathrm{exe}}, r_t^G\right) \prod_{d \in \mathcal{P}_t} \left(v_t^d\right)^{w_{t,d}}, \qquad \sum_{d \in \mathcal{P}_t} w_{t,d} = 1$$

Using a weighted geometric mean ensures that a severe failure on any critical engineering dimension drags down the overall score rather than being averaged away, while the evaluator reports the exact failing scenarios and quantities for targeted diagnosis.

### A Worked Example
Consider the automotive task `XAUTO-07` (electric axle drive with regenerative braking), which requires coupling closed-loop motor control, a three-phase converter, an interior permanent-magnet synchronous motor, drivetrain gearing, and finite-mass longitudinal vehicle dynamics without prescribed speed or torque playback. Its test suite spans five native scenarios across all four families: nominal startup and regeneration transition (primarily D), reduced acceleration demand (M/C), reduced regenerative braking (C/D), moderate-demand cyclic operation (A/Q), and asymmetric pedal excitation (R).

The Claude Opus 4.8 Run 1 candidate passes all three prerequisite gates ($\Gamma_t = 1$). It scores 100.00 on accuracy (A), output quality (Q), and dynamic delays (D), and 99.90 on robustness (R), but drops to 78.25 on mechanistic fidelity (M) due to weaker electromechanical coupling and 71.88 on control and causal integrity (C) due to weaker braking-input fidelity and response. Combining the unrounded scores with expert weights (0.25, 0.10, 0.25, 0.20, 0.10, 0.10 for A/Q/M/C/R/D) yields an overall task score of 88.03, pinpointing electromechanical coupling and braking response as the remaining weaknesses.

## Key Experimental Results

### Main Results
Six agent systems (model + harness) are evaluated across all 101 tasks over three independent runs in an isolated MATLAB/Simulink R2025a environment. While the 101 reference systems average 96.01, the top agent reaches only 42.86, with statistically significant separation into four performance tiers (adjacent-tier Wilcoxon $p \le 0.012$).

| Agent System | Overall | Delivered | Executable | G Pass | End-to-End 6-Dim Mean (A / Q / M / C / R / D) |
|---|---|---|---|---|---|
| Claude Opus 4.8 + Claude Code | **42.86** | 94.72% | 86.47% | **76.90%** | 47.95 / 63.24 / 52.34 / 48.82 / 46.72 / 45.90 |
| GPT-5.5 + Codex | 41.72 | **98.68%** | **94.72%** | 75.58% | 48.80 / 61.94 / 56.34 / 44.87 / 46.05 / 44.81 |
| DeepSeek-V4-Pro + Claude Code | 28.40 | 97.03% | 88.12% | 61.39% | 36.08 / 49.31 / 38.05 / 38.57 / 33.75 / 33.93 |
| Qwen3.8-Max + Claude Code | 25.01 | 89.77% | 80.86% | 53.80% | 31.24 / 42.20 / 34.62 / 29.15 / 29.77 / 32.41 |
| GLM-5.3-Flash + Claude Code | 4.98 | 96.04% | 48.18% | 13.20% | 7.03 / 9.72 / 7.25 / 8.92 / 7.02 / 6.60 |
| Qwen3.8-27B-FP8 + Claude Code | 1.60 | 30.36% | 13.53% | 6.27% | 3.09 / 4.38 / 3.34 / 4.91 / 2.81 / 3.28 |
| Reference (101 reference systems) | 96.01 | 100.00% | 100.00% | 100.00% | — |

Averaged across all six systems, output quality Q is highest (38.46), whereas operating-domain robustness R (27.69) and dynamic response and recovery D (27.82) are lowest. Even after conditioning on G-passing models (Post-G), Opus 4.8 and GPT-5.5 remain in the 53–72 range across A/M/C/R/D, confirming substantial post-qualification headroom.

### Ablation Study
To isolate the impact of native simulation feedback and MCP tooling, the authors evaluate Claude Opus 4.8 + Claude Code on ten strong-performing cross-domain tasks (one per domain) under Full MCP, No-Simulation MCP (disabling simulation calls while retaining MCP build/query/compile), and Batch-only (removing MCP completely in favor of stateless shell batch scripts; three-run means):

| Tool Condition | Delivered | Executable | G Pass | Overall Score | Delta vs. Full MCP |
|---|---|---|---|---|---|
| Full MCP | 100.00% | 100.00% | 100.00% | **78.46** | — |
| No-Simulation MCP | 53.33% | 33.33% | 13.33% | 7.88 | -70.58 (lower on 10/10 tasks, $p=0.002$) |
| Batch-only | 60.00% | 50.00% | 40.00% | 18.23 | -60.23 (lower on 8/10 tasks, $p=0.010$) |

Domain experts also classified all 95 delivered Opus 4.8 Run 1 candidates by structural proximity to the reference system to test whether structural similarity proxies engineering quality:

| Structural Relation | $n$ | G Pass | End-to-End Mean | Post-G Mean | Top Quartile | Zero Score |
|---|---|---|---|---|---|---|
| Reference-Aligned | 39 | 87.18% | 52.13 | 59.80 | 12 | 7 (2 pass G) |
| Partially Similar | 43 | 83.72% | 44.05 | 52.61 | 9 | 10 |
| Structurally Distinct | 13 | 69.23% | 42.37 | **61.20** | 3 | 4 |

### Key Findings
- **Shallow execution hides large qualification gaps**: Across all runs, delivery and executability average 84.43% and 68.65%, yet engineering qualification drops to 47.85%. For instance, GLM-5.3-Flash delivers 96.04% of artifacts but scores only 4.98 overall.
- **Structural similarity is a poor proxy for engineering performance**: Among G-passing models, Structurally Distinct candidates actually outscore Reference-Aligned ones (61.20 vs. 59.80), and half of the top-quartile models (12/24) are Partially Similar or Structurally Distinct (e.g., `XMECH-11` and `XAERO-07` achieve 85.10 and 80.07 using lumped formulations). Conversely, seven Reference-Aligned candidates score zero, including `XMECH-10` and `XCOMM-01` which resemble the reference topology yet fail on actuation or target estimation.
- **Cross-domain bottlenecks follow three distinct regimes**: For Opus 4.8, power electronics and fluid systems are qualification-dominated (low G pass, solid Post-G), battery and aerospace suffer post-qualification deficits (86.67%–90.00% G pass but 38.29–47.21 Post-G), and mechanical and communication systems exhibit compound bottlenecks.
- **High engineering scores coexist with severe diagram disorder**: Among 31 Opus 4.8 Run 1 models scoring $\ge 70$, experts judged 8 to be severely disordered. Layout-only reorganization (adjusting only block positions and line routes) eliminated block overlap completely across all 8 models, cut line-crossing density by 22.7%–85.1%, and reduced routing detours in 7/8 cases.
- **Evaluator rankings align closely with human experts**: In blind ratings of 30 cross-domain models by two experts (weighted Cohen's $\kappa=0.90$), evaluator scores achieved Spearman $\rho=0.94$ with the expert mean (exceeding inter-expert $\rho=0.87$), and remained $\rho=0.88$ on the 18 nonzero candidates.

## Highlights & Insights
- **Executable-system profiles decouple engineering compliance from topological imitation**: Anchoring both natural-language prompts and hidden test suites to observable simulation behavior prevents reference leakage while fairly rewarding valid lumped or signal-level modeling alternatives.
- **Hierarchical gating plus weighted geometric aggregation sharpens failure diagnosis**: Separating delivery, execution, and qualification from six-dimensional scoring prevents empty shells from skewing averages and exposes whether a domain fails at basic construction or multi-condition tuning.
- **Layout-only intervention exposes an overlooked readability gap**: Quantifying block overlap, routing detours, and line crossings on high-scoring models shows that current agents optimize for simulation pass rates while neglecting human maintainability—an insight directly transferable to CAD, PCB, and schematic generation benchmarks.
- **Tool ablations prove closed-loop simulation is indispensable**: Disabling only simulation calls within MCP collapses performance from 78.46 to 7.88, underscoring that engineering-grade model generation requires an iterative loop of specification-driven modeling, native simulation checks, and multi-condition correction.

## Limitations & Future Work
- **Proprietary toolchain dependency and evaluation latency**: As the authors note, SimuVerity requires native MATLAB/Simulink R2025a and domain toolboxes, and running multi-scenario native compilation and simulation is slow, limiting high-throughput evaluation or online RL reward scaling.
- **Coupled model-and-harness evaluation**: Because GPT-5.5 runs in Codex while the other five models run in Claude Code, the benchmark evaluates combined agent systems rather than strictly isolating base-model capability from harness design; the 101-task scale also leaves 9–11 tasks per domain.
- **Diagram readability is not yet an automated scoring criterion**: Layout quality is currently audited post hoc on high-scoring subsets rather than scored automatically; integrating static layout metrics alongside parallelized or cached simulation scheduling is a natural next step.

## Related Work & Insights
- **vs SimuBench (Liang & Zhao, 2026)**: Both target multi-domain text-to-Simulink generation, but SimuBench emphasizes basic executability and reference similarity; SimuVerity replaces reference proximity with requirement-grounded native simulation across six engineering dimensions, catching deceptive reference-aligned failures.
- **vs ASWE-Bench (Abdalla et al., 2026)**: ASWE-Bench introduces boundary and time-series simulation tests for automotive control logic; SimuVerity generalizes requirement-level native simulation to ten physical and control engineering domains and explicitly evaluates mechanistic fidelity and causal integrity.
- **vs SimuGen (Ren et al., 2025) & SLGPT (Shrestha & Csallner, 2021)**: These focus on image-to-diagram reconstruction or toolchain fault discovery via basic execution checks; SimuVerity shifts the objective to end-to-end engineering compliance under prescribed operating envelopes.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Introduces a well-grounded executable-system-profile and hierarchical six-dimensional native-simulation benchmark that directly addresses the flaws of reference-similarity scoring.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Strong empirical rigor across six agent systems, three repeated runs, bootstrap CIs and Wilcoxon tests, blind expert validation, structural-relation analysis, layout interventions, and tool ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, clean notation, and transparent appendix walkthroughs (such as the complete `XAUTO-07` scoring breakdown).
- Value: ⭐⭐⭐⭐⭐ Establishes an engineering-grade standard for Simulink agents and provides transferable evaluation methodology for broader executable-artifact generation domains.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] CLASHarness: Benchmarking Multi-Agent Conflict in Computer Use via a Controllable and Verifiable Generation Pipeline](clasharness_benchmarking_multi-agent_conflict_in_computer_use_via_a_controllable.md)
- [\[ICLR 2027\] The Next Challenge for Agentic Cybersecurity: A Realistic, Contamination-Free Reverse Engineering Benchmark](the_next_challenge_for_agentic_cybersecurity_a_realistic_contamination-free_reve.md)
- [\[ICLR 2027\] AgentBaton: Efficient Model Collaboration in Agentic Tasks](agentbaton_efficient_model_collaboration_in_agentic_tasks.md)
- [\[ICLR 2027\] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks](osworld_20_benchmarking_computer_use_agents_on_long-horizon_real-world_tasks.md)
- [\[ICML 2026\] Rule2DRC: Benchmarking LLM Agents for DRC Script Synthesis with Execution-Guided Test Generation](../../ICML2026/llm_agent/rule2drc_benchmarking_llm_agents_for_drc_script_synthesis_with_execution-guided_.md)

</div>

<!-- RELATED:END -->
