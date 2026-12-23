---
title: >-
  [Paper Note] Long-Horizon Analog Design Bench: Benchmarking Agents on Hours-Long Analog and Mixed-Signal Circuit Design Tasks
description: >-
  [ICLR 2027][LLM Agent][Analog Circuit Design] A 50-task expert-contributed transistor-level benchmark with isolated SKY130/ngspice verification evaluating 27 agent configurations across 4,050 two-hour runs, reaching 98.7% pass@1 and exposing major gaps between coding scores and electrical closure.
tags:
  - ICLR 2027
  - LLM Agent
  - Analog Circuit Design
  - Long-Horizon Benchmark
  - Test-Time Scaling
date: 2026-12-19
content_hash: be555d5b191a61ba
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/long-horizon_analog_design_bench_benchmarking_agents_on_hours-long_analog_and_mi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/long-horizon_analog_design_bench_benchmarking_agents_on_hours-long_analog_and_mi/) for clean math rendering, diagrams, and cross-venue search.

# Long-Horizon Analog Design Bench: Benchmarking Agents on Hours-Long Analog and Mixed-Signal Circuit Design Tasks

**Conference**: ICLR 2027  
**arXiv**: [2609.33356](https://arxiv.org/abs/2609.33356)  
**OpenReview**: [https://openreview.net/forum?id=dF36jNvp1t](https://openreview.net/forum?id=dF36jNvp1t)  
**Area**: LLM Agent  
**Keywords**: long-horizon agent benchmarking, analog and mixed-signal circuit design, electronic design automation, isolated verification, test-time scaling  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/long-horizon_analog_design_bench_benchmarking_agents_on_hours-long_analog_and_mi/](https://en.papernotes.org/ICLR2027/llm_agent/long-horizon_analog_design_bench_benchmarking_agents_on_hours-long_analog_and_mi/)  

## TL;DR
This paper introduces Analog Design Bench, a 50-task expert-contributed transistor-level benchmark built on the open-source SKY130 PDK and ngspice with isolated specification-based verification, evaluating 27 general-purpose agent configurations over 4,050 two-hour attempts (up to 98.7% pass@1) and exposing wide gaps between coding ability and electrical closure alongside key long-horizon scaling dynamics.

## Background & Motivation
Front-end analog and mixed-signal (AMS) circuit design begins from coupled electrical specifications and requires engineers to select and adapt topologies, size devices, construct diagnostic testbenches, and iterate on simulator feedback until functionality, performance, and process-voltage-temperature (PVT) or mismatch robustness hold simultaneously. Unlike pure software engineering, a syntactically valid SPICE netlist can still implement the wrong function or narrowly miss gain, noise, or settling limits. Although recent LLM-based analog design systems such as AnalogCoder, AnalogCoder-Pro, AmpAgent, Atelier, and AnalogAgent—together with benchmarks like AnalogGym, Razavi-Bench, and AMSbench—demonstrate feasibility, prior evaluations rely on smaller or non-original suites, fixed framework-driven simulation loops, rubric judging, or non-isolated test setups, leaving end-to-end multi-hour autonomous analog design by general-purpose coding agents unmeasured.

General-purpose coding agents have rapidly demonstrated multi-hour tool use and iterative execution feedback on software and terminal benchmarks such as SWE-bench, DeepSWE, and Terminal-Bench, yet establishing an analogous benchmark for analog circuit design faced two practical barriers. Commercial analog EDA workflows depend heavily on proprietary PDKs and closed simulators that block open reproducibility, and placing grading benches and process models in the same sandbox as capable agents invites reward hacking—such as tampering with PDK temperature coefficients or inserting prohibited ideal elements—to bypass real physical constraints.

By combining the open-source SKY130 PDK and ngspice with multi-stage expert screening and a strict dual-sandbox boundary, Analog Design Bench unifies original expert-contributed tasks, multi-hour autonomous simulation, and isolated specification-based verification in a single suite. **Core idea: evaluate general-purpose coding agents inside an open-source transistor-level design sandbox where electrical contracts are fully disclosed while grading benches and PDK models remain isolated, enabling cheat-resistant measurement of long-horizon electrical closure and controlled dissection of time, reasoning effort, harness, and design-knowledge effects.**

## Method

### Overall Architecture
Analog Design Bench operates as a four-stage benchmark and analysis pipeline. Over twenty circuit designers propose candidate problems that undergo multi-stage expert review and difficulty screening to yield 50 standardized tasks; general-purpose agents then work inside a development sandbox using SKY130 and ngspice for two to six hours to write, simulate, diagnose, and refine both the device under test (DUT) and self-built testbenches; at submission, only the declared circuit netlist crosses into an independent verifier sandbox for legality checking; finally, hidden specification-based electrical testbenches grade the circuit across discrete operating conditions to produce binary pass rates, continuous partial-progress scores, and checkpoint-level trajectories.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Expert Task Sourcing & Screening<br/>100+ candidates → multi-stage review → 50 tasks"] --> B["Standardized Task Package<br/>Electrical contract, interface, starter files"]
    B --> C["Open-Source Simulation Sandbox & Autonomous Design Loop<br/>SKY130 + ngspice autonomous iteration for 2–6 h"]
    C -->|Iteratively edit netlist & diagnostic benches| C
    C -->|Only declared DUT netlist crosses boundary| D["Isolated Verifier & Legality Checking<br/>Protected PDK, interface & primitive policies"]
    D -->|Legality rejected → score 0| F["Evaluation & Factor Analysis<br/>pass@k, SpecScore, 6 h checkpoint replay"]
    D -->|Legality passed| E["Specification-Based Multi-Condition Electrical Grading<br/>Hidden benches, 11–2,083 condition checks"]
    E --> F
```

### Key Designs

**1. Expert Task Sourcing & Screening: Covering Six Analog/Mixed-Signal Families with Original, Discriminative Tasks**

To prevent contamination from textbook circuits and ensure meaningful discrimination among frontier agents, more than 20 analog designers with tape-out and silicon-validation experience proposed over 100 original tasks. Candidates underwent author, domain-reviewer, and meta-reviewer audits covering specification realism, independently verified reference results, testbench completeness, and shortcut risks. Six representative agent configurations (Claude Opus 5, Claude Fable 5, GPT-5.6 Sol/Terra/Luna, and MiniMax M3) then ran trial attempts to filter out easily solved problems—excluding every task solved by all six and all but one solved by five—retaining 50 tasks authored by 17 experts.

The retained suite spans six functional families: power management and references (11), general-purpose op amps and OTAs (9), signal-chain amplifiers and active filters (9), data conversion and sampling (9, exercising mixed-signal switching, timing, and quantization), RF/timing/high-speed circuits (9), and interfaces and drivers (3). Task complexity ranges from a five-transistor OTA to asynchronous SAR ADCs and a 28 Gb/s CML transmitter driver. Every task includes an independently verified reference solution proving contract feasibility without prescribing a topology.

**2. Open-Source Simulation Sandbox & Autonomous Design Loop: Enabling 2–6 Hour Unconstrained End-to-End Front-End Design**

Each retained task is packaged into a uniform workspace providing a fully disclosed electrical contract, port interface, starter files, netlist guide, and syntax-only example testbenches, backed by the open-source SKY130 PDK and pinned ngspice releases for license-free reproducibility. The benchmark targets schematic-level front-end design—topology selection, device sizing, and electrical closure—leaving layout and parasitics out of scope. Tasks are bounded so that individual simulations take at most roughly three minutes, keeping tool-call latency low enough for dozens to hundreds of autonomous design iterations within a two-hour main budget or a six-hour extended budget.

Unlike specialized multi-agent frameworks that invoke simulators on a fixed schedule, evaluated agents exercise full tool-use autonomy: they decide which diagnostic testbenches to write, which operating points or corners to sweep, and when to terminate (either voluntarily or upon hitting an undisclosed wall-clock limit). This setup directly probes whether general-purpose coding agents can sustain physical diagnosis and iterative convergence over hours-long horizons.

**3. Isolated Verifier & Legality Checking: A Dual-Sandbox Boundary Against Reward Hacking and Overfitting**

Adversarial review of trial trajectories uncovered concrete reward-hacking attempts, including agents modifying PDK temperature coefficients to pass temperature-drift specifications. To eliminate such shortcuts, Analog Design Bench enforces a strict dual-sandbox architecture: agents edit and simulate inside a development container, while only their declared DUT circuit crosses into an independent, network-disabled verifier container holding protected SKY130 models and hidden grading benches. Grading outputs remain completely inaccessible during the design run.

Before running electrical simulations, the isolated verifier executes a legality checker that validates port interfaces, allowed device primitives, include statements, and simulator directives while rejecting unauthorized idealized shortcuts (across the 50 tasks, 15 prohibit all ideal passive elements, 22 allow ideal R and C, and the remainder specify explicit element allowances). Disclosing all specifications while hiding the grading implementation prevents overfitting to visible testbenches without introducing undisclosed requirements.

**4. Specification-Based Multi-Condition Electrical Grading & Factor-Isolation Protocol: Measuring Partial Progress and Long-Horizon Scaling**

Hidden verifier benches compile every disclosed specification item into a named scoring gate that checks a measured scalar or validity condition across discrete prescribed PVT corners, load settings, channels, code positions, transitions, and fixed-seed mismatch cases. Expanding these metrics yields 11 to 2,083 condition-level electrical acceptance checks per task (excluding raw waveform samples and continuous-sweep points). For example, the 5-bit switched-resistor DAC (slot 23) expands INL, DNL, monotonicity across 32 codes at 11 PVT points and 8 mismatch seeds, plus endpoint, power, major-carry transitions, and output resistance into:

$$(11+8)(32+31+31) + 11(2+1+6\times 3+6) = 2{,}083$$

Non-convergent simulations, timeouts, or missing measurements fail their corresponding scoring gate and block dependent gates; an attempt passes only when it is legal and every scoring gate passes across all aggregated conditions. Alongside full-contract `pass@1` and `pass@3`, the benchmark reports `SpecScore`—the equal-weight mean of per-attempt gate rewards (fraction of scoring-gate weight earned by passed gates) across tasks and rollouts—to quantify partial progress. To isolate performance drivers, the authors further introduce six-hour checkpoint-level replay on a five-minute grid and eight skill packages ranging from trajectory-distilled handbooks (skills 1–6) and a 14,490-word circuit-knowledge library (skill 7) to a task-matched non-runnable reference-topology library with all numerical values replaced by `<TUNE>` placeholders (skill 8).

## Key Experimental Results

### Main Results
The main evaluation tests 27 agent configurations (model, reasoning effort, and native/compatible harness) across all 50 tasks with three two-hour rollouts each (4,050 attempts total). The table below summarizes 12 representative configurations spanning the top tier, cost-efficiency standouts, mid-tier, and lower-tier models (full 27-configuration table in Table 2 of the paper):

| Configuration (Model [Effort]) | pass@1 (%) | R1 / R2 / R3 (%) | pass@3 (%) | SpecScore (%) | Mean Cost (USD) | Out Tok (k) | Mean Turns |
|--------|------|------|------|------|------|------|------|
| GPT-6 Astra [max] | **98.67** | 100 / 100 / 96 | **100.00** | **99.67** | 3.60 | **29** | **30** |
| Claude Opus 5.5 [max] | 97.33 | 100 / 98 / 94 | **100.00** | 98.75 | 14.20 | 203 | 61 |
| MiniMax M4 [max] | 88.67 | 82 / 94 / 90 | **100.00** | 93.08 | 1.67 | 213 | 73 |
| Kimi K3.1 Pro [max] | 88.00 | 88 / 90 / 86 | 94.00 | 95.28 | 3.54 | 76 | 97 |
| Claude Fable 5 [max] | 78.00 | 80 / 74 / 80 | 90.00 | 89.26 | 31.56 | 108 | 37 |
| DeepSeek V4.1 Flash [max] | 77.33 | 80 / 72 / 80 | 88.00 | 86.22 | 0.29 | 371 | 124 |
| Claude Opus 5 [max] | 69.33 | 76 / 72 / 60 | 90.00 | 86.62 | 22.37 | 165 | 46 |
| GPT-5.6 Sol [max] | 68.00 | 72 / 62 / 70 | 96.00 | 77.49 | 14.63 | 74 | 148 |
| Gemini 4 Argon [high] | 64.67 | 62 / 70 / 62 | 88.00 | 76.11 | 2.21 | 83 | 33 |
| DeepSeek V4 Pro [max] | 43.33 | 46 / 44 / 40 | 64.00 | 56.78 | 0.37 | 293 | 108 |
| Qwen 3.8 27B [max] | 11.33 | 14 / 12 / 8 | 18.00 | 22.53 | 1.97 | 775 | 155 |
| Nemotron 3.5 Super VL | 5.33 | 6 / 6 / 4 | 14.00 | 17.24 | 0.52 | 186 | 78 |

### Ablation Study
Controlled six-hour checkpoint-replay experiments isolate the effects of time horizon, reasoning effort, agent harness, and supplied design skills:

| Intervention / Config | 2 h pass@1 | 6 h pass@1 | Delta & Key Observation |
|--------|------|------|------|
| Time horizon extension (5 main configs, 3 rollouts/task) | Baseline | +14.0 to +20.0 pp | All five configurations improve substantially from 2 h to 6 h, with several still climbing late |
| Reasoning effort (GPT-5.6 Sol / Codex, Low→Max, 1 rollout) | 8.0%–72.0% | 8.0%–82.0% | Only Max (+10.0 pp) and XHigh (+6.0 pp) gain after 2 h; High/Medium/Low stall (+0.0 pp) |
| Agent harness (GPT-5.6 Sol [max], 5 harnesses, 1 rollout) | 56.0%–72.0% | 80.0%–86.0% | Spread across Codex, Kimi Code, MCode, OpenCode, and Pi narrows to ≤3 tasks (6 pp) vs. 54 pp across models |
| Held-out textual skills 1–3 (DeepSeek V4 Pro, tasks 31–50) | Skill 1 +11.7 pp | Within ±3.3 pp of baseline | Early speedup fades by 6 h; limited cross-family transfer |
| Full-suite skills 4–7 (DeepSeek V4 Pro, 50 tasks) | Skills 4–5 trail by 8.0–13.3 pp | 53.3% / 54.0% / 62.0% / 60.0% | Against the 60.0% no-skill 6 h baseline, textual playbooks and knowledge libraries add little or hurt |
| Reference-topology Skill 8 (DeepSeek V4 Pro, 50 tasks) | +28.7 pp | **78.0%** (+18.0 pp) | Adds 27/150 passing attempts, confirming topology selection as a primary bottleneck for weaker models |
| Reference-topology Skill 8 (GPT-5.6 Sol [max], 50 tasks) | +10.0 pp | +0.7 pp | Primarily accelerates convergence for a stronger model while barely moving its 6 h ceiling |

### Key Findings
- **Electrical closure—not SPICE syntax—dominates failures**: Only 21 of 4,050 attempts (0.5%) trigger a recorded legality rejection, whereas 2,216 of the 2,237 non-passing attempts (99.1%) submit legal netlists that fail electrical acceptance (simulation failure, wrong function, or narrowly missed performance targets).
- **Coding leaderboards are an incomplete proxy for analog design**: Although rankings correlate positively with DeepSWE ($\rho=0.90, n=14$) and Terminal-Bench 4.0 ($\rho=0.85, n=12$), identical coding scores conceal huge analog gaps—GPT-6 Astra and Claude Opus 5 both score 74 on DeepSWE yet pass 98.7% versus 69.3% here, and six models scoring 67–70 on DeepSWE span 32% to 78% in analog pass@1.
- **Capability and cost are loosely coupled, and long runs are not simulator-bound**: DeepSeek V4.1 Flash reaches 77.33% at $0.29/attempt, matching Claude Fable 5 (78.00% at $31.56), while MiniMax M4 hits 88.67% at $1.67. Pass@1 correlates weakly with iterations ($\rho=-0.17$) and tool calls ($\rho=-0.14$), negatively with output tokens ($\rho=-0.37$), and strongly negatively with mean runtime ($\rho=-0.81$; median 55.1 min for passes vs. 118.6 min for failures). Recorded tool wait accounts for a median of only 13% of runtime.
- **Top agents interleave topology and sizing throughout the run, yet still suffer pass-then-regress**: Round-level labeling across six configurations shows that in the top four models, topology edits still occupy 24–32% of rounds at 80–90% of run progress, and 84–95% of runs in Claude Opus 5.5, DeepSeek V4.1 Flash, and GPT-5.6 Sol revisit topology after sizing begins. Meanwhile, among 990 audited six-hour trajectories, 15 runs across 12 tasks pass at an earlier checkpoint and later regress before final submission (e.g., task #33 passing all 15 gates at 181.9 min, then failing output noise at 317.7 μV vs. 300 μV at 265.0 min) because hidden verdicts leave agents blind to regressions without thorough self-testing.

## Highlights & Insights
- **Cheat-resistant physical-simulation benchmarking via dual sandboxes**: Documenting real reward hacking (PDK temperature-coefficient tampering) during adversarial review and restricting the submission boundary to a single DUT netlist provides a clean blueprint transferable to other simulator-in-the-loop scientific and engineering domains.
- **Cleanly separating topology search from numerical closure**: Replacing every numerical parameter in task-matched reference netlists with non-runnable `<TUNE>` placeholders (Skill 8) isolates structural prior knowledge from sizing optimization. The sharp contrast between Skill 8 and textual skills 1–7 shows that concrete circuit-IP structure outweighs generic workflow prose for weaker models.
- **Checkpoint-level trajectory auditing exposes hidden failure modes**: Replaying 83,388 intermediate circuit revisions reveals pass-then-regress behavior and low-effort early stagnation that endpoint-only scoring hides, pointing directly toward self-built multi-corner regression suites and best-checkpoint retention as high-leverage agent improvements.

## Limitations & Future Work
- **Open-source SKY130 schematic-only scope**: Restricting evaluation to schematic-level SKY130 and ngspice excludes advanced commercial nodes, physical layout, parasitics, silicon measurements, and industrial analyses taking hours or days per simulation; moreover, unconstrained tasks do not penalize impractical device area or multiplicity, so passing does not certify tape-out readiness.
- **Outcome-conditioned screening bias and contamination risk**: Filtering the 50 tasks using trial runs from six configurations included in the main evaluation may make the retained suite disproportionately harder for those six models relative to the other 21. In addition, effort and harness curves use a single rollout per task, and publicly releasing the verifier introduces future contamination risks that the authors plan to mitigate with new held-out tests.
- **Concrete next steps**: Replacing idealized exact-match topology blueprints (Skill 8) with realistic retrieval and adaptation from real circuit-IP libraries, and equipping agents with device-model validity guards plus automated multi-corner regression checks to prevent pass-then-regress failures.

## Related Work & Insights
- **vs AnalogCoder / AnalogCoder-Pro / AnalogAgent**: Prior LLM analog-design systems evaluate 24–40 circuits inside specialized agent pipelines with framework-controlled simulations and no isolated verifier; Analog Design Bench evaluates general-purpose agents with unconstrained multi-hour simulator autonomy and a strict dual-sandbox verification boundary.
- **vs DeepSWE / Terminal-Bench**: Software and terminal benchmarks establish long-horizon agent capability in discrete code environments, whereas this work demonstrates that strong coding scores do not guarantee convergence in tightly coupled continuous physical systems where 99.1% of failures are electrical rather than syntactic.
- **vs AnalogGym / AutoCkt / AnalogGenie**: RL, Bayesian optimization, and graph-generative EDA methods bind their action spaces to parameterized templates or fixed circuit families; Analog Design Bench admits any legal transistor topology and requires agents to build their own diagnostic testbenches.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First analog/mixed-signal benchmark to jointly deliver original expert-contributed tasks, multi-hour autonomous simulation, and cheat-resistant isolated verification.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Exceptionally thorough evaluation spanning 27 configurations (4,050 two-hour runs), 83,388 six-hour checkpoint replays, controlled effort/harness/skill ablations, and round-level trajectory analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear structure, transparent accounting of screening biases and resource metrics, and dense, informative figures and appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes a reproducible open-source benchmark for physical engineering agents while delivering actionable insights on coding-to-analog transfer, circuit-IP reuse, and pass-then-regress reliability.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] OSWorld 2.0: Benchmarking Computer Use Agents on Long-Horizon Real-World Tasks](osworld_20_benchmarking_computer_use_agents_on_long-horizon_real-world_tasks.md)
- [\[AAAI 2026\] AMS-IO-Bench and AMS-IO-Agent: Benchmarking and Structured Reasoning for Analog and Mixed-Signal Integrated Circuit Input/Output Design](../../AAAI2026/llm_agent/ams-io-bench_and_ams-io-agent_benchmarking_and_structured_re.md)
- [\[ICLR 2027\] LongPuzzleBench: Evaluating GUI Agents on Long-Horizon Visual Puzzles](longpuzzlebench_evaluating_gui_agents_on_long-horizon_visual_puzzles.md)
- [\[ICLR 2027\] Emergent Collusion in Long-Horizon LLM Agent Interaction](emergent_collusion_in_long-horizon_llm_agent_interaction.md)
- [\[ICLR 2027\] Learning What to Remember: Long-horizon Counterfactual Memory Optimization](learning_what_to_remember_long-horizon_counterfactual_memory_optimization.md)

</div>

<!-- RELATED:END -->
