---
title: >-
  [Paper Note] TerminalWorld: Benchmarking Agents on Real-World Terminal Tasks
description: >-
  [NeurIPS2026][Others][Terminal Benchmark] The first large-scale benchmark automatically reverse-engineered from in-the-wild asciinema recordings, featuring 1,530 Docker-validated tasks and revealing a 62.5% ceiling and an efficiency paradox for frontier agents.
tags:
  - NeurIPS2026
  - Others
  - Terminal Benchmark
  - AI Agent
  - Evaluation
date: 2026-10-30
content_hash: 260522535terminal
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/terminalworld_benchmarking_agents_on_real-world_terminal_tasks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/terminalworld_benchmarking_agents_on_real-world_terminal_tasks/) for clean math rendering, diagrams, and cross-venue search.

# TerminalWorld: Benchmarking Agents on Real-World Terminal Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2605.22535](https://arxiv.org/abs/2605.22535)  
**OpenReview**: [https://openreview.net/forum?id=dtdZBik7WV](https://openreview.net/forum?id=dtdZBik7WV)  
**Code**: [https://github.com/EuniAI/TerminalWorld](https://github.com/EuniAI/TerminalWorld)  
**Area**: Others  
**Keywords**: terminal agent benchmark, reverse engineering, Docker environment reproduction, execution feedback calibration, efficiency paradox  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/terminalworld_benchmarking_agents_on_real-world_terminal_tasks/](https://en.papernotes.org/NeurIPS2026/llm_agent/terminalworld_benchmarking_agents_on_real-world_terminal_tasks/)  

## TL;DR
TerminalWorld introduces a scalable data engine that automatically reverse-engineers 80,870 raw asciinema terminal recordings into 1,530 verified terminal tasks (with a 200-task human-vetted Verified core subset), revealing that state-of-the-art LLMs plateau at a 62.5% pass rate and suffer an efficiency paradox where failed trials consume 3.3× more tokens.

## Background & Motivation
The command-line interface (CLI) is becoming the primary operational substrate for autonomous AI agents, powered by tool-using LLMs and frameworks such as SWE-agent, OpenHands, and model-native assistants like Claude Code and Codex CLI. However, reliably evaluating whether these agents can navigate authentic, diverse software engineering and systems administration tasks remains an open problem. Existing benchmarks such as Terminal-Bench and LongCLI-Bench rely predominantly on manual curation by domain experts. This labor-intensive paradigm struggles to keep pace with evolving toolchains and developer practices, and human authors frequently bias tasks toward synthetic, adversarial puzzles that diverge from realistic workflows. Concurrently, automated synthesis methods developed for training LLMs lack the rigorous verification needed to guarantee ground-truth environment faithfulness and test oracle soundness.

The fundamental challenge in building an authentic yet scalable terminal benchmark lies in the messy, uncurated nature of in-the-wild developer traces. Naturally occurring terminal logs are riddled with typos, failed attempts, and verbose outputs while completely omitting explicit goal descriptions; more critically, transcripts record only textual I/O streams without capturing the underlying operating system state, dynamic dependencies, or environment configurations of the host machine; finally, terminal tasks are open-ended, and statically generated LLM test assertions easily suffer from false positives and false negatives.

TerminalWorld resolves these challenges by tapping into asciinema, a public repository of voluntarily shared terminal session recordings, to build an evaluation system that is authentic by construction. **Core idea: reverse-engineer uncurated asciinema terminal transcripts into outcome-oriented instructions and clean reference bash scripts, deploy an autonomous agent to physically rebuild and debug containerized execution environments via runtime feedback, and calibrate test suites through a three-way execution trial loop covering all-passing, no-op, and partial solutions.**

## Method

### Overall Architecture
The TerminalWorld pipeline consists of four sequential, automated stages: harvesting and sanitizing large-scale human terminal recordings; distilling user intent into an outcome-oriented instruction paired with a clean reference Bash script; using an LLM agent to iteratively reverse-engineer and repair the Docker execution environment; and synthesizing test assertions calibrated via pre/post snapshot diffs and three-way execution trials.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Terminal Recordings<br/>80,870 asciinema sessions"] --> B["1. Multi-Stage Data Filtering & Sanitization<br/>Filter PII / TUIs / non-reproducible sessions"]
    B --> C["2. Task Instruction Synthesis & Script Extraction<br/>Outcome-oriented prompt + clean Bash script"]
    C --> D["3. Feedback-Driven Environment Reproduction<br/>Dependency inference + in-container replay + repair"]
    D --> E["4. Test Suite Generation & Three-Way Calibration<br/>Snapshot diffing + AllPassing / Nop / Partial trials"]
    E --> F["High-Fidelity TerminalWorld Benchmark<br/>1,530 validated tasks + 200 Verified core tasks"]
```

### Key Designs

**1. Multi-Stage Data Filtering & Sanitization: Isolating pure CLI workflows from noisy sessions**
Human terminal recordings provide genuine workflows but introduce severe noise, privacy risks, and nondeterminism. The collection pipeline enforces a strict multi-stage filter across 80,870 candidate transcripts: first, personal identifiable information (PII), private credentials (API keys, authentication tokens), and destructive commands (`rm -rf *`) are scanned and purged; second, full-screen Text User Interfaces (TUIs such as Vim, Nano, and Emacs) or graphical applications are eliminated to constrain the action space strictly to standard terminal streams (`stdin`, `stdout`, `stderr`); third, sessions reliant on inaccessible remote URLs, proprietary commercial tools, or non-Linux OS features are discarded to guarantee containerized reproducibility; finally, an LLM evaluates session coherence to remove trivial loops (e.g., repetitive exploratory `ls` and `cat`), distilling 9,492 high-quality terminal traces.

**2. Task Instruction Synthesis & Script Extraction: Establishing rigorous outcome-based state contracts**
To avoid leaking procedural hints into evaluation prompts, an LLM distills the underlying developer intent from the session transcript, title, and metadata into a concise, outcome-oriented instruction. The instruction strictly specifies the desired end state rather than command steps, barring specific utility mentions, shell flags, or step enumerations. It also mandates persistent target output paths (e.g., redirecting final artifacts to `/app/result.txt`) while discarding transient terminal banners. Simultaneously, the reference script extractor processes long transcripts in chunks to strip trial-and-error keystrokes, compiling an idempotent reference Bash script that guarantees the target file state is deterministically established upon completion.

**3. Feedback-Driven Environment Reproduction: Agentic iterative container debugging**
Because session transcripts record only textual exchanges without capturing host OS configuration, TerminalWorld utilizes an LLM agent (Claude Code) acting as a reverse-engineering system administrator. The agent inspects the extracted Bash script, detects system tools and language runtimes, and synthesizes a base `Dockerfile` (and `docker-compose.yaml` for multi-service environments). The agent then triggers a physical build, launches the container, and replays the reference solution. When dynamic library errors, missing packages, or unmet environment variables cause a non-zero exit code, the agent inspects the `stderr` logs, patches the container specification, and rebuilds until the reference solution executes cleanly with exit code 0. This loop successfully reproduced execution sandboxes for 5,035 tasks.

**4. Test Suite Generation & Three-Way Calibration: Eliminating false positives and false negatives via differential execution**
To address the test oracle problem in open-ended terminal automation, the data engine takes pre- and post-execution filesystem snapshots inside the validated container. By inspecting actual file state deltas, an agent generates explicit validation assertions (checking file existence, cryptographic checksums, or schema compliance) while filtering out brittle non-deterministic properties like timestamps or ephemeral process IDs. The synthesized test suite must then survive three execution trials in isolated, fresh containers:
- **AllPassing Trial**: executes the ground-truth reference solution, requiring all test assertions to pass (guaranteeing task solvability and ruling out false negatives);
- **Nop Trial**: runs against an unedited initial container state, requiring all tests to fail (preventing trivial auto-passes and false positives);
- **Partial Trials**: executes ablated or truncated versions of the reference solution, requiring at least one assertion to fail (enforcing fine-grained test discriminability).
Only test suites satisfying all three trials are retained, producing 1,530 validated benchmark tasks, from which 200 tasks were manually audited and verified by expert software engineers to create the gold-standard Verified subset.

## Key Experimental Results

### Main Results
On TerminalWorld-Verified (200 tasks), frontier proprietary and open-weight LLMs were evaluated using the standardized Terminus-2 agent scaffold under Harbor with complete network isolation (`network_mode: none`).

| Model Type | Model | Pass Rate (%)† | Avg. Turns | Avg. Tokens (K) | Avg. Time (min) | Total Cost ($) | Cost / Pass ($) |
|---|---|---|---|---|---|---|---|
| Closed | Claude Opus 4.7 | 62.5 (64.8) | 16.7 | 261.5 | 3.6 | 63.47 | 0.51 |
| Closed | Gemini 3.1 Pro | 55.0 (57.0) | 10.6 | 173.2 | 4.0 | 56.82 | 0.52 |
| Closed | GPT-5.5 | 53.5 (56.6) | 14.8 | 499.0 | 3.0 | 100.28 | 0.94 |
| Open | Kimi K2.6 | 57.5 (60.2) | 16.9 | 289.6 | 5.5 | 17.68 | 0.15 |
| Open | GLM 5.1 | 57.0 (58.5) | 15.5 | 189.1 | 7.0 | 18.24 | 0.16 |
| Open | Qwen3.6-Max-Preview | 54.0 (56.8) | 12.5 | 172.2 | 6.9 | 21.44 | 0.20 |
| Open | DeepSeek-V4-Pro | 50.0 (52.1) | 20.1 | 398.0 | 9.4 | 17.35 | 0.17 |
| Open | MiniMax M2.7 | 49.0 (50.8) | 27.5 | 683.6 | 9.3 | 10.95 | 0.11 |

*Note: † Resolved rate in parentheses = Pass / (Total - Errors), excluding harness initialization anomalies.*

### Ablation Study
To isolate the impact of agent scaffolds versus underlying model reasoning, four different agent architectures were benchmarked on TerminalWorld-Verified with Claude Opus 4.7 held constant.

| Agent Scaffold | Underlying Model | Pass Rate (%) | Resolved Rate (%) | Avg. Turns | Avg. Tokens (K) | Total Cost ($) | Cost / Pass ($) |
|---|---|---|---|---|---|---|---|
| Terminus-2 (standard scaffold) | Claude Opus 4.7 | 62.5 | 64.8 | 16.7 | 261.5 | 63.47 | 0.51 |
| Claude Code (native CLI assistant) | Claude Opus 4.7 | 58.0 | 60.7 | 18.0 | 667.7 | 105.12 | 0.91 |
| mini-SWE-agent | Claude Opus 4.7 | 52.0 | 59.8 | 17.1 | 206.4 | 56.94 | 0.55 |
| OpenHands | Claude Opus 4.7 | 45.0 | 57.3 | 21.9 | 410.9 | 371.21 | 4.12 |

### Key Findings
- **Frontier models hit an operational ceiling**: Even the strongest frontier model (Claude Opus 4.7) solves only 62.5% of tasks, with an average pass rate across all models of 54.8%, demonstrating that authentic developer workflows present challenges not captured in synthetic benchmarks.
- **The Efficiency Paradox**: Success rate is negatively correlated with interaction turns ($r = -0.49$) and token expenditure ($r = -0.62$). Failed attempts consume 3.3× more tokens and 1.4× more execution time than successful runs, accounting for 63% of overall inference costs. Models lacking precise stopping criteria wander in unproductive exploration loops.
- **Weak correlation with expert-curated benchmarks ($r = 0.20$)**: Scores on Terminal-Bench 2.0 do not transfer reliably to TerminalWorld. While GPT-5.5 scores 82.7% on Terminal-Bench 2.0, it drops to 53.5% on TerminalWorld. Conversely, competitive open-weight models (Kimi K2.6, GLM 5.1) rival closed-source systems at 4× to 8× lower cost per solved task.
- **Alternative command paths over human imitation**: Evaluating command set Jaccard similarity between successful agent trajectories and human reference scripts reveals a median overlap of only 21.4%. Agents leverage alternative CLI toolchains (e.g., parsing network pcaps using Python and `tshark` rather than `ettercap`) to satisfy the required end-state contracts.

## Highlights & Insights
- **Scalable data flywheel grounded in reality**: By tapping into asciinema recordings, TerminalWorld bypasses human authoring bottlenecks and aligns naturally with real-world developer tools and practices as they evolve.
- **Agent-driven environment synthesis loop**: Leveraging an LLM agent to iteratively resolve dependency conflicts and rebuild Docker sandboxes successfully recovers operational software runtime stacks for over 5,000 tasks.
- **Rigorous three-way test oracle verification**: The tri-fold AllPassing, Nop, and Partial trial mechanism offers an automated blueprint for validating execution-based code and terminal benchmarks without human test suite authoring.

## Limitations & Future Work
- **Exclusion of TUI and interactive sessions**: Current evaluations omit text-based user interfaces (such as Vim or Nano) and multi-step interactive prompts requiring pseudo-terminal (PTY) emulation.
- **Legacy environment fragility**: Approximately 10% of tasks run on legacy OS images (e.g., Ubuntu 16.04 or CentOS 6) where out-of-date package repositories complicate toolchain injection for third-party agents.
- **Future directions**: Expanding to multimodal terminal interfaces, multi-host networked environments, and interactive human-in-the-loop CLI debugging scenarios.

## Related Work & Insights
- **vs Terminal-Bench / LongCLI-Bench**: Prior benchmarks rely on manual expert curation, which limits diversity (241 tasks vs. 1,530 tasks) and risks over-indexing on artificial puzzle-like challenges. TerminalWorld introduces 1,280 unique commands (91% absent from Terminal-Bench) spanning 18 operational categories.
- **vs TermiGen / CLI-Gym / Endless Terminals**: Earlier trajectory synthesis efforts focus primarily on creating training data for reinforcement learning and lack multi-stage physical sandbox verification. TerminalWorld provides an end-to-end evaluation pipeline with calibrated test oracles and a human-reviewed gold standard.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering data engine reverse-engineering real-world asciinema sessions into Docker-validated evaluation tasks]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive benchmarking across 8 leading frontier LLMs, 4 agent frameworks, and deep behavioral comparisons with human workflows]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally clear problem framing, thorough methodology, and comprehensive appendix detailing harness configurations]
- Value: ⭐⭐⭐⭐⭐ [Provides a crucial, realistic, and continuously replenishable benchmark for CLI agents and autonomous software engineering systems]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Terminal-Bench: Benchmarking Agents on Difficult, Real-World Tasks in the Command Line Interface](../../ICLR2026/llm_agent/terminal-bench_benchmarking_agents_on_hard_realistic_tasks_in_command_line_inter.md)
- [\[NeurIPS 2026\] UniClawBench: A Universal Benchmark for Proactive Agents on Real-World Tasks](uniclawbench_a_universal_benchmark_for_proactive_agents.md)
- [\[NeurIPS 2026\] AndroidReality: How Far Are Mobile Agents from the Real World?](https://en.papernotes.org/NeurIPS2026/llm_agent/androidreality_how_far_are_mobile_agents_from_the_real_world/)
- [\[ICLR 2026\] VitaBench: Benchmarking LLM Agents with Versatile Interactive Tasks in Real-world Applications](../../ICLR2026/llm_agent/vitabench_benchmarking_llm_agents_with_versatile_interactive_tasks_in_real-world.md)
- [\[NeurIPS 2026\] ECHO: Terminal Agents Learn World Models for Free](echo_terminal_agents_learn_world_models_for_free.md)

</div>

<!-- RELATED:END -->
