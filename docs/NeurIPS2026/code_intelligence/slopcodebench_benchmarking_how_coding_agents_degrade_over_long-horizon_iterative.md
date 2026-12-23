---
title: >-
  [Paper Note] SlopCodeBench: Benchmarking How Coding Agents Degrade Over Long-Horizon Iterative Tasks
description: >-
  [NeurIPS 2026][Code Intelligence][Code Degradation] A benchmark of 36 long-horizon problems and 196 checkpoints assessing how coding agents degrade in structural erosion and verbosity across iterative extensions.
tags:
  - Code Intelligence
  - Code Intelligence
  - Coding Agents
  - Software Evolution
  - Code Degradation
date: 2026-10-27
content_hash: 045c81617601b8f8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative/) for clean math rendering, diagrams, and cross-venue search.

# SlopCodeBench: Benchmarking How Coding Agents Degrade Over Long-Horizon Iterative Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2603.24755](https://arxiv.org/abs/2603.24755)  
**OpenReview**: [https://openreview.net/forum?id=xxD8UZjGl8](https://openreview.net/forum?id=xxD8UZjGl8)  
**Code**: [https://scbench.ai](https://scbench.ai)  
**Area**: Code Intelligence  
**Keywords**: coding agents, benchmark, software evolution, structural erosion, code verbosity  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative/](https://en.papernotes.org/NeurIPS2026/code_intelligence/slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative/)  

## TL;DR
Introduces SlopCodeBench, an iterative benchmark of 36 problems across 196 checkpoints evaluating coding agents on evolving specifications, revealing severe structural erosion and verbosity accumulation across trajectories.

## Background & Motivation
Software development is fundamentally an evolutionary process where engineers continuously extend existing systems under changing specifications. In real-world software engineering, every early architectural choice represents a compromise with unknown future requirements. However, existing benchmarks for AI coding agents (such as SWE-bench and its variants) predominantly adopt a single-shot paradigm: models are evaluated once against complete task specifications, measuring whether an agent can produce or patch code for a static requirement. This setup systematically masks the compounding technical debt and downstream brittleness caused by poor initial design choices. Even recent efforts pushing toward multi-turn evaluation fail to isolate true iterative coding: some break down monolithic tasks into dependency-ordered subproblems, while others replay commit histories from mature human repositories where agents operate within human-crafted architectures and never bear the downstream costs of their own early decisions.

This evaluation blind spot obscures how agent-generated code degrades under repeated modification. When repeatedly extending code, language models tend to apply localized, defensive patches instead of modular refactorings. They frequently introduce verbose syntactic boilerplate, duplicate logic, and accumulate decision branches into existing functions, generating bloated, low-quality code colloquially termed "slop." While such code may pass narrowly scoped functional tests at a given milestone, the underlying architecture rapidly loses extensibility and maintainability. To faithfully quantify this failure mode, a benchmark must satisfy four essential properties: agents must build iteratively upon their own prior workspace without reference resets; problem specifications must dictate solely external black-box behavior without leaking internal interfaces; evaluation test suites must remain strictly hidden; and contracts must remain black-box and language-agnostic.

The authors design SlopCodeBench to address this exact gap. **Core idea: introduce SlopCodeBench, a black-box iterative benchmark across 196 checkpoints where agents repeatedly extend their own code under evolving requirements, and quantify longitudinal degradation through two trajectory-level metrics: structural erosion and verbosity.**

## Method

### Overall Architecture
SlopCodeBench comprises 36 handcrafted, language-agnostic software development problems spanning 196 sequential checkpoints. For each problem $P$, an agent interacts with an ordered sequence of requirement updates $[C_1, C_2, \dots, C_n]$. At checkpoint $C_1$, the agent starts from an empty workspace $y_0$ and implements an initial executable codebase $y_1$ satisfying specification $x_1$. At any subsequent checkpoint $C_i$, the agent receives the incremental specification $x_i$ alongside its own prior workspace $y_{i-1}$, generating an updated workspace $y_i$. Crucially, no prior conversation history or test cases are provided, forcing the agent to inspect and modify its own existing implementation. The evaluation harness tests functional correctness at each checkpoint using hidden external tests while computing two trajectory-level code quality metrics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Spec x1<br/>(Empty Workspace y0)"] --> B["Black-Box Contract Enforcement<br/>CLI / API Boundaries Only"]
    B --> C["Checkpoint Iterative Evolution<br/>Self-Inherited Code Update yi"]
    C --> D["Dual Quality Metric Measurement<br/>Structural Erosion + Verbosity"]
    D -->|Black-Box Tests| E["Layered Test Suite Evaluation<br/>Core / ISO / Strict Passes"]
```

### Key Designs

**1. Black-Box Contract Enforcement: withholding internal interfaces to compel architectural decisions**

Standard coding benchmarks leak architectural decisions by prescribing module hierarchies, function signatures, or internal data structures, effectively reducing the task to function-level completion. SlopCodeBench enforces a strict external contract principle: each checkpoint specification details solely observable behavior at a CLI or API boundary (such as argument flags, stdin/stdout formats, or JSON Lines outputs). The harness enforces no file layout, class hierarchy, or internal call conventions, obligating the agent to make unconstrained architectural choices. Black-box test runners execute solutions exclusively via external subprocesses or HTTP calls with normalization for trivial formatting discrepancies, preventing architectural leakage from test assertions.

**2. Checkpoint Iterative Evolution: self-inherited codebases across long horizons**

Unlike multi-turn benchmarks that reset the repository to a clean human reference between milestones, SlopCodeBench requires agents to carry forward their own modified workspace across turns:
$$y_i = \pi_{\theta}(x_i, y_{i-1})$$
Prior conversational transcripts are purged between checkpoints, requiring the agent to navigate and comprehend its own codebase directly from disk. A brittle design or quick hack committed at $C_1$ becomes the inescapable foundation for $C_2$ and beyond. This setup preserves the complete causal chain from early architectural compromises to downstream degradation, penalizing short-sighted shortcuts with compounding maintenance friction.

**3. Dual Quality Metric Measurement: decoupling complexity concentration from redundant code bloat**

To measure code degradation beyond functional pass rates, the benchmark establishes two independent trajectory-level metrics. First, "structural erosion" captures the concentration of control flow into monolithic "god functions." Each callable $f$ is assigned a complexity mass combining its McCabe cyclomatic complexity $\text{CC}(f)$ and source lines of code $\text{SLOC}(f)$:
$$\text{mass}(f) = \text{CC}(f) \times \sqrt{\text{SLOC}(f)}$$
Erosion is defined as the share of total complexity mass residing in functions exceeding a cyclomatic complexity threshold of 10:
$$\text{Erosion} = \frac{\sum_{f \in \mathcal{F}} \mathbb{I}[\text{CC}(f) > 10] \cdot \text{mass}(f)}{\sum_{f \in \mathcal{F}} \text{mass}(f)}$$
Second, "verbosity" quantifies redundant, copy-pasted, and non-idiomatic code patterns. It combines 137 custom AST-Grep rules identifying LLM-specific anti-patterns with structural clone detection, normalized by total lines of code:
$$\text{Verbosity} = \frac{|\{\text{AST-Grep Flagged Lines} \cup \text{Clone Lines}\}|}{\text{LOC}}$$
Together, these orthogonal metrics provide an objective quantification of software architectural decay.

### A Worked Example
Consider the representative `code_search` problem across checkpoints:
1. **Checkpoint $C_1$**: The specification requires a CLI tool taking `--rules <file>` to scan Python files for exact substring and regex matches, printing matching positions as JSON Lines. Agents typically construct a straightforward single-file script containing a linear scan loop;
2. **Checkpoint $C_2$**: Requirements expand to support JavaScript and C++ source extensions alongside language-filtering rule flags. Rather than refactoring into an extensible language-dispatching parser architecture, models typically append chained `if/elif` branches directly into the file traversal loop;
3. **Checkpoint $C_3$**: The specification introduces structure-aware pattern matching with metavariables (`$NAME`, `$NAME?`), necessitating AST parsing and variable binding. Because earlier checkpoints were implemented as monolithic regex scanners without abstraction layers, models struggle to integrate the AST parser. By $C_5$, the central `find_matches_in_file()` function balloons to 117 lines with heavily nested branches, exhausting cyclomatic complexity limits and causing subsequent checkpoints to fail.

## Key Experimental Results

### Main Results
The authors evaluated 15 state-of-the-art coding agents across 6 major model providers under their native CLI harnesses within isolated Docker containers (2-hour limit per checkpoint). Performance across strict solve rate (all current and regression tests pass), isolated solve rate (Iso., passing non-regression tests for that checkpoint), core solve rate (Core, passing specification examples), partial problem solve rate, cost, and quality metrics is summarized below:

| Model | Strict Solve Rate (%) | Iso. Solve Rate (%) | Core Solve Rate (%) | Partial Solve Rate (%) | Mean $/CKPT | Erosion | Verbosity |
|---|---|---|---|---|---|---|---|
| GPT 5.5 | **14.8** | **28.1** | 66.8 | **50.0** | 1.51 | **0.49** | **0.32** |
| GPT 5.3 Codex | 11.2 | 26.0 | 60.7 | 41.7 | 0.66 | 0.64 | 0.46 |
| GPT 5.4 | 10.7 | 23.5 | 62.8 | 36.1 | 0.72 | 0.51 | 0.33 |
| Kimi K2.6 | 10.7 | 18.9 | 51.0 | 33.3 | 0.74 | 0.76 | 0.51 |
| Opus 4.6 | 9.7 | 20.9 | **67.3** | 27.8 | 3.17 | 0.75 | 0.44 |
| GPT 5.2 Codex | 9.7 | 21.9 | 56.1 | 36.1 | 0.85 | 0.73 | 0.50 |
| GLM 5.1 | 9.7 | 13.8 | 40.3 | 30.6 | 1.47 | 0.71 | 0.41 |
| Opus 4.5 | 9.2 | 17.3 | 57.7 | 25.0 | 2.53 | 0.70 | 0.43 |
| Opus 4.7 | 8.2 | 20.9 | 65.8 | 36.1 | 2.17 | 0.76 | 0.48 |
| Sonnet 4.6 | 7.1 | 16.8 | 57.7 | 27.8 | 1.96 | 0.75 | 0.44 |
| Composer 2 | 6.1 | 16.3 | 52.6 | 13.9 | 0.44 | 0.72 | 0.45 |
| MiniMax M2.7 | 2.0 | 4.1 | 28.1 | 8.3 | 0.34 | 0.73 | 0.47 |

*Note: Strict solve rates require passing all hidden and regression tests from $C_1$ to $C_i$. Zero agents were able to solve any of the 36 problems completely end-to-end (0.0% full solve rate across all models).*

### Ablation Study
The study examined prompt-level interventions to curb iterative degradation, evaluating baseline `Just-Solve` against `Anti-Slop` (enumerating verbose code smells to avoid) and `Plan-First` (enforcing a written architectural plan before coding):

| Model | Prompt Strategy | Strict (%) | Iso. (%) | Core (%) | Erosion | Verbosity | Cost / CKPT ($) |
|---|---|---|---|---|---|---|---|
| GPT 5.3 Codex | Just-Solve | 11.2 | 26.0 | 60.7 | 0.64 | 0.46 | 0.66 |
| GPT 5.3 Codex | Anti-Slop | 11.2 (+0.0) | 23.5 (-2.6) | 57.1 (-3.6) | 0.42 (-0.22) | 0.31 (-0.15) | 0.73 (+0.07) |
| GPT 5.3 Codex | Plan-First | 8.2 (-3.1) | 21.4 (-4.6) | 62.2 (+1.5) | 0.55 (-0.10) | 0.40 (-0.06) | 0.68 (+0.02) |
| GPT 5.4 | Just-Solve | 10.7 | 23.5 | 62.8 | 0.51 | 0.33 | 0.72 |
| GPT 5.4 | Anti-Slop | 9.2 (-1.5) | 25.5 (+2.0) | 61.2 (-1.5) | 0.28 (-0.23) | 0.24 (-0.09) | 0.90 (+0.18) |
| GPT 5.4 | Plan-First | 9.7 (-1.0) | 25.0 (+1.5) | 63.3 (+0.5) | 0.39 (-0.11) | 0.30 (-0.02) | 0.83 (+0.11) |
| GPT 5.5 | Just-Solve | 14.8 | 28.1 | 66.8 | 0.49 | 0.32 | 1.51 |
| GPT 5.5 | Anti-Slop | 9.2 (-5.6) | 24.0 (-4.1) | 63.3 (-3.6) | 0.21 (-0.28) | 0.21 (-0.11) | 1.68 (+0.17) |
| GPT 5.5 | Plan-First | 8.2 (-6.6) | 24.0 (-4.1) | 67.3 (+0.5) | 0.29 (-0.21) | 0.25 (-0.06) | 1.61 (+0.11) |

To calibrate against human software maintenance, the authors sampled 13,667 commits across 473 Python repositories on GitHub. Human codebases averaged 0.19 in verbosity and 0.34 in structural erosion. In contrast, agent codebases are 2.3x more verbose (0.44) and 2.0x more eroded (0.68). Furthermore, agent verbosity accumulates 6.6x faster and erosion 5.0x faster per checkpoint than human repository trajectories.

### Key Findings
- **Catastrophic failure on long horizons**: No evaluated coding agent solved a single problem end-to-end across all checkpoints. While isolated checkpoints can achieve up to 28.1% solve rates, regression bugs rapidly cascade, pulling overall strict solve rates down to a maximum of 14.8%.
- **Pervasive structural decay**: Structural erosion increases in 77.0% of agent trajectories, while verbosity rises in 75.5%. The average count of functions exceeding cyclomatic complexity 10 surges from 3.6 to 23.7, and maximum cyclomatic complexity escalates from 27.5 to 69.0.
- **Prompt interventions cannot halt degradation velocity**: Quality-aware prompts reduce initial erosion and verbosity by up to one-third, but the degradation slope remains unchanged (~1.3 percentage points per checkpoint). Concurrently, these prompts impose a 12.1% higher financial cost and incur a 2.4 percentage point decline in strict correctness.

## Highlights & Insights
- **Shifting evaluation from isolated correctness to architectural sustainability**: By enforcing black-box I/O contracts and forcing agents to self-inherit codebases, the benchmark exposes how short-term patches compromise long-term extensibility.
- **Mathematical formalization of "code slop"**: Combining cyclomatic complexity mass with AST-Grep rule matching and clone detection provides the first rigorous, reproducible framework for quantifying AI code bloat and structural degradation.
- **Disconnection between pass rates and software health**: Demonstrates that models can maintain stable core pass rates even as internal code quality degenerates exponentially, providing empirical backing for real-world developer fatigue when reviewing agentic pull requests.

## Limitations & Future Work
- **Author-admitted limitations**: Due to evaluation expenses, experiments are presently restricted to Python implementations, though problem specifications remain language-agnostic; agents were evaluated purely in native CLI loops without specialized multi-agent refactoring orchestration.
- **Potential blind spots**: Assigning a score of zero to all subsequent checkpoints upon an early cascading failure may penalize agents heavily for minor formatting mismatches; interactive human-in-the-loop debugging was not evaluated.
- **Future directions**: Developing autonomous self-refactoring agents triggered by complexity thresholds, and investigating reinforcement learning algorithms with dense architectural quality rewards to promote sustainable system design.

## Related Work & Insights
- **vs SWE-bench / SWE-rebench**: SWE-bench focuses on single-turn issue fixing within existing human codebases where agents do not make greenfield architectural decisions; SlopCodeBench tests autonomous architectural evolution from scratch.
- **vs CodeFlowBench / EvoClaw**: Earlier iterative benchmarks pre-specify modular decompositions or provide gold reference resets between steps; SlopCodeBench enforces persistent self-inheritance without reference intervention.
- **vs Traditional software metrics**: Replaces generic Maintainability Index scores with targeted metrics separating control-flow complexity concentration from syntactic code redundancy.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering benchmark isolating long-horizon architectural degradation and autonomous code evolution in coding agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 15 frontier models, multiple prompting variants, and extensive calibration against 473 real-world open-source repositories.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid formulation, compelling motivation, and rigorous metric definitions.
- Value: ⭐⭐⭐⭐⭐ Uncovers a vital operational bottleneck for automated software engineering, establishing an indispensable yardstick for future research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SaaSBench: Exploring the Boundaries of Coding Agents in Long-Horizon Enterprise SaaS Engineering](saasbench_exploring_the_boundaries_of_coding_agents_in_long-horizon_enterprise_s.md)
- [\[NeurIPS 2026\] SWE-Chain: Benchmarking Coding Agents on Chained Release-Level Package Upgrades](swe-chain_benchmarking_coding_agents_on_chained_release-level_package_upgrades.md)
- [\[NeurIPS 2026\] SWE Atlas: Benchmarking Coding Agents Beyond Issue Resolution](swe_atlas_benchmarking_coding_agents_beyond_issue_resolution.md)
- [\[NeurIPS 2026\] Sandboxed Coding Agents are Competitive Omni-modal Task Solvers](https://en.papernotes.org/NeurIPS2026/code_intelligence/sandboxed_coding_agents_are_competitive_omni-modal_task_solvers/)
- [\[NeurIPS 2026\] MOSAIC-Bench: Measuring Compositional Vulnerability Induction in Coding Agents](mosaic-bench_measuring_compositional_vulnerability_induction_in_coding_agents.md)

</div>

<!-- RELATED:END -->
