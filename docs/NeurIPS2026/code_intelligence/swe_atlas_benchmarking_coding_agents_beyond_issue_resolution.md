---
title: >-
  [Paper Note] SWE Atlas: Benchmarking Coding Agents Beyond Issue Resolution
description: >-
  [NeurIPS 2026][Code Intelligence][Coding Agents] Evaluates LLM coding agents across Codebase Q&A, Test Writing, and Refactoring using programmatic checks and expert rubrics.
tags:
  - Code Intelligence
  - Code Intelligence
  - Coding Agents
  - Software Engineering
  - Benchmark
date: 2026-10-27
content_hash: b1286c4b5d1e233d
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/swe_atlas_benchmarking_coding_agents_beyond_issue_resolution/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/swe_atlas_benchmarking_coding_agents_beyond_issue_resolution/) for clean math rendering, diagrams, and cross-venue search.

# SWE Atlas: Benchmarking Coding Agents Beyond Issue Resolution

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08366](https://arxiv.org/abs/2605.08366)  
**Code**: [https://github.com/scaleapi/SWE-Atlas](https://github.com/scaleapi/SWE-Atlas)  
**Area**: Code Intelligence  
**Keywords**: coding agents, software engineering benchmarks, mutation testing, code refactoring, codebase Q&A  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/swe_atlas_benchmarking_coding_agents_beyond_issue_resolution/](https://en.papernotes.org/NeurIPS2026/code_intelligence/swe_atlas_benchmarking_coding_agents_beyond_issue_resolution/)  

## TL;DR
SWE Atlas introduces an expert-crafted benchmark suite of 284 tasks spanning Codebase Q&A, Test Writing, and Refactoring, pairing programmatic execution checks with atomic rubric grading to evaluate software engineering rigor and code maintainability beyond superficial functional resolution.

## Background & Motivation
The adoption of Large Language Models (LLMs) as autonomous coding agents has fundamentally transformed software engineering benchmarks, moving the frontier from isolated function-level code synthesis to end-to-end bug fixing and issue resolution. Benchmarks such as SWE-bench Pro and TerminalBench have established rigorous standards for repository-level functional resolution. However, equating professional software engineering exclusively with bug fixing or feature implementation creates a critical evaluation blind spot. Professional engineering demands preserving repository health, preventing future regressions, and synthesizing complex architectural dependencies—qualities that conventional issue-patching benchmarks fail to measure.

Empirical studies on real-world coding agent usage demonstrate that developers frequently rely on agents for tasks beyond patch resolution, specifically Codebase Q&A, Test Writing, and Refactoring. These workflows require cognitive postures that diverge sharply from compliant bug fixing. Refactoring demands restructuring logic without altering observable behavior or accumulating dead-code artifacts. Test writing requires an adversarial mindset to anticipate subtle edge cases and achieve meaningful coverage, rather than writing weak assertions solely to pass checks. Codebase Q&A requires synthesizing high-level architectural knowledge backed by live runtime tracing. Evaluating models exclusively on functional issue resolution risks incentivizing them to become proficient "patchers" that nevertheless fail as professional "engineers" capable of maintaining large codebases over time.

To address these limitations, this paper introduces SWE Atlas to benchmark the broader spectrum of software engineering capabilities. **The core idea is to establish 284 expert-authored tasks spanning Codebase Q&A, Test Writing, and Refactoring across active open-source projects, evaluated via a hybrid verification regime combining programmatic execution checks (mutation testing and regression suites) with atomic, expert-designed rubrics that grade structural quality and maintainability.**

## Method

### Overall Architecture
SWE Atlas draws from 18 actively maintained, copyleft-licensed open-source repositories to construct 284 realistic software engineering tasks authored by senior professional engineers. Every task runs in an isolated containerized environment with version control history re-initialized to prevent solution leakage. The evaluation architecture pairs programmatic deterministic verifiers with atomic rubric-based LLM judges (Rubric-as-a-Judge) tailored specifically to each workflow's requirements.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Under-specified task specification<br/>Natural language objective and runtime sandbox"] --> B["Three professional SWE workflows"]
    B --> C["Runtime Codebase Q&A<br/>Exploration, application setup and execution tracing"]
    B --> D["Adversarial Test Writing<br/>Target location, test authoring and manifest generation"]
    B --> E["Behavior-Preserving Refactoring<br/>Multi-file re-architecture and artifact cleanup"]
    C --> F["Hybrid verification pipeline"]
    D --> F
    E --> F
    F --> G["Programmatic execution checks<br/>Mutation testing suite / regression test validation"]
    F --> H["Structured rubric inspection<br/>Atomic binary checklist and anti-pattern penalties"]
    G --> I["Task pass determination: passes programmatic checks and mandatory rubrics"]
    H --> I
```

### Key Designs

**1. Three professional SWE workflows: expanding beyond issue resolution**

Traditional benchmarks treat task specifications as unambiguous functional bug tickets. SWE Atlas introduces under-specified, goal-oriented formulations across three critical engineering categories:
1. **Codebase Q&A (124 tasks)**: Simulates questions an engineer faces during developer onboarding, architecture investigation, runtime anomaly diagnosis, or security audits. Models cannot answer via static token matching alone; they must actively set up the project, execute runtime queries, and trace data flow through live processes.
2. **Test Writing (90 tasks)**: Given an under-specified testing objective and an execution script, the agent must explore the codebase, identify code under test across the testing pyramid (unit, integration, acceptance), and write a test suite along with a manifest detailing all additions.
3. **Refactoring (70 tasks)**: The agent receives a problem statement specifying code duplication, monolithic structures, or interface migrations. In 64% of tasks, an explicit target interface specification is supplied. The agent must update call sites, propagate signatures across modules, and eradicate obsolete helpers and imports.

**2. Runtime Codebase Q&A: enforcing empirical runtime tracing over static hallucination**

Prior repository Q&A benchmarks evaluate static code reading against GitHub issue text. In contrast, SWE Atlas Q&A tasks focus on operational systems questions where answers depend on dynamic runtime behavior. The agent must build the environment, launch the server, issue requests, and inspect live stack traces. The evaluation couples comprehensive answer rubrics with strict negative rubrics that explicitly penalize responses lacking concrete runtime evidence or offering purely theoretical explanations for dynamic execution bugs.

**3. Adversarial Test Writing: manifest verification and programmatic mutation checks**

To prevent models from gaming test benchmarks by writing vacuous tests with superficial assertions, SWE Atlas employs a three-tier evaluation protocol:
- *Manifest Check*: The agent submits a structured manifest file documenting every newly created test case; an LLM judge confirms that the manifest faithfully matches the committed diff.
- *Mutation Check*: The agent's tests are executed against the unmodified codebase, where they must pass. The target functions are subsequently replaced with a hand-authored mutation patch (a skeleton swap that returns a no-op or raises an unimplemented exception). The tests must fail against the broken mutant code.
- *Rubric Check*: An LLM judge grades test comprehensiveness (mandatory), alongside test placement and repo-level conventions (qualitative).

**4. Behavior-Preserving Refactoring: multi-file dependency updates and artifact hygiene**

Refactoring in large repositories involves substantial edit volumes, averaging more than twice the line changes of SWE-bench Pro. The evaluation enforces both functional equivalence and structural cleanup:
- *Regression Tests*: The full test suite runs at the base commit and again against the post-refactor codebase combined with a hidden task test patch. Any transition from pass to fail or any failure in hidden tests fails the task. Modifying existing test files is strictly forbidden.
- *Rubric Verification*: Grades whether the structural goals are realized (Code Maintainability), documentation and docstrings are aligned, and obsolete definitions, dead functions, and unused import statements are fully eradicated (Artifact Cleanup), while penalizing interface breaks (Negative Rubrics).

**5. Structured rubric inspection: atomic binary grading for reproducible evaluation**

To evaluate qualitative aspects of software engineering that cannot be asserted through unit tests, SWE Atlas defines checklists of atomic, self-contained binary checks. Each rubric item is graded independently as a YES/NO verdict by an LLM judge (Claude Opus 4.5). Across 284 tasks, tasks contain an average of 10.5 to 17.4 rubric items. Rubrics are classified into mandatory (must-have) items that determine pass/fail status and qualitative items that record adherence to engineering conventions. Independent audits across three senior software engineers show an agreement of Cohen's $\kappa = 0.88$ with human annotators and pairwise model Macro-F1 exceeding 0.87, establishing that atomic rubrics yield objective, low-variance evaluations.

## Key Experimental Results

### Main Results
Frontier proprietary models and open-weight models were evaluated using the containerized Harbor framework across both vendor-native scaffolds (Codex CLI, Claude Code, Gemini CLI) and a minimal baseline scaffold (mini-SWE-agent). Metrics report Pass@1 averaged over three trials (with Wilson 95% confidence intervals), Pass3 (the fraction of tasks passing across all three trials), and per-workflow Pass@1.

| Model & Scaffold Configuration | Overall Pass@1 (%) | Consistency Pass3 (%) | Codebase Q&A (%) | Test Writing (%) | Refactoring (%) |
|---|---|---|---|---|---|
| **GPT-5.4 (Codex)** | **43.49** $\pm$ 3.32 | **29.2** | **40.80** | **44.36** | 44.29 |
| **Opus 4.7 (Claude Code)** | 41.89 $\pm$ 3.31 | **29.2** | 40.30 | 38.51 | **48.57** |
| GPT-5.3 Codex (Codex) | 37.38 $\pm$ 3.25 | 24.3 | 32.60 | 38.98 | 42.38 |
| Opus 4.6 (Claude Code) | 34.93 $\pm$ 3.20 | 22.9 | 33.30 | 36.67 | 35.58 |
| Sonnet 4.6 (Claude Code) | 31.63 $\pm$ 3.12 | 14.4 | 31.20 | 31.76 | 32.21 |
| Gemini 3.1 Pro (Gemini CLI) | 25.23 $\pm$ 2.91 | 13.9 | 16.03 | 31.23 | 33.81 |
| *Standardized mini-SWE-agent* | | | | | |
| Opus 4.7 (mini-SWE) | **38.94** $\pm$ 3.25 | 27.1 | 36.02 | **43.25** | **38.60** |
| GPT-5.4 (mini-SWE) | 38.00 $\pm$ 3.26 | **28.9** | **36.30** | 40.00 | 38.46 |
| Opus 4.6 (mini-SWE) | 31.83 $\pm$ 3.12 | 21.1 | 30.00 | 36.08 | 29.61 |
| GLM-5 (Top Open-Weight) | 24.03 $\pm$ 2.87 | 11.6 | 20.50 | 28.74 | 24.24 |
| Kimi K2.5 | 19.05 $\pm$ 2.64 | 9.9 | 13.10 | 25.77 | 20.95 |
| Gemini 3 Flash | 15.65 $\pm$ 2.44 | 7.7 | 8.20 | 30.30 | 10.00 |
| MiniMax M2.5 | 15.20 $\pm$ 2.41 | 6.0 | 10.30 | 18.60 | 19.52 |

### Ablation Study: Functional Checks vs. Rubric Rigor
To examine whether conventional test suites mask substandard engineering, the authors measured the discrepancy between pure programmatic checks and comprehensive rubric validation under mini-SWE-agent.

| Workflow & Evaluation Dimension | Programmatic Pass Rate (%) | Must-Have Rubric Pass Rate (%) | Engineering Gap (pp) | Primary Failure Characteristics |
|---|---|---|---|---|
| **Test Writing (TW)** | ~50 - 65% | ~35 - 45% | 10 - 15 pp | Weak assertions; testing happy paths while ignoring failure states |
| **Refactoring (RF)** | 60 - 80% | 30 - 48% | 15 - 40 pp | Incomplete call-site propagation; leaving dead code and unused imports |
| **Codebase Q&A (Failure Mode)** | - | 46% (Claude: No Runtime Evidence) | - | Relying on static code reading instead of running live service tracing |

### Key Findings
- **Engineering quality severely lags functional correctness**: Across both Refactoring and Test Writing, programmatic tests pass far more frequently than the required rubrics. In Refactoring, models achieve 60–80% pass rates under pure regression testing, but drop by 15–40 percentage points when audited for Code Maintainability and Artifact Cleanup.
- **Steep consistency dropoff (Pass@1 to Pass3)**: Top models experience a 30–50% relative decline from Pass@1 to Pass3 (dropping from ~43% to 29%), while open-weight models drop by more than half, indicating that autonomous agents remain brittle across repeated runs on non-trivial tasks.
- **More tests do not equal better tests**: Agents often generate large volumes of happy-path tests with superficial assertions that pass on mutated, non-functional code. Frontier models write fewer, more targeted test cases that accurately kill mutants and catch breaking changes.
- **Multi-agent delegation enhances exploration**: In Codebase Q&A, Claude Code leveraged sub-agent delegation in 96.5% of trials (averaging 2.64 sub-agents per trial for Opus 4.6), enabling parallel module exploration and runtime tracing, which yielded superior answer completeness.

## Highlights & Insights
- **Holistic software engineering benchmark**: Shifts the paradigm from isolated issue patching to full-lifecycle engineering activities including comprehension, adversarial verification, and architectural maintenance.
- **Mutation testing as an agent gatekeeper**: Employs skeleton swap mutation patches alongside manifest validation to eliminate false positives in automated test generation.
- **Distinct exploration dynamics across model families**: GPT-5.4 frontloads repository search and file navigation early in the trajectory, whereas Claude Opus models concentrate tool usage on runtime building, service startup, and verification near the end.

## Limitations & Future Work
- **Single-turn scope**: Tasks are currently single-turn, excluding multi-turn collaborative workflows such as interactive code reviews, requirements clarification, and iterative human steering.
- **Omission of adjacent engineering domains**: Critical software engineering verticals such as DevOps, CI/CD pipeline automation, infrastructure configuration, and cybersecurity auditing remain outside the current benchmark scope.
- **Contamination risks in open-source data**: Although tasks are expert-rewritten and memorization screens show low lexical similarity (Jaccard indices of 0.08–0.51 between generated solutions and upstream PRs), sourcing from public GitHub repositories presents a recurring risk of data contamination in future model generations.

## Related Work & Insights
- **vs SWE-bench / SWE-bench Pro**: SWE-bench centers exclusively on resolving GitHub issues verified by unit tests; SWE Atlas targets complementary underrepresented workflows (Q&A, testing, refactoring) and integrates rubric-based engineering quality evaluation.
- **vs SWT-bench / TestEval**: Existing test evaluation benchmarks focus on Python bug-reproduction tests; SWE Atlas covers multi-tier testing pyramids (unit, integration, acceptance) validated by mutation testing.
- **vs RefactorBench**: RefactorBench assesses stateful reasoning on smaller code snippets; SWE Atlas features enterprise-scale, multi-file refactoring edits evaluated for both behavioral preservation and dead-artifact cleanup.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first comprehensive benchmark evaluating code maintainability, mutation testing, and runtime Q&A beyond simple issue resolution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 284 tasks across multiple closed and open models, native and standardized harnesses, supported by mutation and rubric ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Thoroughly analyzes failure modes and provides clear empirical breakdowns of why agents fail as professional engineers.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable evaluation suite for measuring true software engineering competence and code maintainability in coding agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SWE-Chain: Benchmarking Coding Agents on Chained Release-Level Package Upgrades](swe-chain_benchmarking_coding_agents_on_chained_release-level_package_upgrades.md)
- [\[NeurIPS 2026\] PBT-Bench: Benchmarking AI Agents on Property-Based Testing](https://en.papernotes.org/NeurIPS2026/code_intelligence/pbt-bench_benchmarking_ai_agents_on_property-based_testing/)
- [\[NeurIPS 2026\] SlopCodeBench: Benchmarking How Coding Agents Degrade Over Long-Horizon Iterative Tasks](slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative.md)
- [\[NeurIPS 2026\] TACT: Mitigating Overthinking and Overacting in Coding Agents via Activation Steering](tact_mitigating_overthinking_and_overacting_in_coding_agents_via_activation_stee.md)
- [\[NeurIPS 2026\] MOSAIC-Bench: Measuring Compositional Vulnerability Induction in Coding Agents](mosaic-bench_measuring_compositional_vulnerability_induction_in_coding_agents.md)

</div>

<!-- RELATED:END -->
