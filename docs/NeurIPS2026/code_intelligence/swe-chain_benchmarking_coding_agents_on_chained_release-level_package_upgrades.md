---
title: >-
  [Paper Note] SWE-Chain: Benchmarking Coding Agents on Chained Release-Level Package Upgrades
description: >-
  [NeurIPS 2026][Code Intelligence][Coding Agents] Benchmarking coding agents on chained release-level Python package upgrades where prior changes carry over across successive releases.
tags:
  - Code Intelligence
  - Code Intelligence
  - Coding Agents
  - Software Evolution
  - Benchmark
date: 2026-10-27
content_hash: eecfac47a4b104ed
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/swe-chain_benchmarking_coding_agents_on_chained_release-level_package_upgrades/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/swe-chain_benchmarking_coding_agents_on_chained_release-level_package_upgrades/) for clean math rendering, diagrams, and cross-venue search.

# SWE-Chain: Benchmarking Coding Agents on Chained Release-Level Package Upgrades

**Conference**: NeurIPS 2026  
**arXiv**: [2605.14415](https://arxiv.org/abs/2605.14415)  
**OpenReview**: [https://openreview.net/forum?id=pQ3yrw2J9j](https://openreview.net/forum?id=pQ3yrw2J9j)  
**Code**: [https://github.com/mh-lam/SWE-Chain](https://github.com/mh-lam/SWE-Chain)  
**Area**: Code Intelligence  
**Keywords**: coding agents, continuous software evolution, package upgrades, benchmark evaluation, specification synthesis  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/swe-chain_benchmarking_coding_agents_on_chained_release-level_package_upgrades/](https://en.papernotes.org/NeurIPS2026/code_intelligence/swe-chain_benchmarking_coding_agents_on_chained_release-level_package_upgrades/)  

## TL;DR
Presents SWE-Chain, the first benchmark evaluating coding agents on continuous chained release-level upgrades across real Python packages, using DecompSynth to ground specifications in release notes and code diffs while uncovering critical agent bottlenecks in preventing regressions across version transitions.

## Background & Motivation
As LLM-driven coding agents such as Claude Code and Codex evolve into capable software assistants interacting with terminal tools and navigating repository file trees, benchmark evaluation has progressively expanded from isolated function-level code generation to repository-level issue resolution (e.g., SWE-bench). More recently, research attention has shifted toward long-horizon software evolution. However, existing benchmarks either segment trajectories by benchmark-selected commit pairs (SWE-CI), use synthetic checkpoints (SlopCodeBench), or reconstruct mid-release milestones (EvoClaw). None of these segmentation boundaries corresponds to the actual moments when package maintainers bundle, document, and ship software releases. Furthermore, initial attempts at release-level evaluation (such as SWE-EVO) concatenate raw release notes with uncurated GitHub issue and pull request dumps, exposing agents to noisy error logs and images, while treating each version transition as an isolated, single-step problem without carrying code modifications forward.

The fundamental tension lies in the fact that real-world package maintenance is inherently cumulative and bound to release boundaries. Every official release bundles multiple feature enhancements, refactorings, and bug fixes, requiring developers to implement new requirements without breaking existing functionality. When agents resolve issues in isolation, benchmark harnesses reset clean codebases between tasks, which fundamentally masks the risk of code degradation, technical debt accumulation, and catastrophic regression that arises when an agent must continuously maintain a codebase built on its own prior modifications.

To answer whether coding agents can sustain continuous package evolution without degrading existing capabilities, the core idea is to **construct SWE-Chain, the first benchmark for chained release-level package upgrades, paired with a divide-and-conquer DecompSynth pipeline that aligns release notes with code diffs to produce grounded specifications, evaluating agents as each transition sequentially builds upon their own prior codebase.**

## Method

### Overall Architecture
The SWE-Chain pipeline consists of four major stages: benchmark construction and Docker containerization, cross-version test validation, divide-and-conquer specification synthesis (DecompSynth), and chained version upgrade execution with Build+Fix regularization. First, 12 release chains across 9 mature Python packages are extracted and containerized using unified multi-version Docker environments. Second, test suites from target versions are evaluated across consecutive gold codebases to extract upgrade-related tests. Third, DecompSynth partitions large diffs into manageable batches, maps diff hunks to release-note tasks, and generates structured, grounded specifications. Finally, the evaluated agent starts from an initial clean codebase and sequentially implements each upgrade step, carrying forward its own modified codebase to the next step, while execution-level setup failures trigger a single controlled Build+Fix repair pass.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Package Metadata & Source Extraction<br/>PyPI/GitHub Release Notes + Git Diffs"] --> B["Chain-Level Docker Environment Setup<br/>Pinned interpreter and shared dependencies"]
    B --> C["Cross-Version Validation & Test Partitioning<br/>Identify FAIL_TO_PASS upgrade test suite"]
    C --> D["DecompSynth Specification Synthesis<br/>Hunk multi-label matching & structured specs"]
    D --> E["Chained Upgrade Execution & Codebase Inheritance<br/>Agent builds upon its own prior codebase"]
    E -->|Execution/Import Error| F["Build+Fix Regularization Pass<br/>One controlled repair attempt with error traceback"]
    E -->|Normal Exit| G["Isolated Hidden Test Container Evaluation<br/>Compute Resolving / Precision / F1"]
    F --> G
```

### Key Designs

**1. Chain-Level Docker Environment & Upgrade Test Partitioning: Balancing Environment Consistency with Behavioral Isolation**
In real software evolution, external dependency requirements often drift across versions. Rebuilding separate container images for every minor release introduces severe overhead and breaks interactive state persistence. SWE-Chain constructs a single, unified Dockerfile per upgrade chain that pins the Python interpreter and shared cross-version dependencies while allowing each release to resolve its specific package landscape, verified by ensuring the clean starting codebase has fewer than 0.25% test failures. For each version upgrade step $\mathcal{V}_i$ from $v_{i-1}$ to $v_i$, the test suite $\mathcal{Q}_{v_i}$ is run on both gold codebases $c_{v_{i-1}}$ and $c_{v_i}$. Following SWE-bench conventions, upgrade-related tests are explicitly partitioned into $\mathcal{U}_i=\{q \in \mathcal{Q}_{v_i} \mid r(q, c_{v_{i-1}}) \in \{\text{fail}, \text{error}\} \land r(q, c_{v_i}) = \text{pass}\}$, isolating new behavioral requirements from existing functionality preservation.

**2. DecompSynth Divide-and-Conquer Specification Synthesis: Grounding Release Notes with Diff Evidence**
Relying directly on unstructured maintainer release notes leaves requirements ambiguous, while concatenating issues and PRs introduces excessive noise. DecompSynth decomposes specification synthesis into a divide step and a conquer step. In the divide step, file-level diffs are sorted by line count and greedily packed into bounded batches (up to 20 files, 150 hunks, and 3,000 diff lines), whereupon a matching agent $\pi_{\theta}^{\text{map}}$ assigns hunks across tasks $\mathcal{L}=\{1,\dots,n\} \cup \{\text{doc}, \text{others}\}$. In the conquer step, the synthesis agent $\pi_{\theta}^{\text{syn}}$ takes each task $\mathcal{T}^{(k)}$ along with its matched hunks $\mathcal{M}^{(k)}$ to generate an oracle-like specification containing problem statement, conceptual and grounded constraints, expected behaviors, and acceptance criteria. Hunks mapped to others are analyzed to synthesize supplementary implicit tasks missed by release notes.

**3. Chained Version-Upgrade Protocol & Build+Fix Regularization: Real Codebase Carryover and Brittle Failure Relief**
An upgrade chain is defined as an ordered sequence of release steps $[\mathcal{V}_1, \dots, \mathcal{V}_N]$. Beginning at the clean repository $c_{v_0}$, the agent sequentially executes each upgrade conditioned on synthesized specification $\mathcal{S}_i$, outputting $\hat{c}_{v_i} = \pi_{\theta}(\mathcal{S}_i, \hat{c}_{v_{i-1}})$. Because black-box evaluations can severely penalize semantically viable implementations due to non-behavioral execution breakages (such as missing package-level imports or test collection exceptions), SWE-Chain incorporates a Build+Fix regularization step inspired by multi-attempt benchmarks. If execution-level errors are detected, the system provides an error stack trace and permits a single controlled repair attempt. This prevents cascading chain terminations caused by superficial setup hurdles while maintaining stringent evaluation standards.

### A Worked Example
Consider an agent upgrading `attrs` along the chain from version 21.3.0 to 26.1.0:
1. **Workspace Initialization**: The evaluation framework deploys clean code at 21.3.0 under `/app` within the chain container and launches a headless agent session.
2. **Task Specification Dispatch**: The agent receives structured specifications for version 21.4.0 synthesized by DecompSynth, specifying discrete requirements such as parameter validations in `evolve()` and deprecation warning shifts.
3. **Execution & Build+Fix**: The agent edits the codebase. If test collection triggers an `ImportError` due to an omitted constant export in `__all__`, the Build+Fix mechanism catches the exception and provides the traceback, allowing the agent to resolve the export in a single repair step.
4. **Codebase Inheritance**: The resulting modified codebase $\hat{c}_{v_1}$ is archived and immediately mounted as the baseline for the subsequent upgrade to 22.1.0. Any hidden regressions or unaddressed edge cases introduced during 21.4.0 persist in the workspace and are directly evaluated by 22.1.0's test suite, testing the agent's ability to maintain long-term architectural health.

## Key Experimental Results

### Main Results
Evaluation was conducted across 12 upgrade chains spanning 9 popular Python repositories (attrs, conan, Flask, Jinja2, poetry, PyJWT, pytest, urllib3, xarray), encompassing 155 version transitions and 1,660 upgrade tasks. Nine frontier agent-model configurations across Anthropic, OpenAI, Z.AI, and MiniMax were evaluated under three agent CLI frameworks.

| Agent CLI | Provider | Model | Resolving (Build) | Resolving (Build+Fix) | Precision (Build) | Precision (Build+Fix) | F1-score (Build+Fix) | Final Passing |
|---|---|---|---|---|---|---|---|---|
| Claude Code | Anthropic | Claude-Opus-4.7 | 58.3% | 60.8% | 67.4% | 80.6% | 68.5% | 91.9% |
| Claude Code | Anthropic | Claude-Opus-4.6 | 38.8% | 44.3% | 51.3% | 64.9% | 50.8% | 85.8% |
| Claude Code | Anthropic | Claude-Sonnet-4.6 | 34.4% | 39.8% | 53.4% | 66.5% | 45.9% | 84.5% |
| Codex CLI | OpenAI | GPT-5.5 | 52.2% | 57.5% | 72.0% | 80.1% | 64.8% | 92.2% |
| Codex CLI | OpenAI | GPT-5.4 | 45.3% | 47.5% | 59.2% | 72.2% | 54.9% | 90.4% |
| Codex CLI | OpenAI | GPT-5.3-Codex | 47.1% | 51.8% | 70.5% | 76.3% | 59.2% | 90.9% |
| OpenCode | OpenAI | GPT-5.4 | 39.3% | 43.4% | 54.7% | 63.8% | 46.5% | 89.7% |
| OpenCode | Z.AI | GLM-5.1 | 27.5% | 38.1% | 31.8% | 49.9% | 40.1% | 84.1% |
| OpenCode | MiniMax | MiniMax-M2.7-HS | 14.5% | 20.2% | 25.8% | 34.2% | 21.2% | 70.3% |
| **Average** | - | - | **39.7%** | **44.8%** | **54.0%** | **65.4%** | **50.2%** | **86.6%** |

### Ablation Study: Impact of Specification Granularity (pytest 8.0 Chain)
Five specification granularity levels were ablated on the pytest 8.0 chain: L1 uses raw release notes concatenated with issues/PRs (SWE-EVO style); L2 contains problem statements only; L3 adds conceptual expectations and regression constraints (default setting); L4 incorporates grounded code-level constraints; and L5 provides full acceptance criteria and behavioral definitions.

| Model | Metric | L1 (Raw Concat) | L2 (Statement Only) | L3 (Default: Constraints) | L4 (Grounded Constraints) | L5 (Full Acceptance Criteria) |
|---|---|---|---|---|---|---|
| Claude-Opus-4.7 | Resolving | 44.5% | 62.6% | 66.1% | 66.7% | 73.9% |
| Claude-Opus-4.7 | Precision | 8.9% | 7.8% | 88.1% | 89.2% | 93.5% |
| Claude-Opus-4.7 | F1-score | 14.8% | 13.9% | 75.5% | 76.3% | 82.5% |
| GPT-5.5 | Resolving | 47.4% | 44.5% | 53.4% | 68.1% | 67.8% |
| GPT-5.5 | Precision | 9.9% | 9.5% | 92.1% | 93.3% | 89.7% |
| GPT-5.5 | F1-score | 16.3% | 15.7% | 67.6% | 78.7% | 77.3% |

### Key Findings
- **Chained package upgrades present substantial difficulty**: Across all configurations, the average Build+Fix resolving rate reached only 44.8% with an F1-score of 50.2%, indicating that current frontier agents fail to implement more than half of expected release upgrades when forced to inherit past code modifications.
- **Constraints are essential to prevent catastrophic regression**: Transitioning from L2 to L3 yielded a dramatic leap in precision (from ~8% to ~90%), demonstrating that without explicit preservation constraints, coding agents perform overly aggressive refactorings that break widespread existing test suites.
- **Build+Fix remedies brittle execution failures**: The Build+Fix stage primarily elevated precision from 54.0% to 65.4% by resolving collection and import exceptions, allowing models to overcome minor integration hurdles without trivializing the benchmark's underlying coding challenges.
- **Agent CLI and model alignment matters**: GPT-5.4 achieved significantly higher F1 when deployed via Codex CLI (54.9%) compared to OpenCode (46.5%), confirming that native CLI prompt formatting and tool integration play a substantial role in complex maintenance scenarios.

## Highlights & Insights
- **First-of-its-kind chained release evolution setup**: Replaces conventional single-issue repair with realistic multi-step release maintenance where an agent's code modifications are carried across consecutive official versions.
- **Divide-and-conquer DecompSynth pipeline**: Eliminates the noise of raw PR/issue threads by mapping individual diff hunks to release notes in bounded batches, providing a robust, repeatable blueprint for synthesizing grounded software engineering tasks.
- **Robust test-collection harness for broken intermediate code**: Implements pytest stubbing and incremental logging plugins that capture execution outcomes even when mid-upgrade codebases suffer partial import breaks.

## Limitations & Future Work
- **Domain restriction to Python packages**: All 12 evaluation chains are drawn from open-source Python packages; polyglot ecosystems, compiled languages, and proprietary enterprise monoliths remain unexplored.
- **Single-attempt repair budget**: The Build+Fix protocol permits only one fix attempt for execution errors, whereas real developers iteratively consult interactive debugging outputs and local unit tests.
- **Prohibited external dependency installations**: Anti-cheating sandbox restrictions disable package managers, preventing agents from modifying `pyproject.toml` or resolving upstream dependency bumps. Future extensions could evaluate multi-agent workflows equipped with safe dependency resolution environments.

## Related Work & Insights
- **vs SWE-bench / SWE-bench Verified**: SWE-bench tests single GitHub PR patches in isolated, fresh environments; SWE-Chain requires agents to maintain and evolve the same codebase across chained multi-release lifecycles.
- **vs SWE-EVO**: SWE-EVO treats package versions as isolated evaluation units with noisy issue dumps; SWE-Chain structures specifications through DecompSynth and evaluates cumulative codebase inheritance.
- **vs SlopCodeBench / EvoClaw**: SlopCodeBench and EvoClaw rely on synthetic checkpoints or commit replays; SWE-Chain aligns evaluation strictly with official maintainer-tagged release boundaries.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First benchmark to establish chained release-level package maintenance with cumulative codebase inheritance.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 9 frontier configurations across 12 chains, 155 transitions, and 1,660 tasks with detailed granularity and cost ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formulations, rigorous algorithm listings, and thorough experimental documentation.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable evaluation platform for transitioning coding agents from isolated bug fixing to enterprise-grade continuous software maintenance.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SWE Atlas: Benchmarking Coding Agents Beyond Issue Resolution](swe_atlas_benchmarking_coding_agents_beyond_issue_resolution.md)
- [\[NeurIPS 2026\] SlopCodeBench: Benchmarking How Coding Agents Degrade Over Long-Horizon Iterative Tasks](slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative.md)
- [\[NeurIPS 2026\] PBT-Bench: Benchmarking AI Agents on Property-Based Testing](https://en.papernotes.org/NeurIPS2026/code_intelligence/pbt-bench_benchmarking_ai_agents_on_property-based_testing/)
- [\[NeurIPS 2026\] TACT: Mitigating Overthinking and Overacting in Coding Agents via Activation Steering](tact_mitigating_overthinking_and_overacting_in_coding_agents_via_activation_stee.md)
- [\[NeurIPS 2026\] StaminaBench: Stress-Testing Coding Agents over 100 Interaction Turns](https://en.papernotes.org/NeurIPS2026/code_intelligence/staminabench_stress-testing_coding_agents_over_100_interaction_turns/)

</div>

<!-- RELATED:END -->
