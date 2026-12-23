---
title: >-
  [Paper Note] SaaSBench: Exploring the Boundaries of Coding Agents in Long-Horizon Enterprise SaaS Engineering
description: >-
  [NeurIPS 2026][Code Intelligence][Coding Agents] SaaSBench evaluates coding agents on from-scratch development of 30 enterprise SaaS systems using a dependency-aware DAG protocol, finding integration is the primary bottleneck.
tags:
  - Code Intelligence
  - Code Intelligence
  - Coding Agents
  - Software Engineering Benchmark
  - SaaS Systems
date: 2026-10-27
content_hash: cf116d32b1f83417
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/saasbench_exploring_the_boundaries_of_coding_agents_in_long-horizon_enterprise_s/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/saasbench_exploring_the_boundaries_of_coding_agents_in_long-horizon_enterprise_s/) for clean math rendering, diagrams, and cross-venue search.

# SaaSBench: Exploring the Boundaries of Coding Agents in Long-Horizon Enterprise SaaS Engineering

**Conference**: NeurIPS 2026  
**arXiv**: [2605.17526](https://arxiv.org/abs/2605.17526)  
**OpenReview**: [https://openreview.net/forum?id=kL0sdKjzQO](https://openreview.net/forum?id=kL0sdKjzQO)  
**Code**: [https://github.com/ShadeCloak/SaaSbench](https://github.com/ShadeCloak/SaaSbench)  
**Area**: Code Intelligence  
**Keywords**: Coding Agents, Software Engineering Benchmark, SaaS System Generation, Long-Horizon Interaction, Dependency-Aware Evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/saasbench_exploring_the_boundaries_of_coding_agents_in_long-horizon_enterprise_s/](https://en.papernotes.org/NeurIPS2026/code_intelligence/saasbench_exploring_the_boundaries_of_coding_agents_in_long-horizon_enterprise_s/)  

## TL;DR
Addressing the limitation that existing coding agent benchmarks focus on toy or single-stack projects without real enterprise constraints, this paper introduces SaaSBench, the first benchmark spanning 30 market-grounded enterprise SaaS systems built and deployed from scratch, revealing through a dependency-aware DAG hybrid evaluation that system integration rather than isolated business logic is the primary failure bottleneck.

## Background & Motivation
With the rapid advancements in large language models for software engineering, autonomous coding agents have progressively evolved from function-level synthesis and localized code repair toward long-horizon planning and full-stack project development. Existing benchmarks have expanded from isolated function challenges (such as HumanEval and MBPP) to repository-level issue resolution (such as SWE-bench) and recent from-scratch project generation (such as NL2Repo-Bench, PRDBench, and RepoGenesis). However, these setups remain largely confined to structurally simplified, single-stack, or weakly coupled toy applications, leaving a critical evaluation gap when measuring agent behavior under real enterprise-level constraints.

Real-world Software as a Service (SaaS) engineering requires much more than generating isolated business logic. It demands mastering heterogeneous environment orchestration across frontends, backend APIs, persistent relational schemas, authentication layers, and asynchronous job workers while maintaining cross-component state consistency. Prior benchmarks lack grounding in real commercial software markets and rely primarily on flat end-to-end execution signals or unconstrained unit test pass rates. Consequently, foundational deployment or migration failures trigger cascading test failures across downstream checks, obscuring the true capability bottlenecks of coding agents.

To explore the true capability boundaries of state-of-the-art coding agents in enterprise software engineering, an evaluation testbed grounded in real commercial software with rigorous dependency gating and reproducible metrics is sorely needed. **The core idea is to build SaaSBench, the first benchmark grounded in real open-source enterprise SaaS products spanning 30 full-stack tasks, combining long-context PRDs, an ambiguity-resolution knowledge base, and a DAG-based hybrid evaluation paradigm to accurately diagnose system-level engineering bottlenecks.**

## Method

### Overall Architecture
SaaSBench formalizes the entire lifecycle of enterprise software engineering across two core phases: task artifact construction and dependency-aware DAG evaluation. On the task specification side, each task is defined by a comprehensive Product Requirements Document (PRD) averaging 4,363 lines paired with an ambiguity-resolution Knowledge Base (KB). The agent operates autonomously inside an isolated Docker container with preinstalled system dependencies, granted full freedom to write code, manage database schemas, and deploy services from scratch. Once deployment is initiated, the evaluation engine topologically executes validation nodes modeled within a Directed Acyclic Graph (DAG) using linear chains of executable validation primitives.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Specifications<br/>Long-context PRD + Knowledge Base (KB)"] --> B["Market-Grounded Task Space<br/>6 SaaS domains / 30 full-stack projects"]
    B --> C["Autonomous Engineering Execution<br/>Docker container development & live deployment"]
    C --> D["Dependency-Aware DAG Protocol<br/>5,370 validation nodes topologically executed"]
    D --> E["Hybrid Verification & Prerequisite Gating<br/>Binary gates / Weighted scores / LLM-as-Judge"]
    E --> F["Six-Dimensional Diagnostic Profiling<br/>Deploy / Data / API / Logic / AuthZ / Quality"]
```

### Key Designs

**1. Market-Grounded Task Space with Long-Context Requirement Specification**

Departing from synthetic or arbitrarily scoped programming challenges, SaaSBench grounds its task definitions in real commercial software categories and high-activity open-source implementations. It covers 30 fine-grained tasks across six major SaaS domains (Customer & Growth, Productivity & Collaboration, Commerce & Finance, Data & Content Infrastructure, Security & Identity, and Domain & Workflow Platforms). Each task provides an extensive PRD averaging 4,363 lines that specifies technical constraints, database schemas, state machines, REST/GraphQL API contracts, RBAC permission models, and deployment procedures. Crucially, an ambiguity-resolution Knowledge Base (KB) supplements the PRD with deterministic specifications for edge behaviors such as default pagination sizes, deletion semantics, and fallback logic, eliminating natural language ambiguities.

**2. Topologically Sorted DAG Evaluation Protocol with Prerequisite Gating**

To resolve the challenge of cascading test failures in tightly coupled enterprise systems, SaaSBench models the verification suite as a Directed Acyclic Graph $G=(V, E)$, where each node $v \in V$ represents an independently scored validation unit and each directed edge $e \in E$ denotes an explicit prerequisite dependency. Nodes execute sequential chains of executable primitives (e.g., HTTP requests, authenticated session establishment, database assertions, and LLM rubric judgments). When an upstream prerequisite fails, downstream nodes are marked as `Skipped dependency` rather than failed, isolating foundational infrastructure crashes from deep business logic assessments and preventing compounding penalties.

**3. Multi-Modal Hybrid Scoring across Six Orthogonal Engineering Dimensions**

To ensure faithful and balanced assessment across disparate software aspects, SaaSBench implements three complementary scoring mechanisms:
- **Binary Scoring**: Enforced on strict boundary requirements such as access control gating, token authentication, and security restrictions;
- **Weighted Scoring**: Allocated to multi-step CRUD workflows and pipeline operations that permit partial progress;
- **LLM-as-Judge Scoring**: Reserved exclusively for non-deterministic visual layout and presentation checks (e.g., frontend homepage layout), utilizing Claude Sonnet 4.5 at temperature = 0 under bounded rubrics.

All 5,370 validation nodes map exhaustively to six orthogonal engineering backbones: Deployment Availability (Deploy), Persistent Data Modeling (Data), API Protocol Consistency (API), Business Logic Correctness (Logic), Authentication & Authorization (AuthZ), and Engineering Quality (Quality).

**4. Systematic Trajectory Categorization and Failure Attribution**

To uncover why agents fail during end-to-end development, SaaSBench establishes a five-tier execution trajectory taxonomy (T1 through T5): ranging from disciplined end-to-end execution (T1), single-backbone bottlenecks (T2), and runnable but shallow business logic (T3), to superficially accessible but structurally broken systems (T4), and non-runnable or crashing stacks (T5). This attribution taxonomy enables researchers to diagnose whether agent breakdowns stem from deep business rule misunderstandings or foundational environment setup failures.

### A Worked Example
Taking the Community Forum task (Discourse seed) as a representative walkthrough:
1. **Input & Setup**: The agent ingests `/app/task.md` (detailing Ruby on Rails, PostgreSQL, and Ember frontend requirements) and `/app/knowledge_base.json`, autonomously executing environment setup, database migrations, and web server boot in the prebuilt container.
2. **Topological Execution**: The evaluation harness initiates the DAG, first probing `Deploy_ServiceHealthCheck`. Once passed, it verifies `Data_UserSchemaMigration` and `AuthZ_AdminBootstrap`.
3. **Dependency Protection**: If password hashing errors cause `AuthZ_Login` to fail, downstream nodes like `Logic_PostThreadCreation` and `Logic_TrustLevelPromotion` are marked as `Skipped dependency`. This pinpoints authentication as the true bottleneck while keeping logic metrics uncorrupted.
4. **Hybrid Scoring**: For visual validation, primitive P17 captures the rendered forum index and invokes the LLM Judge to evaluate layout coherence against a 1-6 rubric.

## Key Experimental Results

### Main Results
The authors evaluated eight premier language models (Claude Opus 4.7, DeepSeek V4 Pro, GLM 5.1, GPT-5.4, Gemini 3.1 Pro, Kimi K2.6, MiniMax M2.7, and Qwen 3.6 Plus) across two agent frameworks (OpenHands and Claude Code). Performance is reported via overall Pass@1, Node Coverage, and domain breakdown scores across Customer & Growth (CG), Productivity & Collaboration (PC), Commerce & Finance (CF), Data & Content Infrastructure (DCI), Security & Identity (SI), and Domain & Workflow Platforms (DW).

| Agent Framework | Model | Pass@1 (%) | Node Cov. (%) | CG | PC | CF | DCI | SI | DW |
|-----------------|-------|------------|---------------|-----|-----|-----|-----|-----|-----|
| OpenHands | Qwen 3.6 Plus | 4.09 | 5.85 | 4.19 | 3.42 | 2.10 | 2.43 | 3.70 | 9.38 |
| OpenHands | Kimi K2.6 | 8.36 | 8.94 | 5.78 | 6.97 | 2.60 | 5.79 | 17.45 | 14.88 |
| OpenHands | MiniMax M2.7 | 6.78 | 6.43 | 3.59 | 5.87 | 1.98 | 13.22 | 3.28 | 13.98 |
| OpenHands | GPT-5.4 | 7.44 | 8.83 | 7.63 | 2.23 | 0.98 | 6.34 | 14.25 | 15.96 |
| OpenHands | Gemini 3.1 Pro | 8.10 | 8.91 | 1.94 | 3.37 | 2.30 | 8.46 | 25.25 | 14.20 |
| OpenHands | DeepSeek V4 Pro | 10.97 | 10.55 | 4.29 | 9.97 | 4.35 | 10.37 | 21.93 | 20.60 |
| OpenHands | GLM 5.1 | 10.23 | 11.21 | 14.03 | 7.02 | 3.97 | 10.65 | 16.22 | 8.12 |
| OpenHands | Claude Opus 4.7 | 18.12 | 18.24 | 36.16 | 8.62 | 4.62 | 7.69 | 24.90 | 20.55 |
| Claude Code | Qwen 3.6 Plus | 5.95 | 6.10 | 6.85 | 7.12 | 2.92 | 6.48 | 0.53 | 10.39 |
| Claude Code | Kimi K2.6 | 9.70 | 9.70 | 4.49 | 9.90 | 0.48 | 10.51 | 22.07 | 14.38 |
| Claude Code | MiniMax M2.7 | 9.26 | 10.62 | 11.07 | 5.63 | 4.92 | 8.46 | 17.57 | 8.56 |
| Claude Code | GPT-5.4 | 10.62 | 9.81 | 11.90 | 4.17 | 2.40 | 14.50 | 20.62 | 11.41 |
| Claude Code | Gemini 3.1 Pro | 10.12 | 10.12 | 11.29 | 4.28 | 1.47 | 9.97 | 30.15 | 5.60 |
| Claude Code | DeepSeek V4 Pro | 13.19 | 12.13 | 15.96 | 8.98 | 4.48 | 12.78 | 22.90 | 14.16 |
| Claude Code | GLM 5.1 | 13.60 | 15.28 | 11.08 | 10.57 | 6.75 | 13.91 | 25.93 | 16.73 |
| Claude Code | Claude Opus 4.7 | **20.68** | **18.50** | 21.51 | 9.30 | 15.65 | 37.14 | 34.35 | 7.06 |

### Ablation Study across Engineering Dimensions
Fine-grained evaluation across the six orthogonal engineering capability backbones reveals pronounced discrepancies across system layers:

| Capability Backbone | Node Count | Total Score Share (%) | Best Score (Claude Opus 4.7 / Claude Code) | Representative Score Range | Primary Capability Bottleneck Characteristics |
|---------------------|------------|-----------------------|--------------------------------------------|----------------------------|------------------------------------------------|
| Deploy (Deployment) | 289 | 3.7% | 22.76 | 11.57 - 21.31 | Highest relative performance; basic container startup is manageable |
| Data (Modeling) | 854 | 11.0% | 14.57 | 5.97 - 12.88 | Moderate performance; handles simple tables but fails on migrations |
| API (Contracts) | 1,216 | 18.8% | 7.92 | 0.27 - 6.84 | Sharp drop; inconsistent route parameters, payload schemas, and status codes |
| Logic (Business) | 1,179 | 27.2% | 8.79 | 0.69 - 7.81 | Major bottleneck; fails complex state transitions and domain edge cases |
| AuthZ (Security) | 1,023 | 18.7% | 11.55 | 2.46 - 8.24 | Low-to-moderate; RBAC role checks and token validations often skipped |
| Quality (Presentation) | 809 | 20.6% | 2.66 | 0.54 - 3.59 | **Lowest overall**; UI rendering errors, missing assets, and unhandled errors |

### Key Findings
- **Enterprise-scale generation remains largely unsolved**: Even the strongest configuration (Claude Code with Claude Opus 4.7) attains only 20.68% Pass@1, while most models linger below 14%, confirming that end-to-end enterprise SaaS development is far beyond current agent capabilities.
- **Failures concentrate in early setup rather than deep logic**: Execution trajectory analysis demonstrates that 95.6% of capability units fail before reaching deep business logic (63.5% in crashing/unstable T5 stacks, and 32.1% in superficially reachable but hollow T4 systems). Only 3.8% of units reach the stage where business logic implementation is the primary bottleneck (T3).
- **Long-horizon token budgets do not guarantee success**: In OpenHands, MiniMax M2.7 used 279 steps and 24.4M tokens yet achieved only 6.78% Pass@1 due to repetitive debugging loops; conversely, GPT-5.4 halted after just 36 steps (1.4M tokens) with 7.44% Pass@1 due to premature convergence. Effective reason-act-observe loops matter far more than raw step budgets.
- **Tightly integrated IDE frameworks outperform generic agent loops**: Claude Code achieved an average Pass@1 of 11.64% across models compared to 9.26% for OpenHands, benefiting from superior context management, workspace tracking, and error diagnostics.

## Highlights & Insights
- **Transition from toy scripts to real enterprise engineering**: SaaSBench breaks away from synthetic single-file benchmarks by establishing an authentic full-stack testbed across 8 programming languages, 6 database engines, and 13 application frameworks.
- **Noise-free DAG evaluation with prerequisite gating**: By compiling tests into an explicit prerequisite DAG and skipping downstream checks upon foundational failures, SaaSBench eliminates catastrophic cascading false negatives in full-stack evaluation.
- **The "Integration over Logic" paradigm shift**: The benchmark provides concrete empirical proof that coding agents are bottlenecked not by writing isolated algorithms, but by multi-component integration, configuration management, and schema orchestration.

## Limitations & Future Work
- **Author-acknowledged limitations**: The benchmark currently evaluates 30 static tasks from scratch, which does not capture dynamic development realities such as distributed microservice architectures, extreme concurrency, or continuous requirement churn.
- **Independent observations**: SaaSBench employs a single-shot generation paradigm that lacks agile iterative feedback (e.g., incremental client reviews or interactive bug reports); furthermore, LLM-as-Judge evaluation of frontends remains focused on static visual layout rather than complex dynamic interactions.
- **Future directions**: Expanding SaaSBench to support agile multi-round feature evolution and providing agents with live browser automation and container diagnostic telemetry.

## Related Work & Insights
- **vs SWE-bench / SWE-bench Pro**: SWE-bench evaluates localized bug fixes and issue resolution within existing single-language repositories. SaaSBench evaluates from-scratch generation, full-stack orchestration, and live multi-container deployment across heterogeneous enterprise stacks.
- **vs NL2Repo-Bench / PRDBench / RepoGenesis**: Prior project-level benchmarks are confined to single-stack Python/Java projects or toy microservices. SaaSBench incorporates 8 languages, 6 databases, 4,363-line PRDs, and a dependency-aware DAG evaluation protocol that reflects true enterprise complexity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering enterprise SaaS generation benchmark featuring a rigorous dependency-aware DAG evaluation protocol.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 8 foundation models, 2 agent frameworks, 6 capability backbones, and detailed trajectory breakdowns.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured presentation with clear architectural diagrams and diagnostic empirical findings.
- Value: ⭐⭐⭐⭐⭐ Sets a rigorous new standard for diagnosing and guiding the development of autonomous software engineering agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SlopCodeBench: Benchmarking How Coding Agents Degrade Over Long-Horizon Iterative Tasks](slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative.md)
- [\[NeurIPS 2026\] MOSAIC-Bench: Measuring Compositional Vulnerability Induction in Coding Agents](mosaic-bench_measuring_compositional_vulnerability_induction_in_coding_agents.md)
- [\[NeurIPS 2026\] TACT: Mitigating Overthinking and Overacting in Coding Agents via Activation Steering](tact_mitigating_overthinking_and_overacting_in_coding_agents_via_activation_stee.md)
- [\[NeurIPS 2026\] Sandboxed Coding Agents are Competitive Omni-modal Task Solvers](https://en.papernotes.org/NeurIPS2026/code_intelligence/sandboxed_coding_agents_are_competitive_omni-modal_task_solvers/)
- [\[NeurIPS 2026\] SWE Atlas: Benchmarking Coding Agents Beyond Issue Resolution](swe_atlas_benchmarking_coding_agents_beyond_issue_resolution.md)

</div>

<!-- RELATED:END -->
