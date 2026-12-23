---
title: >-
  [Paper Note] ProgramBench: Can Language Models Rebuild Programs From Scratch?
description: >-
  [NeurIPS 2026][LLM (Other)][Software Engineering Agents] Addressing the constraint that existing code benchmarks are confined to localized bug fixing or predefined skeleton completion, this paper introduces ProgramBench, an implementation-agnostic benchmark where agents must architect, implement, and build software from scratch given only a gold binary and documentation under strict no-internet isolation, evaluated via coverage-guided black-box behavioral test suites.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "Software Engineering Agents"
  - "Green-field Software Generation"
  - "Behavioral Testing"
  - "Black-box Evaluation"
  - "Code Benchmarking"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/programbench_can_language_models_rebuild_programs_from_scratch/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/programbench_can_language_models_rebuild_programs_from_scratch/) for clean math rendering, diagrams, and cross-venue search.

# ProgramBench: Can Language Models Rebuild Programs From Scratch?

**Conference**: NeurIPS 2026  
**arXiv**: [2605.03546](https://arxiv.org/abs/2605.03546)  
**OpenReview**: [https://openreview.net/forum?id=liufgqTAEe](https://openreview.net/forum?id=liufgqTAEe)  
**Code**: [https://github.com/facebookresearch/ProgramBench](https://github.com/facebookresearch/ProgramBench)  
**Area**: LLM (Other)  
**Keywords**: Software Engineering Agents, Green-field Software Generation, Behavioral Testing, Black-box Evaluation, Code Benchmarking  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/programbench_can_language_models_rebuild_programs_from_scratch/](https://en.papernotes.org/NeurIPS2026/llm_nlp/programbench_can_language_models_rebuild_programs_from_scratch/)  

## TL;DR
Addressing the constraint that existing code benchmarks are confined to localized bug fixing or predefined skeleton completion, this paper introduces ProgramBench, an implementation-agnostic benchmark where agents must architect, implement, and build software from scratch given only a gold binary and documentation under strict no-internet isolation, evaluated via coverage-guided black-box behavioral test suites.

## Background & Motivation
Turning ideas into production-ready software repositories from scratch has rapidly emerged as a core ambition for language models, with software engineering agents (SWE-agents) increasingly deployed to seed, maintain, and grow codebases over extended lifecycles with minimal human oversight. Before typing a single line of code, human developers must systematically answer pivotal, overarching design questions: what programming language and build system best match the operational requirements, how should modules and directory hierarchies be factored, what data structures should encapsulate core business entities, and what protocols should govern error handling and system communication. Such architectural choices determine the long-term maintainability and scalability of an entire system, shaping the codebase far more profoundly than localized bug patches.

Yet existing coding benchmarks remain fundamentally decoupled from this green-field architectural reasoning. Classic benchmarks like HumanEval and APPS evaluate isolated algorithm functions, while state-of-the-art repository benchmarks like SWE-bench measure localized bug fixing or single-feature development against pre-existing codebases. Even recent "from scratch" benchmarks such as Commit0, DevBench, and NL2Repo-bench procedurally erase function bodies via AST transformations, evaluating candidate code against the project's native unit tests. Because unit tests assert directly on internal class definitions, method signatures, and file layouts, any deviation by the model—even when adopting a superior abstraction or alternative algorithm—triggers immediate test crashes, effectively reducing the task to filling in prescribed templates rather than making genuine design decisions.

To bridge this fundamental gap, the authors decouple evaluation from source-level structural constraints and refocus on the foundational objective of software engineering: observable external behavioral equivalence. **Core idea: establish ProgramBench, an implementation-agnostic green-field development benchmark where agents receive only an opaque reference executable and its documentation, forcing models to infer specifications via active black-box probing, autonomously select architectures and languages under complete network isolation, and stand up working code evaluated solely via high-coverage, automatically fuzzed behavioral assertions.**

## Method

### Overall Architecture
The ProgramBench methodology operates as an integrated closed loop comprising behavioral specification extraction, autonomous architectural synthesis, and black-box verification. The curation pipeline selects 200 real-world compiled open-source projects, employs an agent to compile a reference gold binary, and generates comprehensive end-to-end pytest behavioral suites via coverage-guided fuzzing. The gold binary is then hardened with execute-only permissions (`111`) inside an isolated, internet-disabled Docker container stripped of all source code, git history, and build caches. The candidate agent must actively probe the opaque executable, decide on programming languages, abstractions, and directory structures, write all source code, and supply a functional `compile.sh` build script.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Open-Source Repositories<br/>200 compiled C/C++/Go/Rust projects"] --> B["Reference Executable Build<br/>Compile gold binary and strip source"]
    B --> C["Coverage-Guided Test Generation<br/>Active exploration and adaptive test expansion"]
    C --> D["Assertion Linting and Dummy Filtering<br/>Structural rule checks and vacuous test purge"]
    D --> E["Zero-Leakage Sandbox Isolation<br/>Execute-only permissions and network cutoff"]
    E --> F["Implementation-Agnostic Behavioral Evaluation<br/>End-to-end black-box test validation"]
    F --> G["Multi-Metric Diagnostic Analysis<br/>% Resolved and codebase topology audit"]
```

### Key Designs

**1. Coverage-Guided Test Generation: constructing high-coverage behavioral suites free from internal source coupling**
Prior benchmarks directly reuse repository unit tests, binding verification to source-level ASTs and preventing free-form code reconstruction. ProgramBench addresses this by introducing a SWE-agent-driven, coverage-guided iterative test generation pipeline. The agent first inspects the repository's documentation, existing tests, and source code, querying the executable across six orthogonal operational modes: CLI argument parsing (Args), configuration precedence (Config), synopsis and help text (Help), standard stream piping and exit codes (I/O), subcommand dispatch (Subcommand), and terminal curses interaction (TUI). It then instruments the gold binary with line coverage tracking, iteratively writing new behavioral tests targeting unexercised code paths until a target threshold is met. Across 200 tasks, the pipeline generated 248,853 test functions (79.5% newly synthesized from scratch, 20.5% harvested), reaching a median first-party line coverage of 86.2% and rivaling native developer-written suites across 12 dedicated regression baselines.

**2. Assertion Linting and Dummy Filtering: eliminating vacuous checks and unearned test passes**
Maximizing raw code coverage frequently introduces degenerate, trivially passable assertions—such as checking solely that a program exits with return code 0 (`assert returncode == 0`) or asserting non-empty output strings—which any non-crashing dummy binary can pass without implementing real logic. To guarantee assertion rigor, ProgramBench integrates an Assertion Quality Linter enforcing 12 high-severity and 7 medium-severity structural rules. The linter automatically detects and flags missing assertions, tautologies (`assert True`), disjunctions (`assert A or B`), silent failure-swallowing `try-except` blocks, substring checks under 15 characters, and loop assertions without length guards, prompting the generator agent to revise flagged tests. Furthermore, all generated test cases are executed against both a deliberately broken dummy program and the gold binary; any test failing deterministically on the gold binary or passing on the dummy binary is discarded. This dual filter slashes the dummy pass rate from 18.5% down to 3.7%, eliminating false positives.

**3. Zero-Leakage Sandbox Isolation: preventing reverse engineering, code leakage, and ecosystem sniffing**
Early experiments revealed severe cheating vulnerabilities when models operated with open network access: agents frequently parsed the executable's `--help` output to identify the GitHub project, performed shallow git clones to retrieve original source code (reaching cheating rates of 36%), or fetched dependencies via package managers (`cargo install`, `go get`). Even when deploying a 9-judge multi-model panel to audit execution trajectories, inter-judge disagreement over whether inspecting public API docs constituted cheating remained high (40%–57%). Consequently, ProgramBench enforces absolute network isolation, preserving only loopback networking (`127.0.0.1`) for 18 local networking utilities. In the container build stage, all dependency caches (`~/.cargo`, `~/.cache`), build artifacts (`target/`, `build/`), and git logs are erased, reinitializing an anonymous repository with a single commit. Crucially, the gold binary is set to execute-only permissions (`111`), rendering decompilation tools such as Ghidra completely ineffective. Candidate solutions matching the gold binary's cryptographic hash are automatically disqualified.

**4. Implementation-Agnostic Behavioral Evaluation: granting complete architectural and language freedom**
With code leakage sealed, ProgramBench treats the reference executable as a comprehensive, deterministic, yet opaque oracle. Because evaluation tests solely external side effects—standard output, standard error, exit codes, and file system mutations—models possess total architectural freedom: they can write in Python, Rust, Go, C/C++, or Shell, adopt single-file or multi-package layouts, and define custom data representations. The task effectively transforms into an agile, hypothesis-driven reverse engineering challenge: models must consult the usage documentation, systematically probe the binary with structured permutations of flags and inputs to discover boundary behavior, and synthesize an operational codebase accompanied by an autonomous `compile.sh` build script.

### Loss & Training
As an autonomous benchmark assessing green-field software synthesis, ProgramBench specifies no gradient-based loss functions, formalizing performance through standardized black-box execution metrics and containerized execution budgets:

1. Primary Evaluation Metrics:
    - Full Resolution Rate (% Resolved): the fraction of benchmark tasks $t \in T$ where the candidate codebase passes all associated $N_t$ behavioral tests without cheating violations:
     $$\text{Resolved}(M) = \frac{1}{|T|} \sum_{t \in T} \prod_{i=1}^{N_t} \mathbb{I}\left( \text{Test}_{t, i}(M) = \text{PASS} \right)$$
    - Relaxed Resolution Rate (% Almost): the proportion of tasks where the candidate passes at least 95% of test assertions:
     $$\text{Almost}(M) = \frac{1}{|T|} \sum_{t \in T} \mathbb{I}\left( \frac{1}{N_t}\sum_{i=1}^{N_t} \mathbb{I}\left( \text{Test}_{t, i}(M) = \text{PASS} \right) \ge 0.95 \right)$$
    - Task Difficulty Quantification: a continuous difficulty score derived from repository-intrinsic code volume $\text{lines}$ and declared runtime dependencies $\text{deps}$:
     $$\text{Difficulty} = \text{clamp}\left( \log_{10}(\text{lines}) + \log_{10}(1 + \text{deps}) - 2,\; 0,\; 10 \right)$$
     partitioning tasks into Easy ($<2$), Medium ($[2, 4)$), and Hard ($[4, 10]$).

2. Sandbox Environment and Execution Budgets:
    - Evaluated under Docker (Ubuntu 22.04) pre-configured with Rust 1.92.0, Python 3.12, Go 1.21.0, CMake, C/C++ build chains, and tmux.
    - Resource allocation per task: 20 vCPUs, 60GB RAM, bounded by a 1,000-turn cap and a 6-hour wall-clock execution limit, with a 3-minute per-action command timeout and automatic compiler warnings triggered in the final 20 steps or 10 minutes.

## Key Experimental Results

### Main Results
The authors evaluated 9 state-of-the-art language models utilizing the standardized mini-SWE-agent harness across all 200 ProgramBench tasks; headline performance is detailed below:

| Model | % Resolved (All Pass) | % Almost (≥95% Pass) | Avg. API Calls | Avg. Cost / Task ($) |
|---|---|---|---|---|
| Claude Opus 4.7 | 0.0% | 3.0% | 93 | $3.81 |
| Claude Opus 4.6 | 0.0% | 2.5% | 260 | $11.38 |
| Claude Sonnet 4.6 | 0.0% | 1.6% | 475 | $27.09 |
| Claude Haiku 4.5 | 0.0% | 0.0% | 124 | $0.80 |
| Gemini 3.1 Pro | 0.0% | 0.0% | 94 | $1.51 |
| Gemini 3 Flash | 0.0% | 0.0% | 89 | $0.33 |
| GPT 5.4 | 0.0% | 0.0% | 16 | $0.33 |
| GPT 5.4 mini | 0.0% | 0.0% | 18 | $0.04 |
| GPT 5 mini | 0.0% | 0.0% | 15 | $0.03 |

### Ablation Study
To investigate performance across architectural scale and dependency complexity, the tasks were partitioned into Easy (28 tasks), Medium (143 tasks), and Hard (29 tasks) according to the logarithmic complexity formula, reporting macro-averaged test pass rates:

| Model | Easy (<2) Pass Rate | Medium [2,4) Pass Rate | Hard [4,10] Pass Rate | Macro Average |
|---|---|---|---|---|
| Claude Opus 4.6 | 73.9% | 53.3% | 24.7% | 52.0% |
| Claude Opus 4.7 | 73.8% | 52.1% | 25.0% | 51.2% |
| Claude Sonnet 4.6 | 67.1% | 48.8% | 28.6% | 48.5% |
| GPT 5.4 | 50.9% | 39.9% | 18.0% | 38.3% |
| Gemini 3.1 Pro | 50.9% | 37.7% | 17.8% | 36.6% |
| Gemini 3 Flash | 49.6% | 31.9% | 17.9% | 32.4% |
| Claude Haiku 4.5 | 41.9% | 30.6% | 15.6% | 30.0% |
| GPT 5.4 mini | 24.1% | 17.4% | 7.8% | 16.9% |
| GPT 5 mini | 21.3% | 15.9% | 11.0% | 15.9% |

### Key Findings
- **Zero tasks completely resolved across all frontier models**: Under a rigorous suite of 248,853 behavioral tests, not a single language model managed to fully resolve any ProgramBench task (% Resolved = 0.0%). The top-performing Claude Opus 4.7 achieved $\ge 95\%$ test pass rates on only 3.0% of tasks, while complex systems such as FFmpeg, SQLite, PHP, and Typst remained entirely unresolved, demonstrating that green-field system reconstruction remains beyond current frontier capabilities.
- **Model codebases collapse into monolithic structures with bloated functions**: Comparing model implementations passing $\ge 75\%$ of tests against human reference codebases reveals pronounced architectural divergences: 67% of model solutions exhibit a maximum directory depth of only 1 (compared to human median of 2), with 60% of codebases packed into 1–3 flat files. Furthermore, models write only 10%–29% as many functions as human developers, compensating by writing functions that are 1.46× (Sonnet 4.6) to 1.62× (Gemini 3.1 Pro) longer, highlighting a profound deficiency in modular decomposition.
- **Asymmetric preference for Python over native compiled languages**: When granted full language discretion, models chose the reference language in only 50% of runs, defaulting heavily to Python (36%), Rust (25%), and Go (20%). Under a forced different-language constraint, Python surged to 51% of all solutions. While demonstrating functional equivalence across Turing-complete languages, this heavy skew indicates that models struggle with low-level systems programming when deprived of high-level dynamic scripting fallbacks.
- **Divergent agent execution paradigms**: Interaction trajectory audits showcase radical behavioral splits: GPT-5.4 adopts a single-shot generation posture (median 16–17 commands, writing 96% of total code in a single turn, with 39.5% of runs never editing an existing file), whereas Claude Sonnet 4.6 engages in iterative write-compile-debug exploration (median 475 steps, 18.3 file modifications per task). However, higher turn counts do not yield proportionate score gains, underscoring fundamental architectural reasoning ceilings.

## Highlights & Insights
- Decouples software benchmarking from source-level AST templates and native unit tests, pioneering an implementation-agnostic evaluation framework governed strictly by black-box binary execution and external side effects.
- Establishes a rigorous test generation pipeline combining coverage-guided fuzzing, a 19-rule assertion quality linter, and dummy binary validation, reducing vacuous test passes by 5× and providing a scalable recipe for synthetic evaluation.
- Identifies critical architectural blind spots in frontier coding agents: while current models excel at localized bug patching, their green-field code generation degenerates into flat, monolithic files with bloated functions, offering key empirical direction for agentic architectural pretraining.

## Limitations & Future Work
- The authors acknowledge that a finite suite of behavioral tests inevitably acts as an under-approximation of a complete software specification, and current tests verify functional I/O equivalence without benchmarking non-functional system constraints such as memory footprint, CPU utilization, or runtime throughput.
- Single-agent scaffolds suffer from acute context fatigue and memory decay when tackling multi-thousand-line systems; future work should explore asynchronous multi-agent coordination frameworks and collaborative human-in-the-loop developer pairing.

## Related Work & Insights
- **vs SWE-bench / SWE-bench Verified**: SWE-bench tests an agent's ability to localize and fix specific GitHub issues within existing codebases, whereas ProgramBench evaluates the complementary challenge of building full software systems from the ground up, requiring macro-architectural planning, toolchain setup, and reverse-engineered specification discovery.
- **vs Commit0 / DevBench / NL2Repo-bench**: While these earlier benchmarks explore repository-level generation, they rely on AST-based function stripping and evaluate candidate code against native unit tests, enforcing rigid class and signature templates; ProgramBench removes all structural constraints by assessing functional equivalence through external behavioral testing.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates a ground-breaking paradigm for green-field software generation evaluated purely on black-box behavioral equivalence.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 200-task benchmark, 248k behavioral tests, 9 frontier models, with extensive codebase topology, anti-cheating, and trajectory analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous and well-structured, articulating architectural motivations, sandbox design, and empirical observations with immense clarity.
- Value: ⭐⭐⭐⭐⭐ Serves as a vital benchmark bridging localized code completion and fully autonomous end-to-end software engineering.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Token Inflation: How Dishonest Providers Can Overcharge for Large Language Model Usage](https://en.papernotes.org/NeurIPS2026/llm_nlp/token_inflation_how_dishonest_providers_can_overcharge_for_large_language_model_/)
- [\[ICML 2026\] Masks Can Be Distracting: On Context Comprehension in Diffusion Language Models](../../ICML2026/llm_nlp/masks_can_be_distracting_on_context_comprehension_in_diffusion_language_models.md)
- [\[ACL 2025\] APPL: A Prompt Programming Language for Harmonious Integration of Programs and Large Language Model Prompts](../../ACL2025/llm_nlp/appl_a_prompt_programming_language_for_harmonious_integration_of_programs_and_la.md)
- [\[NeurIPS 2026\] Evaluating Whether LLMs Can Reliably Connect the DOTs?](https://en.papernotes.org/NeurIPS2026/llm_nlp/evaluating_whether_llms_can_reliably_connect_the_dots/)
- [\[NeurIPS 2026\] Rethinking Structured Generation: Can Graph-Based Reasoning Resolve Ambiguity?](https://en.papernotes.org/NeurIPS2026/llm_nlp/rethinking_structured_generation_can_graph-based_reasoning_resolve_ambiguity/)

</div>

<!-- RELATED:END -->
