---
title: >-
  [Paper Note] RepoMirage: Probing Repository Context Reasoning in Code Agents with Perturbations
description: >-
  [NeurIPS 2026][llm_agent][Code Agents] Introduces RepoMirage to probe repository context reasoning in code agents via semantics-preserving perturbations and explicit structural tasks, revealing exploration drift and demonstrating gains from RepoAnchor scaffolding.
tags:
  - NeurIPS 2026
  - llm_agent
  - Code Agents
  - Repository Context Reasoning
  - Software Engineering
date: 2026-12-01
content_hash: 2605261770000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/repomirage_probing_repository_context_reasoning_in_code_agents_with_perturbation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/repomirage_probing_repository_context_reasoning_in_code_agents_with_perturbation/) for clean math rendering, diagrams, and cross-venue search.

# RepoMirage: Probing Repository Context Reasoning in Code Agents with Perturbations

**Conference**: NeurIPS 2026  
**arXiv**: [2605.26177](https://arxiv.org/abs/2605.26177)  
**Code**: [https://anonymous.4open.science/r/RepoMirage](https://anonymous.4open.science/r/RepoMirage)  
**Area**: LLM Agent  
**Keywords**: Code Agents, Repository Context Reasoning, Semantics-Preserving Perturbations, Exploration Drift, Structural Scaffolding  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/repomirage_probing_repository_context_reasoning_in_code_agents_with_perturbation/](https://en.papernotes.org/NeurIPS2026/llm_agent/repomirage_probing_repository_context_reasoning_in_code_agents_with_perturbation/)  

## TL;DR
This paper introduces RepoMirage, a two-stage perturbation-based benchmark built on SWE-Bench Verified that exposes code agents' reliance on localized cues rather than true repository context reasoning, and proposes RepoAnchor to alleviate the diagnosed exploration drift through structure-first scaffolding.

## Background & Motivation
Large language model (LLM) based code agents have made remarkable strides, advancing rapidly from function-level code generation to repository-level software engineering benchmarks such as SWE-Bench Verified. In real-world software maintenance, bug fixing and feature extension inherently require holistic cross-file reasoning: a defect surfaced in one module often stems from modified constraints or interface contracts located elsewhere, compelling developers to trace multi-hop call graphs, resolve configuration dependencies, and coordinate distributed edits. This fundamental ability to identify, navigate, and reason across dispersed task-relevant code entities in a codebase is termed repository context reasoning.

Despite surging leaderboard scores, current evaluations treat issue resolution primarily as an end-to-end task, measuring success solely by whether a generated patch passes predefined test cases. Upon examining the operational traces of frontier agents on SWE-Bench Verified, the authors uncovered an unexpectedly localized pattern: among instances resolved by GPT-5, 53.8% involved inspecting only a single file, and 88.0% involved at most three files; similarly, DeepSeek-V3.2 resolved over 55.7% of its successful instances within three inspected files. These observations suggest that high benchmark pass rates may largely capitalize on superficial shortcuts—such as high lexical overlap between issue descriptions and file names, explicit top-level import statements, and collocated constant definitions—rather than demonstrating deep cross-file reasoning.

Constructing an entirely new benchmark with heavier multi-file demands often introduces confounding factors, such as unfamiliar build environments or divergent task formulations, making it difficult to attribute failures accurately. To isolate context reasoning while preserving identical problem semantics and execution environments, this work adopts perturbation as a diagnostic tool. **Core idea: by applying semantics-preserving AST perturbations to mask localized surface cues, RepoMirage forces code agents into cross-file reasoning under RepoMirage-Perturb and RepoMirage-Extend, diagnosing a mechanistic bottleneck termed exploration drift and demonstrating that structure-first scaffolding via RepoAnchor substantially recovers reasoning capability.**

## Method

### Overall Architecture
RepoMirage is built upon SWE-Bench Verified and comprises two complementary evaluation stages along with a structure-first mitigation framework:
1. **RepoMirage-Perturb**: Retains original issue descriptions and test suites while applying three types of semantics-preserving AST perturbations via LibCST to eliminate direct local cues, forcing agents to inspect a broader repository context;
2. **RepoMirage-Extend**: Formulates four explicit task families by converting the structural bottlenecks introduced by perturbations into directly verifiable objectives;
3. **RepoAnchor**: Resolves the identified "exploration drift" failure mode by decoupling the agent trajectory into an exploratory structure-extraction stage (producing an `INSTRUCTION.md` artifact) and a structure-guided code-construction stage.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["SWE-Bench Verified Repositories & Instances"] --> B["Stage 1: Semantics-Preserving Codebase Perturbations<br/>LibCST AST transforms maintaining functional equivalence"]
    B --> C["Stage 2: Explicit Structural Reasoning Tasks<br/>Transforming perturbation bottlenecks into 4 verifiable tasks"]
    C --> D["Behavioral Diagnosis: Exploration Drift Analysis<br/>Transition probabilities quantify explore→edit bottlenecks"]
    D --> E["Stage 3: RepoAnchor Structure-First Scaffolding<br/>Decoupled workflow: exploration yields INSTRUCTION.md for editing"]
```

### Key Designs

**1. Semantics-Preserving Codebase Perturbations: Weakening Local Cues to Enforce Context Access**

To prevent code agents from relying on superficial textual shortcuts, the framework applies three types of AST-level perturbations using LibCST while strictly preserving program semantics. First, **Dependency-path indirection** intercepts direct absolute imports in target files and reroutes them through an auto-generated 4-layer proxy chain, removing direct module naming cues and requiring multi-hop dependency tracing. Second, **Runtime-target masking** renames the true target file and replaces its original location with a package-level wrapper directory whose `__init__.py` dynamically loads the renamed implementation, while placing superficially similar decoy files (with subtle logical inversions or shuffled aliases) nearby; this compels the agent to distinguish runtime execution reality from surface lexical plausibility. Third, **Local-value externalization** extracts local constant literals from target files into separate JSON resource files loaded and merged at runtime, breaking single-file self-containment and forcing the model to associate program logic with external definitions. All perturbed repositories are validated against official SWE-Bench PASS_TO_PASS and gold FAIL_TO_PASS test suites to ensure strict semantic fidelity and solvability.

**2. Explicit Structural Reasoning Tasks: Converting Implicit Bottlenecks into Measurable Goals**

Because end-to-end patch generation can mask intermediate reasoning failures due to test suite limitations or search heuristics, RepoMirage-Extend reformulates the perturbed codebases into four explicit task families:
- **Multi-File Issue Resolution**: Retains benchmark instances whose original gold patches span multiple files, evaluating whether agents can coordinate distributed edits across perturbed structures;
- **Proxy Chain Completion**: Randomly erases intermediate forwarding logic within the 4-layer proxy chain; the agent must trace upstream imports and downstream usages to restore the proxy file, verified deterministically by inspecting resolved runtime aliases;
- **Runtime Target Identification**: Conceals the wrapper's reference to the true runtime implementation file; the agent must inspect nearby decoy files, construct runtime probes, and restore the dynamic binding in `__init__.py`;
- **Missing-Constant Recovery**: Erases the keys of extracted key-value pairs in external JSON files while retaining values; the agent must analyze usage contexts (e.g., loop bounds, dictionary keys, arithmetic offsets) in the target file and reconstruct the dictionary mapping, verified against the ground-truth merged key-value store.

**3. Behavioral Diagnosis and Exploration Drift Quantification: Pinpointing Agent Bottlenecks**

To diagnose why agents fail under enhanced context demands, the paper parses shell commands from agent execution traces into three primary states: Explore (aggregating search and read actions), Edit, and Test. State transition probabilities are defined as:
$$p_{a\rightarrow b} = \frac{\#(a \rightarrow b)}{\sum_{s \in \mathcal{S}} \#(a \rightarrow s)}, \quad a, b \in \{\textit{explore}, \textit{edit}, \textit{test}\}$$
Analyzing these trajectories reveals that while the number of distinct accessed files and the proportion of pre-edit exploration steps both increase substantially under perturbation, $p_{\textit{explore} \rightarrow \textit{explore}}$ rises significantly while $p_{\textit{explore} \rightarrow \textit{edit}}$ drops sharply. This phenomenon is termed **exploration drift**: agents access a broader repository context upon encountering structural indirection, yet fail to consolidate these disparate observations into actionable architectural models, becoming paralyzed in circular exploration until their execution budget is exhausted.

**4. RepoAnchor Structure-First Scaffolding: Decoupling Exploration from Implementation**

Motivated by trajectory diagnoses and experiments showing that providing structural hints dramatically restores agent performance, the authors design RepoAnchor, a two-stage prototype workflow that decouples exploration from downstream problem-solving:
- **Stage 1 (Repository Localization & Structure Understanding)**: The agent is restricted to read-only exploration and runtime probing, strictly forbidden from modifying production code. Its sole objective is to summarize the inspected repository structure, active modules, runtime target bindings, and dependencies into an intermediate `INSTRUCTION.md` file;
- **Stage 2 (Structure-Guided Problem Solving)**: The downstream coding agent receives the task description alongside the generated `INSTRUCTION.md`, using this explicit structural scaffolding to directly target relevant source files, execute precise edits, and run regression tests. This physical separation prevents single-trajectory context overload and eliminates exploration drift.

## Key Experimental Results

### Main Results
All experiments were conducted using mini-swe-agent under the standard bash-only setting across 8 frontier models. The primary evaluation evaluates issue resolution rates (Resolved %) and average inspected files (Avg. #Files) on SWE-Bench Verified versus RepoMirage-Perturb.

| Model | SWE-Bench Resolved (%) | Perturb Resolved (%) | Relative Drop (%) | SWE-Bench Avg. Files | Perturb Avg. Files | Access Ratio |
|---|---|---|---|---|---|---|
| GPT-4.1 | 38.40 | 18.20 | -52.60% | 1.69 | 7.10 | 4.20× |
| GPT-5 | 65.00 | 49.00 | -24.61% | 2.83 | 7.04 | 2.49× |
| Gemini-3.1-Pro | 70.60 | 54.40 | -22.95% | 17.32 | 24.94 | 1.44× |
| Claude-Sonnet-4.6 | 75.20 | 63.20 | -15.96% | 2.20 | 6.76 | 3.07× |
| DeepSeek-V3.2 | 70.00 | 52.00 | -25.71% | 4.66 | 14.32 | 3.07× |
| MiniMax-M2.7 | 78.20 | 65.40 | -16.37% | 2.24 | 6.92 | 3.09× |
| Qwen3-Coder-Next | 69.20 | 42.60 | -38.44% | 4.66 | 26.90 | 5.77× |
| Qwen3.6-35B-A3B | 67.80 | 53.40 | -21.24% | 2.52 | 11.90 | 4.72× |
| **All-Model Average** | **66.80** | **49.78** | **-27.00%** | **4.77** | **13.24** | **3.49×** |

On RepoMirage-Extend, where context reasoning is directly tested across four explicit task categories, frontier model performance drops drastically from 66.80% to 25.25%:

| Model | Multi-File (%) | Proxy Chain (%) | Runtime Target (%) | Missing Const. (%) | Average Success (%) |
|---|---|---|---|---|---|
| GPT-4.1 | 2.86 | 4.17 | 3.52 | 2.78 | 3.40 |
| GPT-5 | 25.71 | 11.11 | 35.92 | 36.80 | 27.60 |
| Gemini-3.1-Pro | 14.29 | 22.22 | 43.66 | 71.53 | 41.40 |
| Claude-Sonnet-4.6 | 15.71 | 36.81 | 30.28 | 23.61 | 28.20 |
| DeepSeek-V3.2 | 20.00 | 11.80 | 59.86 | 57.64 | 39.80 |
| MiniMax-M2.7 | 22.86 | 7.64 | 26.76 | 6.25 | 14.80 |
| Qwen3-Coder-Next | 17.14 | 29.17 | 7.04 | 34.03 | 22.60 |
| Qwen3.6-35B-A3B | 24.29 | 14.58 | 19.01 | 38.89 | 24.20 |
| **Task Average** | **17.86** | **17.19** | **28.26** | **33.94** | **25.25** |

### Ablation & Intervention Analysis
To verify that structural bottlenecks are the root cause and that explicit scaffolding mitigates the deficit, the authors evaluated the effect of prepending structural hints (+ Structural Hints) on RepoMirage-Extend:

| Configuration | Multi-File | Proxy Chain | Runtime Target | Missing Const. | Average Success (%) | Note |
|---|---|---|---|---|---|---|
| GPT-5 (Baseline) | 25.71 | 11.11 | 35.92 | 36.80 | 27.60 | Standard RepoMirage-Extend |
| GPT-5 + Hints | 28.57 | 81.94 | 60.56 | 61.81 | **62.60** | + Global structural prior hints |
| DeepSeek-V3.2 (Baseline) | 20.00 | 11.80 | 59.86 | 57.64 | 39.80 | Standard RepoMirage-Extend |
| DeepSeek-V3.2 + Hints | 24.29 | 86.11 | 84.51 | 85.42 | **76.80** | + Global structural prior hints |

### Key Findings
- **Complementary Perturbation Dimensions**: Individual ablation of each perturbation strategy (Fig. 3) confirms that dependency indirection, runtime-target masking, and constant externalization all independently degrade accuracy; combining all three achieves the lowest success rates, demonstrating that each targets orthogonal aspects of repository context reasoning.
- **Task Difficulty Gradient**: Proxy Chain Completion emerges as the most difficult task (17.19% mean accuracy), underscoring that multi-hop symbolic dependency resolution is a major blind spot for LLMs. Multi-File issue resolution is similarly suppressed (17.86%), showing the severe difficulty of coordinating distributed edits under weakened local cues.
- **Empirical Evidence of Exploration Drift**: Transition heatmaps reveal that performance decline does not stem from a failure to search, but rather from getting trapped in circular $explore \rightarrow explore$ steps, failing to translate broadened exploration into concrete edits ($explore \rightarrow edit$).
- **General Effectiveness of RepoAnchor**: Decoupling exploration into an explicit `INSTRUCTION.md` structural scaffolding yields consistent performance gains across all evaluated models and tasks, with Multi-File improvements exceeding even those provided by oracle structural hints.

## Highlights & Insights
- **Controlled Perturbation as a Diagnostic Probe**: Utilizing LibCST syntax tree rewriting guarantees rigorous semantic and functional equivalence (validated by PASS_TO_PASS and FAIL_TO_PASS suites) while stripping away superficial local shortcuts, establishing a principled methodology for isolating true reasoning from heuristic pattern-matching.
- **Uncovering Exploration Drift**: Proves that expanding context windows and file-search budgets does not automatically confer repository-level intelligence. In fact, inspecting 3× to 5× more files without structured synthesis frequently degrades decision-making into exploratory paralysis.
- **Actionable Architectural Guidance**: RepoAnchor demonstrates that separating unconstrained exploration from downstream code construction through an explicit structural intermediate (`INSTRUCTION.md`) offers an effective, low-overhead blueprint for next-generation software engineering agents.

## Limitations & Future Work
- **Ecosystem Scope**: The benchmark currently focuses exclusively on Python repositories where AST manipulation (via LibCST) and dynamic module loading are readily manageable; extending the perturbation suite to statically typed languages with multi-step build systems (e.g., C/C++, Rust, Java) remains unaddressed.
- **Task Paradigm Diversity**: The derived tasks primarily maintain a bug-fixing and puzzle-completion framing; future iterations could encompass code review, repository-level test generation, architectural refactoring, and long-horizon feature additions.
- **Error Propagation in Two-Stage Workflows**: RepoAnchor's second-stage solver relies heavily on the fidelity of the `INSTRUCTION.md` produced during stage one; hallucinated or incomplete structural summaries risk misleading downstream edits, indicating a need for iterative bidirectional verification loops.

## Related Work & Insights
- **vs. SWE-Bench / SWE-Bench Verified**: Existing benchmarks measure end-to-end task completion on raw repositories where many issues can be resolved via single-file edits using local keywords; RepoMirage introduces targeted perturbations to decouple and expose the latent repository context reasoning bottleneck.
- **vs. CodeCrash / ReCode / Adversarial Code Transformations**: Traditional perturbation works apply surface transformations (e.g., variable renaming, dead code injection) to test syntax robustness; RepoMirage specifically alters codebase topological organization to diagnose multi-file reasoning capabilities.
- **vs. Agentless / SWE-agent**: While recent agent frameworks focus on optimizing single-trajectory command prompts and file-viewing tools, RepoMirage demonstrates that monolithic agent loops inevitably suffer from exploration drift, proving the necessity of structure-first scaffolding such as RepoAnchor.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering application of semantics-preserving AST perturbations to isolate and evaluate repository context reasoning in code agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 8 frontier proprietary and open-source models, paired with fine-grained trajectory transition analysis and proactive mitigation.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly coherent exposition, rigorous formalization of trajectory metrics, and clear alignment between empirical findings and architectural solutions.
- Value: ⭐⭐⭐⭐⭐ Exposes a critical illusion in current SE benchmark scores and provides a proven structure-first paradigm for the engineering of future code agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] MoCA-Agent: A Market-of-Claims Code Agent for Financial and Numerical Reasoning](https://en.papernotes.org/EMNLP2026/llm_agent/moca_agent_a_market_of_claims_code_agent_for_financial_and_numerical_reasoning/)
- [\[NeurIPS 2026\] Toward Interactive Understanding of Code APIs](https://en.papernotes.org/NeurIPS2026/llm_agent/toward_interactive_understanding_of_code_apis/)
- [\[NeurIPS 2026\] From History to State: Constant-Context Skill Learning for LLM Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/from_history_to_state_constant-context_skill_learning_for_llm_agents/)
- [\[NeurIPS 2026\] 3DCodeBench: Benchmarking Agentic Procedural 3D Modeling Via Code](3dcodebench_benchmarking_agentic_procedural_3d_modeling_via_code.md)
- [\[NeurIPS 2026\] Toward Executable Multi-framework Front-end Code Generation with Self-Correction](https://en.papernotes.org/NeurIPS2026/llm_agent/toward_executable_multi_framework_front_end_code_generation_with_self_corr/)

</div>

<!-- RELATED:END -->
