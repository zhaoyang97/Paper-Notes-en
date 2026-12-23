---
title: >-
  [Paper Note] Workspace-Bench 1.0: Benchmarking AI Agents on Workspace Tasks with Large-Scale File Dependencies
description: >-
  [NeurIPS 2026][Agent Benchmarking] To tackle the core challenges of heterogeneous file dependencies and version lineage in realistic office environments, this paper introduces Workspace-Bench, the first large-scale benchmark for Workspace Learning comprising 5 worker profiles, 74 file formats, 388 tasks, and 7,399 rubrics, exposing critical bottlenecks in existing top agents on cross-file and version reasoning.
tags:
  - "NeurIPS 2026"
  - "Agent Benchmarking"
  - "Workspace Learning"
  - "Large-Scale File Dependencies"
  - "Cross-File Reasoning"
  - "Lineage Tracing"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/workspace-bench_10_benchmarking_ai_agents_on_workspace_tasks_with_large-scale_fi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/workspace-bench_10_benchmarking_ai_agents_on_workspace_tasks_with_large-scale_fi/) for clean math rendering, diagrams, and cross-venue search.

# Workspace-Bench 1.0: Benchmarking AI Agents on Workspace Tasks with Large-Scale File Dependencies

**Conference**: NeurIPS 2026  
**arXiv**: [2605.03596](https://arxiv.org/abs/2605.03596)  
**OpenReview**: [https://openreview.net/forum?id=j6N0WCi7o1](https://openreview.net/forum?id=j6N0WCi7o1)  
**Code**: [https://github.com/OpenDataBox/Workspace-Bench](https://github.com/OpenDataBox/Workspace-Bench)  
**Area**: LLM Agent  
**Keywords**: Agent Benchmarking, Workspace Learning, Large-Scale File Dependencies, Cross-File Reasoning, Lineage Tracing  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/workspace-bench_10_benchmarking_ai_agents_on_workspace_tasks_with_large-scale_fi/](https://en.papernotes.org/NeurIPS2026/llm_agent/workspace-bench_10_benchmarking_ai_agents_on_workspace_tasks_with_large-scale_fi/)  

## TL;DR
To tackle the core challenges of heterogeneous file dependencies and version lineage in realistic office environments, this paper introduces Workspace-Bench, the first large-scale benchmark for Workspace Learning comprising 5 worker profiles, 74 file formats, 388 tasks, and 7,399 rubrics, exposing critical bottlenecks in existing top agents on cross-file and version reasoning.

## Background & Motivation
Recent rapid iterations in foundation models and agent execution harnesses have empowered AI agents with impressive proficiency in graphical user interface grounding and multi-turn tool invocation. However, when deployed into authentic corporate knowledge workflows and specialized business operations, agent scaling faces severe headwinds. Industry surveys indicate that nearly half of enterprises identify inference costs as their primary blocker, while on existing office benchmarks such as TheAgentCompany and OfficeBench, state-of-the-art agents achieve task completion rates of merely 24% to 47%. The fundamental limitation stems from the fact that existing benchmarks predominantly evaluate models on pre-packaged, isolated file sets or clean, single-style directory structures, treating inter-file synergies as incidental byproducts rather than an active exploration problem.

In realistic workplace workflows, the digital environments navigated by knowledge workers are far from pristine sandboxes; they represent intricate digital ecosystems accumulated across long organizational evolution. Information spans dozens of distinct file formats, lives across directory trees up to 8 levels deep, and is surrounded by historical revisions, obsolete drafts, and implicit cross-file associations connecting spreadsheets, slide decks, technical specifications, and team discussions. To draft an inter-departmental proposal or audit permissions, an agent must possess "Workspace Learning" capabilities—autonomously exploring relevant context across noisy directories, resolving version lineages, and consolidating dispersed evidence. Existing benchmarks leave a critical evaluation gap in testing this end-to-end relational discovery and dependency reasoning.

To bridge this evaluation void, this work sources authentic workflows from 154 enterprise task scenarios on ByteDance's Lark platform to build a benchmark featuring large-scale, relational file dependencies. **Core idea: by constructing realistic digital workspaces covering 5 professional roles, 74 heterogeneous file formats, and 20,476 interconnected artifacts, this benchmark introduces 388 file-dependency-driven tasks across 6 evaluation dimensions evaluated against 7,399 fine-grained rubrics to systematically quantify agents' Workspace Learning capabilities in cross-file retrieval, contextual reasoning, and version lineage tracing.**

## Method

### Overall Architecture
Workspace-Bench establishes a high-fidelity, process-aware end-to-end evaluation benchmark for autonomous agents. The system pipeline is structured into three core tiers: first, generating diverse directory hierarchies and populating cross-modal files with grounded derivations across 5 internet enterprise job roles; second, curating 388 authentic tasks annotated with minimal required dependency graphs and decomposing them into fine-grained binary assertion rubrics; and third, executing evaluations through a dual-parallel sandboxed runtime equipped with multi-strategy artifact extraction, a parallel BFS-based incremental environment rollback mechanism, and an Agent-as-a-Judge scoring engine.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Workspace Simulation Requirements<br/>5 Professional Personas + Real Workflows"] --> B["Top-Down Two-Stage Workspace Construction<br/>Directory Generation + Grounded Hybrid Population"]
    B --> C["Dependency-Driven Task & Rubric Curation<br/>388 Tasks + Explicit Dependency Graphs + 7,399 Rubrics"]
    C --> D["Dual Parallel Sandbox & Multi-Strategy Extraction<br/>Workspace/Task Parallelism + Path/Replica/Fuzzy Search"]
    D --> E["Parallel BFS Incremental Rollback<br/>Hash-Based Diffing & Sub-Second Reset"]
    E --> F["Process-Aware Multi-Metric Assessment<br/>Rubric Pass Rate / TCR / Dependency Graph F1"]
```

### Key Designs

**1. Top-Down Two-Stage Workspace Construction: Realistic Topologies and Heterogeneous Interconnections**
To move beyond the constraints of monolithic, clean sandboxes in prior benchmarks, this design constructs realistic workspaces tailored to five professional personas: Operations Manager, Logistics Manager, Product Manager, Backend Developer, and Researcher. The process first generates workflow-aligned directory trees up to 8 levels deep conditioned on persona profiles and injects structural noise such as historical revisions, redundant folders, and ambiguous naming. Next, a semantic crawler traverses the trees to collect authentic public resources (e.g., arXiv preprints, GitHub repositories, technical specifications, and spreadsheets), while LLMs synthesize grounded derivations such as discussion emails, design docs, and progress reports. Verified by domain experts for structural coherence, the resulting workspaces encompass 20,476 files (exceeding 20GB) across 74 distinct file formats (spreadsheets 37.5%, documents 35.3%, code and config 12.7%) with an average parent directory depth of 3.7, authentically capturing real-world multi-modal diversity and version history.

**2. Dependency-Driven Task and Rubric Curation: Fine-Grained Process-Aware Evaluability**
Recognizing that a single overall task success rate fails to diagnose intermediate failures (such as producing a plausible summary from an outdated revision), the benchmark curates 388 tasks from 154 real-world office scenarios and annotates each with a minimal necessary file dependency graph (averaging 4.7 essential files and 5.1 dependency edges). Rather than relying on simple exact string matching, an auxiliary agent pipeline combined with expert validation translates open-ended goals into an average of 19.1 verifiable binary assertion rubrics per task (7,399 total rubrics). These rubrics are categorized into Foundation criteria (25.0%, checking file naming conventions and designated paths), Result-oriented criteria (54.8%, verifying statistical calculation, cross-source inferences, and factual completeness), and Process-oriented criteria (20.2%, checking whether execution followed required dependency sequences), enabling simultaneous assessment of deliverable correctness and decision logic.

**3. Dual Parallel Sandbox Scheduling and Multi-Strategy Artifact Extraction: Throughput and Capture Recall**
Large-scale agent evaluation faces significant throughput bottlenecks and the risk of uncaptured output artifacts scattered across arbitrary workspace paths. The system deploys a dual parallel acceleration framework: workspace-level parallelism schedules tasks concurrently across the 5 independent persona environments (yielding a 5x throughput gain), while task-level parallelism provisions cloned replicas within a managed sandbox pool. Upon task completion, to capture outputs without relying on rigid paths, the framework implements a three-pronged extraction strategy: instruction-constrained explicit path declaration in the agent's response, centralized retrieval from an enforced global replica directory, and metadata-guided global fuzzy filename traversal. Deduplicating these streams guarantees complete artifact recall before judge evaluation.

**4. Parallel BFS Incremental Environment Rollback: Efficient Sub-Second State Restoration**
In a multi-task shared sandbox architecture, destroying and recloning full container images introduces severe I/O overhead and latency. To address this, the evaluation engine implements a parallel breadth-first search (BFS) incremental discrepancy rollback algorithm bounded by a concurrency parameter $\text{MaxP}$. The system maintains an untouched baseline snapshot $S_{Root}$ alongside the modified sandbox $M_{Root}$. Traversing level by level, the algorithm deletes extraneous nodes in $M_{Dir} \setminus S_{Dir}$, copies missing nodes from $S_{Dir} \setminus M_{Dir}$, and overwrites modified files whose binary hashes deviate from the baseline snapshot. Directories dynamically extend the BFS frontier into $NextLayer$. This design eliminates container rebuilding, achieving sub-second environment resets and high sandbox reuse efficiency.

## Key Experimental Results

### Main Results
Experiments were conducted on the balanced Workspace-Bench-Lite subset (100 representative tasks reducing evaluation cost by ~70%) across 4 agent harnesses (DeepAgent, Hermes, OpenClaw, Codex) paired with 7 foundation model backbones, using Seed-2.0-Lite as the standardized Agent-as-a-Judge backbone.

| Agent Harness | Backbone LLM | Easy Tasks (%) | Medium Tasks (%) | Hard Tasks (%) | Total Rubric Pass Rate (%) | Pass@70 Rate (%) |
|---|---|---|---|---|---|---|
| DeepAgent | GLM-5.1 | 59.2 | 61.9 | 60.5 | **61.0** | 45.0 |
| Hermes | GLM-5.1 | 73.9 | 57.3 | 52.1 | 57.7 | 40.0 |
| OpenClaw | GLM-5.1 | 65.7 | 56.3 | 56.3 | 57.5 | 46.0 |
| OpenClaw | Qwen-3.6-Plus | 62.0 | 59.6 | 46.3 | 55.6 | 42.0 |
| Codex | GLM-5.1 | 52.7 | 59.3 | 42.7 | 53.1 | 39.0 |
| Hermes | MiniMax-M2.7 | 58.4 | 53.9 | 48.2 | 52.6 | 37.0 |
| Hermes | Qwen-3.6-Plus | 51.8 | 50.4 | 51.3 | 50.9 | 36.0 |
| Hermes | Kimi-2.5 | 61.6 | 49.9 | 42.7 | 49.1 | 31.0 |
| Codex | GPT-5.4 | 42.9 | 51.5 | 43.4 | 47.7 | 28.0 |
| OpenClaw | GPT-5.4 | 50.6 | 52.2 | 37.6 | 47.1 | 33.0 |
| Codex | Kimi-2.5 | 58.0 | 53.5 | 30.9 | 46.9 | 30.0 |
| OpenClaw | Kimi-2.5 | 56.3 | 47.1 | 35.6 | 44.5 | 32.0 |
| Hermes | GPT-5.4 | 60.4 | 46.0 | 35.2 | 44.3 | 28.0 |
| DeepAgent | Gemini-3.1-Pro | 55.9 | 39.0 | 27.1 | 37.2 | 23.0 |
| DeepAgent | Grok-4.3 | 24.5 | 13.6 | 9.7 | 13.8 | 3.0 |
| **Human + Tools** | **Human Expert** | **83.1** | **80.5** | **79.2** | **80.7** | **85.0** |

### Ablation Study
Ablation and diagnostic analyses evaluate agent TCR@70 success across the six workspace capability dimensions and performance sensitivity to dependency graph edge density.

| Evaluation Dimension / Task Complexity | Edge Density Range | Average Rubric Pass Rate (%) | Core Capability Bottleneck (TCR@70 Analysis) |
|---|---|---|---|
| Low Edge Density | 0–2 edges (33.8% of tasks) | 51.4 | Workspace Exploration: ~48% (solid CLI navigation tools) |
| Moderate Edge Density | 3–5 edges (36.9% of tasks) | 46.0 | Result-Providing Files: ~42% (moderate multi-source consolidation) |
| High Edge Density | $\ge 6$ edges (29.4% of tasks) | 35.7 | Content Relations: ~35% (contextual reasoning collapse) |
| Heterogeneous File Understanding | 74 cross-format types | 33.2 | Format Parsing Bottleneck (drops to ~30% across configurations) |
| Lineage Tracing | Historical versioning | 31.8 | Temporal Lineage Deficit (frequently selects obsolete drafts, <25%) |

### Key Findings
- **Sharp Degradation on Hard Tasks and Dense Dependencies**: Across all agent setups, rubric pass rates drop monotonically from 51.4% on Easy tasks to 46.0% on Medium and 35.7% on Hard tasks. When dependency graphs contain 6 or more edges, performance deteriorates severely due to context decay and fragmented multi-file reasoning.
- **Heterogeneous Formats and Lineage Tracing Form Core Bottlenecks**: Among the six capability dimensions, agents demonstrate decent baseline proficiency in raw directory exploration and direct result-file retrieval, but consistently bottom out on Heterogeneous File Understanding and Lineage Tracing. Error analysis reveals that Missing Content and Reasoning Errors account for the vast majority of failures, whereas Format and Process errors are negligible.
- **Interaction Turns Do Not Guarantee Quality**: High turn counts and heavy token consumption do not translate into higher success. Configurations like Hermes + GLM-5.1 achieve superior inference efficiency (>55% pass rate with fewer than 30 turns and low token usage). Conversely, weaker backbones paired with DeepAgent or OpenClaw frequently enter pathological retry loops exceeding 50 turns and 600K tokens per task while stagnating below 40% accuracy.
- **Human Collaboration Sustains High Resilience**: Human experts using tool assistance achieve an average pass rate of 80.7% (sustaining 79.2% even on Hard tasks), exhibiting no precipitous drop-off with task complexity and highlighting humans' innate strength in discovering cross-file dependencies and temporal versioning.

## Highlights & Insights
- **From Isolated Document QA to Holistic Workspace Learning**: Breaking away from benchmarks that spoon-feed pre-selected files, this work pioneers realistic multi-persona workspaces containing 20,476 files, compelling agents to autonomously discover task-relevant data within messy organizational structures.
- **Fine-Grained Process-Aware Assertion System**: By equipping 388 tasks with minimal ground-truth dependency graphs and 7,399 binary assertion rubrics, the benchmark evaluates both final deliverable fidelity and intermediate dependency navigation.
- **Reusable Parallel Sandbox and Incremental BFS Rollback**: The dual-parallel execution engine paired with parallel BFS hash-diffing rollback provides an efficient, sub-second environment reset mechanism for scalable, long-horizon agent testing.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: The current benchmark focuses primarily on local relational file systems and document workflows, leaving real-time asynchronous IM message streams and live enterprise SaaS API interactions for future expansions.
- **Critical Assessment**: The evaluation relies on Seed-2.0-Lite under an Agent-as-a-Judge setup; while fine-grained assertions minimize subjectivity, evaluating highly complex multi-page reports may still introduce subtle model-specific evaluation biases. Furthermore, synthetic artifacts generated by LLMs during population may exhibit slight domain-specific stylistic homogeneity.
- **Future Directions**: Extending the environment to interactive multi-user collaborative platforms (such as real-time concurrent doc editing) and developing native topological graph memory layers within agent harnesses to track multi-file version lineage.

## Related Work & Insights
- **vs TheAgentCompany & OfficeBench**: While both simulate workplace and OS environments, their workspaces typically cover fewer than 10–20 file formats and feature uniform, single-persona folder structures where tasks often resolve within a single file. Workspace-Bench spans 74 formats, 5 personas, and explicit dependency graphs evaluating cross-file synergy and version lineage.
- **vs SWE-bench**: SWE-bench focuses specifically on software engineering repositories for issue resolution and unit testing. Workspace-Bench addresses general knowledge work environments encompassing documents, spreadsheets, slides, configurations, and scripts, emphasizing heterogeneous business logic alignment.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first benchmark dedicated to Workspace Learning and large-scale file dependencies, departing from isolated tool-use evaluation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 15 configurations across 4 harnesses and 7 models, featuring human baselines, 6 capability dimension ablations, efficiency metrics, and error categorization.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, comprehensive formalizations, and an insightful 5-stage conceptualization of Workspace Learning.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable testing ground and practical architectural guidance for transitioning autonomous agents from isolated demos to mission-critical workplace deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Political Neutrality as Balanced Approval: A Large-Scale Human Evaluation of AI Responses](https://en.papernotes.org/NeurIPS2026/llm_evaluation/political_neutrality_as_balanced_approval_a_large-scale_human_evaluation_of_ai_r/)
- [\[NeurIPS 2026\] WorldCoder-Bench: Benchmarking Physically Grounded 3D World Synthesis](../code_intelligence/worldcoder-bench_benchmarking_physically_grounded_3d_world_synthesis.md)
- [\[NeurIPS 2026\] Strategic Decision Support for AI Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/strategic_decision_support_for_ai_agents/)
- [\[NeurIPS 2026\] RamanBench: A Large-Scale Benchmark for Machine Learning on Raman Spectroscopy](../others/ramanbench_a_large-scale_benchmark_for_machine_learning_on_raman_spectroscopy.md)
- [\[NeurIPS 2026\] RT-J: Large-Scale Pretraining of Relational Transformers for Context-Efficient Predictions](https://en.papernotes.org/NeurIPS2026/graph_learning/rt_j_large_scale_pretraining_of_relational_transformers_for_context_eff/)

</div>

<!-- RELATED:END -->
