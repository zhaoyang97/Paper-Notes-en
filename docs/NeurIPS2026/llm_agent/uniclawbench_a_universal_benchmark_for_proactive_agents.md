---
title: 'UniClawBench: A Universal Benchmark for Proactive Agents on Real-World Tasks'
categories:
- paper_notes
tags:
- LLM Agent
- Benchmark
- Proactive Agent
- Tool Use
description: '[NeurIPS 2026][LLM Agent][Agent Evaluation] Addressing the limitations
  of existing agent benchmarks that rely on static sandbox environments, lack multi-turn
  closed-loop interaction, and obscure failure causes behind application scenarios,
  UniClawBench introduces the first dynamic real-world benchmark across five foundational
  capabilities, leveraging a three-role information firewall and step-by-step completion
  checkpoints.'
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/uniclawbench_a_universal_benchmark_for_proactive_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/uniclawbench_a_universal_benchmark_for_proactive_agents/) for clean math rendering, diagrams, and cross-venue search.

# UniClawBench: A Universal Benchmark for Proactive Agents on Real-World Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2607.08768](https://arxiv.org/abs/2607.08768)  
**Code**: [https://github.com/HKU-MMLab/UniClawBench](https://github.com/HKU-MMLab/UniClawBench)  
**Area**: Others  
**Keywords**: Agent Evaluation, Proactive Agent, Closed-Loop Evaluation, Real-World Benchmark, Multi-Turn Interaction  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/uniclawbench_a_universal_benchmark_for_proactive_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/uniclawbench_a_universal_benchmark_for_proactive_agents/)  

## TL;DR
Addressing the limitations of existing agent benchmarks that rely on static sandbox environments, lack multi-turn closed-loop interaction, and obscure failure causes behind application scenarios, UniClawBench introduces the first dynamic real-world benchmark across five foundational capabilities, leveraging a three-role information firewall and step-by-step completion checkpoints.

## Background & Motivation
The rapid advancement of large language models and multimodal foundation models has spurred the development of proactive agents (e.g., OpenClaw, Nanobot). These agents transcend simple single-turn conversational assistants by directly operating web browsers, terminal environments, and desktop graphical user interfaces, functioning as 24/7 digital coworkers across everyday personal and professional workflows. However, systematically and reliably measuring their genuine operational capabilities in unpredictable real-world environments remains a critical and urgent challenge.

Existing agent benchmarks suffer from three fundamental structural bottlenecks. First, conventional benchmarks (such as WebArena and OSWorld) predominantly operate within sandboxed website mirrors or offline virtual machine snapshots, creating a substantial performance discrepancy compared to open-ended, live web environments. Second, they overwhelmingly adhere to a single-turn evaluation paradigm, ignoring the inherently iterative, closed-loop feedback loop where real users inspect intermediate artifacts and issue course corrections. Most importantly, previous benchmarks categorize tasks by application scenarios (such as "office" or "research"), conflating multiple heterogeneous capabilities into broad buckets and preventing researchers from diagnosing whether a failure originates from visual perception, long-context tracking, or tool invocation.

Constructing a closed-loop evaluation framework within live environments introduces two severe technical hurdles: the absence of static ground-truth answers due to real-time dynamics (e.g., fluctuating e-commerce prices), and the dilemma between providing natural multi-turn user guidance and avoiding benchmark contamination. Specifically, if an automated user simulator is exposed to the ground truth or underlying grading criteria to guide the agent, it risks leaking privileged hints and solution trajectories to the evaluated model. **Core idea: UniClawBench establishes the first capability-driven benchmark for proactive agents in dynamic real-world environments across five foundational capabilities (Skill Usage, Exploration, Long Context, Multimodal, and Cross Platform), employing a three-role closed-loop architecture (Executor, Supervisor, and User Simulator) with an information firewall and fine-grained checkpoint rubrics to achieve leak-free, highly diagnostic multi-turn evaluation.**

## Method

### Overall Architecture
UniClawBench operates as a host-supervised, container-executed runtime environment. The benchmark comprises 400 carefully curated bilingual task packages executed within isolated Docker containers provisioned with real software tools, live web browsers, and local file systems. To enable realistic iterative feedback while rigorously preventing test contamination, the evaluation architecture decouples execution and scoring across three distinct roles: the Executor Agent, the hidden Supervisor Agent, and the public User Simulator Agent.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Real Task Package & Environment Inputs<br/>Docker / Tools / Services / Public Instruction"] --> B["Executor Agent<br/>Multi-turn tool usage & cross-app actions"]
    B --> C["Observable Trajectory & Artifact Collection<br/>Execution logs / screenshots / generated files"]
    subgraph S1 ["Information Firewall Closed-Loop Evaluation"]
        direction TB
        C --> D["Dynamic Checkpoint Evaluation Mechanism<br/>Hidden supervisor fine-grained evidence audit & scoring"]
        D -->|Coarse progress signal<br/>pass / fail / continue| E["User Simulator Agent<br/>Generates natural feedback from visible trace"]
        E --> F["Feedback Rewriter & Sanitizer<br/>Filters privileged hints and rubric leakage"]
    end
    F -->|Multi-turn interactive guidance| B
    D -->|Evaluation termination| G["Benchmark Evaluation Report<br/>Pass Rate (PR) & Average Score (AS)"]
```

At the start of an evaluation run, the Executor operates inside an isolated Docker container with access only to public instructions and declared tools, manipulating CLI commands, browsers, or GUI applications. At the conclusion of each turn, the runtime aggregates observable interaction transcripts, tool logs, and generated disk artifacts, forwarding them to the hidden Supervisor located in a segregated workspace. The Supervisor scores the progress against fine-grained, checkpoint-based rubrics and emits a structured state (`pass`, `fail`, or `continue`). When a task is incomplete but recoverable, only a high-level status signal is transmitted across the information firewall to the User Simulator. The User Simulator crafts human-like clarification and follow-up guidance based exclusively on the visible trajectory, which is subsequently sanitized by a feedback rewriter before returning to the Executor. The interactive loop supports up to two follow-up turns until passing, irrecoverable failure, or timeout.

### Key Designs

**1. Capability-Oriented Task Taxonomy and Realistic Task Packages: Disentangling Failure Bottlenecks at the Source**

Rather than organizing tasks by application domain, UniClawBench decomposes agent evaluation into five orthogonal, foundational capability dimensions:
- **Skill Usage**: Evaluates an agent's proficiency in inspecting, selecting, and executing specialized tools, local services, or CLI workflows (e.g., boarding-pass OCR, SQLite database querying, Git/Docker repository audits, spreadsheet reconciliation), requiring strictly formatted and verifiable output artifacts;
- **Exploration**: Assesses open-ended investigation and reverse-engineering capabilities in the presence of incomplete, noisy, or unmapped environments (e.g., reverse-engineering undocumented web APIs to pull data directly, resolving silent shell environment configuration conflicts, identifying optimal candidate options under quantitative constraints), demanding an auditable trail of negative and positive evidence;
- **Long-Context Reasoning**: Tests an agent's capacity to aggregate and maintain evidence across heterogeneous sources, extended document collections, and lengthy interaction traces (e.g., synthesizing headphone reviews across Bilibili and YouTube while verifying live pricing and specifications, multi-constraint travel scheduling), requiring global constraint consistency;
- **Multimodal Understanding**: Requires extracting, interpreting, and producing information grounded in visual, audio, or video modalities where correctness strictly depends on non-textual evidence (e.g., locating academic figures and reconstructing diagrams, inspecting refrigerator food photos to plan recipes, generating synchronized subtitles);
- **Cross-Platform Coordination**: Evaluates state preservation and data synchronization across disparate application boundaries (e.g., reading a PDF research paper, populating an entry in desktop Zotero, exporting a BibTeX citation, and authoring an Obsidian markdown note accompanied by verification screenshots).

The benchmark includes 400 bilingual tasks (40 English and 40 Chinese tasks per capability), each packaged as a complete bundle containing public instructions, background assets, runtime tool configurations, expected deliverables, and private reference rubrics.

**2. Dynamic Step-by-Step Checkpoint Evaluation: Eliminating Dependence on Fragile Static Ground Truth**

In open-ended and live digital environments, matching against pre-recorded static strings is inherently fragile. UniClawBench replaces static answers with fine-grained, step-by-step completion checkpoints. Every task defines explicit intermediate milestones, required file hashes, and behavioral evidence signatures that must be observable in the execution trajectory.

The hidden Supervisor (powered by GPT-5.4 with high reasoning effort) maintains access to private evaluation rubrics and reference criteria. Following each turn, it audits the collected artifacts and produces a structured tri-state verdict:
- `pass`: All required checkpoints and terminal objectives are fully satisfied;
- `fail`: An irrecoverable error has occurred (e.g., critical data corrupted or goal impossible to fulfill);
- `continue`: Progress is partially achieved or flawed, but the task remains viable for recovery in subsequent turns.

Concurrently, the Supervisor assigns a normalized Average Score (AS) based on completed checkpoints. For runs exceeding execution deadlines (30 minutes global and 20 minutes per turn for standard tasks; 45 minutes global and 30 minutes per turn for long-context tasks), the benchmark credits the run with the highest checkpoint score achieved across completed turns rather than discarding partial progress.

**3. Three-Role Information Firewall Architecture: Realistic Multi-Turn Interaction Without Evaluation Leakage**

To simulate genuine human-agent collaborative refinement without inadvertently revealing solutions or grading rubrics, UniClawBench introduces a three-role information firewall:

- **Executor**: Interacts solely with public task instructions, containerized tools, and conversational user follow-ups, remaining completely blind to grading rubrics and hidden ground-truth criteria;
- **Supervisor**: Holds complete privileged knowledge of rubrics and references to perform rigorous trajectory auditing, but is prohibited from conversing with the Executor, outputting only the coarsest high-level status signal (`pass`, `fail`, or `continue`) across the information boundary;
- **User Simulator**: Simulates an authentic non-technical end user, inspecting only the visible trajectory, surface outputs, and the Supervisor's high-level status signal, generating natural conversational feedback without access to hidden rubrics or reference answers;
- **Feedback Rewriter**: Sanitizes the simulated user feedback before transmission to the Executor, stripping away any accidental privileged hints, formatting leaks, or unnatural technical directives.

This decoupled architecture guarantees that follow-up interactions reflect authentic user behavior while maintaining complete scientific integrity and isolation of test rubrics.

### Loss & Training
UniClawBench is an evaluation benchmark and does not involve model training or parameter optimization. The evaluation protocol is strictly standardized:
1. **Containerized Hardware Isolation**: All runs are hosted on Intel Core i7-13700 machines with 16GB RAM, with each task container allocated a dedicated 2GB memory quota.
2. **Timeout Budgets**: Standard tasks enforce a 30-minute global and 20-minute per-turn timeout; long-context tasks allocate a 45-minute global and 30-minute per-turn budget, averaging 17.4 minutes per task execution.
3. **Core Metrics**: Pass Rate (PR, percentage of tasks terminating in a verified `pass`) and Average Score (AS, mean checkpoint completion score awarded by the supervisor).

## Key Experimental Results

### Main Results: Cross-Model Capability Comparison (Standardized on OpenClaw)
To isolate intrinsic model reasoning from agent framework architectures, ten leading foundation models were evaluated under identical conditions using the OpenClaw framework (v2026.3.11). Both supervisor and user simulator roles were orchestrated by GPT-5.4.

| Model | Skill Usage (PR / AS) | Exploration (PR / AS) | Long Context (PR / AS) | Multimodal (PR / AS) | Cross Platform (PR / AS) | Overall (PR / AS) |
|---|---|---|---|---|---|---|
| **Claude Opus-4.8** | 0.550 / 0.829 | 0.825 / 0.928 | 0.438 / 0.576 | 0.175 / 0.493 | 0.388 / 0.686 | **0.475 / 0.702** |
| **Claude Sonnet-4.6** | 0.512 / 0.873 | 0.812 / 0.913 | 0.400 / 0.649 | 0.212 / 0.626 | 0.338 / 0.753 | **0.455 / 0.763** |
| **GPT-5.4** | 0.512 / 0.845 | 0.775 / 0.897 | 0.225 / 0.705 | 0.175 / 0.617 | 0.350 / 0.804 | **0.407 / 0.774** |
| **Kimi-2.6** | 0.438 / 0.834 | 0.775 / 0.884 | 0.287 / 0.655 | 0.075 / 0.494 | 0.237 / 0.679 | **0.362 / 0.709** |
| **Gemini-3.1-Pro** | 0.300 / 0.769 | 0.850 / 0.947 | 0.188 / 0.646 | 0.163 / 0.583 | 0.125 / 0.690 | **0.325 / 0.727** |
| **Qwen-3.5-Plus** | 0.300 / 0.771 | 0.787 / 0.915 | 0.200 / 0.648 | 0.075 / 0.583 | 0.225 / 0.737 | **0.318 / 0.731** |
| **Gemini-3.0-Flash** | 0.287 / 0.750 | 0.800 / 0.899 | 0.163 / 0.621 | 0.087 / 0.544 | 0.075 / 0.678 | **0.282 / 0.698** |
| **GPT-5.4-Mini** | 0.188 / 0.681 | 0.688 / 0.834 | 0.100 / 0.498 | 0.062 / 0.454 | 0.037 / 0.615 | **0.215 / 0.616** |
| **Gemini-3.1-Flash-Lite** | 0.050 / 0.569 | 0.600 / 0.835 | 0.062 / 0.374 | 0.037 / 0.409 | 0.025 / 0.530 | **0.155 / 0.543** |
| **GPT-4.1** | 0.075 / 0.492 | 0.512 / 0.769 | 0.075 / 0.338 | 0.075 / 0.418 | 0.025 / 0.425 | **0.152 / 0.488** |

### Ablation Study: Cross-Framework Architectural Analysis and Token Consumption
To investigate how agent framework topologies shape and constrain foundation model performance, three representative models (GPT-5.4, Claude Opus-4.8, and Kimi-2.6) were benchmarked across OpenClaw (centralized single-agent), EDICT (multi-agent Kanban orchestration), and Nanobot (ultra-lightweight core).

| Model | Framework | Skill Usage (PR/AS) | Exploration (PR/AS) | Long Context (PR/AS) | Multimodal (PR/AS) | Cross Platform (PR/AS) | Overall PR | Overall AS | Input Tokens (M) | Output Tokens (k) |
|---|---|---|---|---|---|---|---|---|---|---|
| **GPT-5.4** | OpenClaw | 0.512 / 0.845 | 0.775 / 0.897 | 0.225 / 0.705 | 0.175 / 0.617 | 0.350 / 0.804 | **0.407** | **0.774** | 1.15 | 11.0 |
| | EDICT | 0.375 / 0.791 | 0.725 / 0.883 | 0.212 / 0.693 | 0.125 / 0.559 | 0.250 / 0.792 | **0.338** | 0.744 | 1.68 | 18.3 |
| | Nanobot | 0.338 / 0.684 | 0.675 / 0.819 | 0.150 / 0.569 | 0.050 / 0.499 | 0.237 / 0.630 | **0.290** | 0.640 | 0.57 | 9.5 |
| **Claude Opus-4.8** | OpenClaw | 0.550 / 0.829 | 0.825 / 0.928 | 0.438 / 0.576 | 0.175 / 0.493 | 0.388 / 0.686 | **0.475** | **0.702** | 0.78 | 16.4 |
| | EDICT | 0.475 / 0.751 | 0.713 / 0.838 | 0.362 / 0.583 | 0.175 / 0.576 | 0.350 / 0.687 | **0.415** | 0.687 | 2.15 | 42.7 |
| | Nanobot | 0.525 / 0.766 | 0.787 / 0.867 | 0.338 / 0.548 | 0.037 / 0.264 | 0.237 / 0.488 | **0.385** | 0.587 | 0.49 | 16.2 |
| **Kimi-2.6** | OpenClaw | 0.438 / 0.834 | 0.775 / 0.884 | 0.287 / 0.655 | 0.075 / 0.494 | 0.237 / 0.679 | **0.362** | **0.709** | 1.09 | 22.9 |
| | EDICT | 0.388 / 0.813 | 0.725 / 0.868 | 0.250 / 0.601 | 0.075 / 0.506 | 0.163 / 0.686 | **0.320** | 0.695 | 2.53 | 51.5 |
| | Nanobot | 0.263 / 0.684 | 0.725 / 0.847 | 0.200 / 0.501 | 0.050 / 0.317 | 0.150 / 0.519 | **0.278** | 0.573 | 0.86 | 21.3 |

### Key Findings
1. **Pervasive Halfway Failure Phenomenon**: Across all evaluated models, pass rates strictly remained below 50% (topping out at 47.5% for Claude Opus-4.8), despite high checkpoint average scores (0.70–0.77). This reveals that modern agents reliably achieve partial, intermediate milestones but struggle with execution fragility over long action chains, frequently committing fatal, unrecoverable errors.
2. **Sharp Disparity Across Capability Dimensions**: Agents demonstrated strong competence in Exploration (PR 0.77–0.85) and Skill Usage (PR 0.40–0.55), but degraded severely on Long-Context Reasoning (PR 0.20–0.44), Cross-Platform Coordination (PR 0.12–0.39), and Multimodal Understanding (PR dropping to 0.07–0.21), establishing multimodal grounding and cross-application state tracking as primary industry bottlenecks.
3. **Framework Architecture Bottlenecks Outweigh Model Choice**: The centralized OpenClaw architecture consistently outperformed EDICT and Nanobot. EDICT suffered from substantial "coordination friction," where sub-agents dropped context during discrete polling handoffs and consumed 2–3× more tokens. Nanobot achieved remarkable token thrift (saving over 50% tokens) but struggled to preserve extended reasoning context necessary for complex verifications.
4. **Substantial Gains from Multi-Turn User Feedback**: Multi-turn performance tracking confirmed progressive success improvements across interaction cycles, validating that real-world interactive feedback is indispensable for error recovery.
5. **High Human-LLM Evaluator Alignment**: Independent blind audits by three human experts on 50 sampled trajectories demonstrated a 92.0% agreement on pass/fail decisions, alongside strong correlations with human scores ($r = 0.71$ Pearson, $\rho = 0.68$ Spearman), confirming the reliability of automated checkpoint supervision.

## Highlights & Insights
- **Capability-Driven Decomposition**: Replaces ambiguous scenario classifications with five orthogonal capability axes, enabling precise root-cause diagnostics of agent failures.
- **Three-Role Closed-Loop with Information Firewall**: Completely decouples privileged grading rubrics from simulated conversational user feedback, resolving the tension between natural interaction and benchmark contamination.
- **Cross-Framework Disentanglement**: Demonstrates that multi-agent orchestration overhead and token-saving context pruning can actively bottleneck foundation model reasoning in long-horizon real-world tasks.

## Limitations & Future Work
- **Curated Dataset Scale**: The benchmark currently comprises 400 manually constructed tasks; scaling to thousands of diverse scenarios while maintaining task package quality remains an ongoing goal.
- **Live Environment Volatility**: Network latency, external website layout updates, and anti-scraping measures can introduce occasional flakiness in live-environment execution.
- **Model-Based Evaluator Overhead and Bias**: Relying on GPT-5.4 for both supervision and user simulation entails significant API costs and may reflect subtle stylistic inductive biases.

## Related Work & Insights
- **vs WebArena [53] / OSWorld [45]**: Prior web and OS benchmarks test single-turn actions within offline website mirrors or virtual machines; UniClawBench evaluates proactive agents in dynamic live Docker environments with multi-turn feedback and checkpoint scoring.
- **vs GAIA [26] / AgentBench [20]**: GAIA and AgentBench focus on general assistant question-answering across application domains; UniClawBench targets proactive, multi-tool digital coworkers evaluated on orthogonal capability bottlenecks.
- **vs ClawBench [52] / ClawMark [25]**: Previous OpenClaw benchmarks emphasize production web writes or multi-day coworker tracking under static answers; UniClawBench introduces a three-role information firewall, checkpoint rubrics, and systematic cross-framework analysis.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering capability-driven taxonomy and three-role information firewall for closed-loop proactive agent evaluation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive cross-model (10 models) and cross-framework (3 systems) evaluations with token accounting and human alignment validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorously organized with lucid exposition of benchmark architecture and experimental insights.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable diagnostic benchmark and architectural blueprint for transitioning proactive agents from sandboxes to real-world deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] TerminalWorld: Benchmarking Agents on Real-World Terminal Tasks](terminalworld_benchmarking_agents_on_real-world_terminal_tasks.md)
- [\[ACL 2026\] Shopping Companion: A Memory-Augmented LLM Agent for Real-World E-Commerce Tasks](../../ACL2026/llm_agent/shopping_companion_a_memory-augmented_llm_agent_for_real-world_e-commerce_tasks.md)
- [\[NeurIPS 2025\] ContextAgent: Context-Aware Proactive LLM Agents with Open-World Sensory Perceptions](../../NeurIPS2025/llm_agent/contextagent_context-aware_proactive_llm_agents_with_open-world_sensory_percepti.md)
- [\[ICLR 2026\] FingerTip 20K: A Benchmark for Proactive and Personalized Mobile LLM Agents](../../ICLR2026/llm_agent/fingertip_20k_a_benchmark_for_proactive_and_personalized_mobile_llm_agents.md)
- [\[ICLR 2026\] VitaBench: Benchmarking LLM Agents with Versatile Interactive Tasks in Real-world Applications](../../ICLR2026/llm_agent/vitabench_benchmarking_llm_agents_with_versatile_interactive_tasks_in_real-world.md)

</div>

<!-- RELATED:END -->
