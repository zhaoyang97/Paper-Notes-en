---
title: >-
  [Paper Note] DSAgentBench: Can Agents Automate End-to-End Data-Science Workflows in Real Computer Environments?
description: >-
  [EMNLP 2026][LLM Agent][Data Science] The first benchmark evaluating autonomous agents on end-to-end data-science workflows in real operating systems, featuring 275 multi-stage tasks and deterministic execution evaluators.
tags:
  - EMNLP 2026
  - LLM Agent
  - Computer-Use Agent
  - Data Science
  - OSWorld
date: 2026-11-08
content_hash: fa074670efd81dfe
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/dsagentbench_can_agents_automate_end_to_end_data_science_workflows_in_real_compu/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/dsagentbench_can_agents_automate_end_to_end_data_science_workflows_in_real_compu/) for clean math rendering, diagrams, and cross-venue search.

# DSAgentBench: Can Agents Automate End-to-End Data-Science Workflows in Real Computer Environments?

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.107/)  
**Code**: [https://github.com/vis-nlp/DSAgentBench](https://github.com/vis-nlp/DSAgentBench)  
**Area**: LLM Agent  
**Keywords**: data science agents, computer-use agents, real operating system, end-to-end workflows, deterministic evaluation  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/dsagentbench_can_agents_automate_end_to_end_data_science_workflows_in_real_compu/](https://en.papernotes.org/EMNLP2026/llm_agent/dsagentbench_can_agents_automate_end_to_end_data_science_workflows_in_real_compu/)  

## TL;DR
DSAgentBench introduces the first benchmark to evaluate autonomous agents executing end-to-end data-science workflows inside real operating system environments across 275 multi-stage tasks, demonstrating that open-source models score below 1% and the strongest closed-source model achieves only 56.70% task success.

## Background & Motivation
Real-world data science is fundamentally an iterative, long-horizon craft spanning data acquisition, exploratory analysis, feature engineering, statistical modeling, validation, and insight reporting. Human data scientists operate inside functioning computer operating systems where they continuously coordinate heterogeneous tools—including Jupyter notebooks, VS Code, command-line terminals, web browsers, and relational databases. In this setting, practitioners must inspect uncleaned datasets, resolve environment dependencies, debug unexpected execution traces, and dynamically refine downstream modeling decisions based on intermediate quantitative findings. However, existing data science benchmarks (such as DS-1000, MLAgentBench, DSBench, and DSEval) remain confined to sandboxed notebook kernels or static unit tests that merely evaluate syntactically isolated code snippets, stripping away the critical real-world demands of file system navigation, environment state management, and multi-tool orchestration.

At the same time, general computer-use agent benchmarks such as OSWorld and WebArena evaluate multimodal agents on desktop and web interfaces through screenshots and accessibility trees. Yet their task distributions primarily target general desktop automation—such as operating system configuration, form filling, and basic office application clicks—lacking the complex statistical reasoning, machine learning pipelines, and multidimensional analytical depth required in professional data science practice. This leaves a critical capability gap unmeasured: can multimodal agents autonomously plan and execute complete, end-to-end data-science workflows when placed in an unconstrained desktop operating system?

To bridge this divide, this paper extends the OSWorld framework into an authentic data-science desktop environment equipped with native development tools and live data sources. **Core idea: establish DSAgentBench, the first comprehensive benchmark evaluating autonomous agents on end-to-end data-science workflows inside real computer operating systems, featuring 275 human-curated tasks, an unprivileged standard GUI action space, and deterministic execution-based evaluators that verify semantic correctness, visual artifacts, and trained model performance.**

## Method

### Overall Architecture
DSAgentBench frames data science as an autonomous, long-horizon decision-making problem within a live computing environment: $\mathcal{T} = \{(C_i, I_i, V_i)\}_{i=1}^N$. Here, $C_i$ specifies the initial system snapshot (directory structures, pre-installed packages, local data, and active application windows); $I_i$ is the natural language analytical instruction; and $V_i$ is a deterministic Python evaluation script. Operating without task-specific privileged APIs, the agent perceives the desktop state through high-resolution screenshots (with optional accessibility tree metadata) and generates atomic keyboard and mouse actions across a step budget of up to 15 actions to complete the requested workflow.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Natural language instruction & desktop observation<br/>(1920×1080 screenshot / A11y tree)"] --> B["Real data-science operating system<br/>Jupyter / VS Code / Terminal / SQLite / Web"]
    B --> C["Full data-science lifecycle task suite<br/>275 curated tasks / six lifecycle stages"]
    C --> D["Unprivileged unified action space<br/>mouse actions / keyboard actions / control tokens"]
    D --> E["Multidimensional deterministic evaluator<br/>script validation / artifact check / numeric matching / model verification"]
    E --> F["Task success determination & diagnostic scoring<br/>continuous score [0, 1] & success rate (≥0.95)"]
```

### Key Designs

**1. Full data-science lifecycle task suite: curated multi-stage workflows grounded in practice**
To capture the true complexity of data-science practice rather than isolated code synthesis, DSAgentBench analyzes 100 top-ranking Kaggle competition solutions and constructs 275 challenging tasks categorized into six core lifecycle stages: Data Acquisition (23 tasks), Exploratory Data Analysis (EDA, 119 tasks, comprising 43.3% of the benchmark to mirror real-world time investment), Feature Engineering (37 tasks), Modeling (41 tasks), Evaluation and Deployment (12 tasks), and Visualization and Reporting (33 tasks). Sourced from GitHub, Kaggle, OpenML, SQLite databases, and web endpoints, datasets span flat CSVs, relational multi-table schemas, and multimodal tables with image/text attributes. Task difficulty is heavily skewed toward long-horizon reasoning (47.6% Hard, 46.9% Medium, and only 5.5% Easy), with 56.7% demanding multi-stage execution (e.g., load–clean–visualize or model–tune–stack) where agents must interpret intermediate outputs to guide subsequent steps. Tasks underwent a rigorous dual-annotator verification pipeline (creator authoring followed by independent verifier baseline execution), achieving 86% initial agreement and 100% final consensus.

**2. Unprivileged unified action space: evaluating authentic desktop competence**
Rather than offering programmatic shortcut APIs or privileged code-execution backdoors, DSAgentBench deploys an Ubuntu virtual machine at 1920×1080 resolution containing standard developer tools (VS Code, Jupyter Notebook, Chrome, and SQLite) and enforces interaction via a strictly unified action space $\mathcal{A}$:
- **Mouse actions**: absolute coordinate movement (`MOVE_TO`), dragging (`DRAG_TO`), multi-directional scrolling (`SCROLL`), along with left, right, and double clicks;
- **Keyboard actions**: text entry (`TYPING`), key presses (`PRESS`), system hotkeys (`HOTKEY`), and raw key transitions (`KEY_DOWN`, `KEY_UP`);
- **Control meta-actions**: execution pauses (`WAIT`), task completion (`DONE`), and explicit abortion (`FAIL`).
Observations are provided either as raw pixel screenshots or as hybrid screenshots augmented with the AT-SPI accessibility tree (A11y), capturing element bounding boxes, roles, and focus states. This forces agents to launch software, write correctly indented scripts in editors, run terminal commands, and handle unexpected GUI pop-ups exactly like a human practitioner.

**3. Multidimensional deterministic evaluator: verification beyond syntax to model performance**
Standard unit tests check only whether code exits without raising an exception, frequently failing to detect flawed logic or degenerate models. DSAgentBench introduces custom deterministic Python evaluators $V_i$ for every task, executing directly within the VM filesystem after episode termination through a five-stage verification hierarchy:
- **Script validation**: confirms the required Python script was authored and executes cleanly in the target environment;
- **Artifact verification**: checks that all requested data files (`.csv`, `.txt`, `.json`, `.png`) exist and contain valid non-empty content;
- **Tolerance-based numerical matching**: parses quantitative outputs (such as correlation coefficients, slope estimates, or aggregated statistics) using regex and applies float tolerance windows (e.g., $\epsilon = 0.01$) against ground truth;
- **Trained model inspection**: on machine learning tasks, loads the saved model weights from disk and evaluates inference performance on held-out test splits against explicit metric thresholds (e.g., $F_1 \ge 0.70$ or accuracy targets);
- **Grounded visual judging**: for chart generation, validates mandatory visual metadata (labeled axes, titles, legends, data column bindings) programmatically, and routes semantic chart alignment to an independent VLM judge (GPT-4o judged by Gemini-2.5-Pro, and vice versa) only after passing deterministic checks.
Each evaluator computes a continuous score in $[0, 1]$, defining task success strictly as achieving an overall score $\ge 0.95$.

## Key Experimental Results

### Main Results
The benchmark evaluates 15 closed-source, hybrid, and open-source vision-language agents under Screenshot-only and Screenshot + A11y Tree settings, compared against three human data science professionals.

| Model | Observation Modality | DA (%) | EDA (%) | FE (%) | Model (%) | Vis (%) | Eval (%) | Overall Success (%) |
|---|---|---|---|---|---|---|---|---|
| **Human Performance** | Desktop VM | 73.91 | 90.76 | 91.89 | 73.17 | 78.79 | 83.33 | **85.09** |
| Claude-4.6-Sonnet | Screenshot + A11y | 47.82 | 64.88 | 56.75 | 46.34 | 42.42 | 66.67 | **56.70** |
| Claude-4.6-Sonnet | Screenshot-only | 43.48 | 57.98 | 51.35 | 41.46 | 39.39 | 50.00 | **50.55** |
| GPT-5 | Screenshot + A11y | 26.08 | 33.44 | 29.72 | 32.22 | 15.15 | 33.33 | **29.81** |
| GPT-5 | Screenshot-only | 17.39 | 27.41 | 27.03 | 26.83 | 9.09 | 16.67 | **23.63** |
| GPT-4o | Screenshot + A11y | 13.04 | 29.66 | 35.14 | 21.95 | 15.62 | 8.33 | **24.54** |
| GPT-4o | Screenshot-only | 0.00 | 27.06 | 24.24 | 16.67 | 7.14 | 33.33 | **19.34** |
| Gemini-2.5-Pro | Screenshot + A11y | 4.35 | 22.78 | 33.33 | 14.81 | 30.77 | 0.00 | **20.81** |
| OpenAI CUA | Screenshot + A11y | 4.35 | 9.52 | 6.06 | 2.86 | 6.67 | 0.00 | **6.61** |
| Jedi-7B w/ GPT-4o | Screenshot-only | 0.84 | 0.00 | 0.00 | 0.00 | 1.00 | 0.00 | **0.73** |
| OpenCUA-72B | Screenshot-only | 4.35 | 0.91 | 0.00 | 0.00 | 0.00 | 0.00 | **0.73** |
| UI-Tars-1.5-7B | Screenshot-only | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **0.00** |
| GUI-OWL-7B | Screenshot-only | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **0.00** |

### Ablation Study & Root-Cause Failure Analysis
The authors ablate action step budgets on GPT-4o and conduct trajectory-level manual error inspection on 604 closed-source runs and 150 open-source runs.

| Step Budget / Setting (GPT-4o) | Task Success Rate (%) | Average Score | Core Takeaway |
|---|---|---|---|
| **15 Steps Budget** (Default) | 24.54 | 0.55 | Baseline evaluation limit |
| **30 Steps Budget** | 25.45 | 0.56 | Doubling budget yields marginal +0.91% improvement |
| **50 Steps Budget** | 25.81 | 0.57 | Extending budget cannot resolve grounding loops |
| **Terminal-First Prompting** | 20.73 (vs 19.34) | - | Prompting CLI preference provides negligible gain (+1.39%) |

| Representative Model | UI Grounding Failure (%) | Terminal / Environment (%) | Code & Syntax Error (%) | Analytical Logic Failure (%) |
|---|---|---|---|---|
| **UI-Tars-1.5-7B** (Open-source) | **98.18** | 1.82 | 0.00 | 0.00 |
| **GUI-OWL-7B** (Open-source) | **97.09** | 1.09 | 1.45 | 0.36 |
| **OpenAI CUA** | **94.44** | 2.78 | 0.46 | 2.31 |
| **GPT-4o** | **80.00** | 5.64 | 13.33 | 1.03 |
| **Claude-4.6-Sonnet** | 32.77 | 9.24 | **43.70** | **14.29** |
| **GPT-5** | 41.67 | 8.33 | **38.33** | **11.67** |

### Key Findings
- **Open-source GUI agents fail completely in scientific workflows**: Models such as UI-Tars, GUI-OWL, and OpenCUA achieve between 0.00% and 0.73% success, with over 97% of failures caused by low-level UI grounding mistakes (misclicking buttons, getting stuck on editor notifications, or failing to activate the terminal).
- **Substantial gap between leading frontier agents and human experts**: Claude-4.6-Sonnet leads all models at 56.70% (Screenshot + A11y), yet remains nearly 30 percentage points below the human expert baseline (85.09%). Once agents master UI grounding, failures shift directly to code syntax and complex analytical logic (such as improper data splits, unhandled missingness, or inadequate model convergence).
- **Steep degradation on multi-stage tasks**: Across all evaluated models, single-stage success rates are roughly double those of multi-stage tasks (e.g., Claude-4.6-Sonnet achieves 63.86% single-stage vs. 51.24% multi-stage; GPT-5 drops from 39.49% to 22.43%), proving that maintaining state consistency across long-horizon exploratory loops remains an open challenge.
- **Action budget is not the bottleneck**: Tripling the action budget from 15 to 50 steps yields less than a 1.3% increase in success rate; failing agents typically enter repetitive action cycles rather than running out of time during active computation.

## Highlights & Insights
- **Bridging the desktop OS and data science divide**: By embedding data science workflows into a real Ubuntu desktop with VS Code, Jupyter, and Chrome, DSAgentBench transitions agent research from synthetic Python code puzzles to realistic computer-use problem solving.
- **Rigorous artifact- and metric-based evaluation**: By examining on-disk generated artifacts, verifying statistical numbers against ground truth with numerical tolerances, and validating trained model performance thresholds, the benchmark prevents agents from gaming syntax checks with hallucinated scripts.
- **Clear diagnostic dichotomy between grounding and analytical reasoning**: The benchmark's error attribution demonstrates that GUI grounding is a prerequisite gatekeeper, while mathematical modeling and statistical reasoning represent the true downstream frontier for autonomous data scientists.

## Limitations & Future Work
- **Lack of accessibility tree support in open-source agents**: All evaluated open-source models only accept screenshot inputs and cannot ingest A11y trees, limiting apples-to-apples architectural comparisons across structured UI modalities.
- **High computation and time overhead**: Resetting virtual machine states, rendering full desktop displays, and waiting for model training scripts make large-scale evaluations resource-intensive.
- **Absence of multi-agent collaboration setups**: Tasks are currently tackled by a single agent; evaluating role-specialized agent teams (e.g., data engineer, ML engineer, visualizer) inside real OS environments represents an exciting future direction.

## Related Work & Insights
- **vs DS-1000 / DSBench / DSEval**: Prior data science benchmarks evaluate static Python functions or notebook cells without an active operating system; DSAgentBench tests end-to-end multi-tool execution across the full operating system stack.
- **vs OSWorld / WebArena**: OSWorld tests general desktop automation (e.g., changing OS themes or sending emails), lacking domain-specific data exploration, statistical hypothesis testing, and model fitting; DSAgentBench focuses specifically on the rigorous data-science lifecycle.
- **vs DA-CODE / MLAgentBench**: While DA-CODE introduces multi-file workflows, it remains confined to a sandboxed notebook without GUI interaction or system-level tool coordination; DSAgentBench provides unconstrained desktop interaction.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ The first benchmark to couple real operating system computer-use with the complete end-to-end data-science lifecycle.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation of 15 frontier models across two observation modalities, human benchmarks, step ablations, and extensive trajectory error attribution.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear problem formulation, rigorous methodology, transparent task taxonomy, and detailed appendix documentation.
- Value: ⭐⭐⭐⭐⭐ A milestone benchmark that sets a rigorous standard for developing grounded, verifiable, and genuinely autonomous data-science agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?](../../NeurIPS2026/llm_agent/chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_.md)
- [\[NeurIPS 2026\] BankerToolBench: Evaluating AI Agents in End-to-End Investment Banking Workflows](../../NeurIPS2026/llm_agent/bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows.md)

</div>

<!-- RELATED:END -->
