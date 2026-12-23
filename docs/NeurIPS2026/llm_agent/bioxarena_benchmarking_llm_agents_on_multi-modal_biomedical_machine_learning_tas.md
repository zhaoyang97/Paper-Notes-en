---
title: >-
  [Paper Note] BioXArena: Benchmarking LLM Agents on Multi-Modal Biomedical Machine Learning Tasks
description: >-
  [NeurIPS 2026][LLM Agent][Biomedical ML] BioXArena introduces an end-to-end biomedical machine learning coding benchmark spanning 76 tasks across 9 domains, systematically evaluating 18 agent-backbone configurations on model building, code execution, and held-out prediction on heterogeneous multimodal biomedical data.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Biomedical ML
  - Multi-Modal
  - Code Generation
  - Benchmark
date: 2026-11-30
content_hash: 7d6c8b9a1e2f3a4b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/bioxarena_benchmarking_llm_agents_on_multi-modal_biomedical_machine_learning_tas/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/bioxarena_benchmarking_llm_agents_on_multi-modal_biomedical_machine_learning_tas/) for clean math rendering, diagrams, and cross-venue search.

# BioXArena: Benchmarking LLM Agents on Multi-Modal Biomedical Machine Learning Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15766](https://arxiv.org/abs/2605.15766)  
**Code**: [https://github.com/BioXArena/BioXArena](https://github.com/BioXArena/BioXArena)  
**Area**: LLM Agent  
**Keywords**: LLM Agent, Biomedical Machine Learning, Multi-Modal Benchmark, Code Generation, Autonomous Modeling  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/bioxarena_benchmarking_llm_agents_on_multi-modal_biomedical_machine_learning_tas/](https://en.papernotes.org/NeurIPS2026/llm_agent/bioxarena_benchmarking_llm_agents_on_multi-modal_biomedical_machine_learning_tas/)  

## TL;DR
BioXArena introduces a standardized biomedical machine learning coding benchmark spanning 76 tasks across 9 domains, requiring LLM agents to write runnable code, train predictive models, and submit predictions on held-out test splits under controlled compute and runtime budgets, comprehensively evaluating 18 agent-backbone configurations across predictive accuracy and execution reliability.

## Background & Motivation
Large language model (LLM) agents are rapidly progressing from passive question answering toward autonomous scientific workflows, demonstrating strong potential in inspecting files, writing and repairing code, invoking external tools, and iteratively refining experimental pipelines. In machine learning, this paradigm shift is particularly pronounced: agents can now automate core segments of the model-building loop, spanning exploratory data analysis, feature engineering, model selection, training, and iterative validation. Within computational biology and biomedical engineering, deploying useful agents to construct predictive models across molecules, cells, tissues, protein structures, and patient clinical cohorts holds immense promise for accelerating therapeutic target discovery and personalized medicine. However, advancing this frontier requires a benchmark tailored to realistic research workflows—one that tests not only biological domain knowledge, but also whether an agent can transform heterogeneous biomedical datasets into runnable, high-performing predictive models under realistic compute and time constraints.

Current biomedical evaluation benchmarks remain sharply divided into two distinct paradigms. On one hand, biomedical reasoning and QA benchmarks (such as LAB-Bench, BixBench, BioAgent Bench, BioProBench, and BiomniBench) test an agent's capability to retrieve scientific literature, answer domain-specific queries, orchestrate bioinformatics pipelines, or generate multi-step analysis traces. Yet, they stop short of requiring agents to construct task-specific predictive models, train on ground-truth data, and submit held-out test predictions. On the other hand, emerging machine learning coding benchmarks (such as MLE-bench, AIRS-Bench, and BioML-bench) evaluate end-to-end model building, but remain heavily constrained in biomedical breadth, task volume, native data formats, and modality diversity, typically relying on pre-cleaned tabular Kaggle competitions. This leaves an evident void: existing benchmarks fail to capture the multi-source, multi-modal interfaces ubiquitous in real-world biomedical machine learning.

To address this challenge, the field requires a comprehensive benchmark that unites heterogeneous biomedical data interfaces with end-to-end model building, code execution, and held-out quantitative grading. **The core idea is to curate and standardize 76 end-to-end BioML tasks across 9 domains from primary scientific literature and databases into BioXArena, employing hidden private labels, a unified execution sandbox, and biology-aware 0-to-100 metrics to systematically characterize 18 agent-backbone configurations across modeling performance, execution reliability, and test-time compute scaling.**

## Method

### Overall Architecture
BioXArena formalizes biomedical machine learning evaluation as an end-to-end code synthesis, training, and held-out prediction task: for each packaged task capsule, an agent receives a standardized specification `description.md`, public training and test input assets, and a template `sample_submission.csv`. Operating within an isolated, internet-disabled sandbox environment (standardized with 1 NVIDIA A100 GPU, 16 CPU cores, 96 GB RAM, and a strict 2-hour wall-clock budget), the agent must autonomously inspect inputs, engineer multimodal features, select and train an ML or deep learning model, and output `submission.csv` matching the test IDs, accompanied by execution metadata `metrics.json` and the final reproducible script `solution.py`. Scoring is subsequently conducted by external, held-out task graders utilizing hidden ground-truth labels.

The overall architecture encompasses five foundational modules: an expert-curated repository of 76 task capsules spanning 9 domains, standardized multimodal and multi-source data interfaces, an automated sandboxed runner and retry orchestration loop, biology-aware adaptive evaluation metrics mapped to a unified 0–100 scale, and an exhaustive failure-mode taxonomy with model family attribution.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Capsule Inputs<br/>Public Data / Task Description / Sample Submission"] --> B["Unified Sandbox Environment<br/>Isolated GPU/CPU Container with 2h Budget"]
    B --> C["Agent Code Synthesis & Multi-Turn Repair<br/>Code Extraction / Execution Tracing / Traceback Feedback"]
    C --> D["Held-Out Evaluator Scoring<br/>Private Hidden Ground-Truth / Task-Specific Metric"]
    D --> E["Biology-Aware Normalization & Diagnostics<br/>Unified 0-100 Score / Failure Taxonomy / Lineage Audit"]
```

### Key Designs

**1. Expert-Curated Benchmark of 76 Tasks Across 9 Domains: Overcoming Narrow Biomedical Coverage and Format Homogeneity**

Unlike prior benchmarks that repurpose pre-packaged Kaggle tables, BioXArena was curated by computational biology and machine learning researchers directly from primary scientific sources (including GTEx, ENCODE, PDB, TCGA, OpenProblems, and ChEMBL). It spans 76 tasks distributed evenly across 9 distinct domains: Sequence (10 tasks), Single-cell (10 tasks), Structure (8 tasks), Network-biology (8 tasks), Chemical-biology (8 tasks), Perturbation-dynamics (8 tasks), Phenotype-disease (8 tasks), Imaging (8 tasks), and Text-integrated tasks (8 tasks).

The benchmark rigorously enforces realistic data interfaces: 67 of the 76 tasks (88.2%) are multi-source, requiring the joint integration of at least two independent data channels; 46 of the 76 tasks (60.5%) are operationalized as multi-modal, demanding the fusion of inputs across disparate modality families (tabular metadata, pathology/radiology images, free text, DNA/RNA/protein sequences, single-cell count matrices, and 3D atomic coordinates). The public repository totals 71.64 GiB, with a median training set size of 9,662 units—8.6× larger than BioML-bench.

**2. Minimal Runner and Heterogeneous 18 Agent-Backbone Configurations: Disentangling Scaffolding from Base LLM Competence**

To scientifically determine whether agent performance stems from base LLM coding reasoning or complex external tool scaffolding, the authors engineered the Minimal Runner. Minimal strips away domain-specific tool retrieval and iterative tree searches, relying solely on a deterministic code-extract, execute, validate, and multi-turn repair loop (`Prompt → API Call → Code Extraction → Sandboxed Execution → Error Feedback Loop`), with a strictly bounded retry budget of `MAX_ATTEMPTS=3`.

Building on this unified interface, BioXArena evaluates 18 distinct configurations across four agent paradigms:
- 7 Minimal backends isolating model capability: GPT-5.6-sol, Claude Opus 4.6, Gemini-3.1-Pro, GLM-5.1, Qwen3.6-Plus, Gemma-4-31B, and DeepSeek-V3.2;
- 7 General-purpose coding harnesses: OpenCode (GPT-5.6-sol, Opus 4.6), Codex (GPT-5.6-sol, GPT-6 Astra), and Claude Code (Opus 4.6, Opus 5, Opus 5.5);
- 2 Biomedical-specialized agents: Biomni (Claude Sonnet 5, equipped with specialized bioinformatics tools) and STELLA (Claude Sonnet 5, multi-agent Manager-Dev-Critic hierarchy);
- 2 Machine learning research agents: MLEvolve (Gemini-3.1-Pro, evolutionary code search) and MLMaster2 (DeepSeek-V4-Pro, hierarchical cognitive caching).

**3. Biology-Aware Adaptive Evaluation and Unified Metric Normalization: Preventing Spurious Metric Gaming**

Given that biomedical prediction targets range from rare disease phenotypes to continuous kinetic constants, BioXArena rejects one-size-fits-all metrics. Instead, tasks are assigned biology-aware evaluators aligned with their clinical or biochemical objectives: Pearson/Spearman correlation for continuous affinity and ranking (including within-group correlation across targets or experiments); Macro-F1, ROC-AUC, Macro ROC-AUC, and AUPRC for class-imbalanced classification; Harrell's C-index for patient survival analysis; Mean Dice across 15 anatomical structures for 3D organ segmentation; TM-score for structural protein alignment; and Counting Accuracy (within a 10% tolerance margin) for cell counting.

To aggregate heterogeneous metrics into an interpretable benchmark leaderboard, all metrics are normalized to a consistent $[0, 1]$ scale (reported as $0 \sim 100$): metrics bounded in $[0, 1]$ are preserved, while correlation metrics in $[-1, 1]$ undergo linear transformation:
$$S = \frac{r + 1}{2}$$
Crucially, uncompleted runs, timeout terminations, malformed CSV submissions, and degenerate constant predictions (which yield undefined correlations) are assigned a penalized score of 0, directly coupling modeling efficacy with execution reliability.

**4. Fine-Grained Failure Taxonomy and Source-Identity Decontamination Protocol: Guaranteeing Evaluation Rigor**

To dissect execution bottlenecks in long-horizon scientific workflows, BioXArena introduces a mutually exclusive 6-class failure taxonomy: No submission (No sub., unconfirmed execution failure without a timeout), Timeout (exceeding the 2-hour wall-clock limit), ID mismatch (ID mm, misaligned rows or missing test sample identifiers), Non-finite outputs (NaN/Inf), Constant predictions (degenerate constant regressors), and Format errors (incorrect column names or data types).

Furthermore, addressing data contamination concerns where models might exploit memorized benchmark splits, the benchmark incorporates a paired Source-Identity Masking ablation across 10 information-rich CSV tasks. By scrubbing explicit database names, project descriptions, URLs, and recoding native sample IDs while preserving raw feature distributions, splits, and labels, the experiment demonstrated negligible performance deviation (65.62% original vs. 66.47% masked, $\Delta = +0.85$ pp), confirming that models rely on genuine feature representations rather than memorized dataset identities.

## Key Experimental Results

### Main Results
Under the standardized per-task allocation (1× A100 GPU, 16 CPU cores, 96 GB RAM, 2-hour budget), the overall performance across all 76 tasks for the 18 evaluated configurations is summarized below:

| Configuration (Harness + Backbone) | Successful Tasks (OK/76) | Failed Tasks (Fail/76) | Valid-Only Avg Score | Penalized Task Avg Score | Mean Runtime (min) |
|---|---|---|---|---|---|
| Codex + GPT-6 Astra | 76 | 0 | 73.91 | 73.91 | 16.4 |
| Claude Code + Opus 5.5 | 72 | 4 | 77.89 | 73.79 | 28.0 |
| OpenCode + GPT-5.6-sol | 75 | 1 | 69.61 | 68.69 | 18.6 |
| Codex + GPT-5.6-sol | 76 | 0 | 68.67 | 68.67 | 7.7 |
| Claude Code + Opus 5 | 63 | 13 | 79.13 | 65.59 | 70.8 |
| Minimal + GPT-5.6-sol | 75 | 1 | 66.22 | 65.35 | 4.8 |
| Claude Code + Opus 4.6 | 74 | 2 | 66.29 | 64.55 | 45.3 |
| MLEvolve + Gemini-3.1-Pro | 74 | 2 | 64.99 | 63.27 | 120.0 |
| Biomni + Sonnet 5 | 67 | 9 | 69.01 | 60.86 | 13.5 |
| Minimal + GLM-5.1 | 71 | 5 | 64.98 | 60.70 | 25.8 |
| OpenCode + Opus 4.6 | 63 | 13 | 72.82 | 60.38 | 58.3 |
| Minimal + Gemini-3.1-Pro | 73 | 3 | 61.30 | 58.88 | 3.9 |
| Minimal + Opus 4.6 | 67 | 9 | 66.26 | 58.41 | 49.9 |
| STELLA + Sonnet 5 | 60 | 16 | 69.64 | 54.98 | 25.9 |
| Minimal + Qwen3.6-Plus | 76 | 0 | 54.99 | 54.99 | 9.4 |
| MLMaster2 + DeepSeek-V4-Pro | 63 | 13 | 64.57 | 53.53 | 120.0 |
| Minimal + Gemma-4-31B | 60 | 16 | 57.72 | 45.57 | 31.7 |
| Minimal + DeepSeek-V3.2 | 55 | 21 | 55.01 | 39.81 | 8.7 |
| **Best-per-task Upper Bound** | **76** | **0** | **79.63** | **79.63** | - |

### Fixed-Backbone Scaffold Ablation (DeepSeek-V3.2)
To rigorously isolate the role of agent scaffolds independent of base model intellect, 5 agent architectures were benchmarked with an identical DeepSeek-V3.2 backbone:

| Scaffold (All DeepSeek-V3.2) | Successful (OK) | Failed (Fail) | Primary Failure Modes | Valid-Only Avg | Penalized Task Avg | Mean Runtime (min) |
|---|---|---|---|---|---|---|
| MLEvolve (Evolutionary Search) | 69 | 7 | Timeout: 5, ID mm: 2 | 63.46 | 57.62 | 120.0 |
| Biomni (Biomedical Tool Env) | 60 | 16 | No sub.: 8, Timeout: 8 | 58.80 | 46.42 | 37.2 |
| MLMaster2 (Hierarchical Cache) | 49 | 27 | Timeout: 27 | 63.50 | 40.93 | 120.0 |
| Minimal (Extract-Run-Repair) | 55 | 21 | No sub.: 12, ID mm: 9 | 55.01 | 39.81 | 8.7 |
| STELLA (Multi-Agent Team) | 49 | 27 | No sub.: 18, Timeout: 6, Const.: 3 | 55.45 | 35.77 | 52.1 |

### Key Findings
- **General-purpose coding harnesses surpass domain-specialized agents**: Codex with GPT-6 Astra (73.91) and Claude Code with Opus 5.5 (73.79) dominate the benchmark, comfortably exceeding biomedical specialists Biomni (60.86) and STELLA (54.98). Mature CLI coding harnesses offer superior file inspection, command execution, and error recovery, whereas biomedical tools frequently introduce orchestration bloat and brittle dependencies.
- **Execution reliability is as critical as predictive modeling prowess**: Across 1,368 total runs, 143 failures occurred (10.5% failure rate). Missing submissions (45.5%) and timeouts (37.8%) accounted for 83.2% of all failures. Claude Code with Opus 5 achieved the highest raw predictive quality on completed tasks (79.13), yet suffered 13 failures, pulling its penalized score down to 65.59.
- **Scaffold complexity incurs severe context and runtime penalties**: Under a shared DeepSeek-V3.2 backbone, STELLA scored lower than the bare Minimal runner (35.77 vs. 39.81). Log inspections reveal that STELLA's multi-agent dialogues accumulated massive conversational histories that breached DeepSeek's 163K-token context window (9 context errors), while MLMaster2's exhaustive search loops exhausted the 2-hour budget across 27 tasks.
- **Marked domain heterogeneity across biomedical problems**: Single-cell biology was the most successfully solved domain (mean penalized score 73.0), followed by chemical biology (69.2). Conversely, text-integrated tasks (46.4) and 3D protein structure prediction (54.7) proved substantially more difficult. The hardest individual task, gene regulatory network inference, averaged only 22.4.
- **Test-time budget scaling exhibits domain-specific returns**: Extending MLEvolve's runtime budget from 2 hours to 12 hours boosted chemical biology by 14.7 percentage points (from 63.4 to 78.1, improving all 8 tasks, with `bace1` recovering from a 2h crash to score 87.0). However, phenotype-disease tasks improved by merely 0.5 points, demonstrating that brute-force compute expansion cannot overcome underlying representation bottlenecks in complex clinical regimes.

## Highlights & Insights
- **First comprehensive end-to-end BioML coding benchmark**: BioXArena successfully transitions biomedical agent evaluation from passive question-answering toward autonomous scientific problem solving, bridging raw multi-source biological data directly with deployed predictive pipelines.
- **Rigorous contamination audit via source-identity masking**: The paired masking ablation systematically invalidates the hypothesis that agents achieve high performance via simple database memorization, establishing that models genuinely infer patterns from input feature matrices.
- **Crucial trade-off between scaffolding complexity and completion rates**: Complex multi-agent topologies and multi-step reasoning trees frequently collapse in long-horizon scientific tasks without stringent context compaction and time management, often proving inferior to streamlined, robust execution runners.

## Limitations & Future Work
- **Author-admitted limitations**: Due to cluster budget constraints, primary leaderboard evaluations reflect single runs per configuration (with robustness repeats limited to baseline subsets); furthermore, the 2-hour per-task limit implicitly biased agents toward fast gradient-boosted trees (GBDTs) over deep 3D equivariant molecular networks.
- **Observed limitations**: While test labels are kept strictly private, public distribution splits for classic benchmark datasets remain accessible, leaving subtle distribution-level prior exposure an ongoing open question.
- **Future directions**: Incorporating adaptive compute scaling governed by task hardness, introducing test-time verification loops, and building domain-native sandboxed execution environments for specialized structural biology packages.

## Related Work & Insights
- **vs BioML-bench**: BioML-bench covers only 24 tasks across 4 domains (with 29.2% multimodal inputs) evaluated primarily via Kaggle medals; BioXArena expands to 76 tasks across 9 domains with 60.5% multimodal tasks and unified biology-aware continuous grading.
- **vs LAB-Bench / BixBench / BiomniBench**: Prior works emphasize literature QA, pipeline orchestration, or LLM-judged analysis traces without requiring executable model training and held-out prediction; BioXArena demands end-to-end code synthesis, training, and blind submission.
- **vs MLE-bench**: MLE-bench benchmarks general competitive data science (predominantly standard tabular and computer vision tasks); BioXArena provides specialized interfaces for atomic 3D structures, single-cell multi-omics, and regulatory genomic sequences.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first standardized, 76-task multimodal biomedical machine learning coding benchmark, expanding the frontier of AI for Science agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Encompasses 18 agent-backbone configurations, matched-scaffold and matched-backbone ablations, 12-hour budget scaling, and systematic failure-mode taxonomy.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally rigorous and well-structured, featuring lucid definitions of multimodal criteria and precise metric normalization.
- Value: ⭐⭐⭐⭐⭐ Delivers vital empirical baselines and foundational infrastructure for the deployment of autonomous coding agents in biomedical discovery.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] GroupMemBench: Benchmarking LLM Agent Memory in Multi-Party Conversations](groupmembench_benchmarking_llm_agent_memory_in_multi_party_conversations.md)
- [\[NeurIPS 2026\] LITMUS: Benchmarking Behavioral Jailbreaks of LLM Agents in Real OS Environments](litmus_benchmarking_behavioral_jailbreaks_of_llm_agents_in_real_os_environm.md)
- [\[NeurIPS 2026\] SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks](skillsbench_benchmarking_how_well_agent_skills_work_across_diverse_tasks.md)
- [\[ICLR 2026\] CoMind: Towards Community-Driven Agents for Machine Learning Engineering](../../ICLR2026/llm_agent/comind_towards_community-driven_agents_for_machine_learning_engineering.md)
- [\[NeurIPS 2026\] Can LLM Agents Respond to Disasters? Benchmarking Heterogeneous Geospatial Reasoning in Emergency Operations](can_llm_agents_respond_to_disasters_benchmarking_heterogeneous_geospatial_reason.md)

</div>

<!-- RELATED:END -->
