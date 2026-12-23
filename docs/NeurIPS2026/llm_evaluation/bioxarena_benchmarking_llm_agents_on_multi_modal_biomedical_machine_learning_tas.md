---
title: >-
  [Paper Note] BioXArena: Benchmarking LLM Agents on Multi-modal Biomedical Machine Learning Tasks
description: >-
  [NeurIPS 2026][LLM Evaluation][biomedical machine learning] Addressing the gap where existing biomedical AI benchmarks emphasize question answering or narrow pipelines without evaluating end-to-end predictive modeling, BioXArena introduces a standardized benchmark comprising 76 end-to-end multi-modal machine learning tasks across 9 biomedical domains, systematically evaluating 18 agent-backbone configurations under controlled sandbox environments.
tags:
  - "NeurIPS 2026"
  - "LLM Evaluation"
  - "biomedical machine learning"
  - "large language model agents"
  - "automated model building"
  - "multimodal benchmark"
  - "code generation evaluation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/bioxarena_benchmarking_llm_agents_on_multi_modal_biomedical_machine_learning_tas/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/bioxarena_benchmarking_llm_agents_on_multi_modal_biomedical_machine_learning_tas/) for clean math rendering, diagrams, and cross-venue search.

# BioXArena: Benchmarking LLM Agents on Multi-modal Biomedical Machine Learning Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15766](https://arxiv.org/abs/2605.15766)  
**Code**: [https://github.com/bioxarena/bioxarena](https://github.com/bioxarena/bioxarena)  
**Area**: LLM Evaluation  
**Keywords**: biomedical machine learning, large language model agents, automated model building, multimodal benchmark, code generation evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/bioxarena_benchmarking_llm_agents_on_multi_modal_biomedical_machine_learning_tas/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/bioxarena_benchmarking_llm_agents_on_multi_modal_biomedical_machine_learning_tas/)  

## TL;DR
Addressing the gap where existing biomedical AI benchmarks emphasize question answering or narrow pipelines without evaluating end-to-end predictive modeling, BioXArena introduces a standardized benchmark comprising 76 end-to-end multi-modal machine learning tasks across 9 biomedical domains, systematically evaluating 18 agent-backbone configurations under controlled sandbox environments.

## Background & Motivation
Large language model (LLM) agents are rapidly progressing from passive question-answering engines into autonomous scientific practitioners capable of inspecting complex file systems, writing and debugging code, invoking specialized external tools, and executing complete scientific workflows. In general data science and machine learning engineering, benchmarks such as MLE-bench have demonstrated that agents can automate substantial portions of the model-building loop, spanning exploratory data analysis, feature engineering, architecture design, model training, and private test set inference. The potential impact is particularly profound in biomedical computing, where AI systems are urgently needed to build predictive models across diverse modalities including molecules, single-cell transcriptomics, histology and radiological images, protein 3D structures, and clinical phenotypes.

However, existing biomedical agent benchmarks exhibit critical blind spots. One line of work focuses primarily on biomedical reasoning, literature comprehension, and bioinformatics workflow orchestration (such as LAB-Bench, BixBench, BioProBench, and BiomniBench). These suites evaluate whether an agent can answer multiple-choice biology questions, describe wet-lab protocols, or execute pre-defined command-line scripts, but they never require agents to train predictive models on raw datasets or submit predictions for held-out evaluation. Conversely, existing biomedical machine learning coding benchmarks (such as AIRS-Bench or BioML-bench) remain severely constrained in scope, task scale, and data diversity: for example, BioML-bench comprises only 24 tasks largely sourced from Kaggle competitions, with only 29.2% involving multi-modal inputs, and relies heavily on pre-flattened tabular formats. They fail to reflect the heterogeneous data interfaces encountered in real biomedical research, such as paired multi-omics integration, spatial transcriptomics coordinate mapping, or raw 3D atomic structures.

To bridge this gap, a collaborative effort between machine learning and computational biology experts was undertaken to establish an end-to-end machine learning engineering benchmark mirroring authentic biomedical research interfaces. **The core idea is to establish BioXArena, an end-to-end biomedical machine learning coding benchmark comprising 76 expert-curated tasks across 9 core domains with high multi-modal and multi-source coverage (60.5% multi-modal and 88.2% multi-source), evaluating general-purpose coding agents, biomedical agents, and ML search systems under controlled sandboxes with biology-aware unified scoring.**

## Method

### Overall Architecture
BioXArena evaluates LLM agents on complete, self-contained biomedical machine learning tasks. The system architecture consists of curated and standardized Public Task Capsules, a strictly controlled sandbox execution environment, and an isolated private evaluator with biology-aware metric normalization. Each public capsule provides structured training inputs, unlabelled test features, a task specification document `description.md`, and a format-verifying `sample_submission.csv`. All candidate agents operate under an identical per-task resource budget (1 NVIDIA A100 GPU, 16 CPU cores, 96 GB RAM, and a 2-hour wall-clock limit) without external internet access. Agents must inspect the input data, engineer features, write executable Python code (`solution.py`), train predictive models, and emit a valid `submission.csv`, which is subsequently scored by held-out task-specific graders on a unified 0-to-100 scale.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["76 Curated Biomedical ML Data Sources<br/>(Sequence/Single-cell/Structure/Network/Chem/Perturb/Pheno/Imaging/Text)"] --> B["1. High-Heterogeneity Multi-Modal Task Standardization<br/>Standardized capsules with hidden private test labels"]
    B --> C["2. Unified Sandbox Execution & Fault-Tolerant Harness<br/>Controlled resources (A100 + 16 cores + 96GB) & 2h runtime budget"]
    C --> D["3. 18 Agent-Backbone Configurations for Autonomous Modeling<br/>Minimal runners / general coding harnesses / biomedical / ML search agents"]
    D --> E["4. Biology-Aware Held-Out Grading & Score Normalization<br/>Private evaluators / linear correlation rescaling / invalid output penalties"]
```

### Key Designs

**1. High-Heterogeneity Multi-Modal Task Standardization: Faithful Real-World Biomedical Interfaces**  
Unlike traditional benchmarks that flatten inputs into simplified single-table CSVs, BioXArena preserves the natural complexity and native formats of primary biomedical data. Curated from over 40 authoritative repositories and research literature, the 76 tasks span 9 foundational domains: sequence biology (10 tasks), single-cell biology (10 tasks), macromolecular structure (8 tasks), network biology (8 tasks), chemical biology (8 tasks), perturbation dynamics (8 tasks), phenotype–disease modeling (8 tasks), biomedical imaging (8 tasks), and text-integrated tasks (8 tasks). Crucially, 88.2% (67/76) of tasks require agents to integrate at least two distinct data sources or channels, and 60.5% (46/76) require combining distinct modality families (including tabular data, high-resolution microscopy/CT volumes, natural language questions, nucleotide/amino acid sequences, single-cell sparse count matrices, spatial coordinates, and PDB molecular structures). File formats include CSV, H5AD (AnnData), NPZ/NPY, PDB/mmCIF, WFDB biosignals, and compressed JSONL. Rigorous split strategies—such as MMseqs2 30% sequence identity clustering and Taylor–Butina fingerprint clustering—are enforced to prevent data leakage between training and held-out evaluation sets.

**2. Unified Sandbox Execution & Fault-Tolerant Harness: Controlled Resources and Full Traceability**  
To ensure strict reproducibility and isolate the effect of model architectures from environmental discrepancies, all agents execute inside isolated, internet-disabled Docker/Slurm containers under identical compute allocations (1 NVIDIA A100 80GB GPU, 16 CPU cores, 96 GB RAM, and a strict 2-hour wall-clock limit). The execution harness manages process isolation, enforces memory caps, and systematically logs complete execution traces, generated `solution.py` scripts, intermediate debugging attempts, training runtimes, and input/output token usage. The baseline Minimal runner implements a lean extract–execute–repair loop allowing up to 3 API-call retries for transient runtime crashes or missing files, providing a pure measure of base LLM coding capabilities without scaffolding confounders.

**3. Diverse Agent-Backbone Evaluation Array: Decoupling Scaffolds from LLM Capabilities**  
To untangle the relative contributions of underlying model intelligence versus agentic scaffolding, the benchmark benchmarks 18 distinct configurations across four major system paradigms:  
- *Minimal Runner Baseline*: A lean three-step extraction-execution-repair loop applied to 7 leading LLM backbones (GPT-5.6-sol, Claude Opus 4.6, Gemini-3.1-Pro, GLM-5.1, Qwen3.6-Plus, Gemma-4-31B, and DeepSeek-V3.2) to evaluate intrinsic modeling ability under a fixed scaffold;  
- *General-Purpose Coding Harnesses*: Mature command-line developer agents equipped with multi-turn shell interactions, file editing, and iterative self-repair, including OpenCode (GPT-5.6-sol, Opus 4.6), Codex (GPT-5.6-sol, GPT-6 Astra), and Claude Code (Opus 4.6, Opus 5, Opus 5.5);  
- *Specialized Biomedical Agents*: Agents equipped with domain-specific toolkits and literature priors, including Biomni (powered by Claude Sonnet 5 with an A1 ReAct loop) and STELLA (a multi-agent architecture featuring Dev, Tool-Creation, and Critic agents, powered by Sonnet 5);  
- *Machine Learning Search Systems*: Long-horizon code exploration engines, including MLMaster2 (Monte Carlo Tree Search with DeepSeek-V4-Pro) and MLEvolve (Monte Carlo Graph Search with 5 specialized sub-agents—Draft, Improve, Debug, Evolution, and Fusion—powered by Gemini-3.1-Pro).

**4. Biology-Aware Held-Out Grading & Score Normalization: Unified Metric Formulation**  
Biomedical predictive tasks exhibit severe class imbalances, skewed distributions, and domain-specific validation constraints. Standard classification accuracy is often misleading. BioXArena assigns 9 distinct metric families strictly aligned with the underlying biological objective: continuous expression or binding affinity regression utilizes Pearson correlation or Spearman rank correlation; rare-positive identification (such as sparse transcription factor binding sites or protein interface residues) utilizes AUPRC; imbalanced multi-class diagnostic categorization utilizes Macro-F1 or Macro ROC-AUC; clinical survival prognosis utilizes C-index; and structural modeling utilizes TM-score or mean Dice. To construct an aggregate leaderboard across heterogeneous domains, all metrics are mapped to a standardized $[0, 100]$ interval. Specifically, Pearson and Spearman correlation coefficients $r \in [-1, 1]$ are linearly rescaled via:
$$S = \frac{r + 1}{2} \times 100$$
such that $r=0$ (chance/uncorrelated) maps to 50, $r=-1$ maps to 0, and $r=1$ maps to 100. Any invalid submission—such as constant regression outputs yielding undefined division-by-zero variance, non-finite NaN/Inf predictions, misaligned sample IDs, or execution timeouts—receives a penalized score of 0, ensuring that systems cannot inflate overall averages by submitting trivial constant baselines.

## Key Experimental Results

### Main Results
Across the full evaluation of 76 tasks under penalized scoring (where uncompleted or invalid tasks receive 0 points), general-purpose coding agents consistently outperformed both specialized biomedical agents and evolutionary search harnesses. Codex (GPT-6 Astra) achieved the highest overall score of 73.91 with a perfect 76/76 completion record, closely followed by Claude Code (Opus 5.5) at 73.79 (72/76 valid submissions).

| Configuration (Harness + Backbone) | Submissions OK (OK / 76) | Failures (Fail) | Successful Task Mean | Penalized Overall Mean | Mean Time (min) |
|---|---|---|---|---|---|
| **Codex + GPT-6 Astra** | **76** | **0** | **73.9** | **73.91** | 16.4 |
| **Claude Code + Opus 5.5** | 72 | 4 | 77.9 | **73.79** | 28.0 |
| **OpenCode + GPT-5.6-sol** | 75 | 1 | 69.6 | 68.69 | 18.6 |
| **Codex + GPT-5.6-sol** | **76** | **0** | 68.7 | 68.67 | 7.7 |
| **Claude Code + Opus 5** | 63 | 13 | **79.1** | 65.59 | 70.8 |
| **Minimal + GPT-5.6-sol** | 75 | 1 | 66.2 | 65.35 | 4.8 |
| **Claude Code + Opus 4.6** | 69 | 7 | 71.1 | 64.55 | 45.3 |
| **MLEvolve + Gemini-3.1-Pro** | 74 | 2 | 65.0 | 63.27 | 120.0 |
| **Biomni + Sonnet 5** | 67 | 9 | 69.0 | 60.86 | 13.5 |
| **Minimal + GLM-5.1** | 72 | 4 | 64.1 | 60.70 | 25.8 |
| **OpenCode + Opus 4.6** | 63 | 13 | 72.8 | 60.38 | 58.3 |
| **Minimal + Gemini-3.1-Pro** | 72 | 4 | 62.2 | 58.88 | 3.9 |
| **Minimal + Opus 4.6** | 67 | 9 | 66.3 | 58.41 | 49.9 |
| **STELLA + Sonnet 5** | 60 | 16 | 69.6 | 54.98 | 25.9 |
| **Minimal + Qwen3.6-Plus** | 71 | 5 | 58.9 | 54.99 | 9.4 |
| **MLMaster2 + DeepSeek-V4-Pro** | 63 | 13 | 64.6 | 53.53 | 120.0 |
| **Minimal + Gemma-4-31B** | 55 | 21 | 63.0 | 45.57 | 31.7 |
| **Minimal + DeepSeek-V3.2** | 55 | 21 | 55.0 | 39.81 | 8.7 |

### Ablation Study
#### 1. Controlled Scaffold Comparison with a Fixed Backbone (DeepSeek-V3.2)
To eliminate the confounding influence of varying LLM base capabilities, five distinct agent scaffolds were evaluated while fixing DeepSeek-V3.2 as the underlying model. MLEvolve achieved the highest overall score through structured program search. In contrast, STELLA suffered from extreme context window accumulation across its manager and sub-agent roles, exhausting the 163,840-token context limit on 9 tasks and failing on 27 tasks overall, ultimately falling below the simple Minimal runner.

| Scaffold (Fixed DeepSeek-V3.2) | Completed Tasks (OK / 76) | Successful Task Mean | Penalized Overall Mean | Key Failure Modes / Bottlenecks |
|---|---|---|---|---|
| **MLEvolve (MCGS search)** | **69** | **63.5** | **57.62** | Consumes full 120 min, but yields robust code execution |
| **Biomni (A1 ReAct agent)** | 60 | 58.8 | 46.42 | Domain tools frequently failed or yielded empty responses |
| **MLMaster2 (MCTS search)** | 49 | **63.5** | 40.93 | Excessive internal candidate training led to 27 timeouts |
| **Minimal (3-attempt loop)** | 55 | 55.0 | 39.81 | Lacks tool feedback; unrecoverable upon basic package errors |
| **STELLA (Multi-agent dev/critic)** | 49 | 55.5 | 35.77 | Context window overflow (9 tasks) and early exits |

#### 2. Time-Budget Scaling: MLEvolve 2h vs. 12h
In an extended search study on Chemical Biology and Phenotype–Disease domains, MLEvolve (with Gemini-3.1-Pro) was allocated 12 hours per task compared to the standard 2-hour budget:

| Domain | 2h Penalized Score | 12h Penalized Score | Gain ($\Delta$) | Improved Tasks | Top Single Task Gain |
|---|---|---|---|---|---|
| **Chemical Biology** | 63.4 | 78.1 | **+14.7** | 8 / 8 | BACE1 affinity (+87.0, timed out at 2h) |
| **Phenotype–Disease** | 59.5 | 60.0 | **+0.5** | 3 / 8 | Breast-cancer subtype (+12.1) |

### Key Findings
- **General Coding Scaffolds Outperform Biomedical Agents**: Mature developer harnesses (Codex and Claude Code) substantially outperformed biology-specialized frameworks (Biomni and STELLA). In complex end-to-end ML coding, broad system tool proficiency, disciplined context management, and iterative shell debugging prove far more critical than pre-configured biological toolkits.
- **Failures Dominated by Execution Robustness Rather than Biology Knowledge**: Across all 1,368 agent-task evaluations, 143 resulted in failure. Missing submissions (45.5%) and execution timeouts (37.8%) collectively accounted for 83.2% of all failures, whereas NaN/Inf predictions (0.7%) and formatting errors were negligible. Most failures stem from package dependency issues, GPU out-of-memory errors, or unmanaged infinite loops.
- **Single-Cell Tasks Are Easiest; Text-Integrated Multimodal Is Hardest**: Across all 18 systems, single-cell analysis achieved the highest average domain score (73.0), benefiting from mature standard software ecosystems (Scanpy, AnnData). Conversely, text-integrated tasks (46.4) and macromolecular structure tasks (54.7) proved the most challenging due to complex multi-modal alignment across clinical text, images, and 3D coordinates.
- **Polarized Model Family Preferences**: Audits of emitted code show that agents overwhelmingly select gradient boosted trees (LightGBM/XGBoost) for tabular chemical and phenotypic tasks, while adopting pre-trained Transformer encoders or custom PyTorch neural networks for sequence, structure, and single-cell tasks.

## Highlights & Insights
- **Substantial Multi-Modal & Multi-Source Coverage**: Unlike prior Kaggle-centric benchmarks, 60.5% of tasks combine distinct modality families, providing the first realistic testbed for complex multimodal alignment in computational biology.
- **Source-Identity De-contamination Verification**: A paired ablation masking explicit source names, URLs, and sample IDs across 10 rich CSV tasks produced an average delta of +0.85 points, verifying that high agent scores reflect genuine modeling capacity rather than pre-training data memorization.
- **Best-Per-Task Upper Bound Indicates Integration Potential**: An oracle ensemble combining the top-scoring configuration per task reaches an average score of 79.63, surpassing the best single model (73.91) by 5.72 points. This indicates substantial complementary strengths across different agent paradigms.

## Limitations & Future Work
- **High Compute Footprint Precludes Multi-Seed Main Runs**: Executing 18 configurations across 76 tasks with 2-hour allocations required extensive HPC resources, limiting the primary leaderboard to single runs per configuration (supplemented by robustness subsets in the appendix).
- **Time Limits Restrict Deep Foundation Model Fine-Tuning**: The 2-hour budget naturally encourages agents to adopt tabular baselines or shallow neural networks rather than performing full fine-tuning of massive foundation models (e.g., ESM-2, scGPT, or whole-slide pathology encoders).
- **Retrospective Nature Excludes Active Wet-Lab Loops**: The benchmark evaluates retrospective predictive accuracy on static datasets, omitting active learning capabilities such as iterative wet-lab hypothesis generation and closed-loop experimental design.

## Related Work & Insights
- **vs. BioML-bench**: BioML-bench evaluates only 24 tasks with 29.2% multimodal coverage; BioXArena quadruples the task count to 76 across 9 domains with 60.5% multimodal tasks and 8.6x larger median training size.
- **vs. LAB-Bench & BixBench**: These prior suites evaluate biological question answering and bioinformatics pipeline execution traces without requiring executable model training and private test prediction.
- **vs. MLE-bench**: MLE-bench evaluates general Kaggle ML competitions; BioXArena specializes in heterogeneous biomedical data interfaces, non-standard multi-omics files, and biology-aware evaluation metrics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering large-scale, 9-domain multimodal benchmark for end-to-end biomedical ML coding agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 18 agent-backbone systems with controlled ablations on scaffolds, backbones, and time scaling.
- Writing Quality: ⭐⭐⭐⭐⭐ Highly transparent methodology, thorough metric justification, and comprehensive supplementary documentation.
- Value: ⭐⭐⭐⭐⭐ Sets a new standard for AI-for-Science autonomous agent evaluation with direct relevance to real-world biomedical discovery.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Can We Predict Before Executing Machine Learning Agents?](../../ACL2026/llm_evaluation/can_we_predict_before_executing_machine_learning_agents.md)
- [\[ICLR 2026\] Contamination Detection for VLMs Using Multi-Modal Semantic Perturbations](../../ICLR2026/llm_evaluation/contamination_detection_for_vlms_using_multimodal_semantic_perturbations.md)
- [\[NeurIPS 2026\] PotARCin: Multi-Dimensional Evaluation of Skill Acquisition in Abstract Reasoning Tasks](https://en.papernotes.org/NeurIPS2026/llm_evaluation/potarcin_multi-dimensional_evaluation_of_skill_acquisition_in_abstract_reasoning/)
- [\[NeurIPS 2026\] TSNBench: Benchmarking LLM Proficiency in Time-Sensitive Networking](https://en.papernotes.org/NeurIPS2026/llm_evaluation/tsnbench_benchmarking_llm_proficiency_in_time-sensitive/)
- [\[ICML 2026\] Multi$^2$: Hierarchical Multi-Agent Decision-Making with LLM-Based Agents in Interactive Environments](../../ICML2026/llm_evaluation/multi2_hierarchical_multi-agent_decision-making_with_llm-based_agents_in_interac.md)

</div>

<!-- RELATED:END -->
