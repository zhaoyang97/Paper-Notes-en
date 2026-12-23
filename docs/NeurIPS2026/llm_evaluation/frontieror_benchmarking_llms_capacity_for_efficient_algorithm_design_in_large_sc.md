---
title: >-
  [Paper Note] FrontierOR: Benchmarking LLMs' Capacity for Efficient Algorithm Design in Large-Scale Optimization
description: >-
  [NeurIPS 2026][LLM Evaluation][Operations Research Benchmarking] Moving beyond toy-scale mathematical formulation, FrontierOR establishes a benchmark of 180 large-scale optimization tasks from top OR journals with instances up to 10^7 variables/constraints, evaluating LLMs on scalable algorithm engineering and quality-time efficiency against commercial solver baselines.
tags:
  - NeurIPS 2026
  - LLM Evaluation
  - Operations Research
  - Algorithm Design
  - Large-Scale Optimization
  - Self-Evolving Agents
  - Quality-Time Efficiency
date: 2026-10-30
content_hash: 5720d552dfc7d078
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_evaluation/frontieror_benchmarking_llms_capacity_for_efficient_algorithm_design_in_large_sc/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_evaluation/frontieror_benchmarking_llms_capacity_for_efficient_algorithm_design_in_large_sc/) for clean math rendering, diagrams, and cross-venue search.

# FrontierOR: Benchmarking LLMs' Capacity for Efficient Algorithm Design in Large-Scale Optimization

**Conference**: NeurIPS 2026  
**arXiv**: [2605.25246](https://arxiv.org/abs/2605.25246)  
**Code**: [https://github.com/Minw913/FrontierOR](https://github.com/Minw913/FrontierOR)  
**Area**: LLM Evaluation  
**Keywords**: Operations Research Benchmarking, Algorithm Design, Large Language Models, Large-Scale Optimization, Quality-Time Efficiency  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_evaluation/frontieror_benchmarking_llms_capacity_for_efficient_algorithm_design_in_large_sc/](https://en.papernotes.org/NeurIPS2026/llm_evaluation/frontieror_benchmarking_llms_capacity_for_efficient_algorithm_design_in_large_sc/)  

## TL;DR
Addressing the gap where existing benchmarks only assess toy-scale modeling and direct solver calls, FrontierOR introduces 180 literature-grounded large-scale optimization tasks with up to $10^7$ variables and constraints, evaluating frontier LLMs and self-evolving agents on feasibility, solution quality, and quality-time efficiency against verified Gurobi baselines.

## Background & Motivation
Recent advancements in large language models have driven widespread interest in automating operations research modeling and solver-executable code generation. Well-known benchmarks such as NL4OPT, OptiMUS, OptiBench, and ORLM have significantly improved the ability of models to convert natural-language problem specifications into formal mixed-integer programs. However, in practical industrial operations research, the fundamental hurdle is rarely limited to formulating a textbook-valid mathematical program. Real-world decision problems require scalable algorithm design that exploits latent mathematical structures—such as block angularity, temporal coupling, sparsity, cutting planes, or scenario trees—to deliver competitive solutions under tight wall-clock time and memory budgets.

Current benchmarks exhibit a substantial blind spot in evaluating this operational capability. Traditional optimization libraries like TSPLIB, MIPLIB 2017, and CVRPLIB provide extensive numerical instances but lack end-to-end natural-language problem formulations, preventing the evaluation of the full reasoning pipeline from business requirements to code execution. Meanwhile, existing LLM-for-optimization benchmarks (such as CO-Bench, HeuriGym, and GraphArena) remain confined to a small set of classic combinatorial toy problems at scales far below industrial practice. When real-world decision problems scale to $10^5 \sim 10^7$ variables and constraints, monolithic solver formulations reliably trigger combinatorial explosion or out-of-memory crashes, where commercial solvers like Gurobi fail to reach optimality within an hour on 46% of large instances.

Bridging the divide between symbolic formulation correctness and practical algorithmic scalability requires a rigorous evaluation framework grounded in peer-reviewed literature, powered by scalable instances, and secured by hidden expert evaluators. **Core idea: Construct FrontierOR, the first literature-grounded benchmark consisting of 180 complex optimization tasks derived from top OR journals, complete with hidden standalone feasibility checkers and a quality-time efficiency (QTE) metric to systematically evaluate whether LLMs and self-evolving agents can design scalable algorithms that outperform commercial solvers.**

## Method

### Overall Architecture
FrontierOR evaluates the end-to-end capacity of LLMs to read natural-language business problem descriptions and output executable optimization code without exposure to mathematical equations or algorithmic hints. The input presented to the model comprises continuous prose describing operational logic alongside standardized instance and solution JSON schemas. The evaluation architecture cascades through a lightweight tiny-instance gate to filter execution failures early, followed by full execution on large-scale instances evaluated against hidden Gurobi reference solutions and standalone Python feasibility checkers curated through multi-round expert verification.

The benchmark construction and model evaluation pipeline is illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Natural Language Problem Description + I/O Schema"] --> LLM["Evaluated LLM / Self-Evolving Agent"]
    LLM --> Code["Generated Executable Optimization Program"]
    Code --> D1["Literature Grounding & Tiny-Instance Gating<br/>Timeout / Infeasible / Gap > 10% Early Filter"]
    D1 -->|Passes Gate| D2["Dual Expert Audit & Standalone Feasibility Check<br/>Hard Constraint & Domain Re-computation"]
    D2 -->|Feasible Solution| D3["Multi-Dimensional Quality-Time Metric System<br/>Objective Gap & Runtime vs. Gurobi Baseline"]
    D3 --> Out["Evaluation Report (Exec, Feas, Sol.q, QTE)"]
```

### Key Designs

**1. Literature-Grounded Task Curation and Tiny-Instance Functional Gating: Structural Realism with Efficient Screening**
The benchmark tasks are extracted from 180 papers published in premier OR journals, including Operations Research, Management Science, INFORMS Journal on Computing, and Transportation Science (with 38% published in 2020 or later). These cover 5 optimization paradigms (MIP, MINLP, DRO, etc.) across 9 major problem families (routing, scheduling, facility location, resource allocation). On the smallest tier of large instances, a median problem contains approximately 40,000 decision variables and 18,000 constraints, scaling up to $10^7$ scale. To mitigate the immense computational expense of running non-viable code on massive instances, FrontierOR introduces a tiny-instance gate: generated programs are first tested on minimal instances solvable in seconds. A candidate is rejected immediately if it throws runtime errors, outputs infeasible decisions, or yields an optimality gap exceeding 10%, preventing unproductive timeouts on heavy test instances.

**2. Dual-Layer Quality Assurance and Standalone Feasibility Checkers: Eliminating Solver Hallucinations and Exploits**
To guarantee evaluation integrity, every task undergoes an automated cross-verification loop and a three-week audit by 15 OR domain experts. Rather than trusting self-reported objective values output by generated scripts, FrontierOR deploys independent Python checkers that verify candidate solutions directly against the problem's raw constraints:
- Each checker verifies variable domains (binary integrality, bounds, non-negativity) and re-evaluates all hard physical and operational constraints under strict numerical tolerances, assigning zero credit to any violating solution regardless of reported objective values;
- Checkers independently recompute the true objective function from the reported decision variables, neutralizing model hallucinations or unpenalized relaxation exploits;
- Expert auditors cross-examine formulation fidelity, verify that natural-language descriptions leave no ambiguous interpretations, and ensure the checker evaluates fundamental problem constraints rather than solver-specific auxiliary reformulation artifacts.

**3. Quality-Time Multi-Dimensional Efficiency Metrics: Measuring Algorithmic Supremacy Beyond Direct Solver Calls**
Moving beyond binary formulation accuracy, FrontierOR introduces four primary metrics: Execution Rate, Feasibility, Solution Quality (reaching an objective within 1% of or better than Gurobi within the time budget), and Quality-Time Efficiency (QTE), which requires returning a feasible solution within 1% of Gurobi while running strictly faster than or equal to Gurobi's wall-clock time. To preserve fine-grained magnitude information beyond thresholded pass rates, continuous measures $\Delta q$ and $\Delta t$ are formulated:
$$\Delta q = \delta \cdot \frac{o_{\text{ref}}(T) - o_{\text{cand}}(T)}{\max(|o_{\text{cand}}(T)|, |o_{\text{ref}}(T)|)} \in [-1, 1]$$
$$\Delta t = \frac{2}{\pi} \arctan\left(\log \frac{t_{\text{ref}}(Q)}{t_{\text{cand}}(Q)}\right) \in (-1, 1)$$
where $\delta \in \{+1, -1\}$ denotes the optimization direction ($+1$ for minimization, $-1$ for maximization), $o_{\text{ref}}$ and $o_{\text{cand}}$ denote best objectives at common budget $T$ (1 hour), and $t(Q)$ is the wall-clock time required to first attain the 1% quality threshold $Q$. This formulation captures continuous runtime acceleration achieved by decomposition, warm-starting, local search, and matheuristics over generic solvers.

## Key Experimental Results

### Main Results
All experiments were executed on single CPU cores (AMD EPYC 9554) in isolated Docker containers with Python 3.13 and Gurobi 12. Seven state-of-the-art LLMs were evaluated under one-shot generation across the Full set ($n=180$) and the Hard subset ($n=50$, featuring combinatorial blow-up where Gurobi fails to prove optimality within 1 hour).

| Model Class | Model Name | Full Exec. | Full Feas. | Full Sol. q. | Full QTE | Hard Exec. | Hard Feas. | Hard Sol. q. | Hard QTE |
|---|---|---|---|---|---|---|---|---|---|
| Frontier LLMs | Claude Opus 4.6 | 0.93 | **0.62** | 0.48 | **0.31** | 0.94 | 0.60 | **0.44** | **0.32** |
| Frontier LLMs | GPT-5.3-Codex | **0.98** | 0.60 | 0.48 | 0.26 | 0.98 | 0.49 | 0.30 | 0.18 |
| Frontier LLMs | Gemini 3.1 Pro | 0.93 | 0.61 | **0.52** | 0.25 | **1.00** | **0.64** | **0.44** | 0.22 |
| Cost-effective / Open | DeepSeek-R1 | 0.74 | 0.42 | 0.31 | 0.17 | 0.82 | 0.37 | 0.20 | 0.11 |
| Cost-effective / Open | Grok-4.20-beta | 0.74 | 0.28 | 0.22 | 0.13 | 0.76 | 0.20 | 0.14 | 0.06 |
| Cost-effective / Open | Qwen3-Coder-Plus | 0.60 | 0.26 | 0.20 | 0.09 | 0.52 | 0.21 | 0.12 | 0.07 |
| Cost-effective / Open | LLaMA-4-Maverick | 0.47 | 0.18 | 0.13 | 0.06 | 0.52 | 0.13 | 0.07 | 0.02 |

### Self-Evolving Frameworks
On the top 40% most challenging Hard tasks (20 tasks where one-shot generation showed lowest feasibility, quality, and runtime), three inference-time self-evolving frameworks were evaluated using GPT-5.3-Codex as the shared backbone with an identical one-shot seed program and a 30-candidate budget.

| Framework | Search Paradigm | Exec. Rate | Feasibility | Solution Quality | QTE (Beat Gurobi) |
|---|---|---|---|---|---|
| One-Shot Baseline | Direct zero-turn synthesis | 0.80 | 0.45 | 0.18 | 0.15 |
| EoH (Evolution of Heuristics) | Prompt-guided joint thought-code exploration | 0.78 | 0.72 | 0.43 | 0.33 |
| OpenEvolve (MAP-Elites) | Archive-driven in-family evolutionary mutation | **1.00** | 0.92 | 0.61 | 0.49 |
| CORAL (Multi-Agent Memory) | Multi-agent autonomous exploration & memory reuse | **1.00** | **1.00** | **0.67** | **0.50** |

### Key Findings
- **Execution is solved, but high-dimensional algorithmic feasibility remains the core barrier**: Leading frontier models achieved execution rates between 93% and 100%, yet large-instance feasibility lagged behind at 49%~64%. On the Hard subset, the highest one-shot QTE reached only 32% (Claude Opus 4.6), demonstrating that writing executable syntax does not translate into mastering structural algorithmic scalability.
- **Stratification of algorithmic paradigms**: Cost-effective models defaulted almost exclusively to monolithic solver invocations (LLaMA-4-Maverick at 99%, Qwen3-Coder-Plus at 72%), rapidly timing out on large instances. In contrast, frontier models actively generated diverse algorithmic templates; Claude Opus 4.6 allocated only 37% of solutions to monolithic solver calls, distributing 27% to local search/metaheuristics and 27% to matheuristic/hybrid methods, which directly explains its superior QTE.
- **Failure modes transition along the capability frontier**: Weaker models primarily failed at early stages due to mathematical formulation flaws, missing constraints, or schema mismatches. Frontier models largely eliminated basic modeling errors, with remaining failures concentrated in heuristic search stagnation and inability to close optimality gaps on large-scale NP-hard instances.
- **Test-time self-evolution delivers major leaps on hard instances**: On the 20 most difficult tasks, agentic self-evolution with evaluation feedback lifted feasibility from 45% to 100% and expanded QTE from 15% to 50% under CORAL. Cross-agent memory sharing enabled agents to assemble disparate algorithmic components (e.g., greedy bucket heuristics, cutting pattern enumeration, and restricted MIP polish) into highly competitive hybrid algorithms.

## Highlights & Insights
- **From Modeling Assistants to Algorithm Engineers**: FrontierOR marks a fundamental paradigm shift from evaluating LLMs as passive mathematical translators on textbook toys to testing them as algorithm engineers capable of delivering scalable code for multi-million-variable industrial problems.
- **Algorithmic Migration in Multi-Agent Memory**: Findings in CORAL highlight that persistent shared memory allows independent agent threads to cross-pollinate algorithmic modules—such as combining a fast construction heuristic developed by one agent with a specialized cutting-plane subproblem generated by another—discovering matheuristics that exceed single-agent exploration capabilities.
- **Continuous Normalized Efficiency Metrics**: The introduction of arctangent-squashed logarithmic speed ratios ($\Delta t$) and max-normalized objective gaps ($\Delta q$) offers a robust, continuous formulation for evaluating code efficiency across orders-of-magnitude runtime variations, serving as a clean reward signal for future RL training.

## Limitations & Future Work
- **Hardware and Concurrency Constraints**: Current evaluations are restricted to single-core CPU execution. Real-world large-scale OR frequently utilizes multi-threaded parallel Branch-and-Bound, GPU-accelerated first-order solvers, and distributed ADMM clusters.
- **Solver Monopoly in Baselines**: The reference suite relies exclusively on Gurobi 12. Incorporating open-source solvers (e.g., SCIP, HiGHS) and constraint programming (CP-SAT) engines would provide broader ground-truth calibration for open-source research.
- **Inference Compute Budget in Evolution**: Achieving 50% QTE on Hard tasks currently requires tens of agent iteration rounds and substantial inference compute. Developing adaptive stopping policies and budget-aware reasoning traces represents an essential next step.

## Related Work & Insights
- **vs NL4OPT / OptiMUS / ORLM**: Prior benchmarks focus on natural-language-to-MIP symbolic formulation fidelity on small problems solved via black-box solver calls. FrontierOR addresses problems where standard solvers time out or run out of memory, requiring deliberate structural decomposition and algorithmic customization.
- **vs CO-Bench / HeuriGym**: Existing heuristic algorithm benchmarks evaluate a handful of classic graph problems (TSP, CVRP). FrontierOR spans 180 heterogeneous industrial problems from top journals with decisions scaling to $10^7$ variables and constraints, presenting a far more challenging and realistic benchmark.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first literature-grounded large-scale optimization benchmark evaluating LLMs on scalable algorithm engineering rather than formulation alone.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 7 leading models and 3 self-evolving frameworks across 180 tasks, with continuous and discrete metric analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous problem definition, extensive empirical validation, and in-depth algorithmic failure mode dissections.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable evaluation suite and trajectory foundation for the intersection of LLMs, agentic RL, and operations research.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] RxnOptBench: Benchmarking LLMs for Reaction-Condition Optimization in Organic Methodology](https://en.papernotes.org/NeurIPS2026/llm_evaluation/rxnoptbench_benchmarking_llms_for_reaction-condition_optimization_in_organic_met/)
- [\[ICLR 2026\] SparseEval: Efficient Evaluation of Large Language Models by Sparse Optimization](../../ICLR2026/llm_evaluation/sparseeval_efficient_evaluation_of_large_language_models_by_sparse_optimization.md)
- [\[NeurIPS 2026\] Efficient Benchmarking Is Just Feature Selection and Multiple Regression](efficient_benchmarking_is_just_feature_selection_and_multiple_regression.md)
- [\[NeurIPS 2026\] BBOWP-Bench: Evaluating LLMs on Black-Box Optimization Word Problems](https://en.papernotes.org/NeurIPS2026/llm_evaluation/bbowp-bench_evaluating_llms_on_black-box_optimization_word_problems/)
- [\[NeurIPS 2025\] Toward Engineering AGI: Benchmarking the Engineering Design Capabilities of LLMs](../../NeurIPS2025/llm_evaluation/toward_engineering_agi_benchmarking_the_engineering_design_capabilities_of_llms.md)

</div>

<!-- RELATED:END -->
