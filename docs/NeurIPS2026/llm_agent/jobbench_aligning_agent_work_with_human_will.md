---
title: >-
  [Paper Note] JobBench: Aligning Agent Work With Human Will
description: >-
  [NeurIPS 2026][Others][Agent Evaluation] Evaluates AI agents on expert-delegated workflows across 35 occupations using heterogeneous workspaces and fact-anchored chained rubrics, where top models reach only 45.9%.
tags:
  - NeurIPS 2026
  - Others
  - Agent Evaluation
  - Chained Rubrics
  - AI Alignment
date: 2026-10-30
content_hash: 33b05c8e1cc34cb1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/jobbench_aligning_agent_work_with_human_will/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/jobbench_aligning_agent_work_with_human_will/) for clean math rendering, diagrams, and cross-venue search.

# JobBench: Aligning Agent Work With Human Will

**Conference**: NeurIPS 2026  
**arXiv**: [2605.26329](https://arxiv.org/abs/2605.26329)  
**OpenReview**: [https://openreview.net/forum?id=vnyibVJpri](https://openreview.net/forum?id=vnyibVJpri)  
**Code**: [https://github.com/Job-Bench/job-bench-eval](https://github.com/Job-Bench/job-bench-eval)  
**Area**: LLM Agent  
**Keywords**: Agent Evaluation, Occupational Benchmark, Human Will Alignment, Real Workflows, Chained Rubrics  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/jobbench_aligning_agent_work_with_human_will/](https://en.papernotes.org/NeurIPS2026/llm_agent/jobbench_aligning_agent_work_with_human_will/)  

## TL;DR
JobBench shifts the evaluation of workplace agents from economic replacement to human delegation desire, curating 130 realistic workspace tasks across 35 occupations evaluated under 4,631 fact-anchored chained criteria where frontier models max out at only 45.9%.

## Background & Motivation
The prevailing narrative around evaluating workplace AI agents has been framed almost exclusively in terms of economic exposure and displacement. Prior benchmarks such as GDPVal, the Remote Labor Index, and $OneMillion-Bench price professional activities by market wages or contractor pay and test whether an agent can independently produce polished deliverables. By treating the worker as labor to be eliminated and replaced, these benchmarks evaluate agents primarily on end-stage polish across clean, curated packets rather than the messy, multi-source evidence reconciliation that constitutes the true burden of professional knowledge work.

This replacement framing neglects a fundamental human-centered constraint: if AI agents are intended to share workspaces with professionals, evaluation criteria should reflect which duties workers themselves actually want to delegate. Domain experts do not necessarily wish to be replaced; rather, they urgently seek assistance with tedious, cross-source fact-checking, messy data reconciliation, and compliance auditing. Until recently, the absence of systematic, worker-elicited preferences prevented benchmark creators from mapping tasks to human delegation priorities rather than GDP exposure alone.

With the release of Workbank, which surveyed over 1,500 workers across O*NET duties regarding their desire to delegate tasks to AI, grounded delegation signals became accessible. **The core idea is to anchor benchmark design to human delegation preferences rather than gross economic output, evaluating agents across messy, heterogeneous workspaces with fact-anchored chained rubrics that award credit only when an entire professional reasoning trajectory holds together.**

## Method

### Overall Architecture
JobBench evaluates agentic performance across a structured pipeline: identifying high-desire duties from worker surveys, scaffolding them into realistic heterogeneous workspaces, having agents execute end-to-end multi-step analyses, and scoring deliverables using fact-anchored rubric chains.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Delegation Elicitation & Occupational Selection<br/>Workbank desire score > 3 & OEWS wage exposure"] --> B["Heterogeneous Workspace Packaging<br/>Unstructured files, conflicting evidence, public records"]
    B --> C["Agentic Execution & Tool Reasoning<br/>Multi-file reading, bash execution, conflict reconciliation"]
    C --> D["Fact-Anchored Chained Rubric Verification<br/>Joint credit awarded only if all binary criteria pass"]
    D --> E["Ecosystem Attention & Alignment Analysis<br/>Cross-referencing capability with arXiv papers & YC startups"]
```

### Key Designs

**1. Preference-Driven Task Selection and Heterogeneous Workspace Packaging**

Rather than assigning isolated document editing tasks over pre-cleaned inputs, JobBench selects 35 O*NET occupations spanning 10 SOC categories by filtering for high delegation willingness in Workbank (average score > 3.0 out of 5) combined with significant OEWS wage exposure. Domain experts recruited from Prolific and Upwork collaborated to construct 130 tasks (65 in the Main set and 65 in the Easy set). Each task is packaged as an isolated workspace containing an average of 3.9 heterogeneous reference files (up to 15 files per task across 17 formats including CSV, PDF, XLSX, DB, and DOCX). Over 51.7% of main-set files are authentic public records from agencies like the EPA, CDC, and municipal portals. Reference documents deliberately embed conflicting timestamps, divergent definitions, and formatting noise, compelling agents to locate, cross-check, and synthesize evidence rather than simply summarizing an already curated brief.

**2. Fact-Anchored Chained Rubrics for Rigorous Verification**

To prevent subjective scoring and the LLM-judge leniency common in open-ended evaluation, JobBench introduces a system of 4,631 objective binary criteria (averaging 35.6 per task). Each criterion is self-contained, binary, objective, and unambiguous. Rather than treating criteria as disconnected checklist items, rubrics are structured as multi-step reasoning chains representing the dependent arguments a human professional must defend. Credit is granted under an all-or-nothing constraint:

$$z_r = \prod_{c \in C_r} \mathbb{I}(c \text{ passes})$$

$$s_t = \frac{\sum_{r \in R_t} w_r z_r}{\sum_{r \in R_t} w_r}$$

where $C_r$ denotes the full sequence of binary criteria in rubric $r$, and $z_r \in \{0, 1\}$ indicates whether the entire chain passes. The normalized task score $s_t$ weights only chains where every single check holds true. An agent that produces a plausible final report but hallucinates an intermediate threshold calculation or skips a required audit step receives zero credit for that chain.

**3. Three-Stage Quality Filtering and Cost-Effective Evaluation**

To guarantee that all criteria are verifiable and achievable, candidate tasks pass through three quality gates: automated consistency auditing by an audit agent, domain-expert annotator review and pruning, and multi-agent solve trials requiring that the union of passed criteria across sampled runs exceeds 90%. Across the benchmark, 71% of candidate tasks survived, achieving an empirical union pass rate of 95.4%. Furthermore, to overcome the severe cost barriers of grading over 4,600 criteria, the authors validated the use of Grok-4.1-Fast against Claude Opus 4.5 as the rubric judge. The two judges agree within a 0.7% score variance, while reducing full-run evaluation costs by ~20× (from $38–$46 down to $1.50–$2.00).

## Key Experimental Results

### Main Results
The benchmark evaluated 36 model-scaffold configurations on JobBench-Main across four major agent scaffolds: Claude Code, Codex CLI, OpenCode, and OpenClaw.

| Model & Scaffold Configuration | Overall Score | Business & Finance | Computer & Math | Architecture & Engineering | Management | Arts & Media |
|---|---|---|---|---|---|---|
| Claude Opus-4.7 (Claude Code) | **45.9** | 46.1 | 39.2 | **46.6** | **38.8** | **64.2** |
| GPT-5.5 (Codex CLI) | 42.7 | **47.7** | **39.4** | 40.9 | 30.5 | 50.2 |
| GPT-5.4 (Codex CLI) | 38.9 | 38.2 | 34.6 | 35.9 | 23.5 | 51.8 |
| Claude Sonnet-4.6 (Claude Code) | 36.9 | 36.7 | 31.9 | 41.1 | 30.7 | 54.9 |
| Claude Opus-4.6 (Claude Code) | 36.7 | 33.7 | 38.0 | 38.8 | 29.2 | 42.8 |
| GPT-5.4 (OpenCode) | 34.6 | 28.9 | 36.2 | 41.6 | 14.1 | 49.5 |
| GPT-5.3-Codex (Codex CLI) | 33.7 | 31.4 | 35.1 | 22.9 | 20.1 | 48.7 |
| Claude Opus-4.5 (Claude Code) | 32.3 | 30.1 | 32.7 | 36.7 | 16.7 | 42.3 |
| Qwen-3.5-Plus (OpenCode) | 18.5 | 15.1 | 22.8 | 15.8 | 10.3 | 34.4 |
| MiniMax-M2.5 (OpenCode) | 14.8 | 12.2 | 18.1 | 14.2 | 6.74 | 22.5 |
| Gemini-3-Pro (OpenCode) | 11.4 | 11.8 | 12.0 | 12.9 | 8.71 | 11.3 |
| Grok-4.2-Fast (OpenCode) | 4.38 | 2.60 | 5.06 | 3.56 | 3.02 | 10.4 |

### Ablation Study & Complexity Analysis
The authors analyzed the performance gap between replacement-oriented benchmarks (GDPVal) and JobBench, the difficulty step from Easy to Main, and the sensitivity to agent scaffolds and reasoning effort.

| Evaluation Setting / Dimension | Model / Scaffold | Benchmark Score | Runtime Ratio | Trajectory Lines Ratio | Note |
|---|---|---|---|---|---|
| GDPVal Benchmark | GPT-5.4 (Codex) | 83.0 | 1.00× (baseline) | 1.00× (baseline) | Polished single-document editing approaches saturation |
| JobBench-Main | GPT-5.4 (Codex) | 38.9 | 2.40× | 1.30× | Demands multi-source cross-checking and handling conflicting data |
| JobBench-Easy | GPT-5.4 (Codex) | 67.2 | 0.95× | 1.05× | Local clean files without web search or multi-file conflicts |
| Reasoning Effort: Low | GPT-5.4 (Codex) | 33.2 | - | - | Prone to missing key cross-file audit steps |
| Reasoning Effort: xhigh | GPT-5.4 (Codex) | 40.2 | - | - | Scaling reasoning effort provides +7.0 pt monotonic gain |
| Scaffold Comparison (Claude Code) | Sonnet-4.6 | 36.9 | - | - | Strong terminal, file-editing, and tool integration |
| Scaffold Comparison (OpenClaw) | Sonnet-4.6 | 30.6 | - | - | Same base model drops by 6.3 pts across scaffolds |

### Key Findings
- **Substantial headroom across frontier models**: The strongest model-scaffold configuration, Claude Opus-4.7 on Claude Code, achieved only 45.9% on JobBench-Main, followed by GPT-5.5 on Codex CLI at 42.7%. Beyond the Claude and GPT model families, no configuration surpassed 19%, highlighting that existing agents struggle severely on tasks humans most want delegated.
- **Divergence from GDPVal**: While top frontier models approach saturation on GDPVal (GPT-5.4 scores 83.0), the same model plummets to 38.9 on JobBench-Main while consuming 2.4× more execution time, demonstrating that deliverable polish does not translate to robust multi-source reconciliation.
- **Scaffold impact equals model generation leap**: Changing the scaffolding tool (e.g., from Claude Code to OpenClaw for Sonnet-4.6, or Codex to OpenCode for GPT-5.4) produces performance gaps exceeding 4 to 6 percentage points, particularly in administrative, mathematical, and management domains.
- **External attention mismatch**: Analysis across 2,932 arXiv papers and 2,089 YC startups revealed a negative correlation with agent capabilities ($r = -0.15$ for papers, $r = -0.34$ for YC). Research disproportionately concentrates on computer science researchers, whereas startups pile into customer service and financial management, leaving high-desire manual audit duties comparatively neglected.

## Highlights & Insights
- **Conceptual Paradigm Shift**: JobBench pivots evaluation philosophy from replacement (how much labor cost can be eliminated) to augmentation (how effectively can an agent relieve human experts of tedious, error-prone auditing duties).
- **Chained Binary Rubrics**: Structuring evaluation as interconnected chains of verifiable binary claims avoids subjective judge drift while strictly penalizing plausible-sounding hallucinations that rely on flawed inferences.
- **Practical Low-Cost Verification**: Achieving high score agreement between lightweight judges (Grok-4.1-Fast) and flagship models (Opus 4.5) via unambiguous criterion design delivers a 20× cost reduction, providing a template for scalable long-context benchmark grading.

## Limitations & Future Work
- **Domain and Cultural Scope**: Tasks are restricted to digital, document-centric tasks within U.S. O*NET occupational taxonomies, excluding non-English settings, physical embodied work, and real-time interactive collaboration.
- **Evaluation vs. Deployment Safety**: High benchmark scores do not certify safe autonomous deployment in high-stakes fields such as law, medicine, or civil engineering where professional accountability is legally required.
- **Future Directions**: Extending JobBench to multi-turn human-in-the-loop workflows, long-horizon organizational tasks, and multi-agent collaborative environments.

## Related Work & Insights
- **vs GDPVal**: While GDPVal focuses on clean inputs and evaluates whether polished final deliverables can replace human labor, JobBench evaluates heterogeneous workspaces reflecting tasks experts actively wish to delegate.
- **vs SWE-bench & OSWorld**: SWE-bench and OSWorld evaluate coding patches or GUI navigation; JobBench tests multi-document professional reasoning and compliance synthesis across varied real-world data sources.
- **vs Workbank**: Workbank provides the raw survey signals of human automation desire; JobBench operationalizes these preferences into an executable, reproducible, code-and-document benchmark.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering shift from replacement to delegation desire, establishing a human-centered evaluation paradigm.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous testing of 36 configurations across 35 occupations, backed by 4,631 criteria and ecosystem-level attention audits.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid narrative, compelling conceptual grounding, and comprehensive empirical presentation.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable standard and guiding trajectory for deploying AI agents that genuinely empower professionals.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks](skillsbench_benchmarking_how_well_agent_skills_work_across_diverse_tasks.md)
- [\[NeurIPS 2026\] OneMillion-Bench: How Far Are Language Agents from Human Experts?](onemillion-bench_how_far_are_language_agents_from_human_experts.md)
- [\[ECCV 2026\] CiQi-Agent: Aligning Vision, Tools and Aesthetics in Multimodal Agent for Cultural Reasoning on Chinese Porcelains](https://en.papernotes.org/ECCV2026/llm_agent/ciqi-agent_aligning_vision_tools_and_aesthetics_in_multimodal_agent_for_cultural/)
- [\[ICLR 2026\] Collaborative Gym: A Framework for Enabling and Evaluating Human-Agent Collaboration](../../ICLR2026/llm_agent/collaborative_gym_a_framework_for_enabling_and_evaluating_human-agent_collaborat.md)
- [\[ACL 2026\] LLM-Based Human-Agent Collaboration and Interaction Systems: A Survey](https://en.papernotes.org/ACL2026/llm_agent/llm-based_human-agent_collaboration_and_interaction_systems_a_survey/)

</div>

<!-- RELATED:END -->
