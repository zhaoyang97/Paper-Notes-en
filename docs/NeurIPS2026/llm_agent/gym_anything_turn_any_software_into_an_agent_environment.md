---
title: >-
  [Paper Note] Gym-Anything: Turn Any Software into an Agent Environment
description: >-
  [NeurIPS 2026][LLM Agent][computer-use agents] Gym-Anything introduces an automated environment-building framework via a multi-agent creation-audit loop grounded in U.S. GDP data, converting 200 software applications into standardized CUA environments and constructing CUA-World with 10K+ tasks alongside the challenging CUA-World-Long benchmark.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "computer-use agents"
  - "environment construction"
  - "multi-agent systems"
  - "long-horizon benchmark"
  - "vision-language model"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/gym_anything_turn_any_software_into_an_agent_environment/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/gym_anything_turn_any_software_into_an_agent_environment/) for clean math rendering, diagrams, and cross-venue search.

# Gym-Anything: Turn Any Software into an Agent Environment

**Conference**: NeurIPS 2026  
**arXiv**: [2604.06126](https://arxiv.org/abs/2604.06126)  
**Code**: [https://cmu-l3.github.io/gym-anything](https://cmu-l3.github.io/gym-anything)  
**Area**: LLM Agent  
**Keywords**: computer-use agents, environment construction, multi-agent systems, long-horizon benchmark, vision-language model  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/gym_anything_turn_any_software_into_an_agent_environment/](https://en.papernotes.org/NeurIPS2026/llm_agent/gym_anything_turn_any_software_into_an_agent_environment/)  

## TL;DR
Gym-Anything introduces an automated environment-building framework via a multi-agent creation-audit loop grounded in U.S. GDP data, converting 200 software applications into standardized CUA environments and constructing CUA-World with 10K+ tasks alongside the challenging CUA-World-Long benchmark.

## Background & Motivation
Computer-use agents (CUAs, or GUI agents) hold enormous potential for automating and assisting in digitally intensive occupations that represent trillions of dollars in economic value. However, current research on CUAs has predominantly focused on short-horizon tasks evaluated over a narrow collection of consumer-grade software or toy web environments, such as changing desktop wallpaper, filling out simple web forms, or searching online stores. Consequently, high scores on existing benchmarks fail to demonstrate an agent's capability to operate professional, domain-specific software that drives real economic activity, while the lack of diverse, long-horizon trajectory data severely bottlenecks agent pretraining and fine-tuning.

Building faithful and complex software environments at scale poses severe practical hurdles. Real-world workflows—such as analyzing radiology scans in medical imaging platforms or reconciling accounts across enterprise resource planning (ERP) suites—are heterogeneous, stateful, and typically demand hundreds of interaction steps across domain-specific data and background services. Prior attempts have largely relied on manual installation followed by static virtual machine (VM) snapshots. Creating a single environment in this manner demands weeks of manual expert effort, yielding opaque snapshots that cannot be inspected, version-controlled, modularly adapted, or dynamically regenerated.

To overcome this scalability bottleneck, the key insight is to treat environment creation itself as a computer-use and coding agent problem. By establishing a lightweight, standardized environment specification, heterogeneous deployment and verification are cast into actionable scripting tasks. **Core idea: ground software selection in occupational GDP data and employ a multi-agent creation-audit loop—where a coding agent implements environments and produces verifiable evidence, an adversarial audit agent verifies them against quality checklists, and a shared memory accumulates engineering strategies—to automatically turn arbitrary software into standardized, interactable CUA environments with privileged-information verification.**

## Method

### Overall Architecture
The Gym-Anything framework converts arbitrary real-world software applications into Gymnasium-compatible interactive environments and generates verified long-horizon tasks at scale. The overall pipeline consists of four distinct phases: (1) GDP-grounded software selection based on U.S. labor and economic data; (2) a multi-agent creation-audit loop where a Creation Agent ($\text{Agent}_C$) and an Audit Agent ($\text{Agent}_{\text{audit}}$) iteratively build and verify standardized environments using shared memory; (3) a propose-and-amplify task generation pipeline combining expensive agentic seed creation with scalable non-agentic LLM expansion; and (4) a checklist-based VLM verification mechanism augmented with privileged environment information.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Occupational Employment & Wage Data (O*NET / BLS)"] --> B["GDP-Grounded Software Selection<br/>Attribute GDP to software → Filter sandboxable → Tiered selection"]
    B --> C["Layered Environment Specification<br/>install.sh + configure.sh + task_setup.sh + config.yaml"]
    C --> D["Multi-Agent Creation-Audit Loop & Shared Memory<br/>Agent_C writes scripts & gathers evidence ↔ Agent_audit adversarial check"]
    D --> E["Propose-and-Amplify Task Generation<br/>Opus generates seed tasks → Gemini amplifies → Filter & extract privileged data"]
    E --> F["Checklist-Based VLM Verification & Integrity Checks<br/>Weighted subtask scoring + zero-score penalty for workflow bypass"]
    F --> G["CUA-World & CUA-World-Long Benchmark Suite"]
```

### Key Designs

**1. GDP-grounded software selection: breaking free from toy environments to target high economic value**
To align benchmark tasks directly with real-world economic importance rather than arbitrary software convenience, the pipeline implements a rigorous GDP-grounded curation workflow. Utilizing data from O*NET and the U.S. Bureau of Labor Statistics (BLS) across ~900 standardized civilian occupations, each occupation's wage bill is computed and scaled to total national GDP. Next, web-grounded LLM discovery identifies software categories and specific applications routinely used by each profession, yielding an initial catalog of ~16,600 tools across ~1,400 categories. To attribute economic value to each individual application, the paper formulates the decomposition:

$$\text{GDP}_{\text{software}} = \sum_{\text{occ}} \text{GDP}_{\text{occ}} \times p_{\text{computer}} \times s_{\text{category}} \times s_{\text{software}}$$

where $p_{\text{computer}}$ represents the proportion of work involving computers for a given occupation, $s_{\text{category}}$ denotes the share of computer work allocated to that software category, and $s_{\text{software}}$ is the market share of the software within its category. Candidate tools are then filtered for sandbox feasibility (self-hostable, free-tier availability, native GUI, and absence of non-simulable specialized hardware; proprietary software is replaced with the closest open-source/free alternative from the same category). Finally, a 5-tier selection strategy balances overall GDP impact, strategic/STEM domains, and complete representation across all 22 Standard Occupational Classification (SOC) major groups, settling on 200 high-impact applications.

**2. Layered environment specification: decoupling heterogeneous deployments into modular three-stage scripts**
Prior benchmarks relied on opaque virtual machine (VM) snapshots that prevent inspection, modular reuse, and version tracking. The Gym-Anything library establishes a standardized abstraction reducing any environment on Linux, Windows, or Android to a declarative configuration file and three sequential Shell scripts:
- `install.sh`: handles unattended installation of software packages, system libraries, and base runtimes;
- `configure.sh`: seeds realistic data (e.g., clinical CT datasets, open financial ledgers, email archives), initializes internal databases, and configures application settings;
- `task_setup.sh`: prepares the specific runtime initial state, opens target windows, or injects task-specific starter files.

This separation allows AI agents to act purely as script authors rather than low-level infrastructure engineers, while container orchestration, X11 display forwarding, process/network isolation, and multi-tier checkpoint caching are managed automatically by the underlying library. Thousands of tasks for the same software can share cached states from the first two stages, enabling high-concurrency execution (e.g., 400+ concurrent instances across 1,600 CPUs on Slurm/Apptainer clusters).

**3. Multi-agent creation-audit loop & shared memory: eliminating confirmation bias and context fatigue**
When prompting a single agent to author and test complex environments, agents frequently succumb to context fatigue, declaring success prematurely, leaving software stranded on wizard/error screens, or inserting synthetic mock data. To solve this, Gym-Anything introduces an adversarial dual-agent architecture. The Creation Agent ($\text{Agent}_C$) researches requirements, downloads genuine domain datasets, writes the three-stage scripts, runs the software headless, and gathers concrete visual and textual evidence (screenshots and runtime execution logs). The independent Audit Agent ($\text{Agent}_{\text{audit}}$) receives the scripts and evidence documents, evaluating them against strict quality checklists without seeing $\text{Agent}_C$'s self-justifications.

Learnings and debugging solutions across all software are preserved in a shared memory directory $M$, divided into software-specific notes $M_{\text{soft}}$ and general engineering heuristics $M_{\text{general}}$ (e.g., implementing readiness polling probes for web-stack GUI launches). To prevent context explosion as environments accumulate, a Memory Summarization Agent ($\text{Agent}_{\text{summ}}$) periodically condenses common patterns from $M_{\text{soft}}$ into $M_{\text{general}}$, ensuring sublinear scaling in environment creation time.

**4. Propose-and-amplify task generation with privileged information extraction: scaling realistic workflows cost-effectively**
Authoring thousands of diverse, long-horizon tasks purely with frontier agentic loops is economically prohibitive, while naive one-shot prompting produces trivial or broken tasks. Gym-Anything adopts a two-stage propose-and-amplify paradigm. First, a frontier agentic model (Claude Opus 4.5/4.6 via Claude Code) explores the environment to design ~5 difficult, realistic seed tasks per application. Second, an efficient non-agentic LLM (Gemini 3 Pro) uses these verified seeds as in-context exemplars to generate ~75 additional diverse tasks per application, employing sequential instruction conditioning and semantic deduplication. Initial states $o_0$ of all amplified tasks are visually audited via a VLM to filter unexecutable setups.

Concurrently, a dedicated coding agent parses the setup scripts $\mathcal{S}$ and underlying datasets to harvest ground-truth values that are deterministically configured into the environment but hidden from the task instruction $p$. This constitutes privileged information $\mathcal{I} = \text{Extract}(\mathcal{S}, p)$—such as exact tumor coordinates in a CT scan or target account ledger totals—which is provided exclusively to the verifier at test time.

**5. Checklist-based VLM verification with integrity auditing: granular partial credit and shortcut detection**
Evaluating multi-hundred-step trajectories requires a grading function that is both granular and robust against workflow bypasses. The framework pairs the privileged information $\mathcal{I}$ and natural language instruction $p$ to generate a checklist of $N$ weighted subtasks $C = \{(c_i, w_i)\}_{i=1}^N$. The trajectory $\tau$ is scored by evaluating each subtask with a VLM verifier:

$$V(\tau) = \sum_{i=1}^N w_i \cdot \text{VLM}(\tau, c_i, \mathcal{I})$$

To prevent evaluated agents from exploiting environment artifacts (e.g., directly altering backend configuration files via bash, fabricating report strings without UI execution, or guessing answers), an integrity checklist $C_{\text{int}}$ is evaluated concurrently. If the agent violates intended UI workflows, its final score is zeroed out:

$$V_{\text{final}}(\tau) = \begin{cases} V(\tau), & \text{if } \text{IntegrityCheck}(\tau, C_{\text{int}}) = \text{PASS} \\ 0, & \text{otherwise} \end{cases}$$

### A Worked Example: Astronomical Photometry Analysis
Consider the automated environment and task generation pipeline for AstroImageJ, an astronomical image processing application:
1. **Environment Setup**: $\text{Agent}_C$ authors `install.sh` for Java dependencies and the AstroImageJ package, while `configure.sh` downloads a multi-frame FITS sequence of exoplanet WASP-12b from ground-based observatory archives. $\text{Agent}_{\text{audit}}$ inspects startup screenshots, confirming the software displays the main photometry workbench rather than a startup error.
2. **Task & Privileged Information**: The amplified task instruction instructs the agent: *"Analyze the WASP-12 image sequence to detect a planetary transit, determine transit depth, mid-transit time, and estimate planet radius."* The extraction agent extracts privileged information $\mathcal{I}$: ground-truth transit depth $\approx 1.4\%$, transit duration $\approx 2.7$ hours, and expected radius $\approx 1.79 R_{\text{Jup}}$.
3. **Execution & Verification**: The agent loads the sequence, performs differential photometry against comparison stars, and fits a transit curve. The checklist-based VLM verifier assesses the trajectory: (a) sequence correctly loaded into workspace (20 pts); (b) target and reference stars appropriately selected (20 pts); (c) light curve generated showing flux over time (30 pts); (d) reported transit depth and radius match ground truth within acceptable tolerance (30 pts). If the agent simply outputs a text file containing the answer without opening the software or fitting the curve, $C_{\text{int}}$ flags the shortcut and awards 0 points.

### Training Strategy: Trajectory Distillation and Test-Time Auditing
- **Supervised Distillation**: Successful trajectories from a strong open-weight teacher (Kimi-K 2.5) are sampled on CUA-World-Train ($k=4$ rollouts until success, yielding ~2,000 trajectories). A two-stage curriculum fine-tunes Qwen3-VL-2B-Thinking: stage one uses trajectories truncated to 50 steps to master basic visual grounding and GUI operations, followed by stage two training on full 200-step trajectories to instill long-horizon procedural persistence.
- **Test-Time Auditing (TTA)**: To mitigate early termination on long-horizon tasks, an independent auditor model examines the full visual screenshot sequence when the primary agent declares completion. The auditor does not receive the agent's internal chain-of-thought (preventing confirmation bias) and identifies unfulfilled checklist subtasks, injecting actionable feedback to prompt the agent to continue.

## Key Experimental Results

### Main Results
Evaluations were conducted on CUA-World-Test (200-step cap) and the ultra-long-horizon benchmark CUA-World-Long (spanning 200 tasks requiring hundreds of steps). The VLM verifier utilized Gemini 3 Flash to evaluate granular checklists.

Table 1: Evaluation results on CUA-World-Test comparing frontier models and distilled student models

| Model Family | Model | Avg. Score | Pass Rate (%) |
|---|---|---|---|
| Frontier / Large Models | Gemini 3 Flash | 50.1 | 22.6 |
| Frontier / Large Models | Kimi-K 2.5 | 37.1 | 12.8 |
| Small Model Baselines | Qwen3-VL-2B | 12.7 | 1.6 |
| Small Model Baselines | Qwen3-VL-4B | 19.3 | 3.9 |
| **Distilled Student** | **Ours (2B distilled)** | **22.5 (+9.8)** | **4.4 (+2.8)** |

Table 2: Performance on CUA-World-Long under different step budgets and test-time auditing

| Budget / Configuration | Model | Avg. Score | Pass Rate (%) |
|---|---|---|---|
| 500 steps / $5 cost cap | GPT-5.4 | 22.7 | 3.0 |
| 500 steps / $5 cost cap | Claude Sonnet 4.6 | 20.5 | 6.0 |
| 500 steps / $5 cost cap | Kimi-K 2.5 | 33.9 | 5.5 |
| 500 steps / $5 cost cap | Gemini 3 Flash | 36.2 | 7.5 |
| 2,000 steps / No cost cap | GPT-5.4 | 55.5 | 27.5 |
| 2,000 steps / No cost cap | Gemini 3 Flash | 38.7 | 11.5 |
| **2,000 steps + TTA** | **Gemini 3 Flash + TTA** | **-** | **14.0 (+2.5)** |

### Ablation Study
Systematic ablations were performed on teacher selection for distillation, task propose-and-amplify quality, and verification methodology.

Table 3: Teacher model distillation ablation on a 4-software subset

| Teacher Model | Teacher Score | Qwen3-VL-2B Student Score | Qwen2.5-3B Student Score | Note |
|---|---|---|---|---|
| Claude Opus 4.5 | 53.5 | 19.3 | 8.5 | Strongest teacher, but student gain is limited |
| Claude Sonnet 4.5 | 45.5 | 17.5 | 9.8 | Baseline |
| Gemini 3 Flash | 44.0 | 16.3 | 8.3 | Baseline |
| Gemini 3 Pro | 39.3 | 15.8 | 7.0 | Weaker baseline |
| **Kimi-K 2.5** | 39.8 | **25.3** | **15.8** | **Best student performance due to open, detailed reasoning chains** |

Table 4: Ablations on environment and task generation pipeline components

| Component / Ablation | Target Metric | Result & Observation |
|---|---|---|
| Task Amplification: with seed proposals | Setup Success Rate | **88.9%** (Tasks exhibit realistic domain workflows) |
| Task Amplification: without seed proposals | Setup Success Rate | **55.2%** (-33.7% drop; degenerates into trivial feature demos) |
| Audit Setup: Cross-Model Audit | Hidden Issues Detected | **Identifies +2.1 additional issues/env** (catches hardcoded mocks) |
| Audit Setup: Self-Audit | Hidden Issues Detected | Baseline (prone to confirmation bias and script blindspots) |
| Verification: Checklist-based VLM | Human Agreement Rate | **93.3%** (High reliability, interpretable subtask credit) |
| Verification: Direct VLM Judgment | Human Agreement Rate | 81.7% (Prone to halo effects and hallucinated passes) |
| Verification: Programmatic Code Verifier | Human Agreement Rate | 43.3% (Very poor; generated scripts fail on messy runtime states) |

### Key Findings
- **Reasoning transparency matters more than teacher raw benchmark scores**: Although Claude Opus 4.5 is the highest-scoring teacher model (53.5 score), distilling its rollouts into Qwen3-VL-2B yields a student score of 19.3. In contrast, distilling from Kimi-K 2.5 (39.8 teacher score) produces a student score of 25.3. Kimi-K 2.5's open, detailed step-by-step reasoning tokens provide clearer intermediate learning signals for visual-action modeling.
- **Log-linear scaling in software diversity, but out-of-distribution transfer remains constrained**: Doubling training software environments yields an empirical ~3.5-point gain on CUA-World-Test. However, while models recover 65%–87% of the maximum score gain on in-distribution (IID) software, they recover only 22%–27% on out-of-distribution (OOD) held-out software, proving that broad software diversity in training sets is indispensable.
- **Action retry loops dominate failures; Test-Time Auditing recovers dropped subtasks**: Behavioral analysis across ~3,000 trajectories reveals that failed runs spend 78% of their actions trapped in unyielding retry loops (vs. 39% in successful runs). On CUA-World-Long, where agents frequently terminate prematurely, applying Test-Time Auditing (TTA) boosts Gemini 3 Flash's pass rate from 11.5% to 14.0% by pointing out unfinished checklist items.

## Highlights & Insights
- **Adversarial evidence verification for autonomous software setup**: Moving beyond naive self-reporting, Gym-Anything obligates the Creation Agent to provide runtime artifacts (screenshots and logs), allowing the independent Audit Agent to catch wizard halts and mocked data via objective checklists.
- **Privileged information extraction bridges the evaluation gap**: By programmatically mining ground-truth states embedded in configuration scripts, the framework provides the VLM verifier with objective answers without having to write fragile, per-task programmatic scoring scripts.
- **GDP-grounded taxonomy provides realistic benchmark grounding**: Grounding software selection in macroeconomic data and Bureau of Labor Statistics wage distributions shifts CUA evaluation away from synthetic browser forms toward the software that underpins actual professional labor.

## Limitations & Future Work
- **Proprietary software substitution gap**: Because closed-source commercial platforms (e.g., Photoshop, AutoCAD, SAP) cannot be freely sandboxed without license constraints, they were substituted with open-source analogs (e.g., GIMP, FreeCAD, OpenEMR). The degree to which agent capabilities transfer between open-source alternatives and proprietary software remains an open research question.
- **Absence of complete human gold-standard rollouts for CUA-World-Long**: While initial task states and data assets were rigorously verified, full end-to-end human trajectory demonstrations were not gathered for all 200 ultra-long tasks due to high domain expertise requirements.
- **Inherent visual perception bounds of VLM verifiers**: Although the checklist method achieves 93.3% human agreement, VLM verifiers may still occasionally misinterpret intricate technical graphics, minute CAD tolerances, or subtle UI state transitions.

## Related Work & Insights
- **vs. OSWorld / WindowsAgentArena**: Prior desktop benchmarks cover only 9–11 applications and depend on brittle, unversioned VM snapshots. Gym-Anything automates the construction of 200 environments with 10K+ tasks across all 22 SOC occupation groups using modular Shell scripts.
- **vs. GUI-GENESIS**: GUI-GENESIS synthesizes lightweight web replicas for high-frequency RL action exploration within a single web ecosystem; Gym-Anything deploys real, heavy desktop, mobile, and web applications configured with realistic datasets across Linux, Windows, and Android.
- **vs. WebArena / WorkArena**: Existing web benchmarks are confined to a handful of enterprise web interfaces; Gym-Anything generalizes interactive environment creation across diverse operating systems and productivity domains.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering automated multi-agent creation-audit loop for converting arbitrary real software into interactive Gym environments.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 200-software benchmark construction, frontier and distilled model evaluations, ultra-long-horizon analysis, and extensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, crisp problem framing, well-formulated mathematical grounding, and rich supplementary documentation.
- Value: ⭐⭐⭐⭐⭐ Provides crucial infrastructure, datasets, and methodologies to transition computer-use agents from toy tasks to high-value economic productivity workflows.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] InvestigationWorlds: An Agentic Environment for Legal Investigation](https://en.papernotes.org/NeurIPS2026/llm_agent/investigationworlds_an_agentic_environment_for_legal_investigation/)
- [\[ICLR 2026\] Collaborative Gym: A Framework for Enabling and Evaluating Human-Agent Collaboration](../../ICLR2026/llm_agent/collaborative_gym_a_framework_for_enabling_and_evaluating_human-agent_collaborat.md)
- [\[NeurIPS 2026\] HSCO-Bench: An Agent-Driven End-to-End Hardware-Software Co-Design Benchmark for Domain-Specific Accelerators](https://en.papernotes.org/NeurIPS2026/llm_agent/hsco_bench_an_agent_driven_end_to_end_hardware_software_co_design_benchmark_for/)
- [\[NeurIPS 2026\] DiagEval: Trajectory-Conditioned Diagnosis for Reliable Software Evaluation with GUI Agents](https://en.papernotes.org/NeurIPS2026/llm_agent/diageval_trajectory_conditioned_diagnosis_for_reliable_software_evaluation_with/)
- [\[NeurIPS 2026\] GLoVE: Global Verifier for LLM Memory-Environment Realignment](https://en.papernotes.org/NeurIPS2026/llm_agent/glove_global_verifier_for_llm_memory_environment_realignment/)

</div>

<!-- RELATED:END -->
