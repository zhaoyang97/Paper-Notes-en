---
title: >-
  [Paper Note] SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks
description: >-
  [NeurIPS 2026][LLM Agent][Agent Skills] Introduces SkillsBench, a paired-evaluation benchmark across 87 tasks and 8 domains measuring the real-world efficacy of Agent Skills on LLM agents.
tags:
  - NeurIPS 2026
  - LLM Agent
  - Agent Skills
  - Benchmarking
  - Evaluation
date: 2026-10-30
content_hash: b8d4a9c2e1f0735a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/skillsbench_benchmarking_how_well_agent_skills_work_across_diverse_tasks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/skillsbench_benchmarking_how_well_agent_skills_work_across_diverse_tasks/) for clean math rendering, diagrams, and cross-venue search.

# SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks

**Conference**: NeurIPS 2026  
**arXiv**: [2602.12670](https://arxiv.org/abs/2602.12670)  
**OpenReview**: [https://openreview.net/forum?id=Utmr8dZbrt](https://openreview.net/forum?id=Utmr8dZbrt)  
**Code**: [https://github.com/benchflow-ai/skillsbench](https://github.com/benchflow-ai/skillsbench)  
**Area**: LLM Agent  
**Keywords**: agent skills, agent benchmark, paired evaluation, procedural knowledge, BenchFlow  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/skillsbench_benchmarking_how_well_agent_skills_work_across_diverse_tasks/](https://en.papernotes.org/NeurIPS2026/llm_agent/skillsbench_benchmarking_how_well_agent_skills_work_across_diverse_tasks/)  

## TL;DR
Presents SkillsBench, the first paired-evaluation benchmark treating Agent Skills as first-class evaluation artifacts across 87 tasks and 8 domains, demonstrating that expert-curated Skills improve agent resolution rates by +16.6 percentage points on average across 18 model–harness configurations.

## Background & Motivation
As large language model (LLM) agents are deployed into production workflows and expertise-heavy software engineering settings, an architectural tension has become apparent: while foundation models supply broad general reasoning and coding capabilities, they lack the specialized procedural knowledge and domain standard operating procedures that an expert specialist brings on day one. Conversely, full-model fine-tuning for every niche domain is economically prohibitive and risks eroding the model's general reasoning capability. Agent Skills—modular filesystem packages containing structured instructions in `SKILL.md` alongside optional executable scripts and templates—have rapidly emerged as a practical inference-time augmentation paradigm, spurring massive community ecosystems.

However, existing agent benchmarks (such as SWE-bench, Terminal-Bench, and WebArena) measure raw task-solving capabilities in isolation, conflating the base model, the execution harness, and external augmentations into a single monolithic pass rate. They cannot answer the critical practitioner question: will mounting a specific Skill actually improve an agent on a given task, and by how much? Furthermore, ad-hoc evaluations frequently suffer from prompt contamination or leakage, collapsing objective evaluation into trivial instruction-following.

To resolve this evaluation blind spot, SkillsBench establishes an artifact-centric, contamination-free evaluation methodology. **Core idea: establish the first paired-evaluation benchmark treating Agent Skills as first-class artifacts, deploying 87 diverse, expert-level tasks with deterministic verifiers and strict leakage guards to systematically quantify the causal performance delta of modular procedural skills across diverse model–harness configurations.**

## Method

### Overall Architecture
SkillsBench implements an end-to-end benchmarking pipeline centered on authentic professional work, procedural guidance decoupled from specific task solutions, and deterministic programmatic verification. The pipeline comprises four principal stages: sourcing candidate tasks and real-world skills from a large contributor community, applying automated validation gates and maintainer audits to filter out leakage and low-signal cases, encapsulating tasks into the unified containerized `task.md` specification, and executing matched paired evaluations (no-Skills baseline vs. curated-Skills condition) under identical sandbox environments on the BenchFlow framework.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task & Skill Sourcing<br/>400 candidate submissions + 2.01M ecosystem skills"] --> B["Four-Gate Automated Screening & Leakage Audit<br/>Structure check / Oracle run / GPTZero / Leakage probe"]
    B --> C["Curated 87-Task Cross-Domain Suite<br/>8 specialized domains / 3 human-time difficulty tiers"]
    C --> D["Containerized task.md Specification Packaging<br/>Pinned environment / Deterministic pytest verifiers / Isolated skills"]
    D --> E["Paired Execution & Delta Measurement<br/>No-Skills baseline (Arm A) vs Curated Skills (Arm B)"]
    E --> F["Deterministic Scoring & Normalized Headroom Analysis<br/>Programmatic pass/fail rewards & Hake normalized gain g"]
```

### Key Designs

**1. Leakage-Controlled Decoupling of Skills and Task Solutions: Preventing Answer-Key Collapse**
If a Skill explicitly encodes target filenames, proprietary file paths, magic numbers, or ground-truth outputs for a benchmark instance, the evaluation degenerates into a superficial instruction-following check. SkillsBench mandates that Skills encode general procedural domain expertise for an entire class of problems (e.g., standard USGS flood frequency analysis with Log-Pearson Type III distribution fitting, SEC 13F-HR regulatory filing parsing pipelines, or constraint-propagation formulations for flexible job-shop scheduling) rather than individual task solutions. To enforce this, automated CI probes and validation agents scan candidate skills against oracle solutions to detect overlapping command sequences and constants, while task instructions deliberately omit any mention of which Skills to use, forcing agents to discover relevant skills via native progressive disclosure.

**2. Standardized task.md Packaging Specification: Enabling Portable, Deterministic Sandboxing**
To prevent evaluation divergence caused by harness drift, SkillsBench formalizes the portable `task.md` standard. The format combines a strictly validated YAML configuration frontmatter (specifying task difficulty, domain category, hardware limits, and explicit network egress policies such as `network_mode: no-network|allowlist`) with a Markdown instruction body. Each task directory bundles an `environment/` setup with a Dockerfile, an `oracle/` reference script that must pass with 100% accuracy, and a `verifier/` suite. This design unifies configuration, execution constraints, and grading logic into a single versioned artifact, ensuring zero state leakage across isolated container runs.

**3. Deterministic Verification and Paired Normalized Gain: Eliminating LLM-Judge Variance**
Traditional open-ended agent benchmarks frequently rely on LLMs as judges, introducing high variance, subjective bias, and susceptibility to superficial prompt exploits. SkillsBench replaces LLM judges entirely with deterministic pytest batteries that emit CTRF reports and write programmatic binary pass/fail outcomes (reward $\in \{0, 1\}$). Under the paired evaluation protocol, every (model–harness, task) pair is evaluated under strictly matched conditions: without Skills (Arm A) and with curated Skills (Arm B) in identical container sandboxes. In addition to absolute percentage-point lift $\Delta = \text{pass}_{\text{skill}} - \text{pass}_{\text{vanilla}}$, the benchmark measures the fraction of remaining headroom closed via Hake's normalized gain:
$$g = \frac{\text{pass}_{\text{skill}} - \text{pass}_{\text{vanilla}}}{1 - \text{pass}_{\text{vanilla}}}$$
This formulation prevents ceiling artifacts from obscuring performance trends across heterogeneous baseline capabilities.

### Loss & Training
SkillsBench focuses on non-parametric, inference-time augmentation, involving no gradient updates or model parameter training. During evaluation, sampling temperature is fixed to $T=0$ to ensure deterministic reproducibility; reasoning effort is configured to each model's maximum supported tier; and an 8K-token sliding context window manages multi-turn history. Across 18 commercial and open-source model–harness configurations, the aggregate benchmark targets 3 trials per (configuration, task, condition) cell at 256 concurrent container runs, resulting in 9,396 selected public trial executions with complete runtime telemetry and failure mode tracking.

## Key Experimental Results

### Main Results
The primary benchmark evaluation assesses 18 model–harness configurations across all 87 tasks under matched no-Skills and curated-Skills conditions:

| Harness | Model | No Skills Pass (%) | Curated Skills Pass (%) | Absolute Gain ($\Delta$, pp) | Normalized Gain ($g$, %) |
|---------|-------|--------------------|-------------------------|------------------------------|--------------------------|
| OpenHands | GPT-5.5 | 51.5% | 67.3% | +15.8 | 32.6% |
| Codex CLI | GPT-5.5 | 46.8% | 66.5% | +19.7 | 37.0% |
| Claude Code | Opus 4.7 | 43.0% | 61.2% | +18.2 | 31.9% |
| Gemini CLI | Gemini 3.1 Pro | 36.0% | 60.8% | +24.8 | 38.7% |
| OpenHands | GLM 5.1 | 32.7% | 58.4% | +25.7 | 38.1% |
| OpenHands | Claude Opus 4.8 | 45.7% | 54.1% | +8.4 | 15.5% |
| OpenHands | Kimi K2.6 | 33.4% | 54.0% | +20.6 | 31.0% |
| OpenHands | DeepSeek V4 Pro | 26.9% | 50.1% | +23.2 | 31.8% |
| OpenHands | Gemini 3.5 Flash | 41.1% | 48.2% | +7.1 | 12.1% |
| OpenHands | MiniMax M2.7 | 18.1% | 34.9% | +16.8 | 20.5% |
| OpenHands | Gemini 3.1 Flash Lite | 16.0% | 20.1% | +4.1 | 4.9% |
| **Fleet Mean** | **18 Configurations** | **33.9%** | **50.5%** | **+16.6** | **25.5%** |

### Ablation Study
The benchmark investigates structural factors including Skill package quantity, documentation length/complexity, and self-generated skills:

| Dimension / Configuration | Tasks ($N$) | No Skills Pass (%) | With Skills Pass (%) | Absolute Delta ($\Delta_{\text{abs}}$, pp) | Core Finding |
|---------------------------|-------------|--------------------|----------------------|---------------------------------------------|--------------|
| **Skill Quantity** | | | | | |
| 1 Skill package | 23 | 32.2% | 50.2% | +18.0 | Minimal retrieval overhead; high precision |
| 2–3 Skill packages | 43 | 34.4% | 53.4% | **+19.0** | Optimal range; enables multi-module coordination |
| $\ge 4$ Skill packages | 21 | 34.8% | 44.9% | +10.1 | Diminishing returns from context crowding and conflicts |
| **Documentation Complexity** | | | | | |
| Compact | 22 | 37.6% | 56.6% | +19.0 | Focused procedural guidance with executable snippets |
| Standard | 22 | 19.8% | 41.2% | **+21.5** | Balanced procedural instructions and constraints |
| Detailed | 38 | 39.3% | 53.8% | +14.5 | Comprehensive explanations dilute procedural focus |
| Comprehensive | 5 | 39.3% | 40.0% | +0.7 | Exhaustive prose creates excessive overhead (+0.7 pp) |
| **Skill Origin (Claude Code)** | 87 | 43.0% | 34.9% (Self-Gen) | -8.1 | Model-authored skills introduce confident errors and displace task work |

### Key Findings
- **Universal but heterogeneous gains across configurations**: Every tested model–harness combination improves with curated Skills (averaging +16.6 pp; normalized gain 25.5%). However, base capability does not correlate with skill leverage: GLM 5.1 (+25.7 pp) and Gemini 3.1 Pro (+24.8 pp) achieve substantial boosts, whereas Gemini 3.5 Flash improves by only +7.1 pp despite a strong 41.1% baseline.
- **Skills can offset base model scale**: MiniMax M2.7 augmented with Skills reaches a 34.9% pass rate, outperforming the unaugmented baselines of larger models such as GLM 5.1 (32.7%) and MiniMax M3 (29.7%), indicating that modular procedural knowledge compensates for model capacity on complex workflows.
- **Domain gains reflect pretraining distribution gaps**: Domains characterized by brittle, specialized procedural knowledge benefit the most—Natural Science (+28.8 pp), Media & Content Production (+24.1 pp), and Cybersecurity (+18.9 pp)—whereas Software Engineering (+11.6 pp) and Mathematics (+9.7 pp) see smaller gains due to strong pretraining priors and standard tool ubiquity.
- **Self-generated Skills induce negative transfer**: Inverting the paradigm by having models author their own skills before solving reduces performance across all dedicated harnesses (-8.1 to -11.5 pp below the no-Skills baseline), driven by hallucinated invariants (e.g., assuming millimeters instead of unitless coordinates in STL processing) and creator sessions consuming token/turn budgets.

## Highlights & Insights
- **First-of-its-kind paired evaluation methodology**: Replaces monolithic agent scoring with controlled, counterfactual measurement of external knowledge artifacts, creating a blueprint for evaluating retrieval, memory, and scaffolding systems.
- **Five authoring principles for high-leverage Skills**: Detailed trajectory audits on top-performing tasks (+67.0 pp mean lift) reveal five critical attributes: providing executable scripts with calibrated defaults, noting canonical data sources and parsing quirks, specifying verifier-facing format constraints, highlighting mathematical/algorithmic invariants, and crafting distinct frontmatter descriptions for immediate discovery.
- **Failure pattern taxonomy for Skill degradation**: Analysis of the 13 tasks with negative deltas isolates three root causes: heavyweight pipelines displacing simpler direct implementations, generic recipes suppressing native debugging strategies, and mandated complex solver frameworks that agents cannot diagnose.

## Limitations & Future Work
- **CLI-centric scope**: The benchmark is strictly confined to Ubuntu Docker terminal environments, omitting graphical user interfaces (GUI), rich multimodal interactions, and distributed multi-agent systems.
- **Context length confounding**: Skill injection inherently expands prompt token length; although self-generated experiments suggest raw length is insufficient for gains, further length-matched controls (e.g., perturbed or irrelevant documentation) are needed for strict causal isolation.
- **Complexity-aware fallbacks**: Future work should explore adding explicit complexity contracts to `SKILL.md` frontmatter, defining runtime cost expectations and lightweight fallback paths when sophisticated pipelines fail.

## Related Work & Insights
- **vs SWE-bench / Terminal-Bench**: SWE-bench and Terminal-Bench evaluate fixed agent configurations on real-world coding and bash tasks with single pass rates. SkillsBench establishes a paired counterfactual protocol specifically designed to isolate and benchmark the modular efficacy of Agent Skills.
- **vs ToolBench / Voyager**: ToolBench evaluates static API tool-use calling, while Voyager explores lifelong open-ended skill acquisition in Minecraft. SkillsBench elevates Skills to portable, filesystem-based standard operating packages evaluated across realistic enterprise and scientific workflows.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first rigorous, leakage-controlled paired benchmark for evaluating Agent Skills as first-class software artifacts.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 18 model–harness configurations, 9,396 containerized trials, and fine-grained domain and architectural ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear conceptual definitions, rigorous methodology, and deep trajectory-level failure analysis.
- Value: ⭐⭐⭐⭐⭐ Provides foundational empirical evidence and authoring guidelines for inference-time agent augmentation and modular skill ecosystems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SkillOpt: Executive Strategy for Self-Evolving Agent Skills](skillopt_executive_strategy_for_self-evolving_agent_skills.md)
- [\[NeurIPS 2026\] Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries](group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries.md)
- [\[NeurIPS 2025\] MedAgentBoard: Benchmarking Multi-Agent Collaboration with Conventional Methods for Diverse Medical Tasks](https://en.papernotes.org/NeurIPS2025/llm_agent/medagentboard_benchmarking_multi-agent_collaboration_with_conventional_methods_f/)
- [\[NeurIPS 2026\] Rethinking How to Remember: Beyond Atomic Facts in Lifelong LLM Agent Memory](rethinking_how_to_remember_beyond_atomic_facts_in_lifelong_llm_agent_memory.md)
- [\[NeurIPS 2026\] JobBench: Aligning Agent Work With Human Will](jobbench_aligning_agent_work_with_human_will.md)

</div>

<!-- RELATED:END -->
