---
title: >-
  [Paper Note] Agents' Last Exam
description: >-
  [NeurIPS 2026][Others][Agent Evaluation] A comprehensive benchmark of 1K+ expert-contributed professional workflows across 55 subdomains evaluating Generalist Computer-Use Agents with deterministic verification.
tags:
  - LLM Agent
  - Others
  - Agent Evaluation
  - Computer-Use Agent
  - Professional Workflows
date: 2026-10-29
content_hash: 06c7f43ca736a79e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/agents_last_exam/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/agents_last_exam/) for clean math rendering, diagrams, and cross-venue search.

# Agents' Last Exam

**Conference**: NeurIPS 2026  
**arXiv**: [2606.05405](https://arxiv.org/abs/2606.05405)  
**Paper**: [https://arxiv.org/abs/2606.05405](https://arxiv.org/abs/2606.05405)  
**Code**: [https://github.com/agents-last-exam/ale](https://github.com/agents-last-exam/ale)  
**Area**: LLM Agent  
**Keywords**: Agent Evaluation, Computer-Use Agent (CUA), Real-World Workflows, Long-Horizon Planning, Deterministic Verification  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/agents_last_exam/](https://en.papernotes.org/NeurIPS2026/llm_agent/agents_last_exam/)  

## TL;DR
Developed with over 250 industry experts across 13 industry clusters and 55 digital subfields, Agents' Last Exam (ALE) benchmarks Generalist Computer-Use Agents on 1K+ long-horizon authentic workflows, revealing that frontier agent systems achieve less than 1% full pass rate on the hardest industrial tier.

## Background & Motivation
In recent years, frontier AI models have achieved remarkable milestones across celebrated benchmarks, ranging from grandmaster-level competitive games and international mathematics olympiads to competitive software programming. However, by the metric that ultimately registers in real macroeconomic terms—measurable productivity transformation and sustained deployment across core commercial industries—the impact has remained surprisingly muted. This striking disconnect between benchmark triumphs and actual economic utility highlights a fundamental deficiency in current evaluation paradigms: standard benchmarks overwhelmingly prioritize isolated question-answering, synthetic toy environments, or brief, localized UI interactions that fail to reflect the depth and longevity of authentic professional practice.

Constructing a benchmark that faithfully assesses economically meaningful workflows encounters three steep barriers. First, authentic long-horizon projects are prohibitive to collect because they must stem from operational routines in proprietary, domain-specific desktop software rather than crowd-worker prompts. Second, achieving comprehensive cross-industry breadth is exceedingly difficult, requiring sustained collaboration with certified domain specialists mapped across standardized occupational taxonomies. Third, verification across heterogeneous real-world deliverables—ranging from CAD/CAM toolpaths and complex financial models to 3D meshes and game world states—has traditionally forced researchers to rely on costly, subjective human evaluation (as in GDPval and the Remote Labor Index), which hinders reproducible, scalable testing.

This paper addresses these foundational bottlenecks by uniting GUI and CLI execution within a standardized occupational taxonomy anchored in SOC 2018 and O*NET. **Core idea: establish Agents' Last Exam (ALE), a benchmark of 1K+ expert-sourced long-horizon workflows across 55 digital subdomains, evaluating Generalist Computer-Use Agents (GCUA) through a decoupled sandbox environment and a deterministic gate-and-score verification protocol to measure genuine GDP-relevant automation.**

## Method

### Overall Architecture
ALE standardizes evaluation through an decoupled three-way interaction between the Task Specification (`main.py`), the Agent harness, and the remote execution Environment. The primary evaluation subject is the Generalist Computer-Use Agent (GCUA), which natively integrates visual perception, shell commands, file manipulation, and long-range orchestration into a unified action loop. For each task instance, the framework coordinates a declarative `load()` phase declaring virtual machine resource profiles, a deterministic `start()` phase provisioning specialized software and inputs, and an automated `evaluate()` phase that retrieves deliverables from a sandboxed directory to score them deterministically against hidden ground truth.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Expert Industry Project Submissions<br/>55 O*NET subdomains across 13 clusters"] --> B["Five-Stage Quality Control Pipeline<br/>Screening, dry-runs, and peer review"]
    B --> C["Decoupled Sandbox Evaluation Architecture<br/>Task spec load, start, and evaluate"]
    C --> D["Generalist CUA Agent Execution Loop<br/>GUI-as-Tool bridging 14 desktop actions"]
    D --> E["Dual-Axis Multimodal Verification Mechanism<br/>Gate-and-score with deterministic checks"]
    E -->|Evaluation Deliverables| F["Tiered Difficulty Benchmark Splits<br/>Near-Term, Full-Spectrum, and Last-Exam"]
```

### Key Designs

**1. Five-Stage Quality Control Pipeline: Expert Sourcing and De-Synthesizing Workflows**

To eliminate synthetic artifacts and simplistic tasks common in prior evaluations, ALE avoids crowd-sourced lay workers and establishes an advisory committee connecting more than 250 industry practitioners. Experts contribute past professional projects that historically required days or weeks to execute. Each candidate submission passes through five rigorous gates: targeted expert outreach (Expert Sourcing), portal-guided asset specification (Task Submission & Editing), conference-style screening with revision loops (First-Pass Review), containerized implementation with engineer dry-runs (Task Implementation), and final peer review by domain committees (Final QC & Acceptance). This pipeline ensures that every task defines authentic operational constraints, realistic tolerance thresholds, and unambiguous ground-truth references.

**2. Decoupled Sandbox Evaluation Architecture: Four-Directory Contract and Lifecycle Protocol**

To ensure interoperability between arbitrary agent harnesses and diverse backend compute resources (such as Google Cloud Platform VMs and local containers), ALE enforces a strict three-phase lifecycle executed under a four-directory filesystem layout. The virtual workspace partitions files into `input/` (read-only project assets), `software/` (pre-installed commercial applications), `output/` (the agent's sole writable output zone), and `reference/` (hidden ground-truth assets inaccessible during execution). Each task instance executes through a standardized `main.py` implementing `load()` to declare compute hardware specifications (including NVIDIA L4 GPUs for heavy 3D rendering), `start()` to configure initial application windows and assets, and `evaluate()` to compute normalized scores in $[0, 1]$, preventing shortcut solutions and state contamination.

**3. Generalist CUA Agent Execution Loop: Unifying CLI and GUI via Desktop Tool Bridging**

Recognizing that conventional CLI agents lack visual perception (Eyes) while pure GUI agents lack robust system administration, code compilation, and file orchestration (Body, Hands, Feet), ALE centers on the Generalist Computer-Use Agent (GCUA) encompassing all five functional layers. Through a standardized CUA Model Context Protocol (MCP) bridge, ALE equips agents with 14 atomic desktop-action tools—such as keyboard key combinations (`key`, `hold_key`), focused string typing (`type`), cursor movements (`mouse_move`, `click`, `drag`, `scroll`), screen capture (`screenshot`), and coordinate polling—within the same action context as Bash, file I/O, web browsing, and sub-agent spawning. This unification enables models to inspect graphical toolbars in CAM software like PowerMill or spreadsheet layouts in LibreOffice while simultaneously running command-line debugging scripts.

**4. Dual-Axis Multimodal Verification Mechanism: Gate-and-Score and Deterministic Grading**

To score diverse deliverables—such as CNC toolpaths, financial spreadsheets, 3D surface meshes, and interactive runtime states—without relying on subjective LLM evaluators, ALE introduces a dual-axis verification framework spanning comparison forms and score composition patterns. Deterministic code grading accounts for 93.2% of all tasks across the benchmark (utilizing byte-level SHA-256 digests, manifest-driven tabular tolerances, and surface point-cloud sampling distances); targeted visual LLM probes are reserved strictly for the remaining 6.8% of perceptual creative media. Evaluators widely implement a gate-and-score pattern, where critical hard preconditions (such as toolpath collisions or syntax validity) immediately nullify the score to 0 upon failure, after which continuous physical accuracy is awarded:

$$\text{score} = \mathbb{I}(\text{collision} = 0) \times \left( 0.70 \cdot \mathrm{frac\_within}(0.3\,\text{mm}) + 0.30 \cdot \mathrm{frac\_within}(2.0\,\text{mm}) \right)$$

## Key Experimental Results

### Main Results
ALE was evaluated across 16 mainstream agent harness and backbone configurations across three curated difficulty tiers (Near-Term, Full-Spectrum, and Last-Exam), capping each task run at a 5-hour wall-clock execution limit.

| Agent Configuration (Harness + Backbone) | Near-Term (67 tasks) Pass Rate (%) | Near-Term Mean Score | Full-Spectrum (55 tasks) Pass Rate (%) | Last-Exam (38 tasks) Pass Rate (%) | Overall Pass Rate (%) | Total API Cost ($) |
|---|---|---|---|---|---|---|
| Codex (GPT-5.5) | 38.1 | 64.7 | 22.7 | 0.0 | 24.0 | $570 |
| ALE-Claw (GPT-5.5) | 32.8 | 67.4 | 23.6 | 2.6 | 23.0 | $326 |
| Claude Code (Fable 5) | 34.3 | 63.4 | 20.9 | 0.0 | 22.0 | $2402 |
| Cursor (GPT-5.5) | 32.1 | 60.8 | 20.0 | 2.6 | 20.7 | $180 |
| Cursor (Opus 4.7) | 29.9 | 61.2 | 20.0 | 2.6 | 20.4 | $2012 |
| ALE-Claw (Opus 4.7) | 28.4 | 60.5 | 18.2 | 0.0 | 18.4 | $1164 |
| Claude Code (Opus 4.8) | 26.9 | 60.2 | 10.9 | 0.0 | 15.8 | $1894 |
| Claude Code (Opus 4.7) | 20.9 | 54.3 | 12.7 | 0.0 | 13.2 | $1928 |
| Gemini CLI (Gemini 3.1 Pro) | 26.9 | 53.5 | 12.7 | 0.0 | 15.8 | $2037 |
| Grok CLI (Grok 4.3) | 9.0 | 30.4 | 7.3 | 0.0 | 6.6 | $296 |

On ALE-CLI (the 105 Linux-only tasks suitable for terminal-only agents), Codex (GPT-5.5)—which achieves 82% on Terminal-Bench—achieved only a 23.3% overall pass rate, while open-source command-line frameworks (ForgeCode, Hermes, Terminus, OpenHands) scored between 9.0% and 13.3%, illustrating the substantial difficulty premium imposed by genuine industrial workflows.

### Ablation & Factor Analysis
Ablation of model backbones versus orchestration harnesses alongside structured failure root-cause taxonomy highlights the primary bottlenecks in real-world agent execution:

| Evaluation Dimension / Setup | Overall Pass Rate Spread (pp) | Mean Score Range (%) | Key Insights & Analysis |
|---|---|---|---|
| Fixed OpenClaw across 12 Model Backbones | 16.8 pp (4.3% to 21.1%) | 24.4% to 65.7% | The foundation model accounts for roughly $3\times$ the variance of harness choice; GPT-5.5 and Opus 4.7 dominate. |
| Fixed GPT-5.5 across 5 Harnesses | 4.9 pp (19.1% to 24.0%) | 58.2% to 67.4% | Variations in prompt engineering and tool routing yield relatively narrow performance shifts. |
| Fixed Opus 4.7 across 3 Harnesses | 7.2 pp (13.2% to 20.4%) | 54.3% to 61.2% | Cursor achieves slightly higher pass rates than ALE-Claw and Claude Code. |
| Failure Analysis: Approach / Strategy (47%) | 47% share of total failures | - | 30% selected fundamentally wrong strategies, while 17% abandoned or aborted prematurely. |
| Failure Analysis: Domain Understanding (31%) | 31% share of total failures | - | 25% suffered from domain knowledge gaps, and 6% exhibited hallucination or data fabrication. |
| Failure Analysis: Execution / Formatting (22%) | 22% share of total failures | - | 10% formatting discrepancies, 8% code implementation bugs, and 4% desktop GUI interaction failures. |

### Key Findings
- **Last-Exam Tier Remains Saturated at Near-Zero**: On the hardest tier comprising 38 long-horizon tasks, nearly all state-of-the-art models achieved 0.0% pass rates (with rare instances reaching 2.6%), establishing a durable long-term evaluation ceiling for the field.
- **Resource Consumption Is Decoupled from Performance**: Higher token usage and monetary cost do not reliably correlate with success. Claude Code with Fable 5 accrued $2,402 in API fees to achieve an overall mean score of 40.5%, matching ALE-Claw with GPT-5.5, which required only $326.
- **GUI Operations Remain Under-Utilized**: While 34% of public tasks explicitly require interaction with desktop graphical software, models overwhelmingly retreat to writing ad-hoc Bash scripts, demonstrating substantial reluctance and weakness in visual workspace mastery.

## Highlights & Insights
- **Standardized Federal Occupational Grounding**: By rooting task domains in the SOC 2018 and O*NET occupational taxonomies, ALE avoids ad-hoc curriculum selection and delivers complete digital coverage across 55 real-world economic subfields.
- **Replacing Subjective Grading with Physics and Code**: Scoring 93.2% of tasks through deterministic scripts, surface-distance tolerances, and binary safety gates eliminates benchmark drift and enables reproducible offline auditing.
- **Reusable Three-Phase Lifecycle Contract**: The decoupled `load/start/evaluate` protocol and four-directory workspace provide an open architecture for future multi-platform desktop agent evaluations.

## Limitations & Future Work
- **Absence of Physical and Social Embodiment**: Confined to virtual machines, ALE cannot evaluate embodied physical labor, physical sensor calibration, or cross-organizational interpersonal negotiation.
- **Substantial Compute Footprint**: With 5-hour task timeout limits and GPU-accelerated VM requirements, evaluating complete suites remains computationally expensive for academic teams conducting rapid iteration.

## Related Work & Insights
- **vs OSWorld / WebArena**: OSWorld and WebArena benchmark short-horizon UI manipulation over synthetic or localized settings; ALE evaluates long-horizon end-to-end deliverables requiring hours of coupled CLI and GUI operations.
- **vs Terminal-Bench / SWE-bench**: Terminal-Bench tests command-line tasks and SWE-bench evaluates GitHub bug fixes; ALE establishes the GCUA paradigm unifying shell execution with full GUI desktop software.
- **vs GDPval / Remote Labor Index**: GDPval and RLI rely on subjective human expert grading; ALE automates verification using deterministic gates, geometric tolerances, and structured manifests.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Groundbreaking alignment of agent benchmarking with national occupational taxonomies and verified industrial deliverables.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive evaluation across 16 agent-backbone setups, 5-hour task timeouts, and granular failure root-cause breakdowns.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, crisp architectural decoupling, and comprehensive appendix detailing tools and environments.
- Value: ⭐⭐⭐⭐⭐ Pivots agent research from artificial puzzle solving toward economically consequential, GDP-relevant workplace automation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Agent Meltdowns: The Road to Hell Is Paved with Helpful Agents](agent_meltdowns_the_road_to_hell_is_paved_with_helpful_agents.md)
- [\[NeurIPS 2026\] CLAW-Eval: Towards Trustworthy Evaluation of Autonomous Agents](claw_eval_towards_trustworthy_evaluation_of_autonomous_agents.md)
- [\[NeurIPS 2026\] AndroidReality: How Far Are Mobile Agents from the Real World?](https://en.papernotes.org/NeurIPS2026/llm_agent/androidreality_how_far_are_mobile_agents_from_the_real_world/)
- [\[NeurIPS 2026\] CyBiasBench: Benchmarking Bias in LLM Agents for Cyber-Attack Scenarios](https://en.papernotes.org/NeurIPS2026/llm_agent/cybiasbench_benchmarking_bias_in_llm_agents_for_cyber_attack_scenarios/)
- [\[ICML 2026\] When Cloud Agents Meet Device Agents: Lessons from Hybrid Multi-Agent Systems](https://en.papernotes.org/ICML2026/llm_agent/when_cloud_agents_meet_device_agents_lessons_from_hybrid_multi-agent_systems/)

</div>

<!-- RELATED:END -->
