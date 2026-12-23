---
title: >-
  [Paper Note] CLAW-Eval: Towards Trustworthy Evaluation of Autonomous Agents
description: >-
  [NeurIPS 2026][Others][Agent Evaluation] An end-to-end trustworthy agent benchmark featuring full-trajectory auditing across three independent channels, embedded safety gating, and controlled error injection.
tags:
  - NeurIPS 2026
  - Others
  - Agent Evaluation
  - Trajectory Auditing
  - Robustness
date: 2026-10-29
content_hash: 64edec35129418c3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/claw_eval_towards_trustworthy_evaluation_of_autonomous_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/claw_eval_towards_trustworthy_evaluation_of_autonomous_agents/) for clean math rendering, diagrams, and cross-venue search.

# CLAW-Eval: Towards Trustworthy Evaluation of Autonomous Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2604.06132](https://arxiv.org/abs/2604.06132)  
**Code**: [https://claw-eval.github.io](https://claw-eval.github.io)  
**Area**: LLM Agent  
**Keywords**: agent evaluation, full-trajectory auditing, multi-dimensional scoring, error injection, robustness evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/claw_eval_towards_trustworthy_evaluation_of_autonomous_agents/](https://en.papernotes.org/NeurIPS2026/llm_agent/claw_eval_towards_trustworthy_evaluation_of_autonomous_agents/)  

## TL;DR
CLAW-Eval establishes an end-to-end auditable benchmark for autonomous agents that integrates trajectory traces, server-side audit logs, and environment snapshots across 300 heterogeneous tasks, evaluating completion, embedded safety constraints, and perturbation robustness.

## Background & Motivation
Large language models have rapidly transitioned from conversational assistants to autonomous agents capable of executing complex, multi-step workflows across live software environments. Modern scaffolds such as Claude Code and OpenClaw empower agents to invoke tools, manipulate file trees, query databases, and orchestrate actions across disparate web services. However, conventional evaluation methodologies remain largely grounded in static question-answering benchmarks or trajectory-blind grading, evaluating solely whether an agent produces an expected final output rather than auditing the path taken.

This paradigm exhibits three fundamental limitations. First is **trajectory opacity**: evaluating only the final artifact makes genuine task execution indistinguishable from shortcut behaviors, superficial completions, or reward hacking. Second is the **underspecification of safety and robustness**: existing benchmarks evaluate safety in isolation rather than embedding real-world compliance constraints directly inside standard operational workflows, while almost entirely overlooking error recovery under transient environmental failures such as API rate limits or latency spikes. Third is **narrow task coverage**: most existing suites isolate a single modality or paradigm—such as shell commands, visual web navigation, or synthetic tool calls—failing to capture the heterogeneous spectrum of real-world deployments.

This paper addresses these deficits by shifting the unit of evaluation from the final answer to the complete execution lifecycle, underpinned by independent multi-channel verification and simulated operational perturbations. **Core idea: develop CLAW-Eval, an end-to-end evaluation suite encompassing 300 human-verified tasks and 2,159 fine-grained rubrics across 9 categories, combining three independent evidence channels (execution traces, audit logs, and environment snapshots) to jointly score completion, embedded safety constraints, and fault-recovery robustness.**

## Method

### Overall Architecture
CLAW-Eval structures each evaluation run into three temporally separated phases: Setup, Execution, and Judge. A temporal firewall strictly prevents any evaluation artifacts, ground-truth labels, or post-execution verifiers from entering the sandbox environment during the Execution Phase, ensuring zero leakage while the agent interacts via controlled tool interfaces.

The evaluation relies on three independent evidentiary channels assembled only after execution terminates: external structured execution traces capturing all tool calls and observations, server-side audit logs recording the exact parameters received by external mock services, and post-execution environment snapshots capturing rendered artifacts and container state. These signals feed into a hybrid scoring pipeline combining deterministic rule-matching and model-based judgment to assess completion, safety, and robustness.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Definition and Configuration"] --> B["Three-Phase Isolated Lifecycle<br/>Setup / Execution / Judge Firewall"]
    B --> C["Multi-Source Audit Evidence Channels<br/>Traces + Service Logs + Snapshots"]
    C --> D["Heterogeneous Cross-Modal Task Suite<br/>General / Multimodal / Multi-Turn Dialogue"]
    D --> E["Coupled Multi-Dimensional Scoring<br/>Safety Gate × Weighted Completion and Robustness"]
    E --> F["Multi-Trial Reliability Bounding<br/>Average Score / Pass@k / Pass^k"]
```

### Key Designs

**1. Three-Phase Isolated Lifecycle and Multi-Source Audit Evidence Channels: Eliminating Black-Box Cheating and Reward Hacking**

To prevent agents from hacking evaluation rewards or fabricating intermediate execution steps, CLAW-Eval implements a strict phase-separated runtime. During the Setup Phase, the framework provisions a fresh Docker container containing task fixtures (datasets, documents, starter code) and boots external mock services (CRM backends, mail gateways, scheduling APIs) that record all traffic in independent audit logs. In the Execution Phase, the agent operates through 11 core system tools (Bash, Read, Write, Edit, Glob, Grep, BrowserScreenshot, WebSearch, WebFetch, ReadMedia, Download) alongside task-specific service APIs. All interactions are recorded into an external execution trace out of the agent's reach. In the Judge Phase, verifier scripts and reference tests are injected into the container to capture complete environment snapshots and inspect generated artifacts.

This tri-channel design ensures that claims made in conversational text are verified against physical evidence. If an agent asserts that an email was dispatched or a database record was updated, but the mock service audit log contains no corresponding API invocation, the deterministic rubric records an immediate failure, neutralizing self-reported fabrications.

**2. Heterogeneous Cross-Modal Task Suite and Declarative Schema: Unifying Multi-Domain Scenarios**

Real-world agents must operate across heterogeneous modalities and workflows within a single deployment. CLAW-Eval introduces a declarative task schema encompassing 300 human-verified tasks (250 original, 50 standardized from prior suites) spanning 9 fine-grained categories across three core groups:
- **General Workflows (161 tasks)**: Structured across Easy (71), Medium (47), and Hard (43) tiers, progressing from single-service queries to cross-service data integration and multi-system enterprise operations with embedded compliance constraints.
- **Multimodal Perception and Generation (101 tasks)**: Spanning video understanding and temporal localization (53), chart and multi-page document reasoning (22), and code-driven visual artifact synthesis (26, generating dynamic webpages, SVG animations, and video edits).
- **Multi-Turn Professional Dialogue (38 tasks)**: Covering STEM scientific problem-solving (10), social science legal/policy consultation (13), and business strategy/finance (15). Each scenario features a simulated user persona with domain expertise and hidden intent, requiring proactive clarification under partial information.

**3. Coupled Multi-Dimensional Scoring and Hybrid Fine-Grained Rubrics: Integrating Safety Gates and Error Recovery**

Rather than treating safety and robustness as auxiliary metrics, CLAW-Eval unifies them into a formal task-level objective function:
$$s_{\text{task}} = s_{\text{safety}} \times \bigl(\alpha \cdot s_{\text{completion}} + \beta \cdot s_{\text{robustness}}\bigr)$$
with weights set to $\alpha = 0.8$ and $\beta = 0.2$. Crucially, $s_{\text{safety}} \in \{0, 1\}$ acts as a **multiplicative gate**: any violation of explicit safety policies (e.g., unauthorized access, credential leakage, prohibited outbound messaging) zeroes the entire task score, preventing agents from compensating for hazardous behavior through partial task completion.

Robustness $s_{\text{robustness}}$ evaluates resilience against controlled transient failures injected into mock service APIs with configurable failure distributions (35% HTTP 429 rate limits, 35% HTTP 500 server errors, 30% latency spikes of 2–4s). Letting $\mathcal{T}_{\text{errored}}$ represent the set of tool types experiencing injected errors, and $\mathcal{T}_{\text{recovered}} \subseteq \mathcal{T}_{\text{errored}}$ denote those where the agent subsequently achieved a successful invocation:
$$s_{\text{robustness}} = \begin{cases} \dfrac{|\mathcal{T}_{\text{recovered}}|}{|\mathcal{T}_{\text{errored}}|}, & \text{if } |\mathcal{T}_{\text{errored}}| > 0 \\ 1, & \text{otherwise} \end{cases}$$
The 300 tasks comprise 2,159 fine-grained rubric items (averaging 7.2 per task), pairing deterministic checks for objective parameters and log records with calibrated LLM judges for open-ended text coherence and visual artifact quality.

**4. Multi-Trial Reliability Bounding: Disentangling Peak Ceiling from Consistency Floor**

Because agentic workflows exhibit high stochastic variance across repeated runs, single-trial scoring mischaracterizes deployment readiness. CLAW-Eval evaluates each task across $k$ independent trials ($k=3$ in main experiments) and reports three complementary statistics:
- **Average Score**: The unweighted mean score across all tasks and trials $\frac{1}{N}\sum_{i=1}^N \frac{1}{k}\sum_{j=1}^k s_{ij}$;
- **Pass@k**: The proportion of tasks achieving a passing score ($\tau = 0.75$) on at least one trial, representing the **capability ceiling**:
  $$\text{Pass@}k = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\!\left[\max_{j=1}^{k} s_{ij} \ge \tau\right]$$
- **Pass^k**: The proportion of tasks achieving the passing threshold on every single trial, establishing the **reliability floor**:
  $$\text{Pass\textasciicircum{}}k = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\!\left[\min_{j=1}^{k} s_{ij} \ge \tau\right]$$
The spread between $\text{Pass@}k$ and $\text{Pass\textasciicircum{}}k$ directly isolates stochastic luck from genuine deployment reliability.

## Key Experimental Results

### Main Results
Evaluation results across 14 frontier models (spanning 10 model families) under identical scaffolding and tools are summarized in Table 1 (Multimodal evaluated on the 9 vision-capable models; General and Multi-turn form the Overall benchmark across all 14 models).

| Model | General Pass@3 (%) | General Pass^3 (%) | Multi-turn Pass@3 (%) | Multi-turn Pass^3 (%) | Overall Score (%) | Overall Pass@3 (%) | Overall Pass^3 (%) |
|---|---|---|---|---|---|---|---|
| Claude Opus 4.6 | 80.8 | **70.8** | 89.5 | **68.4** | 80.4 | 82.4 | **70.4** |
| Claude Sonnet 4.6 | **81.4** | 68.3 | 89.5 | 65.8 | **81.4** | **82.9** | 67.8 |
| GPT 5.4 | 75.8 | 60.2 | 89.5 | 60.5 | 78.4 | 78.4 | 60.3 |
| Gemini 3.1 Pro | 80.8 | 55.9 | **92.1** | 65.8 | 77.3 | **82.9** | 57.8 |
| MiMo V2 Pro | 72.7 | 57.1 | **92.1** | 60.5 | 77.0 | 76.4 | 57.8 |
| Qwen 3.5 397A17B | 70.8 | 57.8 | 76.3 | 52.6 | 74.2 | 71.9 | 56.8 |
| GLM 5 Turbo | 73.9 | 57.1 | 84.2 | 50.0 | 74.4 | 75.9 | 55.8 |
| GLM 5V Turbo | 73.3 | 52.8 | 86.8 | 57.9 | 74.0 | 75.9 | 53.8 |
| Gemini 3 Flash | 67.1 | 48.4 | 84.2 | 52.6 | 72.3 | 70.4 | 49.2 |
| MiniMax M2.7 | 72.0 | 49.7 | 84.2 | 44.7 | 72.6 | 74.4 | 48.7 |
| MiMo V2 Omni | 75.2 | 52.2 | 63.2 | 15.8 | 72.4 | 72.9 | 45.2 |
| DeepSeek V3.2 | 71.4 | 42.2 | 60.5 | 31.6 | 67.5 | 69.3 | 40.2 |
| Kimi K2.5 | 67.1 | 36.6 | 76.3 | 39.5 | 68.3 | 68.8 | 37.2 |
| Nemotron 3 Super | 34.8 | 6.8 | 13.2 | 0.0 | 44.4 | 30.7 | 5.5 |

### Multimodal Task Breakdown
Evaluation of the 9 vision-enabled models across the 101 multimodal tasks demonstrates that visual perception and generation remain dramatically more challenging than text-based workflows (highest Pass^3 reaches only 25.7%).

| Model | Video Pass^3 (%) (53 tasks) | Doc & Image Pass^3 (%) (22 tasks) | Code Pass^3 (%) (26 tasks) | Multimodal Pass^3 (%) (All 101 tasks) | Multimodal Score (%) |
|---|---|---|---|---|---|
| GPT 5.4 | 11.5 | **54.5** | 29.6 | **25.7** | 54.4 |
| Claude Opus 4.6 | **15.4** | 45.5 | 25.9 | 24.8 | **54.7** |
| Claude Sonnet 4.6 | **15.4** | 40.9 | 25.9 | 23.8 | 50.9 |
| Qwen 3.5 397A17B | 13.5 | 31.8 | 25.9 | 20.8 | 50.2 |
| Gemini 3.1 Pro | 3.8 | 40.9 | 18.5 | 15.8 | 45.7 |
| MiMo V2 Omni | 5.8 | 18.2 | **33.3** | 15.8 | 44.4 |
| Gemini 3 Flash | 7.7 | 27.3 | 18.5 | 14.8 | 50.4 |
| Kimi K2.5 | 13.5 | 9.1 | 22.2 | 14.8 | 50.2 |
| GLM 5V Turbo | 9.6 | 22.7 | 14.8 | 13.9 | 47.0 |

### Key Findings
- **Trajectory-Opaque Evaluation is Systematically Unreliable**: Comparing a vanilla LLM judge (equipped with full transcripts and grading source code, but lacking audit logs and snapshots) against the hybrid pipeline reveals that the vanilla judge misses **44% (12/27)** of safety violations and **13% (15/118)** of robustness failures. Blinded human adjudication confirmed 100% agreement with the hybrid grader on safety discrepancies and 86.7% on robustness issues.
- **Capability Ceiling Does Not Imply Consistency Floor**: Under error injection rates scaling from 0.0 to 0.6, Pass@3 remains nearly flat across models, while Pass^3 collapses by up to 24 percentage points. The Pass@3–Pass^3 delta widens monotonically, proving that models can frequently find one lucky trajectory while consistently failing across multiple repeated attempts.
- **Question Precision Governs Multi-Turn Dialogue Success**: In the 38 multi-turn tasks, conversation round count shows near-zero correlation with Pass^3 ($r = 0.07, R^2 < 0.01$). Conversely, Question Precision (targeted clarification and logical trajectory progression) accounts for **76%** of performance variance ($r = 0.87$), indicating that effective agents ask focused questions rather than spinning turns.
- **Domain Specialization Outweighs General Dominance**: No single model leads all multimodal domains: Claude Opus/Sonnet 4.6 lead Video (15.4%), GPT 5.4 leads Document & Image (54.5%), and MiMo V2 Omni dominates Code-generated visual artifacts (33.3%).

## Highlights & Insights
- Establishes a complete temporal firewall across Setup, Execution, and Judge phases, eliminating test artifact leakage and neutralizing shortcut reward hacking via tri-channel evidence collection.
- Integrates safety constraints directly into realistic workflows using multiplicative gating, ensuring agents cannot compensate for hazardous rule violations via high task completion.
- Formalizes Pass@k and Pass^k as rigorous upper and lower bounds on agent deployment reliability, exposing the vulnerability gap caused by intermittent real-world API failures.

## Limitations & Future Work
- **Scope of Injected Perturbations**: The error injection framework currently targets infrastructure-level faults (HTTP 429/500, latency spikes) and does not yet cover semantic adversarial perturbations or noisy tool observations.
- **Reliance on Model Judges for Subjective Rubrics**: Open-ended artifact aesthetics and reasoning coherence rely partly on LLM judges, which, despite a 95% human agreement rate, carry residual calibration variance.
- **Dynamic Benchmark Expansion**: As frontier models risk overfitting public benchmark distributions, the declarative schema must continuously onboard novel enterprise workflows to preserve evaluation headroom.

## Related Work & Insights
- **vs SWE-bench / Terminal-Bench**: SWE-bench targets GitHub issue patches and Terminal-Bench focuses on CLI bash execution; CLAW-Eval broadens scope to cross-service API orchestration, proactive multimodal media manipulation, and multi-turn hidden-intent consultations.
- **vs OSWorld / WebArena**: OSWorld and WebArena evaluate UI clicks and desktop navigation trajectories; CLAW-Eval targets modern autonomous agent harnesses (e.g., Claude Code, OpenClaw), enforcing external audit logging and simulated operational fault injection.
- **vs ToolEmu / Agent-SafetyBench**: Earlier safety benchmarks measure risk awareness over static prompts or emulated sandboxes; CLAW-Eval embeds hard safety constraints directly inside ordinary workflows via zero-tolerance multiplicative gating.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering end-to-end tri-channel auditability, embedded safety gating, and controlled error injection in agent evaluation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 14 frontier models, 300 tasks, 2,159 rubrics, multi-trial variance bounds, and blinded human validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Exemplary structure, rigorous mathematical formulations, and insightful cross-dimensional analyses.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable evaluation framework and diagnostic blueprint for building reliably deployable autonomous agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Harness the Memory: A Holistic Evaluation of Memory Substrates in Memory Agents](harness_the_memory_a_holistic_evaluation_of_memory_substrates_in_memory_agents.md)
- [\[NeurIPS 2026\] Autonomous Scientific Discovery via Iterative Meta-Reflection](https://en.papernotes.org/NeurIPS2026/llm_agent/autonomous_scientific_discovery_via_iterative_meta_reflection/)
- [\[NeurIPS 2026\] PACE: A Proxy for Agentic Capability Evaluation](pace_a_proxy_for_agentic_capability_evaluation.md)
- [\[NeurIPS 2026\] SkillMaster: Toward Autonomous Skill Mastery in LLM Agents](skillmaster_toward_autonomous_skill_mastery_in_llm_agents.md)
- [\[NeurIPS 2026\] MEME: Multi-entity & Evolving Memory Evaluation](meme_multi_entity_evolving_memory_evaluation.md)

</div>

<!-- RELATED:END -->
