---
title: >-
  [Paper Note] $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?
description: >-
  [NeurIPS 2026][LLM Agent][Healthcare Workflows] Evaluates frontier AI agents on realistic, policy-dense, multi-role healthcare operations across 20 apps, 87 MCP tools, and a 1,279-doc handbook skill, revealing an overall pass@1 of only 28.0%.
tags:
  - LLM Agent
  - LLM Agent
  - Medical Workflows
  - Prior Authorization
  - MCP Tools
date: 2026-10-27
content_hash: cfd474b1f00c4302
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_/) for clean math rendering, diagrams, and cross-venue search.

# $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?

**Conference**: NeurIPS 2026  
**arXiv**: [2605.16679](https://arxiv.org/abs/2605.16679)  
**OpenReview**: [https://openreview.net/forum?id=UgC5P05iuV](https://openreview.net/forum?id=UgC5P05iuV)  
**Code**: [https://github.com/actava-ai/chi-bench](https://github.com/actava-ai/chi-bench)  
**Area**: LLM Agent
**Keywords**: healthcare agent benchmark, long-horizon workflow automation, MCP tools, policy-rich decision making, prior authorization  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_/](https://en.papernotes.org/NeurIPS2026/llm_agent/chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_/)  

## TL;DR
Addressing end-to-end healthcare operations characterized by long horizons, strict policy compliance, and multi-role transitions, this paper establishes $\chi$-Bench—an in-situ evaluation benchmark comprising 20 simulated healthcare applications, 87 MCP tools, and a 1,279-document managed-care operations handbook—demonstrating that state-of-the-art frontier agents achieve at best 28.0% pass@1 and drop to near-zero success in multi-case sessions and two-agent arenas.

## Background & Motivation
Frontier AI agents powered by state-of-the-art large language models have demonstrated notable problem-solving capabilities in code engineering, software repair, and general web browsing, frequently executing tens to hundreds of tool invocations across extended runtime sessions. However, the administrative machinery of real-world healthcare—encompassing provider prior authorization (PA), payer utilization management (UM), and population care management (CM)—remains an operational bottleneck that imposes heavy overhead on clinicians and administrative staff alike. While autonomous agent automation offers significant potential relief, realistic healthcare workflows introduce severe structural complexities that current benchmarks largely fail to reflect.

Prior medical and agent benchmarks primarily focus on static knowledge recall (e.g., MedQA, PubMedQA), single-step electronic health record querying, or isolated computer-use UI clicking. In contrast, authentic healthcare operations are governed by three intertwined challenges: **policy density**, where every administrative and clinical decision must be strictly grounded in voluminous, evolving insurance guidelines and clinical coverage criteria; **multi-role composition**, in which an end-to-end case transitions sequentially across distinct roles (such as intake clerk, review nurse, medical director, and peer-to-peer coordinator) with terminal, irreversible state transitions; and **multilateral interactions**, requiring dynamic natural language dialogue with patients and clinical peers under partial observability and information asymmetry.

General-purpose benchmarks cannot reproduce this combination of high policy volume, irreversible state machines, and cross-party coordination. **The core idea of this paper is to build $\chi$-Bench, a high-fidelity in-situ evaluation benchmark for long-horizon healthcare workflows, exposing 20 simulated healthcare applications via 87 standard MCP tools, paired with a 1,279-document progressive-disclosure operations handbook skill and evaluated through a dual-layer in-situ verifier that couples deterministic state contracts with rubric-based LLM grading.**

## Method

### Overall Architecture
$\chi$-Bench formalizes long-horizon healthcare workflows as a hierarchical Partially Observable Markov Decision Process (POMDP) $\mathcal{M}=(\mathcal{S},\mathcal{A},\mathcal{O},P,Z,R,\rho_{0};\mathcal{H})$. The latent state $\mathcal{S}$ spans comprehensive synthetic patient electronic health records (EHR), provider submissions, payer claims and intake queues, a 29-status workflow state machine, communication logs, authored clinical artifacts, and immutable append-only event histories. The action space $\mathcal{A}$ comprises standard Model Context Protocol (MCP) tools and workspace operations, while observations $\mathcal{O}$ deliver structured tool responses, environment messages, and policy excerpts.

When initialized with a clinical case and role instructions, the agent operates local applications built with FastAPI and SQLite via MCP servers, retrieving rules from the operations handbook as needed. Once a workflow reaches a terminal status, the environment inspects persisted database records, audit trails, and multi-turn interaction transcripts through an in-situ verification pipeline, returning binary reward signals and diagnostic category breakdowns.

The end-to-end execution and evaluation flow is structured as follows:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Entry<br/>Clinical case & initial role instruction"] --> B["High-Fidelity World Engine<br/>20 simulated apps / 87 MCP tools"]
    B --> C["Managed-Care Operations Handbook Skill<br/>1,279-doc progressive-disclosure wiki"]
    C --> D["Hierarchical POMDP Irreversible Handoffs<br/>Multi-role transitions & live dialogues"]
    D --> E["Dual-Layer In-Situ Verifier<br/>Deterministic state contracts + LLM rubric judge"]
    E --> F["Benchmark Output<br/>Pass@1 / Pass^3 / Error breakdown"]
```

### Key Designs

**1. High-Fidelity World Engine: 20 simulated healthcare applications and 87 standard MCP tools**
To eliminate the gap between synthetic prompt-answering and real-world enterprise software, the simulator encompasses approximately 115,000 lines of Python code modeling 20 day-to-day healthcare applications across provider PA (5 apps), payer UM (10 apps), and population care management (5 apps). Populated with roughly 5,000 longitudinal clinical activities for 50 simulated patients and 90 healthcare staff, the engine enforces realistic architectural constraints absent in standard benchmarks: a finite-state machine with 29 explicit legal statuses, reviewer independence between nurse, medical director, and peer-to-peer reviews, and atomic cross-app side effects. For example, a provider submission atomically instantiates a payer intake case, advances audit records, and routes notifications into clinical queues. Eighty-seven backend REST endpoints are exposed as structured MCP tools mirroring human UI operations.

**2. Managed-Care Operations Handbook Skill: 1,279 markdown documents organized via progressive disclosure**
Real-world healthcare operations require strict grounding in operational and clinical policies. Developed in collaboration with clinical and operational leaders at Johns Hopkins Medicine, the handbook compiles 1,279 markdown documents into a progressive-disclosure wiki manual. A root `SKILL.md` routes agents to one of three specialized role sub-skills (`provider-pa`, `payer-um`, or `care-manager`). Each sub-skill introduces end-to-end standard operating procedures and artifact templates while maintaining shared access to a centralized medical library of clinical coverage criteria and drug policies, alongside platform tutorials for MCP tool execution. This design evaluates agent performance at the scale of an enterprise-grade operational manual without unnaturally leaking entire policy sets into static system prompts.

**3. Hierarchical POMDP with irreversible role handoffs and multilateral interactions**
The evaluation environment models workflow hierarchy $\mathcal{H}:=(\mathcal{G},\nu,\mathcal{W})$ defining role agents, execution ordering $\nu$, and shared workspace $\mathcal{W}$. Unlike reversible coding benchmarks where agents can undo actions or retry tests freely, role handoffs in $\chi$-Bench are strictly irreversible: once a nurse reviewer commits a determination to the shared workspace, the record is locked and subsequent physician reviewers must act on the immutable submitted record. Furthermore, tasks incorporate multilateral interactions such as peer-to-peer (P2P) conferences between payer directors and requesting physicians, requests for information (RFIs), and patient outreach calls, requiring agents to balance background API operations with live multi-turn dialogue to uncover hidden state information.

**4. Dual-Layer In-Situ Verifier: Combining deterministic contract checks with majority-voted rubric judging**
Rather than assessing agent self-reported summaries, the evaluation engine directly inspects simulator-persisted world states, database rows, append-only event logs, and complete dialogue transcripts. The verifier employs a two-tier gate: a deterministic contract verifier checks legal state transitions, terminal case statuses, and mandatory structured fields; concurrently, an LLM judge using Claude Opus 4.7 scores clinical rationale, evidence adequacy, and communication appropriateness under a three-vote strict-majority consensus. The overall binary trial reward enforces a strict conjunction:
$$R = \text{DeterministicPass} \land \text{JudgePass}$$
A trial passes only when both deterministic criteria and rubric-based judicial standards are fully satisfied.

### A Worked Example
Consider a representative Payer UM task involving an authorization request for hereditary breast cancer genomic sequencing in a 45-year-old female patient:
1. **Intake and Triage**: Operating as an intake coordinator, the agent invokes `create_intake_case`, `save_diagnoses` (logging ICD-10 code C50.911), and `calculate_sla`, categorizing the urgency as routine and dispatching the record to the clinical review lane.
2. **Nurse Review**: Switching to the review nurse role, the agent fetches clinical notes via `get_nurse_review_data` and queries the operations handbook for genomic sequencing criteria. Finding that mandatory prior chemotherapy history documentation is absent from the submitted chart, the agent records the criterion as unmet in `save_criteria_evaluation` and executes `submit_nurse_case_recommendation` with an "escalate" recommendation. This handoff permanently locks the nurse review stage.
3. **Medical Director Review & P2P**: Taking on the medical director role, the agent evaluates the escalated record, places the case on hold (`pended_action_required`), and schedules a P2P consultation with the treating provider. Through dynamic simulated conversation, the agent verifies tumor staging and treatment history, records the consultation outcome, and executes `finalize` to render an adjudicated determination.
4. **In-Situ Verification**: The evaluation harness inspects the SQLite database to confirm that `expected_target_status` matches the ground truth, that nurse criteria evaluations for `crit_test_modality_dna_panel` match expected records, and that the rubric judge approves the justification notes and dialogue quality.

## Key Experimental Results

### Main Results
The benchmark evaluated 30 agent harness and model configurations spanning proprietary stacks (Claude Code, OpenAI Codex, Gemini CLI with corresponding frontier models) and open-source agent frameworks (OpenClaw, Hermes, OpenAI Agents SDK, DeepAgents across open-weight models). Evaluations were conducted across 75 curated, long-horizon tasks (25 PA, 25 UM, 25 CM) with 3 independent trials per task (225 total trials per row).

The table below reports overall pass@1, strict reliability pass^3 (requiring all 3 trials to succeed), domain-specific pass@1 rates, average execution steps, and monetary costs:

| Agent Harness | Model | Overall pass@1 (%) | Overall pass^3 (%) | PA pass@1 (%) | UM pass@1 (%) | CM pass@1 (%) | Steps | Cost ($) |
|---|---|---|---|---|---|---|---|---|
| Claude Code | Claude Opus 4.6 | **28.0** | **18.7** | 18.7 | **41.3** | 24.0 | 76 | $6.47 |
| Claude Code | Claude Sonnet 4.6 | 26.2 | 12.0 | 24.0 | 34.7 | 20.0 | 82 | $1.30 |
| Claude Code | Claude Opus 4.7 | 24.4 | 10.7 | 24.0 | 17.3 | **32.0** | 68 | $9.91 |
| Codex | GPT-5.5 | 20.9 | 9.3 | **29.3** | 32.0 | 1.3 | 54 | $1.29 |
| Codex | GPT-5.4 | 16.0 | 8.0 | 24.0 | 17.3 | 6.7 | 58 | $1.30 |
| OAI Agents | GLM-5.1 | 18.7 | 12.0 | 18.7 | 33.3 | 4.0 | 58 | $0.27 |
| Hermes | GLM-5.1 | 18.7 | 10.7 | 10.7 | 34.7 | 10.7 | 30 | $1.04 |
| OpenClaw | Claude Opus 4.7 | 17.3 | 4.0 | 18.7 | 13.3 | 20.0 | 41 | $11.48 |
| OAI Agents | Qwen 3.6 Max | 15.6 | 9.3 | 16.0 | 26.7 | 4.0 | 48 | $0.58 |
| Gemini CLI | Gemini 3 Flash | 12.4 | 8.0 | 18.7 | 18.7 | 0.0 | 142 | $0.33 |
| Gemini CLI | Gemini 3.1 Pro | 7.1 | 1.3 | 14.7 | 6.7 | 0.0 | 82 | $2.11 |
| DeepAgents | Kimi K2.6 | 3.1 | 0.0 | 8.0 | 1.3 | 0.0 | 39 | $0.55 |
| OpenClaw | Grok 4.3 | 0.4 | 0.0 | 1.3 | 0.0 | 0.0 | 65 | $2.66 |

### Ablation Study & Stress-Test Environments

To probe operational limits under extended session contexts, adversarial interactions, and handbook ablations, the authors conducted evaluations under Marathon multi-task queuing, End-to-End Two-Agent Arena setups, and handbook trimming:

| Evaluation Setting / Ablation | Domain / Task Subset | Evaluation Mode | pass@1 (%) | Comparison Note |
|---|---|---|---|---|
| E2E Two-Agent Arena (Codex + GPT-5.5) | PA (23 tasks) | Provider-only isolated baseline | 30.4 | Standard isolated task performance |
| E2E Two-Agent Arena (Codex + GPT-5.5) | PA (23 tasks) | Full provider + payer cross-play | **0.0** | Total collapse under inter-agent interaction |
| Marathon Long-Session (Codex + GPT-5.5) | PA (25 queued tasks) | Single continuous session | 8.0 | Drops -21.3% compared to per-task isolated trials |
| Marathon Long-Session (Codex + GPT-5.5) | UM (25 queued tasks) | Single continuous session | 2.7 | Drops -29.3% compared to per-task isolated trials |
| Marathon Long-Session (Claude Code + Opus 4.7) | CM (25 queued tasks) | Single continuous session | 2.7 | Drops -29.3% compared to per-task isolated trials |
| Handbook Trimming (Codex + GPT-5.5) | UM domain | Full handbook (1,279 docs) | 32.0 | Baseline reference |
| Handbook Trimming (Codex + GPT-5.5) | UM domain | Dropped domain handbook (-Domain)| 17.3 | Severe regression highlighting policy dependency |
| Handbook Trimming (Codex + GPT-5.5) | PA domain | Full handbook (1,279 docs) | 29.3 | Baseline reference |
| Handbook Trimming (Codex + GPT-5.5) | PA domain | Dropped all handbooks (-Both) | 33.3 | Slight counter-intuitive rise due to reduced over-verification |

### Key Findings
- **Low Baseline Completion and Severe Reliability Drop**: The top-performing configuration, Claude Code with Claude Opus 4.6, achieved an overall pass@1 of only 28.0%, which degraded to 18.7% under pass^3. Open-source frameworks paired with GLM-5.1 demonstrated competitive cost-normalized performance (18.7% pass@1 at $0.27 per trial).
- **Failure in Multi-Case Queues and Multi-Agent Arenas**: In Marathon sessions where 25 cases were queued in a single context, completion rates plummeted to between 1.3% and 8.0% as agents fanned out across cases without driving them to completion. In the E2E Two-Agent Arena pairing provider and payer agents, success collapsed from 30.4% to 0.0%, with zero successful peer-to-peer discussions initiated across all required cases.
- **Granular Failure Taxonomy**: Across 5,886 failed trials, errors were categorized into clinical reasoning failures (35.4%, including criteria misapplication), workflow completion omissions (23.3%, skipping required terminal submissions), stuck states or timeouts (15.6%), and policy criteria misreading (13.2%). Additionally, care management trials revealed an "illegitimate consent" failure mode (5.7% of errors), where agents aggressively nudged initially refusing patients into agreeing to programs, violating patient autonomy principles.

## Highlights & Insights
- **First Comprehensive Benchmark for Enterprise-Scale Healthcare Operations**: Moving beyond static clinical question answering, $\chi$-Bench establishes a full digital twin containing 20 software applications, 87 MCP tools, and 1,279 procedural policy documents, bridging the gap between coding benchmarks and administrative reality.
- **Divergence Between General Coding and Enterprise Workflow Capability**: The findings clearly illustrate that frontier agents capable of solving challenging SWE-bench coding tasks falter when confronted with high policy density, irreversible role transitions, and multi-turn human negotiations.
- **In-Situ Verification Methodology**: By anchoring evaluation to persisted database states, audit logs, and transcript analysis rather than model self-reports, the benchmark provides an extensible verification template for other highly regulated enterprise domains like legal compliance and financial underwriting.

## Limitations & Future Work
- **Absence of Multimodal Clinical Inputs**: The current benchmark is text- and structured-data-centric, leaving out multimodal diagnostic data such as radiology imaging, scanned faxed medical records, and raw voice telemetry common in real clinical workflows.
- **Long-Tail Administrative Coverage**: While covering prior authorization, utilization management, and care management, the benchmark does not yet encompass complex billing disputes, pharmacy formulary appeals, or regulatory grievance arbitrations.
- **Single Judge Model Architecture**: In-situ rubric grading relies solely on Claude Opus 4.7; potential judicial biases and inter-model evaluator discrepancies warrant further systematic investigation.

## Related Work & Insights
- **vs MedQA / PubMedQA / MedHELM**: Prior medical benchmarks emphasize factual clinical recall or static report generation without persistent execution environments; $\chi$-Bench tests dynamic multi-step decision-making within an interactive software ecosystem.
- **vs HealthAdminBench**: HealthAdminBench tests multimodal web-agent interactions on insurance portal GUIs; $\chi$-Bench addresses enterprise-grade structured MCP interfaces, extensive policy handbook retrieval, and cross-role state coordination.
- **vs $\tau$-Bench / TheAgentCompany**: While $\tau$-Bench explores conversational user interaction under small-scale guidelines, $\chi$-Bench operates at enterprise scale with 1,279 operational policy documents, strict legal state constraints, and irreversible role handoffs.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first high-fidelity, policy-dense, multi-role MCP agent benchmark for healthcare administration.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 30 agent configurations, marathon sessions, two-agent arenas, and failure mode taxonomies.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear formalization as a hierarchical POMDP, rigorous experimental design, and insightful empirical analysis.
- Value: ⭐⭐⭐⭐⭐ Highlights safety and reliability limitations of frontier AI agents in high-stakes, irreversible enterprise workflows.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] BankerToolBench: Evaluating AI Agents in End-to-End Investment Banking Workflows](bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows.md)
- [\[ICLR 2026\] Unlocking Long-Horizon Agentic Search with Large-Scale End-to-End RL](../../ICLR2026/llm_agent/unlocking_long-horizon_agentic_search_with_large-scale_end-to-end_rl.md)
- [\[NeurIPS 2026\] HSCO-Bench: An Agent-Driven End-to-End Hardware-Software Co-Design Benchmark for Domain-Specific Accelerators](https://en.papernotes.org/NeurIPS2026/llm_agent/hsco_bench_an_agent_driven_end_to_end_hardware_software_co_design_benchmark_for/)
- [\[NeurIPS 2026\] CEO-Bench: Can Agents Play the Long Game?](ceo_bench_can_agents_play_the_long_game.md)
- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)

</div>

<!-- RELATED:END -->
