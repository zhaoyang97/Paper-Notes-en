---
title: >-
  [Paper Note] PhysicianBench: Evaluating LLM Agents in Real-World EHR Environments
description: >-
  [NeurIPS 2026][LLM Agent][clinical agents] PhysicianBench introduces an execution-grounded benchmark of 100 clinician-validated, long-horizon tasks across 21 subspecialties in a standard FHIR R4 EHR environment, evaluating LLM agents via 670 granular checkpoints and revealing that the best model (GPT-5.5) achieves only 46.3% single-attempt pass rate and 28.0% consistency.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "clinical agents"
  - "electronic health records (EHR)"
  - "FHIR standard"
  - "complex clinical workflows"
  - "benchmark evaluation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/physicianbench_evaluating_llm_agents_in_real_world_ehr_environments/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/physicianbench_evaluating_llm_agents_in_real_world_ehr_environments/) for clean math rendering, diagrams, and cross-venue search.

# PhysicianBench: Evaluating LLM Agents in Real-World EHR Environments

**Conference**: NeurIPS 2026  
**arXiv**: [2605.02240](https://arxiv.org/abs/2605.02240)  
**Paper**: [https://arxiv.org/abs/2605.02240](https://arxiv.org/abs/2605.02240)  
**Code**: [https://healthrex.github.io/PhysicianBench/](https://healthrex.github.io/PhysicianBench/)  
**Area**: LLM Agent  
**Keywords**: clinical agents, electronic health records (EHR), FHIR standard, complex clinical workflows, benchmark evaluation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/physicianbench_evaluating_llm_agents_in_real_world_ehr_environments/](https://en.papernotes.org/NeurIPS2026/llm_agent/physicianbench_evaluating_llm_agents_in_real_world_ehr_environments/)  

## TL;DR
PhysicianBench introduces an execution-grounded benchmark of 100 clinician-validated, long-horizon tasks across 21 subspecialties in a standard FHIR R4 EHR environment, evaluating LLM agents via 670 granular checkpoints and revealing that the best model (GPT-5.5) achieves only 46.3% single-attempt pass rate and 28.0% consistency.

## Background & Motivation
Recent advances in large language models have driven remarkable performance on medical knowledge recall and single-turn clinical question answering. This momentum is catalyzing a major paradigm shift in clinical AI: moving beyond passive conversational tools toward autonomous agents capable of formulating multi-step plans, invoking clinical tools, interacting with health information software, and executing consequential patient-care actions. In real-world healthcare, a staggering proportion of a physician's daily effort is consumed by electronic health record (EHR) interactions—retrieving historical data across encounters, synthesizing clinical evidence, placing diagnostic and medication orders, and authoring compliant clinical notes. The sheer cognitive and administrative burden of navigating EHRs is a primary driver of clinician burnout globally. While reliable clinical agents could significantly alleviate this burden, quantifying meaningful progress toward this vision requires benchmarks that faithfully capture the authentic complexity, safety standards, and operational friction of modern clinical systems.

However, existing medical agent benchmarks fall substantially short along three critical dimensions. First, most prior benchmarks restrict evaluation to static examination questions (e.g., MedQA, PubMedQA) or ungrounded conversational roleplay (e.g., AgentClinic), bypassing long-horizon, multi-step system interaction. Second, among benchmarks incorporating tool use (e.g., MedAgentBench), tasks are overwhelmingly single-step atomic actions (such as reading a single laboratory value or ordering one lab test) that evaluate isolated skills rather than composite workflows, and virtually none verify whether actions correctly mutate the underlying EHR database state (verifiable execution). Third, existing task scenarios are heavily derived from multiple-choice licensing exams or synthetic patient simulators, stripping away the complex co-morbidities, irregular data patterns, and nuanced referral contexts inherent to authentic clinical care.

To bridge this gap between simplified evaluation and clinical reality, this paper introduces the first execution-grounded benchmark grounded in real EHR production standards. **Core idea: adapt real electronic consultation (e-consult) cases validated through an iterative physician-in-the-loop review pipeline into 100 composite long-horizon tasks (averaging 27 tool calls per task) deployed in isolated FHIR R4 EHR environments, and evaluate agent trajectories across 670 multi-stage checkpoints covering data retrieval, clinical reasoning, action execution, and documentation to enable verifiable end-to-end clinical assessment.**

## Method

### Overall Architecture
PhysicianBench formalizes the clinical workflow of an agent interacting with an electronic health record system as a partially observable Markov decision process (POMDP), defined by the tuple $(\mathcal{S}, \mathcal{A}, T, \mathcal{O}, \Omega, I, C)$. The state space $\mathcal{S}$ encompasses the complete patient record stored within the FHIR database, agent-instantiated clinical resources, and local workspace files. The action space $\mathcal{A}$ comprises 14 structured tools adhering to international healthcare data exchange standards. The observation space $\mathcal{O}$ consists of FHIR JSON resource bundles returned by search tools, confirmation responses from write operations, and file contents. The observation function $\Omega$ enforces realistic partial observability: the agent cannot observe the full database at once and must actively query relevant patient resources using standard parameters and medical codes, mirroring real physician workflow. The transition function $T$ deterministically persists write operations into the database. Each task instance is governed by an instruction $I$ detailing the clinical scenario, patient identifier, and deliverables, and is graded against a task-specific set of evaluation checkpoints $C$.

The overall system architecture operates across three core pillars: real e-consult cases and longitudinal patient records from the Stanford STARR repository are perturbed for privacy and iteratively validated by a physician panel; tasks are instantiated within dedicated Docker containers running production-grade HAPI FHIR JPA servers where agents execute an average of 27 tool calls; and final trajectories are evaluated across 670 checkpoints using a combination of programmatic database queries, hybrid extraction, and structured LLM-judge rubrics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Real E-Consult Cases & STARR EHR Data<br/>21 subspecialties · Privacy perturbations"] --> B["Case-Grounded Task Curation & Physician-in-the-Loop Validation<br/>Initial Checklist Review → Diff Revision → Approval"]
    B --> C["FHIR R4 Interactive EHR Environment & Action Space<br/>Isolated Docker · HAPI JPA · 14 Standard APIs"]
    C --> D["Autonomous Agent Interactive Execution<br/>Avg. 27 tool calls · Multi-step POMDP transitions"]
    D --> E["Granular Checkpoint Evaluation & Verifiable Execution<br/>670 checkpoints · Code / Hybrid / LLM graders"]
    E --> F["Benchmark Results & Diagnostic Error Attribution<br/>Pass@1 / Pass^3 / 4-category failure analysis"]
```

### Key Designs

**1. Case-Grounded Task Curation & Physician-in-the-Loop Validation: eliminating synthetic artifacts through clinical grounding**

Prior medical agent evaluations often rely on synthetic patient generators that lack real-world clinical nuance and multi-condition complexity. PhysicianBench adapts 100 high-complexity clinical scenarios from authentic electronic consultation (e-consult) archives at Stanford Health Care, spanning 21 clinical subspecialties grouped into 8 major clinical domains and 4 primary workflow categories (Diagnosis & Interpretation, Medication Prescribing, Treatment Planning, and Workup & Risk Stratification). Patient records are drawn from the Stanford Research Repository (STARR) and undergo clinical-fidelity-preserving perturbations: continuous laboratory and vital measurements are shifted within physiologic normal or expected pathologic boundaries, categorical diagnostic and medication entries are randomly perturbed with ontology-consistent distractors, and unstructured clinical notes are sanitized via Stanford SecureGPT to purge all HIPAA Safe Harbor identifiers while preserving clinical meaning.

To guarantee rigorous medical validity, a panel of 11 practicing board-certified clinicians executed a multi-round review pipeline:
- Stage 1 (Initial Review): Domain experts evaluate candidate task instructions, solution summaries, and EHR records against a structured 5-dimension checklist covering instruction clarity, clinical reasoning validity, completeness, patient safety, and EHR consistency.
- Stage 2 (Agentic Revision): An LLM agent parses structured clinician ratings and free-text critique, generating unified, cross-artifact code and documentation diffs with explicit clinical rationales.
- Stage 3 (Approval Review): Clinicians inspect side-by-side visual diffs, accepting or rejecting proposed modifications. Tasks undergo multiple iterative cycles until reaching unconditional consensus approval.

**2. FHIR R4 Interactive EHR Environment & Action Space: replicating production-grade clinical software infrastructure**

Healthcare systems enforce stringent semantic and syntactic standards for data interoperability. PhysicianBench builds its runtime environment on Fast Healthcare Interoperability Resources (FHIR) R4, provisioning each task in an isolated Docker container hosting an open-source HAPI FHIR JPA server backed by a persistent H2 database pre-loaded with standardized terminologies (e.g., LOINC codes for observations and vitals). The agent action space $\mathcal{A}$ is defined by 14 function-calling tools:
- Read tools (9 GET endpoints): Querying patient demographics (Patient), problem lists (Condition), laboratory observations, vital signs, social history (Observation), medication requests (MedicationRequest), completed procedures (Procedure), clinical notes (DocumentReference), and existing service requests (ServiceRequest).
- Write tools (4 POST endpoints): Placing medication orders (MedicationRequest), issuing diagnostic orders and referrals (ServiceRequest), booking appointments (Appointment), and recording patient communications (Communication).
- Utility tool (1 endpoint): File-system write utility (write_file) allowing the agent to save consultation notes and management plans to its local workspace.

The framework incorporates four essential execution safeguards: structured JSON error dispatch to enable error recovery; output truncation at 10,000 characters with search refinement guidance; loop detection aborting execution after 5 repeated errors or identical calls; and a 100-step interaction budget.

**3. Granular Checkpoint Evaluation & Verifiable Execution: multi-stage diagnostic assessment beyond end-state text**

Grading medical agents purely on final free-text summaries obscures where reasoning failed along the decision trajectory. PhysicianBench decomposes the 100 tasks into 670 discrete, clinically grounded checkpoints structured across four decision-making milestones:
- Data Retrieval: Verifies whether the agent systematically queried essential historical data (e.g., prior lab trends, baseline renal function, or active drug lists) necessary for downstream decision-making.
- Clinical Reasoning: Assesses intermediate cognitive steps across four sub-competencies, including calculating clinical scores (e.g., CHA2DS2-VASc), synthesizing discordant findings, formulating differential diagnoses, and applying guideline-mandated criteria.
- Action Execution: Validates whether appropriate, correctly parameterized FHIR resources (e.g., accurate medication dosing, frequency, and order intent) were persisted to the server.
- Documentation: Evaluates the completeness, guideline alignment, and clinical safety of the generated consultation note.

Checkpoints are scored through three complementary grader types:
- Code Graders: Programmatically inspect the FHIR server post-execution to verify that created resources match target codes, dose parameters, and status, using timestamp filtering to isolate agent actions from pre-existing records.
- Hybrid Graders: Combine deterministic ground-truth computation from EHR data (e.g., calculated risk scores) with LLM extraction from free-text notes, scoring extraction against ground truth via programmatic logic.
- LLM-Judge Graders: Evaluate complex medical reasoning and qualitative documentation against detailed, clinician-authored rubrics with structured three-level outcomes (pass, partial, fail).

### Loss & Training
PhysicianBench is designed as a standardized benchmark and evaluation harness for inference-time agent assessment; no model parameter tuning or loss optimization is conducted. Models interact with the environment via standardized OpenAI-compatible function-calling APIs. For models supporting native test-time reasoning parameters, the reasoning effort is fixed to high, and task interaction steps are capped at 100.

Performance and reliability are quantified using three complementary metrics across 3 independent trials ($n=3$):
- $\text{Pass@1}$: The percentage of tasks where all checkpoints are fully satisfied on a single attempt.
- $\text{Pass@3}$: The unbiased estimator of solving the task in at least one of $k=3$ independent runs: $\text{pass@}k = 1 - \binom{n-c}{k} / \binom{n}{k}$, capturing the upper-bound potential under multiple attempts.
- $\text{Pass}^3$: The strict reliability metric measuring the probability of achieving complete task success across all $k=3$ runs: $\text{Pass}^3 = c^k / n^k$.

## Key Experimental Results

### Main Results
The benchmark was evaluated across 12 proprietary and open-source models using the standardized 14-tool FHIR environment across 3 independent evaluation runs. The comprehensive performance is detailed in Table 1.

| Model | Model Family | Pass@1 (%) | Pass@3 (%) | Pass^3 (%) | Avg. Tool Calls (#Turns) |
|---|---|---|---|---|---|
| **GPT-5.5** | Proprietary | **46.3 ± 1.2** | **57.4** | **28.0** | 41.9 |
| **Claude Opus 4.6** | Proprietary | 31.7 ± 2.3 | 41.5 | 18.0 | 25.2 |
| **Claude Opus 4.7** | Proprietary | 29.3 ± 2.5 | 37.9 | 18.0 | 16.2 |
| **GPT-5.4** | Proprietary | 27.7 ± 1.5 | 37.7 | 13.0 | 39.8 |
| **Claude Sonnet 4.6** | Proprietary | 23.0 ± 2.6 | 33.2 | 9.0 | 22.3 |
| **DeepSeek V4-Pro** | Open-Source | 18.7 ± 2.9 | 27.9 | 6.0 | 35.3 |
| **Kimi-K2.6** | Open-Source | 17.0 ± 2.6 | 26.3 | 5.0 | 42.4 |
| **MiMo-v2.5-Pro** | Proprietary | 16.7 ± 4.0 | 23.6 | 6.0 | 29.5 |
| **Qwen3.6-Plus** | Proprietary | 13.7 ± 4.0 | 22.6 | 2.0 | 28.0 |
| **MiniMax M2.7** | Proprietary | 8.7 ± 1.2 | 15.9 | 1.0 | 29.7 |
| **Gemini Pro 3.1** | Proprietary | 6.0 ± 1.0 | 9.3 | 3.0 | 30.4 |
| **Grok-4.20** | Proprietary | 5.3 ± 3.2 | 9.7 | 1.0 | 16.7 |

### Ablation Study (Failure Attribution)
Table 2 provides the breakdown of failed checkpoints across the four clinical capability categories (% of total failed checkpoints) based on all 670 checkpoints across models.

| Model | Data Retrieval (%) | Clinical Reasoning (%) | Action Execution (%) | Documentation (%) |
|---|---|---|---|---|
| **GPT-5.5** | 10.0 | 42.5 | 19.4 | 28.1 |
| **Claude Opus 4.6** | 10.0 | 50.4 | 17.4 | 22.2 |
| **Claude Opus 4.7** | 14.2 | 48.3 | 14.3 | 23.2 |
| **GPT-5.4** | 10.3 | 46.1 | 20.6 | 23.0 |
| **Claude Sonnet 4.6** | 11.8 | 50.2 | 18.8 | 19.2 |
| **MiMo-v2.5-Pro** | 12.6 | 52.2 | 17.5 | 17.7 |
| **Qwen3.6-Plus** | 11.6 | 53.8 | 19.3 | 15.3 |
| **MiniMax M2.7** | 13.7 | 50.4 | 20.0 | 15.9 |
| **Gemini Pro 3.1** | 15.2 | 50.1 | 19.7 | 15.0 |
| **Grok-4.20** | 13.6 | 54.4 | 18.7 | 13.4 |
| **DeepSeek V4-Pro** | 12.4 | 58.3 | 15.3 | 14.0 |
| **Kimi-K2.6** | 11.9 | 50.3 | 19.1 | 18.7 |
| **Average Across Models** | **12.4** | **50.4** | **18.8** | **18.4** |

### Key Findings
- **Substantial Gap in Autonomous Clinical Deployment**: Even the leading proprietary agent, GPT-5.5, completes only 46.3% of tasks on a single attempt (Pass@1), and its deterministic consistency over three independent runs ($\text{Pass}^3$) plummets to 28.0%. Open-source models lag further behind, with the best model (DeepSeek V4-Pro) achieving 18.7% Pass@1 and 6.0% $\text{Pass}^3$, demonstrating that current models remain far from safe clinical autonomy.
- **Clinical Reasoning is the Primary Systemic Bottleneck**: Across all models, Clinical Reasoning accounts for an average of 50.4% of all checkpoint failures. Fine-grained inspection reveals that agents rarely commit catastrophic diagnostic hallucinations; rather, failures stem primarily from near-misses and incomplete reasoning, such as dropping mandatory follow-up schedules, missing dosage adjustments for renal impairment, or omitting safety warnings.
- **Prevalence of the Action "Output Gap"**: Action Execution accounts for 18.8% of checkpoint failures across models. The dominant failure mode is an output gap where an agent explicitly details the correct clinical plan in its text note (e.g., recommending a statin or cardiology referral) but fails to dispatch the corresponding FHIR `MedicationRequest` or `ServiceRequest` tool call to the database.
- **Deeper Exploration Drives GPT-5.5's Advantage**: Comparative error analysis between GPT-5.5 and Claude Opus 4.6 shows that both models possess comparable medical domain knowledge, sharing similar rates of incorrect clinical conclusions. GPT-5.5's 14.6-point lead in Pass@1 stems from significantly deeper tool exploration (41.9 vs. 25.2 turns), strict chart fidelity, and comprehensive coverage of multi-item checklists.
- **Variability Across Clinical Workflows and Specialties**: Treatment Planning proves to be the most challenging workflow type (non-GPT-5.5 models average only 23.5% Pass@1), driven by its long-horizon, open-ended nature. Across specialties, performance ranges widely: GPT-5.5 reaches 59.0% in Endocrinology but drops to 29.2% in Nephrology/Urology, which remains difficult across all evaluated models.

## Highlights & Insights
- **First Verifiable EHR Execution Loop**: Moves medical AI evaluation beyond static QA and text matching by anchoring actions in a live HAPI FHIR JPA environment, grading real state changes in patient databases.
- **Clinician-in-the-Loop Annotation Pipeline**: Combines 11 board-certified physician annotators with LLM-assisted diff generation to curate 100 complex tasks from real clinical consultation archives with high clinical fidelity and safety.
- **Actionable Diagnostic Failure Taxonomy**: Checkpoint-level error decomposition cleanly isolates whether agents failed at data retrieval, clinical interpretation, EHR state mutation, or clinical documentation, providing a precise roadmap for building robust medical agents.

## Limitations & Future Work
- **Workflow Scope Limited to E-Consults**: Tasks are derived primarily from outpatient electronic consultations, leaving out continuous critical-care workflows in ICUs, real-time emergency department triage, and inpatient discharge coordination.
- **Absence of Interactive Multi-Stakeholder Collaboration**: Current tasks evaluate fully autonomous execution without human-in-the-loop collaboration, shared decision-making, or iterative clarification between agents, attending physicians, and patients.
- **Multimodal and External Tool Constraints**: The benchmark currently focuses on structured FHIR records and text notes, excluding native DICOM medical imaging, physiological waveforms, and real-time external knowledge retrieval (e.g., RxNorm, UpToDate).

## Related Work & Insights
- **vs MedAgentBench**: While MedAgentBench introduced a FHIR-based evaluation setup, its tasks are predominantly single-step atomic actions (e.g., fetching a single lab value) that evaluate isolated skills without post-execution database state verification. PhysicianBench evaluates long-horizon composite workflows (averaging 27 tool calls) with verifiable execution across 670 checkpoints.
- **vs AgentClinic**: AgentClinic evaluates conversational doctor-patient interactions in simulated diagnostic dialogs without EHR integration or tool use. PhysicianBench evaluates realistic EHR navigation and structured clinical action execution.
- **vs General Agent Benchmarks (SWE-bench, TheAgentCompany)**: Demonstrates that while long-horizon agent execution is challenging generally, clinical environments present unique hurdles including regulatory data standards (FHIR), complex terminology (LOINC), and zero-tolerance safety constraints.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering execution-grounded, verifiable evaluation benchmark for long-horizon clinical LLM agents in a standard FHIR R4 EHR environment.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 12 state-of-the-art models, 21 clinical specialties, 670 checkpoints, and 3 independent trials with rigorous failure attribution.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation, rigorous clinical motivation, and meticulous experimental documentation.
- Value: ⭐⭐⭐⭐⭐ Establishes a definitive and realistic yardstick for measuring clinical autonomy and safety in real-world healthcare AI deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] LITMUS: Benchmarking Behavioral Jailbreaks of LLM Agents in Real OS Environments](litmus_benchmarking_behavioral_jailbreaks_of_llm_agents_in_real_os_environm.md)
- [\[ICLR 2026\] Real-Time Reasoning Agents in Evolving Environments](../../ICLR2026/llm_agent/real-time_reasoning_agents_in_evolving_environments.md)
- [\[NeurIPS 2026\] SETA: Scaling Environments for Terminal Agents](seta_scaling_environments_for_terminal_agents.md)
- [\[NeurIPS 2026\] AndroidReality: How Far Are Mobile Agents from the Real World?](https://en.papernotes.org/NeurIPS2026/llm_agent/androidreality_how_far_are_mobile_agents_from_the_real_world/)
- [\[ICML 2026\] MCP-Persona: Evaluating LLM Agent Capabilities in Real-World Personal Applications via Environment Simulation](../../ICML2026/llm_agent/mcp-persona_benchmarking_llm_agents_on_real-world_personal_applications_via_envi.md)

</div>

<!-- RELATED:END -->
