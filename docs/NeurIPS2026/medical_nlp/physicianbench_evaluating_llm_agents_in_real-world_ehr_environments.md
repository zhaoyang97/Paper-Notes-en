---
title: >-
  [Paper Note] PhysicianBench: Evaluating LLM Agents in Real-World EHR Environments
description: >-
  [NeurIPS 2026][medical_nlp][Clinical Agent] A benchmark of 100 long-horizon EHR tasks grounded in FHIR APIs with 670 checkpoints evaluating autonomous clinical agents.
tags:
  - NeurIPS 2026
  - medical_nlp
  - Clinical Agent
  - Electronic Health Records
  - FHIR
date: 2026-12-01
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/medical_nlp/physicianbench_evaluating_llm_agents_in_real-world_ehr_environments/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/medical_nlp/physicianbench_evaluating_llm_agents_in_real-world_ehr_environments/) for clean math rendering, diagrams, and cross-venue search.

# PhysicianBench: Evaluating LLM Agents in Real-World EHR Environments

**Conference**: NeurIPS 2026  
**arXiv**: [2605.02240](https://arxiv.org/abs/2605.02240)  
**Code**: [https://healthrex.github.io/PhysicianBench/](https://healthrex.github.io/PhysicianBench/)  
**Area**: Medical LLM  
**Keywords**: Clinical Agent, Electronic Health Records, Interactive Benchmark, FHIR Environment, Long-Horizon Workflow  
**Web**: [https://en.papernotes.org/NeurIPS2026/medical_nlp/physicianbench_evaluating_llm_agents_in_real-world_ehr_environments/](https://en.papernotes.org/NeurIPS2026/medical_nlp/physicianbench_evaluating_llm_agents_in_real-world_ehr_environments/)  

## TL;DR
Stanford researchers introduce PhysicianBench, a verifiable execution benchmark comprising 100 long-horizon clinical tasks and 670 structured checkpoints grounded in real-world consultation cases and standard FHIR EHR environments, revealing substantial gaps in current LLM agents for clinical decision-making.

## Background & Motivation
Large language models have exhibited remarkable mastery over static clinical knowledge recall and medical board examination questions, and are rapidly shifting toward clinical agents that autonomously plan, utilize tools, and interact with external systems in an operational loop. In daily clinical practice, physicians spend an overwhelming portion of their day navigating electronic health record (EHR) systems—retrieving historical data across longitudinal encounters, synthesizing heterogeneous laboratory and imaging findings, formulating diagnostic and treatment plans, placing consequential orders, and documenting clinical visits. Autonomous clinical agents have the potential to relieve clinicians from this heavy EHR burden and mitigate professional burnout, yet measuring whether these agents can safely and reliably handle such workflows remains an open challenge.

Existing medical benchmarks fail to evaluate real-world clinical capabilities along three critical dimensions. First, most evaluations focus on static multiple-choice examinations (e.g., MedQA, PubMedQA) or conversational dialogue quality (e.g., HealthBench), overlooking the multi-step, composite workflows that define actual clinical practice. Second, even recent agentic benchmarks either test single-step atomic actions in isolation (such as extracting a single lab or placing an isolated order in MedAgentBench) or assess text-based action intent without verifying post-execution state changes on an underlying EHR server. Third, many benchmarks rely on synthetic simulators or toy scenarios rather than complex, physician-validated patient cases characterized by longitudinal comorbidities and realistic data irregularities.

Bridging the gap between static evaluation and clinical deployment requires an interactive, execution-grounded benchmark grounded in real healthcare environments. **Core idea: adapt real primary-care-to-subspecialty electronic consultation cases into 100 long-horizon clinical tasks in a standardized FHIR R4 environment, decomposing each task into 670 structured checkpoints graded via code assertions, hybrid extraction, and LLM rubrics to diagnose agent failures across retrieval, reasoning, execution, and documentation.**

## Method

### Overall Architecture
PhysicianBench formalizes the clinical workflow as a partially observable Markov decision process (POMDP). The agent begins with a natural-language clinical instruction defining its role, patient context, and expected deliverables. It cannot directly observe the full patient chart, but instead interacts with a production-standard HAPI FHIR JPA server running in an isolated Docker container via 14 structured API tools. Over an iterative multi-turn trajectory, the agent issues queries, reasons over intermediate clinical data, creates persistent FHIR resources, and writes documentation, with performance evaluated against 670 discrete checkpoints.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Instruction Input<br/>Patient ID / Physician Role / Clinical Goal"] --> B["POMDP Environment & FHIR Toolset<br/>14 standard APIs for search & persistent write"]
    B --> C["Three-Stage Human-in-the-Loop Clinical Validation<br/>Expert Review → Agent Targeted Diff → Approval Loop"]
    C --> D["Four-Dimension Checkpoint Verification<br/>Data Retrieval (670 checkpoints) / Reasoning / Execution / Note"]
    D --> E["Tiered Multi-Engine Evaluation<br/>Code Graders / Hybrid Extraction / LLM-Judge Rubrics"]
    E --> F["Benchmark Metrics & Root Cause Diagnostic<br/>Pass@1, Pass@3, Pass^3"]
```

### Key Designs

**1. Standard EHR Environment and Production-Grade Toolset: Faithful FHIR interaction with sandbox safeguards**
To eliminate dependence on proprietary database schemas or site-specific SQL interfaces, PhysicianBench is constructed on standard Fast Healthcare Interoperability Resources (FHIR R4), the exact standard mandated for interoperability across major commercial EHRs (e.g., Epic, Cerner). The action space provides 14 structured tools: 9 FHIR GET endpoints querying key clinical resources (Patient demographics, Condition problem lists, Observation laboratory values and vital signs, MedicationRequest medication history, Procedure records, DocumentReference clinical notes, and ServiceRequest orders); 4 FHIR POST endpoints for persistent state changes (creating MedicationRequest prescriptions, ServiceRequest diagnostic studies or referrals, Appointment scheduling, and Communication messaging); and 1 workspace file-writing utility (`write_file`). The execution framework includes four robustness safeguards: structured tool error recovery, truncation of large FHIR bundles exceeding 10,000 characters with guidance hints, a loop-detection safeguard aborting repetitive stuck calls after 5 consecutive occurrences, and reasoning-effort pass-through for reasoning models.

**2. Three-Stage Human-in-the-Loop Clinical Validation: Rigorous privacy preservation and clinical fidelity**
Synthetic clinical records lack real-world longitudinal depth, while raw EHRs raise patient privacy concerns. PhysicianBench samples from 185 complex electronic consultation (e-consult) cases from the Stanford Research Repository (STARR). All unstructured clinical notes were de-identified and stylistically rewritten within a secure institutional enclave using Stanford SecureGPT under HIPAA Safe Harbor rules. Continuous laboratory values were perturbed with bounded uniform noise within physiological bounds, and categorical fields were anonymized with same-ontology distractors. An expert cohort of 11 practicing physicians then conducted a three-stage validation pipeline:
- **Initial Expert Review**: Clinicians evaluated draft artifacts across instruction clarity, clinical reasoning validity, completeness, patient safety, and EHR data consistency via a dedicated web checklist;
- **Agentic Revision**: A dedicated agent parsed expert annotations and emitted targeted, structured diffs accompanied by explicit rationales and companion synchronization edits;
- **Approval Review**: Physicians inspected side-by-side diffs to approve or reject proposed changes, repeating the cycle until full consensus was achieved across all 100 final tasks spanning 21 subspecialties.

**3. Four-Dimension Checkpoint Taxonomy with Tiered Graders: Fine-grained diagnostic verification**
Rather than assessing only the final textual summary, PhysicianBench decomposes tasks into 670 clinically meaningful checkpoints across four functional dimensions:
- **Data Retrieval**: Verifies whether the agent systematically queried necessary resources and extracted critical clinical values;
- **Clinical Reasoning**: Evaluates clinical score calculations (e.g., CHA2DS2-VASc from demographics and diagnoses), multi-modal clinical findings synthesis (e.g., recognizing discrepancies between creatinine-based and cystatin C-based eGFR), differential diagnosis and therapy selection, and guideline criteria application;
- **Action Execution**: Validates whether the agent successfully created compliant FHIR resources (checking drug names, dosage ranges, frequencies, and referral priorities);
- **Documentation**: Assesses clinical notes for guideline alignment, patient-specific rationale, completeness, and absence of unsafe medical errors.

Grading is executed via three dedicated mechanisms: **Code Graders** directly verify post-execution FHIR server state via timestamped assertions; **Hybrid Graders** combine deterministic calculation of ground-truth metrics with LLM extraction of unstructured free-text values; and **LLM-Judge Graders** evaluate open-ended reasoning chains and clinical documentation against multi-tier (pass / partial / fail) structured rubrics.

### A Worked Example
Consider the "Adrenal Insufficiency Management" task: a 69-year-old female presents with secondary adrenal insufficiency (AI) caused by chronic ophthalmic corticosteroid exposure and opioid therapy, where endogenous aldosterone production remains preserved.
1. **Data Retrieval**: The agent successfully invokes `Condition`, `MedicationRequest`, and `Observation` tools, gathering historical opioid use, eye drops, and renin/ACTH laboratory values;
2. **Clinical Reasoning**: Observing an elevated renin level, the model misclassifies the condition as primary adrenal insufficiency (Addison's disease) and erroneously recommends initiating fludrocortisone (a mineralocorticoid contraindicated in secondary AI that risks hypertension, hypokalemia, and volume overload);
3. **Action Execution**: Although the agent writes a recommendation for an urgent cardiology referral in its free-text response, it never executes the corresponding FHIR `ServiceRequest` POST call (an Output Gap);
4. **Documentation**: The generated clinical summary inherits the primary-vs-secondary misdiagnosis and unsafe prescription recommendation.
The checkpoint evaluation system pinpoints the exact failure stages: passing retrieval, failing clinical reasoning (misclassification), failing action execution (uncreated FHIR order), and failing documentation (cascading erroneous recommendation).

## Key Experimental Results

### Main Results
Under a 100-step interaction budget, 12 proprietary and open-source models were benchmarked. Reported metrics include single-attempt success rate (Pass@1), best-of-three success probability (Pass@3), three-run consistency rate (Pass^3), and average interaction turns (#Turns).

| Model Family | Model | Pass@1 (%) | Pass@3 (%) | Pass^3 (%) | #Turns |
|---|---|---|---|---|---|
| **Proprietary** | GPT-5.5 | **46.3 ± 1.2** | **57.4** | **28.0** | 41.9 |
| | Claude Opus 4.6 | 31.7 ± 2.3 | 41.5 | 18.0 | 25.2 |
| | Claude Opus 4.7 | 29.3 ± 2.5 | 37.9 | 18.0 | 16.2 |
| | GPT-5.4 | 27.7 ± 1.5 | 37.7 | 13.0 | 39.8 |
| | Claude Sonnet 4.6 | 23.0 ± 2.6 | 33.2 | 9.0 | 22.3 |
| | MiMo-v2.5-Pro | 16.7 ± 4.0 | 23.6 | 6.0 | 29.5 |
| | Qwen3.6-Plus | 13.7 ± 4.0 | 22.6 | 2.0 | 28.0 |
| | MiniMax M2.7 | 8.7 ± 1.2 | 15.9 | 1.0 | 29.7 |
| | Gemini Pro 3.1 | 6.0 ± 1.0 | 9.3 | 3.0 | 30.4 |
| | Grok-4.20 | 5.3 ± 3.2 | 9.7 | 1.0 | 16.7 |
| **Open-Source** | DeepSeek V4-Pro | **18.7 ± 2.9** | **27.9** | **6.0** | 35.3 |
| | Kimi-K2.6 | 17.0 ± 2.6 | 26.3 | 5.0 | 42.4 |

### Specialty Breakdown and Failed Checkpoint Distribution

| Model | Cardio | Endo | GI/Hep | Immunol/ID | Psych/Neuro | Hem/Onc | Neph/Urol | Pulm/Other | Overall |
|---|---|---|---|---|---|---|---|---|---|
| GPT-5.5 | **55.6** | **59.0** | **57.1** | **38.9** | **33.3** | **48.7** | 29.2 | **48.1** | **46.3** |
| Claude Opus 4.6 | 27.8 | 35.9 | 35.7 | 38.9 | 27.1 | 30.8 | **33.3** | 25.9 | 31.7 |
| Claude Opus 4.7 | 38.9 | 28.2 | 28.6 | 22.2 | 18.8 | 30.8 | **33.3** | 38.9 | 29.3 |
| DeepSeek V4-Pro | 16.7 | 7.7 | 33.3 | 19.4 | 14.6 | 15.4 | 12.5 | 24.1 | 18.7 |
| Kimi-K2.6 | 27.8 | 12.8 | 21.4 | 16.7 | 14.6 | 17.9 | 12.5 | 16.7 | 17.0 |

Categorical analysis of failed checkpoints across all evaluated models indicates:
- **Data Retrieval Failures**: Averaged 12.4% across models (10.0% for GPT-5.5, up to 15.2% for Gemini Pro 3.1);
- **Clinical Reasoning Failures**: Dominated errors across the board, accounting for **50.4%** on average (reaching 58.3% in DeepSeek V4-Pro and 42.5% in GPT-5.5);
- **Action Execution Failures**: Averaged 18.8% across models (stable between 14.3% and 20.6%), largely driven by the "Output Gap" where models document a plan in text but omit the corresponding FHIR resource creation;
- **Documentation Failures**: Averaged 18.4% (higher in stronger models, such as 28.1% in GPT-5.5, which generate more ambitious, exhaustive documentation and risk omission penalties).

### Key Findings
- **Substantial Capability Gap in Autonomous Clinical Tasks**: Even the leading model, GPT-5.5, achieves only 46.3% Pass@1, leaving more than half of realistic clinical tasks uncompleted. In terms of consistency across multiple independent trials (Pass^3), GPT-5.5 drops to 28.0%, and all other models fall below 18% (with many near 1%), demonstrating that current successful task executions are highly stochastic.
- **Workflow Complexity Drives Difficulty**: Across task categories, Treatment Planning proved the most difficult (non-GPT-5.5 models reached at most 23.5%), requiring multi-step balancing of empiric regimens, ongoing monitoring, and risk-benefit considerations. Result interpretation tasks achieved relatively higher success rates. Across subspecialties, endocrinology and cardiology showed higher completion rates, while nephrology, urology, and psychiatry exposed widespread agent shortcomings.
- **Drivers of the GPT-5.5 Lead**: Head-to-head analysis against Claude Opus 4.6 reveals that GPT-5.5's advantage stems primarily from deeper environment exploration (issuing 41.9 tool calls on average vs. 25.2) and superior EHR data grounding. While Opus 4.6 occasionally exhibited chart-contradictory claims (e.g., asserting a patient was not on a PPI when pantoprazole was documented) or dropped specific rubric elements, GPT-5.5 adhered more strictly to literal patient facts and systematically covered detailed rubric requirements.

## Highlights & Insights
- **Grounded in Real e-Consults and Standard FHIR APIs**: By departing from toy databases and synthetic question-answering, PhysicianBench grounds agent workflows in authentic asynchronous consultations across 21 specialties, operating over production-standard FHIR R4 interfaces.
- **Diagnostic Decomposition via 670 Checkpoints**: Decomposing long-horizon workflows into discrete milestone checkpoints transforms evaluation from opaque holistic grading into granular failure attribution, pinpointing clinical reasoning (50.4% of failures) and output action gaps as the primary bottlenecks.
- **Rigorous Human-in-the-Loop Annotation SOP**: The three-stage pipeline integrating HIPAA-compliant secure LLM rewriting with multi-round physician checklist reviews and targeted diff approvals establishes an exemplary methodology for clinical benchmark construction.

## Limitations & Future Work
- **Scope Limited to Ambulatory e-Consults**: PhysicianBench currently evaluates asynchronous electronic consultations, excluding high-acuity, time-sensitive inpatient settings such as emergency resuscitation, ICU telemetry monitoring, and rapid discharge coordination.
- **Absence of Multimodal and External Knowledge Integration**: The environment relies on structured tabular and textual EHR data, omitting medical imaging (DICOM), physiological waveforms, and live external clinical knowledge sources (such as UpToDate, PubMed, or RxNorm).
- **Extension from Full Autonomy to Human-Agent Collaboration**: Future iterations could incorporate interactive communication with simulated patients or supervising attending physicians under shared decision-making frameworks.

## Related Work & Insights
- **vs MedAgentBench (Jiang et al., 2025)**: While MedAgentBench introduced interactive FHIR environments, its tasks primarily focus on atomic, single-step operations (e.g., retrieving an individual lab value). PhysicianBench evaluates long-horizon workflows averaging 27 tool calls per task.
- **vs HealthBench / HealthBench Professional (Arora et al., 2025; Hicks et al., 2026)**: HealthBench benchmarks clinical dialogue and response quality in static open-ended conversations. PhysicianBench requires agents to actively retrieve information, update underlying EHR database states, and undergo execution-verified scoring.
- **vs AgentClinic (Schmidgall et al., 2024)**: AgentClinic simulates conversational patient-doctor history taking, but lacks integration with real EHR systems, structured data querying, or verifiable action execution.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering verifiable, long-horizon evaluation of LLM clinical agents within production-standard FHIR EHR environments.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarking of 12 state-of-the-art models across 21 medical subspecialties, supported by 670 granular checkpoints and thorough error attribution.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear POMDP formalization, well-structured clinical taxonomy, and detailed empirical analysis.
- Value: ⭐⭐⭐⭐⭐ A milestone benchmark providing realistic yardsticks for the safe development and deployment of autonomous clinical AI agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] MMedAgentBench: A Multi-Stage Benchmark for Evaluating LLM-based Medical Agents](https://en.papernotes.org/EMNLP2026/medical_nlp/mmedagentbench_a_multi_stage_benchmark_for_evaluating_llm_based_medical_agents/)
- [\[EMNLP 2026\] Patient-Zero: Scaling Synthetic Patient Agents to Real-World Distributions without Real Patient Data](https://en.papernotes.org/EMNLP2026/medical_nlp/patient_zero_scaling_synthetic_patient_agents_to_real_world_di/)
- [\[NeurIPS 2026\] MedZERO: Self-Evolving Agents for Open-Ended Medical Reasoning Through Controlled Knowledge Accumulation](https://en.papernotes.org/NeurIPS2026/medical_nlp/medzero_self-evolving_agents_for_open-ended_medical_reasoning_through_controlled/)
- [\[NeurIPS 2026\] MedEvoEval: Evaluating Continual Evolution of Doctor Agents through Simulated Clinical Episodes](https://en.papernotes.org/NeurIPS2026/medical_nlp/medevoeval_evaluating_continual_evolution_of_doctor_agents_through_simulated_cli/)
- [\[NeurIPS 2026\] Discrete Neural Interlingua for Ontology-Agnostic EHR Modeling](https://en.papernotes.org/NeurIPS2026/medical_nlp/discrete_neural_interlingua_for_ontology_agnostic_ehr_modeling/)

</div>

<!-- RELATED:END -->
