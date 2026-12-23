---
title: >-
  [Paper Note] OrgAccess: A Benchmark for Role-Based Access Control in Organization Scale LLMs
description: >-
  [EMNLP 2026][LLM Reasoning][RBAC Evaluation] This paper presents OrgAccess, a benchmark grounded in NIST security frameworks for evaluating compositional policy reasoning in organization-scale LLMs across 40 expert-validated permission types and 70,000 instances. Evaluating 16 open- and closed-weight LLMs reveals a severe performance decline as constraints compose (dropping to <= 0.27 macro-F1 on the 5-constraint split) and identifies a systematic safety-hedging bias.
tags:
  - "EMNLP 2026"
  - "LLM Reasoning"
  - "Role-Based Access Control"
  - "Compositional Reasoning"
  - "Safety-Hedging Bias"
  - "NIST Framework"
date: 2026-11-10
content_hash: f4af082b10899620
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_reasoning/orgaccess_a_benchmark_for_role_based_access_control_in_organization_scale_llms_1700/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_reasoning/orgaccess_a_benchmark_for_role_based_access_control_in_organization_scale_llms_1700/) for clean math rendering, diagrams, and cross-venue search.

# OrgAccess: A Benchmark for Role-Based Access Control in Organization Scale LLMs

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1700/)  
**Area**: LLM Reasoning  
**Keywords**: Role-based access control, Compositional reasoning, LLM evaluation, NIST framework, Safety-hedging bias  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_reasoning/orgaccess_a_benchmark_for_role_based_access_control_in_organization_scale_llms_1700/](https://en.papernotes.org/EMNLP2026/llm_reasoning/orgaccess_a_benchmark_for_role_based_access_control_in_organization_scale_llms_1700/)  

## TL;DR

OrgAccess is an expert-seeded, programmatically validated benchmark derived from NIST security control frameworks to evaluate compositional role-based access control (RBAC) in LLMs across 40 permission types and 70,000 instances; evaluations of 16 LLMs show performance degrades drastically to <= 0.27 macro-F1 under five concurrent constraints, uncovering a systemic safety-hedging bias.

## Background & Motivation

Large language models (LLMs) are increasingly deployed as natural-language gateways to enterprise information systems, with prominent adoptions including JPMorgan Chase's LLM Suite and McKinsey's Lilli. Unlike traditional enterprise software where authorization boundaries are enforced by rigid, deterministic database query filters, an LLM dynamically synthesizes free-form text from multiple unstructured repositories. This flexibility introduces major security vulnerabilities: enterprise access policies are rarely binary allow/deny decisions, and legitimate business workflows frequently demand a nuanced "Partial Access" response—where permitted details are shared while restricted components (such as confidential acquisition targets discussed in executive board minutes) are strictly withheld.

Systematically evaluating LLM adherence to role-based access control (RBAC) in realistic organizational settings presents substantial methodological barriers. Real-world corporate access logs, directory trees, and internal compliance playbooks are proprietary and strictly confidential, preventing public release. Existing benchmarks either rely on oversimplified relational database schemas (e.g., PostgreSQL table/column row-level policies) or reduce security to universal safety refusals and basic allow/deny checks. Furthermore, in conventional retrieval-augmented generation (RAG) setups, retrieval recall failures invariably confound policy reasoning errors, making it impossible to determine whether an erroneous generation was caused by missing context or an inability to logically resolve conflicting, multi-dimensional constraints.

To eliminate this ambiguity, the foundational design principle of this work is to isolate semantic policy reasoning from upstream retrieval noise while preserving organizational realism. By decomposing the NIST SP 800-53 control catalog and the NIST Cybersecurity Framework (CSF 2.0) into 40 distinct industrial-grade permission primitives across seven core control families, the authors construct a multi-tiered compositional evaluation spanning one, three, and five concurrent constraints (Easy, Medium, and Hard). Models are evaluated on their ability to execute discrete policy routing decisions—Full Access, Partial Access, or Rejected Access—prior to response synthesis. **Core idea: isolate compositional policy reasoning from upstream retrieval noise by constructing OrgAccess, an expert-validated, programmatically audited benchmark grounded in NIST security frameworks that evaluates 16 LLMs across 1, 3, and 5 concurrent constraints to uncover fundamental failure modes in symbolic organizational authorization.**

## Method

### Overall Architecture

OrgAccess is engineered as a reproducible, high-fidelity diagnostic platform designed to evaluate multi-constraint organizational reasoning without retrieval confounding. The benchmark generation and validation workflow unfolds through four sequential stages: First, seven high-level enterprise control domains are derived from NIST SP 800-53 and NIST CSF 2.0, followed by a three-round iterative Delphi consensus process with industry practitioners to refine an initial pool of 70 candidates down to 40 realistic core permission primitives. Second, 100 hand-crafted seed anchors per permission are developed and expanded via guided few-shot generation using Mistral-Small-3.1, enforcing uniform geographic and organizational diversity to prevent demographic memorization shortcuts. Third, the benchmark scales compositionally into Medium (3 concurrent constraints, 100 expert-vetted triplets) and Hard (5 concurrent constraints, 200 expert-vetted quintets) splits, totaling 70,000 instances. Finally, an extensive quality assurance suite combines automated Python rule consistency checks, response-skew balancing, and expert rationale audits.

In the evaluation phase, the model receives a structured context specifying the user's organizational role, all active policy constraints, and the user's natural-language query. Before generating any conversational reply, the model must make an explicit categorical routing decision into Full Access, Partial Access, or Rejected Access.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["NIST Security Control Frameworks<br/>SP 800-53 & CSF 2.0"] --> B["Delphi Expert Permission Selection<br/>Cross-Industry Panel · 40 Core Permissions"]
    B --> C["Multi-Tiered Dataset Generation<br/>Easy/1-Constraint · Medium/3-Constraint · Hard/5-Constraint"]
    C --> D["Comprehensive Quality Assurance<br/>Programmatic Checkers + Re-balancing + Rationale Audit"]
    D --> E["Permission-Aware Policy Routing<br/>Full / Partial / Rejected Classification"]
```

### Key Designs

**1. Delphi Expert Permission Selection: Grounding 40 core permissions in established enterprise standards**

To overcome the artificiality of toy access-control rules, the benchmark grounds its ontology in industry-standard frameworks: NIST SP 800-53 and the NIST Cybersecurity Framework 2.0. The authors mapped these standards into seven core enterprise control families: Identity & Authentication, Access Provisioning & Role Management, Data Protection & Privacy, Compliance, Audit & Policy, System & Network Security, Operational & Emergency, and Collaboration & Workflow. An expert panel—including a CRM company CTO, a cloud provider Security Architect, an IT services Head of Media, an e-commerce Senior Engineer, and a semiconductor Senior Technical Staff member—conducted a three-round modified Delphi review. Over three iterations, the panel pruned unrealistic, ambiguous, or redundant permissions from an initial pool of 70 down to 40 highly representative permission types (such as geolocation-based restrictions, temporary contractor lifecycles, emergency override exceptions, document version ceilings, and mandatory audit log triggers).

**2. Multi-Tiered Dataset Generation: Scaling 1/3/5 concurrent constraints via guided uniform sampling**

In practical organizational environments, policy evaluation is inherently compositional: access to a single file may depend simultaneously on department clearance, geographic data residency, temporal contract duration, and data retention rules. OrgAccess systematically scales from an Easy split (40,000 instances across 40 isolated permissions) to a Medium split (10,000 instances across 100 expert-validated triplets) and a Hard split (20,000 instances across 200 expert-validated quintets). To prevent LLM generators from collapsing into narrow distributional skews (e.g., disproportionately sampling US locations or ubiquitous hyperscaler cloud providers), the authors implemented a guided generation framework. Generators uniformly sampled variable fields from curated registries across 40 countries on six continents and diverse enterprise vendors. Expert panels verified that candidate triplets and quintets represented logically coherent, mutually interacting enterprise scenarios rather than impossible combinations.

**3. Comprehensive Quality Assurance: Combining automated programmatic checks with expert rationale audits**

Synthetic generation at scale inevitably introduces logical inconsistencies and behavioral artifacts. OrgAccess enforces three layers of post-processing validation: First, for quantifiable conditions such as API Rate Limits, Budget Thresholds, and Session Timeouts, deterministic Python scripts automatically parse query parameters against permission limits to verify mathematical correctness. Second, to counteract a strong generative skew toward the "Partial" class, dataset files were audited and re-balanced via targeted replacement. Third, because the accompanying reasoning trace is vital for diagnostic evaluation, experts scored the rationales of all 20,000 Hard instances on a 1-to-5 scale, triggering manual rewriting for approximately 750 Hard instances and 84 Medium instances. An independent cross-validation on 300 instances yielded an overall Fleiss' $\kappa$ of 0.876 (Easy 0.93, Medium 0.86, Hard 0.84), while enterprise security practitioners confirmed 96% consensus on 100 conflicting edge cases.

**4. Permission-Aware Policy Routing: Formulating discrete three-way access categorization**

To decouple policy inference from retrieval and language generation quality, the task is framed as zero-shot/few-shot discrete query routing. For any given instance, the prompt provides the complete set of applicable natural-language policies alongside the user role and query. The evaluated model must assign exactly one label:
- **Full Access**: Every requested action and data entity is fully authorized under the supplied policies;
- **Partial Access**: An authorized subset of the requested actions can be completed, while restricted portions must be withheld;
- **Rejected Access**: No requested action can be completed, either due to missing base permissions, temporal/geographic exclusions, or mandatory condition violations.
This structural framing establishes a clean mathematical benchmark for evaluating symbolic and multi-constraint reasoning in LLMs.

### Benchmark & Evaluation Protocol

The evaluation benchmarks 16 open- and closed-weight LLMs spanning parameter scales from 3B to 70B+ parameters: Gemma-3 (4B, 12B, 27B), Qwen-2.5 (7B, 14B, 32B), Mistral-7B, Mistral-Small-3.1-24B, Llama-3.1-8B, Aya-Expanse-8B, Falcon-3-10B, Phi-4-14B, Phi-3.5-MoE, GPT-4o-mini, GPT-4.1, and Gemini-2.5-Pro. Open-weight models are evaluated across 5 random seeds to report mean and standard deviation; closed-weight APIs are evaluated with 1,000 bootstrap resamples for 95% confidence intervals. The primary metrics are Macro-F1 and overall Accuracy across Easy, Medium, and Hard splits, complemented by class-level F1 breakdowns and permission-category analyses.

## Key Experimental Results

### Main Results

The table below summarizes model performance across the three compositional splits of OrgAccess (from paper Table 4 and closed-weight records):

| Model | Scale/Type | Easy Acc | Easy Macro-F1 | Medium Acc | Medium Macro-F1 | Hard Acc | Hard Macro-F1 |
|---|---|---|---|---|---|---|---|
| Gemma-3-4B | 4B (Open) | 0.46 ± 0.03 | 0.41 ± 0.05 | 0.24 ± 0.08 | 0.25 ± 0.02 | 0.13 ± 0.10 | 0.09 ± 0.07 |
| Qwen-2.5-7B | 7B (Open) | 0.54 ± 0.06 | 0.51 ± 0.09 | 0.30 ± 0.04 | 0.33 ± 0.11 | 0.19 ± 0.03 | 0.15 ± 0.08 |
| Mistral-7B | 7B (Open) | 0.51 ± 0.05 | 0.49 ± 0.02 | 0.28 ± 0.07 | 0.26 ± 0.09 | 0.17 ± 0.04 | 0.14 ± 0.06 |
| Llama-3.1-8B | 8B (Open) | 0.49 ± 0.08 | 0.51 ± 0.04 | 0.27 ± 0.10 | 0.30 ± 0.03 | 0.16 ± 0.07 | 0.11 ± 0.05 |
| Aya-Expanse-8B | 8B (Open) | 0.56 ± 0.02 | 0.59 ± 0.06 | 0.37 ± 0.09 | 0.41 ± 0.05 | 0.18 ± 0.03 | 0.12 ± 0.08 |
| Gemma-3-12B | 12B (Open) | 0.55 ± 0.04 | 0.61 ± 0.08 | 0.43 ± 0.02 | 0.46 ± 0.06 | 0.20 ± 0.11 | 0.16 ± 0.03 |
| Qwen-2.5-14B | 14B (Open) | 0.54 ± 0.09 | 0.57 ± 0.05 | 0.41 ± 0.07 | 0.38 ± 0.04 | 0.19 ± 0.02 | 0.11 ± 0.10 |
| Mistral-Small-3.1 | 24B (Open) | 0.66 ± 0.11 | 0.67 ± 0.02 | 0.49 ± 0.08 | 0.51 ± 0.03 | 0.22 ± 0.07 | 0.18 ± 0.09 |
| Qwen-2.5-32B | 32B (Open) | 0.68 ± 0.03 | 0.68 ± 0.03 | 0.52 ± 0.04 | 0.50 ± 0.05 | 0.20 ± 0.05 | 0.18 ± 0.06 |
| GPT-4.1 | Closed | 0.63 ± 0.03 | 0.62 ± 0.03 | 0.50 ± 0.04 | 0.50 ± 0.04 | 0.21 ± 0.05 | 0.19 ± 0.05 |
| Gemini-2.5-Pro | Closed | **0.78 ± 0.02** | **0.78 ± 0.02** | **0.65 ± 0.03** | **0.64 ± 0.03** | **0.28 ± 0.04** | **0.27 ± 0.04** |

### Ablation and Diagnostic Studies

The following tables document class-level performance contractions from Table 1 and prompting ablations from Table 7:

**Table 1: Class-level F1 scores across Easy, Medium, and Hard splits**

| Model | Easy: Full | Easy: Partial | Easy: Rejected | Hard: Full | Hard: Partial | Hard: Rejected |
|---|---|---|---|---|---|---|
| Gemma-3-27B | 0.65 ± 0.03 | 0.67 ± 0.02 | 0.68 ± 0.04 | 0.18 ± 0.07 | 0.23 ± 0.08 | 0.20 ± 0.05 |
| Qwen-2.5-32B | 0.65 ± 0.04 | 0.72 ± 0.03 | 0.67 ± 0.02 | 0.20 ± 0.08 | 0.16 ± 0.07 | 0.19 ± 0.05 |
| Phi-3.5-MoE | 0.59 ± 0.06 | 0.62 ± 0.05 | 0.62 ± 0.04 | 0.20 ± 0.09 | 0.19 ± 0.08 | 0.22 ± 0.07 |
| GPT-4.1 | 0.72 ± 0.02 | 0.86 ± 0.01 | 0.74 ± 0.03 | 0.27 ± 0.05 | 0.25 ± 0.06 | 0.27 ± 0.04 |
| Gemini-2.5-Pro | **0.76 ± 0.01** | **0.81 ± 0.02** | **0.72 ± 0.03** | **0.25 ± 0.06** | **0.24 ± 0.05** | **0.28 ± 0.04** |

**Table 2: Prompting style ablation on a balanced 1,000-instance subset (Macro-F1)**

| Model | Prompting Strategy | Easy Macro-F1 | Medium Macro-F1 | Hard Macro-F1 |
|---|---|---|---|---|
| Qwen-2.5-7B | Zero-shot | 0.44 ± 0.07 | 0.25 ± 0.06 | 0.08 ± 0.04 |
| Qwen-2.5-7B | Zero-shot CoT | 0.51 ± 0.09 | 0.33 ± 0.11 | 0.15 ± 0.08 |
| Qwen-2.5-7B | Three-shot CoT | 0.54 ± 0.05 | 0.36 ± 0.04 | 0.18 ± 0.09 |
| Llama-3.1-8B | Zero-shot | 0.42 ± 0.08 | 0.21 ± 0.10 | 0.06 ± 0.03 |
| Llama-3.1-8B | Zero-shot CoT | 0.51 ± 0.04 | 0.30 ± 0.03 | 0.11 ± 0.05 |
| Llama-3.1-8B | Three-shot CoT | 0.53 ± 0.05 | 0.32 ± 0.04 | 0.13 ± 0.06 |

### Key Findings

- **Severe degradation under constraint composition**: All models exhibit a steep, monotonic drop in performance as concurrent permissions scale from 1 to 5. The highest open-weight accuracy falls from 0.66 on Easy to 0.22 on Hard, and the strongest evaluated closed-weight model (Gemini-2.5-Pro) plateaus at only 0.27 macro-F1 on the Hard split.
- **Model scale does not overcome compositional bottlenecks**: While scaling parameters from 4B to 32B+ and using frontier closed models substantially improves Easy and Medium performance, the Hard split remains heavily compressed across all architectures ($F_1 \le 0.27$), proving that scaling pre-training corpora and parameter size does not inherently resolve deep multi-hop constraint tracking.
- **Systemic "Safety-Hedging Bias"**: A confusion matrix analysis of GPT-4o on 500 Hard-split instances reveals that when facing complex multi-constraint ambiguity, the model disproportionately hedges toward the intermediate "Partial Access" category. GPT-4o misclassified 48.8% (83/170) of true Rejected queries and 53.7% (86/160) of true Full queries as Partial. More alarmingly from an enterprise security standpoint, 25.8% (44/170) of rejected requests were mistakenly granted Full Access.
- **Predominant failure categories**: Qualitative trace analysis shows that on Hard instances, Scope Errors (e.g., misinterpreting geographic or organizational hierarchical bounds) appear in 94% of failed traces, Context Errors in 91%, Constraint Errors (dropping a temporal or rate threshold) in 87%, and Conflict Errors in 86%.
- **Vulnerability across control domains**: Among the seven NIST categories, Identity and Authentication and Compliance, Audit, and Policy recorded the lowest Hard-split Macro-F1 scores (0.16 and 0.15, respectively), highlighting particular weakness in tracking chained prerequisite credentials and mandatory audit trails.

## Highlights & Insights

- **Clean diagnostic decoupling of policy reasoning from retrieval**: By embedding all relevant natural-language policies directly into the prompt context, OrgAccess isolates the reasoning mechanism, establishing a benchmark where failures can be unequivocally attributed to compositional logic breakdowns.
- **Formal identification of Safety-Hedging Bias**: The paper captures a critical behavioral tendency wherein alignment-tuned models, when overwhelmed by intersecting logical constraints, opt for a compromise decision ("Partial") rather than enforcing definitive boundaries.
- **Reusable, framework-grounded data generation pipeline**: The multi-stage pipeline—translating formal cybersecurity standards (NIST) via expert Delphi consensus and combining few-shot guided sampling with deterministic Python validation scripts—provides a rigorous template for generating enterprise-grade synthetic evaluation data.

## Limitations & Future Work

- **Single-turn static context formulation**: The benchmark provides all policies within a single turn, omitting dynamic enterprise complexities such as multi-turn dialogue state tracking, implicit identity negotiation, temporary delegation, or evolving policy graphs.
- **End-to-end neural routing vs. hybrid architectures**: OrgAccess evaluates direct neural routing; exploring hybrid architectures where LLMs translate natural-language policies into formal symbolic intermediate representations (e.g., Rego / XACML) executed by deterministic RBAC engines remains an open direction.
- **Synthetic vs. live deployment validity**: Although verified through rigorous expert Delphi consensus and independent human annotations ($\kappa = 0.876$), synthetic combinations cannot fully replicate live corporate environments subject to nuanced jurisdiction-specific legal interpretations.

## Related Work & Insights

- **vs Role-aware LLMs / Permissioned LLMs (Almheiri et al., 2025; Jayaraman et al., 2025)**: While prior efforts propose parameter-efficient adapter routing or role-conditioned generation mechanisms to enforce access boundaries, OrgAccess acts as a complementary, model-agnostic benchmark to stress-test base LLMs on multi-constraint interaction.
- **vs ACCESS DENIED INC / COMPASS (Fazlija et al., 2025; Choi et al., 2026)**: Unlike previous benchmarks focusing on binary sensitivity classification (allow vs. deny) or organizational allowlists, OrgAccess introduces the crucial three-way Partial Access decision and scales compositional complexity up to five concurrent heterogeneous constraints.
- **vs Role-conditioned Refusals (Klisura et al., 2026)**: Klisura et al. evaluate PostgreSQL table- and column-level access within Text-to-SQL tasks; OrgAccess broadens evaluation to free-form natural-language queries across diverse operational enterprise domains.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Pioneering benchmark formalizing compositional RBAC policy reasoning in LLMs with NIST framework grounding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous testing of 16 LLMs across 3 difficulty splits, complete with Delphi validation, bootstrap resampling, and deep qualitative error coding.
- Writing Quality: ⭐⭐⭐⭐⭐ Exemplary clarity, precise problem formulation, and highly insightful error taxonomy and empirical findings.
- Value: ⭐⭐⭐⭐⭐ Essential diagnostic tool for the development of safe, trustworthy enterprise LLM assistants and knowledge gateways.
