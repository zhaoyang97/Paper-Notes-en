---
title: >-
  [Paper Note] ReLoop: Structured Modeling and Behavioral Verification for Reliable LLM-Based Optimization
description: >-
  [NeurIPS 2026][LLM (Other)][Optimization Code Generation] ReLoop combines four-stage structured modeling and solver-based parameter perturbation verification to detect and repair silent failures in LLM-generated optimization code without ground truth.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Optimization Code Generation
  - Behavioral Verification
  - Silent Failures
date: 2026-10-30
content_hash: 5b6c3d9a1f2e4b8a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/reloop_structured_modeling_and_behavioral_verification_for_reliable_llm-based_op/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/reloop_structured_modeling_and_behavioral_verification_for_reliable_llm-based_op/) for clean math rendering, diagrams, and cross-venue search.

# ReLoop: Structured Modeling and Behavioral Verification for Reliable LLM-Based Optimization

**Conference**: NeurIPS 2026  
**arXiv**: [2602.15983](https://arxiv.org/abs/2602.15983)  
**OpenReview**: [https://openreview.net/forum?id=L82BI6w4zr](https://openreview.net/forum?id=L82BI6w4zr)  
**Code**: [https://github.com/junbolian/ReLoop](https://github.com/junbolian/ReLoop)  
**Area**: LLM (Other)  
**Keywords**: LLM code generation, operations research modeling, behavioral verification, perturbation sensitivity, silent failures  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/reloop_structured_modeling_and_behavioral_verification_for_reliable_llm-based_op/](https://en.papernotes.org/NeurIPS2026/llm_nlp/reloop_structured_modeling_and_behavioral_verification_for_reliable_llm-based_op/)  

## TL;DR
ReLoop integrates four-stage structured generation with solver-based parameter perturbation testing to detect and repair semantic "silent failures" in LLM-generated optimization formulations without requiring ground truth.

## Background & Motivation
Translating natural-language problem descriptions into mathematical optimization code with large language models (LLMs) offers substantial potential for automated enterprise decision-making. However, standard optimization solvers only verify numerical and algebraic feasibility—they cannot determine whether an executable formulation faithfully represents the intended physical reality. This creates a pervasive vulnerability termed "silent failures": the generated code compiles cleanly and the solver returns an optimal status, yet the mathematical program omits critical constraints or cost terms. In multi-period inventory control, an omitted perishability constraint produces plans that stockpile expired inventory; in vehicle routing, dropping time windows dispatches trucks that arrive after customers depart. In both cases, solvers produce optimal solutions to the wrong problem.

Silent failures become particularly acute on compositional problems where multiple operational constraints interact. Empirical evaluations show that frontier open-weight models such as DeepSeek-V3.2 achieve 91.1% solver feasibility but only 0.5% formulation correctness on compositional scenarios—a staggering 90-percentage-point feasibility-correctness gap. Existing validation paradigms fail to detect these errors: solver execution feedback catches syntax errors or infeasibility but misses under-constrained models; LLM self-critique suffers from the same reasoning blind spots that generated the errors; and execution-based reranking requires ground-truth labels that do not exist for novel real-world problems.

The root tension lies in the dual absence of disciplined formulation during generation and independent semantic verification post-generation. Standard end-to-end prompts force LLMs to simultaneously parse narrative, infer mathematical abstractions, and emit Gurobi code, dropping implicit constraints along the way. Furthermore, post-hoc checks remain trapped within the LLM's own semantic space. Addressing this, ReLoop draws on expert modeling workflows and metamorphic testing: **Core idea: decompose optimization modeling into a structured four-stage reasoning chain (understand, formalize, synthesize, verify), and use the solver's objective response to extreme parameter perturbations as an external, ground-truth-free semantic signal to detect silent failures, followed by regression-guarded repair.**

## Method

### Overall Architecture
ReLoop establishes a closed-loop pipeline comprising Structured Generation, Two-Layer Behavioral Verification, and Diagnosis-Guided Repair. Taking a natural language optimization specification $x$ as input, the framework outputs verified Gurobi code along with certified optimal decisions.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Natural-Language Problem Description x"] --> B["Stage 1: Understand Problem<br/>Extract decision variables, bounds & parameters"]
    B --> C["Stage 2: Formalize Mathematical Model<br/>Explicit physical variable-type reasoning"]
    C --> D["Stage 3: Code Synthesis<br/>Decoupled data dictionary access"]
    D --> E["Stage 4: Completeness Verification<br/>Grounded checklist cross-examination"]
    E --> F["L1 Execution Verification & IIS Diagnostics<br/>AST parsing & solver status check (blocking)"]
    F -->|Fatal Failure| G["L1 Diagnosis-Guided Regeneration<br/>Syntax tracebacks / IIS conflicts / unbounded rays"]
    G --> F
    F -->|Pass| H["L2 Behavioral Perturbation Testing (CPT & OPT)<br/>Solver extreme perturbation & response ratio r"]
    H -->|Warning Missing Component| I["Diagnosis-Guided Repair & Regression Guard<br/>Targeted injection + objective drift rollback"]
    H -->|Pass / Info| J["Output Verified Optimization Code & Solution"]
    I --> F
```

### Key Designs

**1. Four-Stage Structured Generation: Mitigating Formulation Errors via Cognitive Decoupling**

Direct generation entangles problem comprehension, mathematical formulation, and programming syntax, frequently causing continuous relaxations where discrete decisions are erroneously treated as continuous variables. ReLoop enforces a four-stage chain-of-thought within a single LLM invocation:
- **Stage 1 (Understand)**: Extracts objective directions, operational rules, and numerical parameters, formulating an explicit structural interpretation $\mathcal{U}$.
- **Stage 2 (Formalize)**: Maps $\mathcal{U}$ into a formal mathematical model $\mathcal{M} = (\mathcal{I}, \mathcal{P}, \mathcal{V}, \mathcal{C}, f)$ with explicit variable-type reasoning (e.g., verifying whether ordering fractions of pallets is physically permissible, enforcing binary or integer constraints).
- **Stage 3 (Synthesize)**: Implements $\mathcal{M}$ into executable GurobiPy code that accesses all parameters via `data["key"]` dictionary lookups, decoupling data extraction from formulation logic to enable runtime perturbation.
- **Stage 4 (Verify Completeness)**: Compares the generated code $\hat{C}$ against the source problem $x$ across an explicit checklist to catch dropped penalty costs or missed bounds before external execution.

**2. Solver-Based Parameter Perturbation Testing: Ground-Truth-Free Semantic Verification**

To avoid the self-consistency limitations of LLM self-evaluation, ReLoop leverages the Perturbation Sensitivity Invariant: if a constraint or cost term is actively represented in the mathematical formulation, subjecting its governing parameter $\theta_i$ to an extreme perturbation $\theta_i \to \tilde{\theta}_i$ will force the constraint to bind or shift the feasible region, inducing a non-negligible change in the optimal objective $z^*(\theta)$.

The response ratio is formally defined as:
$$r_i = \frac{|z^*(\tilde{\theta}_i) - z^*(\theta)|}{|z^*(\theta)|}$$
When baseline objective $z^*(\theta) = 0$, the system defaults to absolute deviation $|z^*(\tilde{\theta}_i) - z^*(\theta)|$. ReLoop deploys two symmetric diagnostic modules:
- **Constraint Presence Testing (CPT)**: For candidate constraints extracted from narrative, CPT applies extreme contraction (e.g., scaling capacities by $\times 0.001$ or demands by $\times 100$). A response ratio $r < \tau_\ell = 5\%$ indicates the constraint is absent, triggering a `Warning`; $r > \tau_h = 30\%$ or perturbation-induced infeasibility confirms the constraint is active (`Pass`); values in $[5\%, 30\%]$ are marked `Info` (uncertain, no repair triggered).
- **Objective Presence Testing (OPT)**: Evaluates candidate objective cost/revenue coefficients (e.g., scaling unit costs by $\times 0.001$). A response $r < 5\%$ flags a missing objective term (`Warning`).

**3. Diagnosis-Guided Repair with Infeasible Subsystem Feedback and Regression Guard**

To prevent repair attempts from introducing secondary defects or breaking existing constraints, ReLoop enforces strict tiered actions and rollback safeguards:
- **L1 Execution Recovery (Blocking)**: L1 is the only layer that halts execution. When syntax fails or the solver reports infeasibility, ReLoop computes the Irreducible Inconsistent Subsystem (IIS) via Gurobi, isolating the minimal set of mutually contradictory constraints and passing their variable names and bounds into the prompt; for unbounded models, extreme variable rays are provided.
- **Diagnostic Granularity and Safety Checks**: Only `Warning` diagnostics trigger targeted repair prompts containing exact failure evidence; `Info` items are explicitly tagged "do not fix" to prevent hallucinated edits. A safety filter blocks mutations to the base parameter dictionary.
- **Objective Regression Guard**: Any candidate repair $C'$ is re-evaluated by L1. If the repair crashes, worsens solver feasibility, or causes an objective shift $|z'^* - z^*| / |z^*| > \tau_r = 4\%$, the repair is judged destructive and instantly rolled back to the pre-repair code $C$.

### Loss & Training
ReLoop operates entirely as a training-free, plug-and-play inference pipeline. The maximum repair iteration budget is set to $N = 3$, with a per-execution timeout of 60 seconds. Numerical parameters are extracted into JSON dictionaries using a lightweight extraction prompt; when extraction fails, ReLoop smoothly falls back to self-contained code generation and applies AST-level code rewriting to perturb numeric constants, maintaining end-to-end verification without human intervention.

## Key Experimental Results

### Main Results
The framework was evaluated on RetailOpt-190 (190 compositional retail inventory instances across 38 archetypes $\times$ 5 numerical variants, featuring 20 periods, 3 SKUs, and 5 distribution centers with shelf-life dynamics, product substitution, and MOQ constraints) across five LLMs spanning three paradigms. Metrics include solver execution rate (Exec%), strict formulation correctness ($\text{Acc}\%_{\epsilon=10^{-4}}$), and practical accuracy ($\text{Acc}\%_{\epsilon=10^{-2}}$).

| Model Paradigm | Model | Configuration | Exec% | $\text{Acc}\% (\epsilon=10^{-4})$ | $\text{Acc}\% (\epsilon=10^{-2})$ |
|---|---|---|---|---|---|
| Foundation | Claude Opus 4.6 | Base (Direct) | 72.1% | 22.6% | 26.8% |
| Foundation | Claude Opus 4.6 | + CoT (Structured) | 93.7% | 31.1% | 34.7% |
| Foundation | Claude Opus 4.6 | + ReLoop (Full) | **100.0%** | **31.1%** | **35.3%** |
| Foundation | DeepSeek-V3.2 | Base (Direct) | 91.1% | 0.5% | 3.7% |
| Foundation | DeepSeek-V3.2 | + CoT (Structured) | 53.2% | 3.7% | 5.8% |
| Foundation | DeepSeek-V3.2 | + ReLoop (Full) | 97.4% | 5.8% | 11.1% |
| Foundation | Qwen3-32B | Base / CoT / ReLoop | 0.0% / 0.0% / 2.1% | 0.0% / 0.0% / 0.0% | 0.0% / 0.0% / 0.0% |
| Offline SFT | OptMATH-32B | Base / CoT / ReLoop | 2.6% / 2.6% / 17.9% | 0.0% / 0.0% / 0.0% | 0.0% / 0.0% / 0.5% |
| Online RL | SIRL-32B | Base / CoT / ReLoop | 0.0% / 0.0% / 1.6% | 0.0% / 0.0% / 0.0% | 0.0% / 0.0% / 0.0% |

### Ablation Study
A cross-benchmark ablation isolates the marginal contribution of each component across two distinct error regimes: the highly compositional RetailOpt-190 and the isolated-constraint MAMO-ComplexLP benchmark (203 LP/MILP problems, tolerance $\epsilon=10^{-6}$).

| Benchmark | Model | Configuration | Exec% | Acc% ($\epsilon=10^{-4} / 10^{-6}$) | Acc% ($\epsilon=10^{-2}$) |
|---|---|---|---|---|---|
| RetailOpt-190 | Claude Opus 4.6 | Direct | 72.1% | 22.6% | 26.8% |
| RetailOpt-190 | Claude Opus 4.6 | + CoT | 93.7% | 31.1% | 34.7% |
| RetailOpt-190 | Claude Opus 4.6 | + CoT + L1 | 99.5% | 31.1% | 35.3% |
| RetailOpt-190 | Claude Opus 4.6 | + CoT + L1 + L2 | **100.0%** | **31.1%** | **35.3%** |
| MAMO-ComplexLP | Claude Opus 4.6 | Direct | 94.1% | 70.4% | - |
| MAMO-ComplexLP | Claude Opus 4.6 | + CoT | 95.6% | 73.9% | - |
| MAMO-ComplexLP | Claude Opus 4.6 | + CoT + L1 | 98.0% | 75.4% | - |
| MAMO-ComplexLP | Claude Opus 4.6 | + CoT + L1 + L2 | 98.0% | **79.8%** | - |
| MAMO-ComplexLP | DeepSeek-V3.2 | Direct | 93.6% | 60.1% | - |
| MAMO-ComplexLP | DeepSeek-V3.2 | + CoT | 87.7% | 59.6% | - |
| MAMO-ComplexLP | DeepSeek-V3.2 | + CoT + L1 | 88.7% | 60.6% | - |
| MAMO-ComplexLP | DeepSeek-V3.2 | + CoT + L1 + L2 | 88.7% | **62.6%** | - |

### Key Findings
- **Complementary Mechanisms on Distinct Error Structures**: Structured generation yields the largest gain on compositional scenarios (+8.5pp strict accuracy on RetailOpt-190 with Claude Opus 4.6), whereas L2 behavioral verification yields its greatest benefit on localized omissions (+4.4pp on MAMO-ComplexLP, $p \approx 0.02$). All 11 corrections on MAMO successfully recovered discrete integrality constraints dropped by continuous relaxation.
- **Execution Crash Recovery via L1**: When prompted with CoT, DeepSeek-V3.2 initially experienced execution drops from 91.1% to 53.2% due to intermediate mathematical formatting leaking into code; L1 diagnostics (syntax traceback and IIS conflict feedback) completely recovered execution to 97.4% and added +8.0pp accuracy on the real-world IndustryOR benchmark.
- **Format Clashes with Narrow SFT**: For the specialized fine-tuned OptMATH-32B model, imposing the four-stage CoT prompt severely disrupted its learned "problem-to-code" mapping on MAMO, dropping accuracy from 56.2% to 30.0% with 84 runtime crashes.

## Highlights & Insights
- **Solver as a Metamorphic Test Oracle**: Repurposing sensitivity analysis as an automated metamorphic testing engine enables rigorous bug detection in optimization models without ground-truth solutions or human annotations.
- **Conservative Guardrails Against Regression**: The dual combination of a wide "Info" buffer ($[5\%, 30\%]$) and a strict 4% objective drift rollback barrier prevents the repair LLM from corrupting valid models or hallucinating inputs.
- **Transferable Verification Paradigm**: The perturbation-response principle can be directly extended to other scientific computing and simulation domains (e.g., finite element analysis, computational fluid dynamics, financial risk engines) where physical invariant testing provides external verification signals.

## Limitations & Future Work
- **Restricted Model Family**: The theoretical perturbation sensitivity assumption requires parameters with non-negative physical meanings within (MI)LPs; non-linear, stochastic, or chance-constrained models fall outside the scope of simple extreme multipliers.
- **Vulnerability to Correlated Extraction Failures**: Candidate parameters are extracted by the LLM; if the model completely fails to identify a constraint concept during parsing, L2 cannot inject perturbation tests for it.
- **Inability to Catch Structurally Flawed Decompositions**: Constraints that reuse identical parameters in mathematically incorrect relations, or models that exhibit subtle coefficient inaccuracies, cannot be detected by parameter presence testing alone.

## Related Work & Insights
- **vs Solver-based Feedback (Chen et al., NeurIPS 2025)**: Standard solver feedback only flags syntactic crashes or infeasibility, leaving silent failures undetected; ReLoop pioneers parameter perturbation to inspect the semantic validity of feasible models.
- **vs Self-Refine / Reflexion (Madaan et al., 2023; Shinn et al., 2023)**: Pure verbal self-correction is constrained by the LLM's own reasoning blind spots; ReLoop replaces subjective self-critique with objective numerical solver responses.
- **vs SAC-Opt (Zhang et al., ICML 2026)**: SAC-Opt reconstructs semantic anchors within the LLM's language space, which remains prone to correlated interpretation errors; ReLoop operates in the physical solver space, offering complementary strengths.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant adaptation of metamorphic sensitivity testing to create an external semantic oracle for LLM optimization code.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across 5 models, 3 benchmarks, 190 newly constructed retail instances, and extensive ablation and fault-injection studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Outstanding clarity, precise formal definitions, transparent reporting of failure modes, and extensive appendix proofs.
- Value: ⭐⭐⭐⭐⭐ Tackles the most dangerous failure mode (silent failures) in LLM-assisted decision systems, providing high industrial utility.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PCBSchemaGen: Reward-Guided LLM Code Synthesis for Printed Circuit Boards (PCB) Schematic Design with Structured Verification](pcbschemagen_reward-guided_llm_code_synthesis_for_printed_circuit_boards_pcb_sch.md)
- [\[NeurIPS 2026\] Training-Free Task Vectors for LLM Behavioral Control](https://en.papernotes.org/NeurIPS2026/llm_nlp/training-free_task_vectors_for_llm_behavioral_control/)
- [\[NeurIPS 2026\] Conformal Language Modeling via Posterior Sampling](https://en.papernotes.org/NeurIPS2026/llm_nlp/conformal_language_modeling_via_posterior_sampling/)
- [\[NeurIPS 2026\] Token Time Continuous Diffusion for Language Modeling](https://en.papernotes.org/NeurIPS2026/llm_nlp/token_time_continuous_diffusion_for_language_modeling/)
- [\[NeurIPS 2026\] LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling](langflow_continuous_diffusion_rivals_discrete_in_language_modeling.md)

</div>

<!-- RELATED:END -->
