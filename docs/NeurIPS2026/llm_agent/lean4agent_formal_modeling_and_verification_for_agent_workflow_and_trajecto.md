---
title: >-
  [Paper Note] Lean4Agent: Formal Modeling and Verification for Agent Workflow and Trajectory
description: >-
  [NeurIPS 2026][LLM Agent][Agent Workflows] The first framework applying the dependent-type proof assistant Lean4 to model and verify LLM agent workflows and execution trajectories, introducing a three-layer library FormalAgentLib for structural, static semantic, and runtime verification alongside a formal-guided evolution module LeanEvolve.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Agent Workflows"
  - "Formal Verification"
  - "Lean4"
  - "Dependent Type Theory"
  - "Trajectory Diagnostics"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/lean4agent_formal_modeling_and_verification_for_agent_workflow_and_trajecto/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/lean4agent_formal_modeling_and_verification_for_agent_workflow_and_trajecto/) for clean math rendering, diagrams, and cross-venue search.

# Lean4Agent: Formal Modeling and Verification for Agent Workflow and Trajectory

**Conference**: NeurIPS 2026  
**arXiv**: [2606.06523](https://arxiv.org/abs/2606.06523)  
**Code**: [https://github.com/RickySkywalker/Lean4Agent](https://github.com/RickySkywalker/Lean4Agent)  
**Area**: LLM Agent  
**Keywords**: Agent Workflows, Formal Verification, Lean4, Dependent Type Theory, Trajectory Diagnostics  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/lean4agent_formal_modeling_and_verification_for_agent_workflow_and_trajecto/](https://en.papernotes.org/NeurIPS2026/llm_agent/lean4agent_formal_modeling_and_verification_for_agent_workflow_and_trajecto/)  

## TL;DR
The first framework applying the dependent-type proof assistant Lean4 to model and verify LLM agent workflows and execution trajectories, introducing a three-layer library FormalAgentLib for structural, static semantic, and runtime verification alongside a formal-guided evolution module LeanEvolve.

## Background & Motivation
Autonomous agents driven by Large Language Models (LLMs) are increasingly deployed in mission-critical, long-horizon domains like software engineering and scientific discovery. However, their execution reliability remains fundamentally vulnerable without mathematical or logical guarantees. Early approaches primarily relied on LLM-as-judge setups, which suffer from severe hallucination, overconfidence, and opacity over long reasoning horizons. Recent efforts introducing Hoare-style contracts, temporal logics, or SMT solvers remain constrained by the expressiveness of their underlying formal languages, failing to natively handle higher-order properties, complex data-dependent constraints, or intricate control flows.

This predicament closely mirrors the foundational challenge in pure mathematics, where the inherent ambiguity of natural language drove the transition toward dependent type theory and formal verification systems like Lean and Coq. Yet, applying such expressive interactive theorem provers to black-box LLM agent systems—which feature complex prompt topologies, implicit context sharing, and non-deterministic environment rollouts—remains largely uncharted territory.

The core challenge lies in mapping ambiguous natural-language step instructions and workflow graphs into rigorous Hoare-style pre- and post-condition contracts, reasoning statically about semantic self-consistency under local LLM soundness assumptions (LLMExec), and deterministically pinpointing faulty nodes along empirical execution trajectories. **Core idea: propose the Lean4Agent framework, building an extensible three-layer Lean4 library FormalAgentLib to conduct structural compilation checks, dependent-type semantic proof propagation, and runtime trajectory fault localization, while leveraging formal diagnostics in LeanEvolve for closed-loop workflow repair.**

## Method

### Overall Architecture
Lean4Agent consists of two primary modules: the static modeling and verification library FormalAgentLib, and the runtime refinement module LeanEvolve. FormalAgentLib is structured into three complementary layers: Layer 1 establishes inductive type systems for variables and nodes to conduct compiler-level structural checks; Layer 2 introduces an extensible dependent-type predicate universe $\mathcal{P}$ that, under the local correctness axiom `LLMExec`, proves static semantic soundness across workflow graphs via Hoare logic; Layer 3 analyzes concrete execution trajectories by combining Lean propositions, external validators, and targeted LLM judges to isolate runtime failure-inducing steps. LeanEvolve then takes the localized formal diagnostics and test suite feedbacks to rewrite workflow specifications, establishing a verified self-improving loop.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Task Specification & Input Parameters"] --> B["Layer 1 Structural Verification<br/>Construct BaseType & StepType Workflow Graph"]
    B --> C["Layer 2 Static Semantic Verification<br/>Dependent-Type Predicates & LLMExec Hoare Deduction"]
    C -->|Pass Verification| D["Agent Execution Rollout<br/>Run Trajectory & State Transitions"]
    C -->|Specification Defect Detected| E["Specification Repair & Rewrite<br/>Fix Unsatisfied Preconditions & Scope Errors"]
    D --> F["Layer 3 Runtime Trajectory Diagnostics<br/>Formal Proposition Checks & Test Feedback Localization"]
    F --> G["LeanEvolve Dual-Mode Evolution<br/>Formal-Guided Repair & Open Exploration"]
    G --> D
```

### Key Designs

**1. Layer 1 Structural Verification: Inductive Type Systems and Workflow Graphs**

To eliminate basic structural defects such as undefined variables, type mismatches, and scoping leaks before deploying models, Layer 1 formalizes fundamental types in Lean4. It defines `BaseType` (covering primitives like `TUnit`, `TString`, `TInt`, `TFloat`, `TBool`, `TJson`, `TList`, `TDict`, and structured `TRecord`) and execution node variants `StepType`. Central execution types contrast conversational history-aware steps `step` with stateless isolated executions `task`, alongside structured extractors (`discover`), boolean validators (`validate`), and parallel flow primitives. A workflow is formally modeled as a tuple:
$$\mathcal{W} = (V, E, v_{\text{entry}}, X, P)$$
where $V$ denotes typed execution nodes explicitly declaring read variables $r_i$ and written variables $w_i$, $E$ models sequential, branching, or looping edges, $v_{\text{entry}}$ and $X$ denote entry and exit sets, and $P$ specifies typed initial parameters. Layer 1 performs graph reachability and type checking entirely offline, intercepting scoping errors such as reading uncollected parallel branch outputs prior to invoking any model.

**2. Layer 2 Static Semantic Verification: Dependent-Type Predicates and LLMExec Axiomatization**

Structural validity alone cannot ensure the semantic consistency of multi-step agent plans. Layer 2 establishes an inductive `PredicateType` system classifying explicit variable constraints, implicit information flows, and graph-level properties. Each predicate is mapped via an interpretation function `toProp` to a Lean4 proposition (e.g., `matchesJsonSchema` for recursive JSON validation, or `ext` for modular domain-specific extensions). Step semantics are framed as Hoare-style contracts:
$$s_i = \langle \rho_i^{(\text{pre})}, v_i, \rho_i^{(\text{post})} \rangle$$
To bridge the gap between deterministic formal logic and stochastic LLMs, Layer 2 posits the fundamental local correctness axiom `LLMExec`: assuming that if the execution environment $\Pi$ satisfies a step's preconditions, the model execution can produce a valid environment $\Pi'$ satisfying its postconditions:
$$\forall s_i \in \mathcal{S}, \forall \Pi, \Pi \models \rho_i^{(\text{pre})} \implies \exists \Pi' = \text{LLM}(v_i, \Pi) \land \Pi' \models \rho_i^{(\text{post})}$$
The workflow is structured into a semantic graph $\mathcal{S}$ comprising parameter nodes $s_{\text{para}}$, standard nodes $S$, loops $L$, and conditions $C$. Lean4 automated theorem proving propagates established facts forward to check whether every downstream node's $\rho_i^{(\text{pre})}$ is formally entailed, detecting subtle semantic contradictions like context-management breaks or option independence violations (`evaluateChoicesIndependent`) without empirical execution.

**3. Layer 3 Execution Trajectory Diagnostics: Hybrid Multi-Tier Verification**

When statically valid workflows fail on challenging edge cases, Layer 3 analyzes the rollout trajectory $\mathcal{T} = s_0 \rightarrow s_1 \rightarrow \cdots \rightarrow s_l$ to pinpoint where the `LLMExec` assumption broke down. Layer 3 employs a tiered verification strategy: decidable base predicates are directly evaluated via compiled Lean4 propositions; environment-bound operational properties (such as URL reachability or complex file system statuses) are handled by external Python validators; and open-ended natural language requirements (such as whether an explanation genuinely explains a root cause) are assessed by an LLM-as-judge enriched with environmental compiler error logs and test failure stack traces. By checking actual runtime states against step-level postcondition obligations, Layer 3 isolates the exact failure-inducing transition.

**4. LeanEvolve Dual-Mode Evolution: Formal-Guided and Exploratory Repair**

Building on the diagnostic outputs of Layer 3, LeanEvolve establishes a closed-loop refinement mechanism operating under two complementary modes. Formal-guided evolution provides the meta-agent with the exact failed node ID, the violated predicate definitions, and environment execution traces, guiding it to target-rewrite prompt instructions or graph connectivity (e.g., enforcing full error stack trace analysis rather than superficial single-line patching). The pure-LLM evolve add-on provides open-ended structural exploration for unconstrained problem instances where formal feedback is sparse. Combining targeted formal fixes with exploratory adjustments allows agents to reliably overcome edge-case failures.

### A Worked Example
Consider a concrete software engineering failure from SWE-Bench, `django_15098`, evaluated using GPT-5.2 on a Layer-2 verified workflow. During initial execution, the model observed only a high-level exception symptom, failing to trace the underlying root cause through the module import chain. Consequently, it applied a superficial, flawed code patch. At the verification node `verify_fix`, although regression tests failed with non-zero exit codes, the loosely specified instruction allowed the workflow to incorrectly mark the patch as verified and proceed to submission.

Layer 3 trajectory verification detected that the actual post-state violated the runtime assertion requiring zero failing tests. It precisely localized the failure to `verify_fix`. Informed by this formal diagnostic, LeanEvolve revised the workflow to require exhaustive import-chain tracing in `fix_issue` and added strict assertions checking exit codes in `verify_fix`. In the subsequent execution rollout, the revised workflow guided the model to identify the true root cause, generating a correct patch that passed all unit tests.

## Key Experimental Results

### Main Results
The authors evaluated FormalAgentLib Layer-2 semantic verification across 5 leading LLMs on the 50-problem hard subset of SWE-Bench-Verified (tasks taking human engineers >1 hour) and a 100-problem subset of ELAIP-Bench (expert AI paper comprehension).

| Model | SWE-Bench Verified-Passed | SWE-Bench Verified-Failed | SWE Diff (Gain) | ELAIP Verified-Passed | ELAIP Verified-Failed | ELAIP Diff (Gain) |
|---|---|---|---|---|---|---|
| GPT-5.2 | 62.67% | 50.00% | +12.67% | 32.00% | 20.33% | +11.67% |
| GLM-5 | 58.00% | 50.67% | +7.33% | 37.33% | 25.00% | +10.83% |
| Kimi-K2.5 | 61.33% | 46.00% | +15.33% | 36.00% | 28.33% | +7.67% |
| Gemma-4-31B | 60.00% | 32.67% | +27.33% | 35.67% | 27.33% | +8.34% |
| Qwen-3.5-27B | 49.33% | 38.00% | +11.33% | 42.00% | 36.67% | +5.33% |
| **Average** | **58.27%** | **43.47%** | **+14.80%** | **36.60%** | **27.53%** | **+9.07%** |

Applying LeanEvolve further boosted SWE-Bench-Verified hard problem solving rates through closed-loop refinement:

| Model | Initial Pass Rate (Verified Workflows) | LeanEvolve Add. Solved | Overall Solved Rate |
|---|---|---|---|
| GPT-5.2 | 62.67% | +8.00% | 70.67% |
| GLM-5 | 58.00% | +4.67% | 62.67% |
| Kimi-K2.5 | 61.33% | +8.67% | 70.00% |
| Gemma-4-31B | 60.00% | +5.33% | 65.33% |
| Qwen-3.5-27B | 49.33% | +10.67% | 60.00% |
| **Average** | **58.27%** | **+7.47%** | **65.74%** |

### Ablation Study
The evaluation isolated the contributions of graph-level predicates in Layer-2 verification and the pure-LLM evolve module in LeanEvolve.

| Configuration / Ablation | Metric / Impact | Description |
|---|---|---|
| Full Layer-2 Verification | 21 / 40 workflows fail | Full semantic checking capturing implicit dataflow and isolation issues |
| w/o Graph-Level Predicates | Only 8 / 40 workflows fail | 13 flawed workflows pass erroneously due to missing graph-level invariants |
| Full LeanEvolve (SWE Hard Add. Solved) | +7.47% average gain | Combined formal-guided diagnostics and open exploratory rewriting |
| w/o Pure-LLM Evolve (Formal-Guided Only) | +5.07% average gain (-2.40%) | Preserves majority of gains, showing formal localization is primary driver |

On the 20-problem ELAIP failure subset where environment test feedback was unavailable, formal-guided evolution outperformed unguided pure-LLM evolution by an average of 7.00% (25.00% vs 18.33% on GPT-5.2; 22.33% vs 11.67% on GLM-5), confirming the value of predicate-level localization.

### Key Findings
- **Disproportionate Benefit for Smaller Models**: Smaller open models exhibit heightened sensitivity to workflow specification quality. On Gemma-4-31B, passing Layer-2 verification yielded a 27.33% accuracy leap on SWE-Bench (60.00% vs 32.67%), demonstrating that structured formal workflows can effectively compensate for weaker raw model capabilities.
- **Criticality of Graph-Level Invariants**: Over 60% of semantic flaws in ELAIP-Bench (13 out of 21 failing plans) stemmed from graph-level properties such as `evaluateChoicesIndependent` or `unifiedLoopBack`. Purely local variable typing fails to catch cross-step information contamination.
- **Robustness of Local Annotation**: An audit of 165 semantic nodes and 1,460 annotated predicates revealed an annotation error rate of only 2.47%. Correcting these errors did not alter the pass/fail outcome of any workflow, verifying that local LLM annotation combined with global Lean propagation is highly resilient.

## Highlights & Insights
- **Dependent Types for Agent Systems**: Breaks beyond the expressiveness boundaries of traditional SMT and temporal logic solvers, successfully handling recursive data schemas, higher-order reasoning, and compositional workflows within Lean4.
- **The LLMExec Axiomatic Bridge**: Elegantly abstracts stochastic language models by formalizing local short-horizon correctness as a logical axiom, making static pre-deployment verification of complex agent workflows mathematically tractable.
- **Compiler-Like Precision in Self-Correction**: Replaces vague text-based reflection with pinpointed counterexample diagnostics, feeding explicit violated predicates directly into workflow synthesis.

## Limitations & Future Work
- **Residual Dependence on LLM Judges**: For unstructured, open-ended natural language requirements lacking formal codification, Layer 3 must fall back to LLM-as-judge, potentially introducing subjective noise.
- **Proof Search Overhead on Scaled Graphs**: As workflows expand into deeply nested multi-agent systems with extensive branching, automated theorem proving and state propagation in Lean4 may encounter scaling latencies.
- **Future Directions**: Leveraging FormalAgentLib's verification signals as dense process rewards in reinforcement learning to train intrinsically verifiable, self-correcting agent architectures.

## Related Work & Insights
- **vs Workflow Orchestration Systems (LangChain, AgentSPEX)**: Existing agent platforms support only syntactic linters and surface-level graph connectivity (equivalent to Layer 1), lacking mathematical verification for semantic consistency or context visibility; Lean4Agent bridges this through Layer 2.
- **vs Tool Contract Verifiers (ToolGate, VeriGuard)**: Prior work primarily constrains isolated tool calls or safety boundaries, failing to model multi-step planning topologies and trajectory-level semantic evolution; Lean4Agent provides a unified framework spanning pre-hoc specifications and post-hoc trajectory repair.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering introduction of the dependent-type proof assistant Lean4 into LLM agent workflow modeling and trajectory verification.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously evaluated across SWE-Bench and ELAIP-Bench across 5 frontier models with 95% bootstrap confidence intervals and granular ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically formal definitions, lucid Hoare-logic expositions, and comprehensive appendix code implementations.
- Value: ⭐⭐⭐⭐⭐ Lays a principled foundational paradigm for correct-by-construction, verifiable autonomous agent systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Reward Modeling for Multi-Agent Orchestration](https://en.papernotes.org/NeurIPS2026/llm_agent/reward_modeling_for_multi_agent_orchestration/)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)
- [\[NeurIPS 2026\] CLIFT: Conformal Self-Verification for Web Agent Training and Test-Time Scaling](https://en.papernotes.org/NeurIPS2026/llm_agent/clift_conformal_self_verification_for_web_agent_training_and_test_time_scaling/)
- [\[NeurIPS 2025\] TrajAgent: An LLM-Agent Framework for Trajectory Modeling via Large-and-Small Model Collaboration](../../NeurIPS2025/llm_agent/trajagent_an_llm-agent_framework_for_trajectory_modeling_via_large-and-small_mod.md)
- [\[NeurIPS 2026\] When Debate Helps: Proposal Supply and Verification-Aware Readout in Multi-Agent Reasoning](https://en.papernotes.org/NeurIPS2026/llm_agent/when_debate_helps_proposal_supply_and_verification_aware_readout_in_multi_agent_/)

</div>

<!-- RELATED:END -->
