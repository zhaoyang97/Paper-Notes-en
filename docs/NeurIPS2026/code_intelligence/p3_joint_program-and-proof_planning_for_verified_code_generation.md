---
title: >-
  [Paper Note] P$^{3}$: Joint Program-and-Proof Planning for Verified Code Generation
description: >-
  [NeurIPS 2026][Code Intelligence][Formal Verification] P3 unifies program decomposition and proof sketching into a shared plan before elaboration, significantly outperforming decoupled program-then-proof pipelines across Lean 4 benchmarks.
tags:
  - Code Intelligence
  - Code Intelligence
  - Formal Verification
  - Program Synthesis
  - Lean 4
date: 2026-10-27
content_hash: 01f05241a45ac88e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/p3_joint_program-and-proof_planning_for_verified_code_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/p3_joint_program-and-proof_planning_for_verified_code_generation/) for clean math rendering, diagrams, and cross-venue search.

# P$^{3}$: Joint Program-and-Proof Planning for Verified Code Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2608.09277](https://arxiv.org/abs/2608.09277)  
**OpenReview**: [https://openreview.net/forum?id=hIC9ua4c4q](https://openreview.net/forum?id=hIC9ua4c4q)  
**Code**: [https://figshare.com/s/2ab7020cacaffcf0d258](https://figshare.com/s/2ab7020cacaffcf0d258)  
**Area**: Code Intelligence  
**Keywords**: formal verification, code generation, joint planning, Lean 4, proof guidance  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/p3_joint_program-and-proof_planning_for_verified_code_generation/](https://en.papernotes.org/NeurIPS2026/code_intelligence/p3_joint_program-and-proof_planning_for_verified_code_generation/)  

## TL;DR
Addressing the structural mismatch in decoupled "program-then-proof" pipelines, $P^3$ introduces joint program-and-proof planning that co-derives computational decomposition and bridging predicates prior to elaboration, achieving superior solve rates and efficiency across Lean 4 benchmarks including the new repository-grounded Lean4Commit0.

## Background & Motivation
With recent advancements in large language models (LLMs), automated code generation has progressed from autocomplete-style snippets to full function synthesis and repository-level engineering. Concurrently, interactive theorem proving environments like Lean 4 have become practical platforms for writing executable programs alongside machine-checkable proofs of their correctness. Verified code generation sits at the intersection of these trends: given a formal specification, an LLM synthesizes both an executable implementation and a kernel-checked correctness proof. Unlike empirical test suites that only probe finite inputs, verified generation delivers mathematically grounded guarantees for all valid inputs, significantly mitigating trust and reliability concerns in AI-authored software.

Despite its great promise, mainstream verified code generation frameworks rely on a decoupled, sequential "program-then-proof" schedule. In this setup, an LLM first commits to a concrete implementation, and an automated solver or LLM-based prover is subsequently invoked to discharge the resulting verification obligations. This sequential ordering introduces a fundamental structural mismatch: an implementation chosen purely for brevity or surface intuition may lack the inductive invariants or case structure necessary for a tractable correctness proof. When verification fails, the model is trapped in brittle, coupled repair loops that thrash between editing code and patching proofs, burning substantial token and time budgets on doomed structural commitments.

This paper revives Dijkstra's foundational view of programming—that a program and its correctness argument should be developed hand in hand. If the structural shape of both artifacts can be co-designed at an abstract level before committing to concrete code, post-hoc repair loops can be prevented by construction. **The core idea is to introduce $P^3$, an agentic framework that first derives a unified program-and-proof plan specifying computational decomposition and bridging predicates, and then guides the coordinated elaboration of the implementation and proof scaffold.**

## Method

### Overall Architecture
$P^3$ operates as an agentic workflow in Lean 4. Given a formal specification $\sigma = (P, Q)$ comprising precondition $P$ and postcondition $Q$, the objective is to synthesize an executable program $\pi$ and an accepted correctness certificate $\kappa$. The workflow divides into two primary stages: joint planning and plan-guided elaboration. In the planning phase, the model proposes and screens candidate plans to lock in a shared structural plan $\rho$ that balances algorithmic requirements with proof complexity. In the elaboration phase, the agent instantiates concrete code $\pi$ and proof scaffold $\kappa$ under the frozen plan $\rho$, leveraging Lean LSP/MCP kernel diagnostics to close proof leaves or execute disciplined horizontal replanning when necessary.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Formal Specification σ=(P, Q)<br/>Precondition P and Postcondition Q"] --> B["Joint Planning<br/>Propose candidates & validate commitments"]
    B --> C["Shared Structural Plan ρ<br/>Freeze decomposition, invariants & lemmas"]
    C --> D["Plan-Guided Elaboration<br/>Synthesize program π and proof scaffold κ"]
    D --> E["Lean 4 Kernel Feedback<br/>Verify theorem obligations & proof leaves"]
    E -->|Local error / open leaf| F["Elaboration-Level Local Repair<br/>Maintain structural plan invariance"]
    F --> E
    E -->|Weak predicate / structural failure| G["Plan-Level Horizontal Replanning<br/>Revert to planning for new strategy"]
    G --> B
    E -->|Kernel accepted| H["Verified Software Artifact (π, κ)<br/>Fully certified by Lean 4"]
```

### Key Designs

**1. Joint Planning: Freezing Four Interdependent Structural Commitments**
Standard sequential pipelines choose implementations in a proof-blind manner, often adopting idioms that drastically complicate subsequent verification (e.g., implementing list maximum via `List.foldl`, which demands inventing a generalized accumulator invariant rather than matching the postcondition directly). Joint planning prevents this blind spot by explicitly freezing four structural commitments within high-level plan $\rho$: (i) the restated formal contract alongside explicit algorithmic and asymptotic instructions; (ii) the program decomposition, fixing the recursion variable, case split, and termination measure (`termination_by`); (iii) standard library and Mathlib support lemmas; and (iv) proof obligations, specifying the bridging predicate connecting preconditions to postconditions along with explicit auxiliary lemma signatures. The planning agent screens candidate plans informally but rigorously, discarding candidates that violate algorithmic instructions or impose excessive proof burdens, and selecting the plan with the minimal anticipated proof friction.

**2. Plan-Guided Elaboration: Coordinated Code and Proof Scaffold Construction**
Under the frozen plan $\rho$, elaboration is transformed from an unconstrained end-to-end search into a tightly constrained realization process. For the program, the agent strictly adheres to the decomposition fixed in $\rho$ (e.g., structural list recursion rather than higher-order fold combinators), preventing arbitrary algorithmic drift during coding. For the certificate, the agent concurrently generates a proof scaffold mirroring the planned shape, including top-level induction steps, auxiliary lemma statements, and `sorry` placeholders at the tactic leaves. Proof completion is thereby reduced to local leaf closure: using Lean 4 LSP/MCP diagnostics, the agent iteratively solves local proof goals without altering the global reasoning architecture.

**3. Two-Tiered Diagnostic Routing and Disciplined Retreat**
By decoupling the generation process into planning and elaboration stages, binary verifier diagnostics are translated into actionable structural feedback. $P^3$ explicitly distinguishes two failure modes: elaboration-level failures, which correspond to localized tactic gaps, missing preservation steps, or minor syntax adjustments, and are resolved via in-place local repairs within bounded iterations; and plan-level failures, which are triggered when local repairs stall or diagnostics reveal that the bridging predicate is fundamentally inadequate (requiring unmodeled algorithms or auxiliary invariants). Upon detecting a plan-level failure, the agent terminates local thrashing and performs a horizontal pivot—discarding the concrete code and proof to re-enter Phase 2 and select an alternative structural plan $\rho$. This disciplined retreat mechanism directly curtails the wasteful full-restart cycles that plague sequential baselines.

### A Worked Example
Consider computing the maximum element of a non-empty integer list (`listMax`). A proof-blind model typically writes the concise implementation `xs.foldl max xs.head!` (Version B). However, proving this implementation against the specification $\forall z \in xs, z \le \text{listMax}(xs)$ requires discovering and establishing a universally quantified accumulator lemma:
$$ys.\text{foldl}\ \max\ init \in init :: ys \ \land\ \forall z \in init :: ys,\ z \le ys.\text{foldl}\ \max\ init$$
Because this lemma is an intrinsic invariant of `foldl` rather than an obvious property of maximum itself, sequential LLMs struggle to infer it from post-hoc verifier failures, repeatedly stalling until forced into complete rewrites.
In contrast, $P^3$'s planning agent contrasts Version B with Version A—a structural recursion over `[x]` and `x::y::t`. The planner observes that Version A's control flow directly mirrors the postcondition, allowing the postcondition itself to serve as the bridging predicate and enabling induction hypotheses to apply directly to list tails without generalized helper lemmas. $P^3$ commits to Version A during planning, allowing the elaboration stage to close both base and inductive cases cleanly with zero backtracking.

## Key Experimental Results

### Main Results
Evaluation was conducted on two standard single-function algorithmic benchmarks—Verina (189 tasks) and AlgoVeri (77 tasks)—as well as the newly curated repository-grounded benchmark Lean4Commit0 (108 real-world libraries, 1,030 total placeholders). Under a fixed $30.0 budget and 180-minute timeout per task, $P^3$ was evaluated against a plain Lean agent (Plain) and a sequential program-then-proof baseline (Seq) across four frontier LLMs:

| Benchmark | Model Backend | Plain Baseline (%) | Seq Baseline (%) | Ours ($P^3$) (%) | Absolute Gain $\Delta$ (%) |
|---|---|---|---|---|---|
| Verina | Codex-GPT-5.5 | 72.0 | 67.7 | **77.2** | +5.2 |
| Verina | Gemini-3-Pro | 59.3 | 60.8 | **72.0** | +11.2 |
| Verina | Claude-Sonnet-4.6 | 64.0 | 61.9 | **73.0** | +9.0 |
| Verina | Claude-Opus-4.7 | 68.8 | 68.3 | **74.6** | +5.8 |
| AlgoVeri | Codex-GPT-5.5 | 36.4 | 33.8 | **44.2** | +7.8 |
| AlgoVeri | Gemini-3-Pro | 33.8 | 31.2 | **39.0** | +5.2 |
| AlgoVeri | Claude-Sonnet-4.6 | 35.1 | 32.5 | **40.3** | +5.2 |
| AlgoVeri | Claude-Opus-4.7 | 39.0 | 40.3 | **48.1** | +7.8 |
| Lean4Commit0 | Codex-GPT-5.5 | 11.1 | 13.0 | **18.5** | +5.5 |
| Lean4Commit0 | Gemini-3-Pro | 09.3 | 11.1 | **15.7** | +4.6 |
| Lean4Commit0 | Claude-Sonnet-4.6 | 10.2 | 13.0 | **17.6** | +4.6 |
| Lean4Commit0 | Claude-Opus-4.7 | 13.9 | 17.6 | **22.2** | +4.6 |

### Ablation Study
To verify whether improvements stem specifically from joint program-and-proof planning rather than generic planning, an ablation setting, Plan-Seq, was evaluated. Plan-Seq constructs implementation plans but is strictly barred from anticipating proof decomposition, bridging invariants, or auxiliary lemmas prior to code generation. Results with Claude-Opus-4.7 show the distinct advantage of joint planning:

| Config | Verina (%) | AlgoVeri (%) | Lean4Commit0 (%) | Note |
|---|---|---|---|---|
| Plain Baseline | 68.8 | 39.0 | 13.9 | Unstructured tool interaction |
| Seq Baseline | 68.3 | 40.3 | 17.6 | Standard program-then-proof |
| Plan-Seq (Implementation-only planning) | 69.8 | 44.8 | 13.9 | Proof-blind plans hurt relational specs |
| Ours ($P^3$) (Joint planning) | **74.6** | **48.1** | **22.2** | Outperforms Plan-Seq by 3.3–8.3% |

### Key Findings
- **Crucial Role of Proof Anticipation for Relational Specifications**: On Lean4Commit0, Plan-Seq drops to 13.9%, performing worse than Seq (17.6%). When tasks involve relational properties linking multiple APIs, planning implementations without considering cross-API proof invariants produces decoupled code structures that make the joint theorems virtually impossible to discharge. Only joint planning achieves coherent multi-API verification (22.2%).
- **Dramatic Efficiency Gains on Difficult Tasks**: On the top 25% most difficult tasks (ranked by mean baseline cost), $P^3$ reduced average per-task costs by 3.0% to 39.6% and wall-clock times by 3.1% to 37.2% across benchmarks. Trace inspection reveals this is driven by a 2x to 4x reduction in full-restart repair loops compared to Seq.
- **High Plan Viability**: Across all 141 successful Verina runs with Claude-Opus-4.7, 92.9% (131 tasks) adhered to their initial structural plan without modification, while only 8.3% of failures stemmed from plan inadequacy, confirming the precision of the sketch-level planning phase.

## Highlights & Insights
- **Operationalizing Dijkstra's Philosophy into LLM Agent Workflows**: Demonstrates for the first time that co-deriving program decomposition and proof obligations in interactive theorem provers resolves the structural divergence of sequential synthesis pipelines.
- **Repository-Derived Multi-API Benchmark Lean4Commit0**: Expands verified code generation from toy single-function problems to 108 real-world software libraries with cross-API relational specifications, backed by a rigorous 3-stage validation pipeline (reference satisfaction, mutation rejection, LLM review).
- **Two-Tiered Error Routing**: Converting compiler feedback into localized elaboration fixes versus structural horizontal pivots eliminates unproductive prompt thrashing and establishes an efficient exploration strategy for formal code synthesis.

## Limitations & Future Work
- **Substrate and Model Specificity**: The current framework is empirically instantiated on Lean 4 and frontier closed-source models (Codex, Gemini, Claude); validation across SMT-based ecosystems (Dafny, Verus) and open-source models remains future work.
- **Library Scope Boundary**: Lean4Commit0 focuses on core entrypoint APIs, leaving out deeply nested system dependencies, asynchronous runtimes, and dynamic features that are difficult to model in pure Lean.
- **Future Directions**: Adapting $P^3$ to SMT-assisted verification by incorporating loop invariants and ghost variables into the planning schema, and exploring reinforcement learning to optimize plan proposal and selection.

## Related Work & Insights
- **vs Sequential Verified Generation (e.g., WybeCoder, Goedel-Code-Prover, AutoVerus)**: Prior systems commit to code before attempting proof synthesis, leading to high-cost repair loops when implementations are proof-hostile; $P^3$ ensures structural consistency by construction.
- **vs Pure Theorem Proving Decomposition (e.g., Planning to Hammer, DeepSeek-Prover-V2)**: Prior planning techniques decompose proof subgoals for fixed theorems; $P^3$ co-optimizes the executable code structure and the proof structure under dual computational and verification constraints.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First framework to formalize joint program-and-proof planning for verified code generation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated across three distinct benchmarks and four frontier LLMs with thorough ablations and efficiency analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear pedagogical flow, compelling running examples, and rigorous technical exposition.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational agentic paradigm for constructing provably correct software via formal verification.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Property-Guided LLM Program Synthesis for Planning](https://en.papernotes.org/NeurIPS2026/code_intelligence/property-guided_llm_program_synthesis_for_planning/)
- [\[ICML 2026\] AlgoVeri: An Aligned Benchmark for Verified Code Generation on Classical Algorithms](../../ICML2026/code_intelligence/algoveri_an_aligned_benchmark_for_verified_code_generation_on_classical_algorith.md)
- [\[NeurIPS 2026\] StepCAD: Mesh-to-CAD Code Generation via LLM Policy and Geometry-Guided Search](https://en.papernotes.org/NeurIPS2026/code_intelligence/stepcad_mesh-to-cad_code_generation_via_llm_policy_and_geometry-guided_search/)
- [\[ACL 2026\] PaT: Planning-after-Trial for Efficient Test-Time Code Generation](../../ACL2026/code_intelligence/pat_planning-after-trial_for_efficient_test-time_code_generation.md)
- [\[NeurIPS 2026\] Veri-Sure: Multi-Agent RTL Code Generation with Temporal Tracing, Slicing and Formal Verification](veri-sure_multi-agent_rtl_code_generation_with_temporal_tracing_slicing_and_form.md)

</div>

<!-- RELATED:END -->
