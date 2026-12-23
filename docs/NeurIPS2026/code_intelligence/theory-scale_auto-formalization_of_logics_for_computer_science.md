---
title: >-
  [Paper Note] Theory-Scale Auto-Formalization of Logics for Computer Science
description: >-
  [NeurIPS 2026][Code Intelligence][Auto-Formalization] Introduces LCS-Bench, the first theory-scale benchmark for auto-formalizing computer science logic in Lean 4 without Mathlib reliance, featuring 85K LoC, a DefEq equivalence checker, and extensive evaluation across 14 LLMs.
tags:
  - NeurIPS 2026
  - "Code Intelligence"
  - Auto-Formalization
  - Theorem Proving
  - Lean 4
date: 2026-10-30
content_hash: 2606.26525_auto
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/code_intelligence/theory-scale_auto-formalization_of_logics_for_computer_science/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/code_intelligence/theory-scale_auto-formalization_of_logics_for_computer_science/) for clean math rendering, diagrams, and cross-venue search.

# Theory-Scale Auto-Formalization of Logics for Computer Science

**Conference**: NeurIPS 2026  
**arXiv**: [2606.26525](https://arxiv.org/abs/2606.26525)  
**OpenReview**: [https://openreview.net/forum?id=iKP2FDkWuw](https://openreview.net/forum?id=iKP2FDkWuw)  
**Paper**: [https://arxiv.org/abs/2606.26525](https://arxiv.org/abs/2606.26525)  
**Area**: Code Intelligence  
**Keywords**: Auto-Formalization, Interactive Theorem Proving, Lean 4, Theory-Scale Benchmark, Formal Verification  
**Web**: [https://en.papernotes.org/NeurIPS2026/code_intelligence/theory-scale_auto-formalization_of_logics_for_computer_science/](https://en.papernotes.org/NeurIPS2026/code_intelligence/theory-scale_auto-formalization_of_logics_for_computer_science/)  

## TL;DR
Addressing the gap where existing auto-formalization benchmarks focus solely on isolated statements and lean heavily on pre-existing mathematical libraries, this paper constructs LCS-Bench—the first stand-alone, theory-scale benchmark based on a complete logic textbook comprising 85K lines of Lean 4 code, accompanied by a novel definitional equivalence checker and revealing that frontier LLMs achieve at best 20.1% pass rate on theory-scale formalization.

## Background & Motivation
Auto-formalization, the translation of informal mathematical and logical reasoning into machine-verifiable declarations and proofs, is an essential gateway toward scalable formal verification and neurosymbolic reasoning. However, existing benchmarks and neural theorem provers overwhelmingly concentrate on isolated statements—such as high-school and undergraduate competition math problems in MiniF2F and PutnamBench—or evaluate models against mature, pre-existing libraries such as Mathlib. This isolated paradigm masks the genuine difficulty of formalizing real-world scientific theories from first principles, where hundreds of heterogeneous definitions, deeply embedded domain-specific languages, operational algorithms, and foundational meta-theorems must interlock into an unbroken, logically coherent formal whole.

The core tension in theory-scale auto-formalization lies in the strict demand for global consistency, faithfulness to the informal prose, and provability along lengthy dependency chains. Unlike standard mathematics, computer science logic is replete with graphical inference diagrams (e.g., Gentzen-style sequent calculi), intricate variable binding and capture-avoiding substitutions, unstated standing conventions across chapters, and dual syntax-semantics layers (soundness, completeness, cut-elimination). Furthermore, existing evaluation protocols rely almost exclusively on simple type-checking (pass@k) or proposition-level equivalence checking (such as BEq+), which are completely incapable of assessing whether inductive types, algebraic constructors, computational definitions, and meta-theorems preserve definitional and structural fidelity in dependent type theory.

To bridge this gap, this paper chooses Jean Gallier's comprehensive classic text, *Logics for Computer Science: Foundations of Automatic Theorem Proving*, as a self-contained foundation. **Core idea: develop an expert-in-the-loop agentic pipeline combining two-layer intermediate representation planning, counter-example-guided sorry-filling, and systematic loophole tracking to construct an 85K-line stand-alone Lean 4 textbook development, deriving a five-track benchmark LCS-Bench and a kernel-level DefEq equivalence checker for heterogeneous theory-scale formalization.**

## Method

### Overall Architecture
Building a theory-scale formalization benchmark requires translating informal textbook prose into a verified Lean 4 repository, followed by an automated data engine that derives structured evaluation instances. The overall construction pipeline consists of four main stages: pre-processing, formalization planning, Lean implementation across three dependency rounds, and formal correctness review with counter-example search and expert intervention. The stabilized Lean artifact then feeds a deterministic data engine that automatically synthesizes five evaluation tracks spanning item-level formalization (IAF), subsection-level formalization (SSAF), distractor-injected formalization (IAF-D), and declaration/item-level theorem proving (DTP/ITP).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Textbook Markdown & ASCII Diagrams<br/>Gallier Logic Textbook"] --> B["Stage 1: Two-Layer Intermediate Representation<br/>L1 Concept Graph + L2 Formal Signature Graph"]
    B --> C["Stage 2: Three-Round Staged Implementation<br/>Inductive Types → Functions → Theorem Statements"]
    C --> D["Stage 3: Counter-Example Search & Review Gate<br/>LSP Prover + Negation Proving + 13-Loophole Catalog"]
    D --> E["Human Expert Intervention<br/>Resolving Missing Assumptions & False Foundations"]
    E --> F["LCS-Bench Lean Artifact<br/>327 Items / 4,076 Declarations / 85K LoC"]
    F --> G["Stage 4: Deterministic Data Engine & DefEq Checker<br/>5 Evaluation Tracks + Sandboxed Definitional Equivalence"]
```

### Key Designs

**1. Two-Layer Intermediate Representation Planning: Concept and Formal Signature Graphs**
Translating dense technical prose directly into Lean code triggers severe conceptual drift and mismatch in formal abstraction. The pipeline addresses this by introducing a two-layer intermediate representation (IR) prior to writing code. The first layer is an informal concept graph (L1), where nodes correspond to precise noun phrases extracted sentence by sentence (e.g., "propositional formula", "left parenthesis count", "disjoint antecedent and succedent") and edges encode textbook-internal dependencies such as IS-A, HAS-A, RELIES-ON, and DEFINED-BY. The second layer is a formal signature graph (L2), which maps every concept node to its concrete Lean realization (inductive, structure, def, theorem) and assigns an explicit embedding level: deep embedding (inductive DSLs) for syntactic calculi, shallow embedding (Lean's native Prop) for semantic valuations, and mixed embedding for meta-theorems linking both. This ensures syntactic expressions remain accessible as first-class inductive datatypes when formulating subsequent meta-theorems.

**2. Three-Round Staged Implementation: Strict Dependency Top-Down Construction**
Within each module, an agentic implementer executes in three topologically ordered rounds, running `lake build` after each step to guarantee compilation:
- Round 1 (Foundational Types): Implements all inductive types and structures that form the structural backbone. Each item is tagged with `@[lcsitem]` linking to its textbook ID, with `@[lcsmain]` marking the primary declaration.
- Round 2 (Computational and Semantic Content): Defines functions, recursive evaluators, normalizers, search procedures, and semantic predicates (validity, satisfiability, tautology) on top of the type definitions.
- Round 3 (Theorem Declarations): Emits theorem and lemma statements drawn directly from the signature graph, leaving proof bodies as `sorry`. An automated implementation validator inspects the declarations to reject vacuous statements, missing inductive constructors, or disconnected stubs, ensuring theory-scale global coherence.

**3. Counter-Example Search and 13-Class Loophole Catalog: Defeating False Foundations**
During the formal verification review, a core design principle is that minimizing `sorry` count is not a valid quality metric—an unproven but faithful statement represents progress, whereas an unfaithful proved statement corrupts the codebase. When iterative LSP-driven tactic search (`rfl, decide, omega` $\to$ `simp, ring` $\to$ `grind, aesop`) stalls, the pipeline triggers automated counter-example search by attempting to prove the negated statement $\exists x, \neg P(x)$. A successful counter-example definitively flags a flawed definition, rerouting it to expert review rather than squandering proof search compute. Furthermore, to combat the phenomenon of "accumulated workarounds on a false foundation"—where models patch downstream code around an unsound upstream lemma—the team formalized a catalog of 13 loophole classes (L1–L13, including existential-over-state-record, trivialized predicates, unwritten invariants, and silent hypothesis strengthening) enforced by a strict three-way review gate that reverts entire dependent chains when upstream drift is uncovered.

**4. Sandboxed DefEq Equivalence Checker: Fine-Grained Heterogeneous Grading**
Because proposition extensionality trivializes truth in Lean (making any two true theorems provably equal) and structural comparison fails under variable renaming, the authors created `Check.lean` (Algorithm 1) to evaluate submissions against ground-truth declarations in isolated environments:
- For definitions (`Definition`): Checks whether the fully reduced body expressions are equal via Lean definitional equality (`ISDEFEQ`) or congruence closure (`GRIND`).
- For theorems (`Theorem`): Checks whether the statement types are equal under `ISDEFEQ` or `GRIND`, ensuring mathematical content matches rather than merely sharing truth values.
- For inductive datatypes (`Inductive`): Enforces constructor name set equality (order-independent) and runs strict `ISDEFEQ` type equality on each constructor signature.
Full transparency reduction (`reduceFully`) strips out local wrappers and typeclass projections within a clean environment, providing robust invariance against $\alpha$-renaming and preventing models from polluting the evaluation namespace.

### A Worked Example: Rectifying Missing Side Conditions in Gentzen Sequent Rules
In formalizing the first-order Gentzen sequent calculus rule for universal quantifier introduction on the right ($\forall\text{:right}$, Definition 5.4.1), the textbook presents the inference schema:
$$\frac{\Gamma \to \Delta, A[y/x]}{\Gamma \to \Delta, \forall x A}$$
accompanied by two critical prose side conditions stated at the bottom of the section: the eigenvariable condition ($y$ must not occur free in the conclusion sequent) and the capture-avoiding condition ($y$ is free for $x$ in $A$).
The initial unassisted formalization generated an unconstrained inductive constructor:
```lean

| allRight (y : Nat) (Γ Δ Λ : List (FormulaN L)) (x : Nat) (A : FormulaN L) :
    GentzenStep1 (Sequent.mk Γ (Δ ++ [formulaSubstN A (var y) x] ++ Λ))
                 (Sequent.mk Γ (Δ ++ [FormulaN.all x A] ++ Λ))
```
While this compiles without error, omitting the side conditions yields an unsound deductive system. Subsequent downstream proof attempts on soundness and cut-elimination repeatedly failed. After counter-example analysis flagged the invalid rule, human experts intervened to incorporate the explicit proof terms directly into the constructor:
```lean

| allRight (y : Nat) (Γ Δ Λ : List (FormulaN L)) (x : Nat) (A : FormulaN L)
    (hfresh : ∀ F ∈ (Sequent.mk Γ (Δ ++ [all x A] ++ Λ)).antecedent ++
                    (Sequent.mk Γ (Δ ++ [all x A] ++ Λ)).succedent, y ∉ formulaFVN F)
    (hfreeFor : isFreeForN (var y) x A) :
    GentzenStep1 (Sequent.mk Γ (Δ ++ [formulaSubstN A (var y) x] ++ Λ))
                 (Sequent.mk Γ (Δ ++ [FormulaN.all x A] ++ Λ))
```
This demonstrates how expert-in-the-loop review and deep dependency tracing prevent subtle mathematical errors from propagating across theory-scale developments.

### Dataset Derivation and Evaluation Tracks
The deterministic data engine processes the verified artifact into five tracks totaling 1,271 instances:
- **IAF (Item-Level Auto-Formalization, 327 instances)**: The atomic unit providing textbook quote, dependent Lean context, and declaration skeleton.
- **SSAF (Subsection-Level Auto-Formalization, 116 instances)**: Requires models to jointly formalize an entire subsection (averaging 18.2 declarations per problem).
- **IAF-D (IAF with Distractors, 327 instances)**: Augments the IAF context with 50% additional semantically related but irrelevant declarations to test retrieval and context robustness.
- **DTP / ITP (Theorem Proving, 420 / 81 instances)**: Replaces proof bodies with `sorry` and tests interactive tactic proof completion.

## Key Experimental Results

### Main Results: Evaluation Across Auto-Formalization Tracks
The benchmark was evaluated on 14 frontier proprietary and open-source models across zero-shot, thinking, and agentic modes. On the primary atomic track IAF, strict pass rates remain remarkably low, with Claude Opus 4.6 leading at only 20.1% under agentic mode.

| Model | Mode | IAF Compile (%) | IAF Pass (%) | SSAF Compile (%) | SSAF Pass (%) | IAF-D Pass (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Claude Opus 4.6** | Agentic | 99.4 ± 0.5 | **20.1 ± 0.7** | 96.6 | **5.2** | — |
| Claude Sonnet 4.6 | Agentic | 98.5 ± 0.2 | 18.0 ± 0.5 | 96.6 | 3.4 | — |
| GPT-5.4 | Agentic | 73.4 ± 0.6 | 16.1 ± 0.4 | — | — | — |
| Kimi K2.5 | Agentic | 73.3 ± 1.9 | 15.3 ± 0.9 | 92.2 | 3.4 | — |
| GLM-5 | Agentic | 61.0 ± 1.3 | 14.7 ± 0.4 | 96.6 | 4.3 | — |
| MiniMax-M2.5 | Agentic | 78.7 ± 1.1 | 12.1 ± 0.1 | 85.3 | 2.6 | — |
| Qwen V3.2 | Agentic | 29.4 | 5.5 | 0.9 | 0.0 | — |
| GPT-OSS-120B | Agentic | 14.4 ± 0.6 | 2.1 ± 0.3 | — | — | — |
| **Claude Opus 4.6** | Thinking | 77.1 ± 1.7 | 17.6 ± 0.3 | 56.9 | 4.3 | 16.2 |
| Claude Sonnet 4.6 | Thinking | 66.9 ± 1.0 | 17.9 ± 0.8 | 42.2 | 2.6 | 15.6 |
| GPT-5.4 | Thinking | 73.9 ± 1.0 | 16.3 ± 0.6 | — | — | — |
| Kimi K2.5 | Thinking | 53.0 ± 0.4 | 14.4 ± 0.4 | 31.9 | 6.9 | 11.0 |
| **Claude Opus 4.6** | Zero-shot | 70.5 ± 0.9 | 16.8 ± 0.5 | 50.0 | 2.6 | 14.1 |
| Claude Sonnet 4.6 | Zero-shot | 57.4 ± 0.4 | 15.0 ± 0.3 | 40.5 | 5.2 | 12.8 |
| GPT-5.4 | Zero-shot | 58.5 ± 1.4 | 15.4 ± 0.4 | — | — | — |
| GLM-5 | Zero-shot | 41.0 ± 0.7 | 13.9 ± 0.6 | 10.3 | 0.9 | 10.7 |

### Feature Tag Ablation and Pass-Rate Impact Analysis
The authors conducted an orthogonal 5-dimensional feature tagging analysis over $N=554$ benchmark items, aggregating across 6 runs of Claude Opus 4.6 ($N=1,950$ trials) to evaluate the pass-rate difference $\Delta = r_{\text{with}} - r_{\text{without}}$.

| Dimension | Feature Tag | Trials ($n$) | Pass Difference $\Delta$ (pp) | Significance | Core Observation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Surface Features** | Short length (`len-short`) | 664 | **+12.5** | $p < 0.001$ | Highly localized and self-contained statements are easier |
| | References figure (`references-figure`) | 131 | **-16.1** | $p < 0.001$ | Translating 2D derivation trees to inductive types is difficult |
| | Informal notation (`informal-notation`) | 149 | **-15.9** | $p < 0.001$ | Textbook typographic abbreviations resist literal translation |
| | Concrete instance (`concrete-instance`) | 451 | **-13.6** | $p < 0.001$ | Specific examples obscure intended abstract polymorphic types |
| **Subject Matter** | Semantic truth (`semantic`) | 603 | **+19.6** | $p < 0.001$ | Valuations and truth tables align well with standard math |
| | Syntactic machinery (`syntactic`) | 1645 | **-16.4** | $p < 0.001$ | Deeply nested proof-tree calculus infrastructure fails frequently |
| | Procedural algorithm (`algorithm`) | 198 | **-19.3** | $p < 0.001$ | Translating imperative proof-search loops into pure Lean functions |
| **Vocabulary** | Binders & substitution (`binders-subst`) | 674 | **-12.9** | $p < 0.001$ | Capturing $\alpha$-renaming and free variable sets is error-prone |
| | Higher-order logic (`higher-order`) | 90 | **+17.9** | $p < 0.001$ | Abstract functions and predicates map directly into Lean types |
| **Definition Shape** | Predicate definition (`predicate-def`) | 281 | **+12.2** | $p < 0.001$ | Prop-valued inductive relations have clean structural forms |
| | Mutual recursion (`mutual-recursion`) | 24 | **-17.5** | $p < 0.05$ | Mutually inductive types trigger termination and kernel issues |

### Key Findings
- **Theory-scale scaling causes severe capability collapse**: Expanding scope from individual items (IAF) to entire subsections (SSAF) causes pass rates to plummet to 3%~5%, even though agentic tooling boosts compilation rates up to 96.6%. The agentic feedback loop easily fixes syntax and local type errors, but fails to resolve semantic misalignment across interconnected declarations.
- **Distractors consistently degrade formalization accuracy**: In IAF-D, adding irrelevant declarations reduces pass rates across all evaluated models by 1~3 percentage points, highlighting that LLMs struggle with dependency isolation in large codebases.
- **Test-time compute exhibits diminishing returns and overthinking**: In extended reasoning modes, incorrect attempts consume $4\times$ to $6\times$ more reasoning tokens than correct ones. Models fail due to fundamental conceptual misunderstandings rather than insufficient compute budgets.
- **Failures concentrate overwhelmingly on non-matching expressions (NMExpr)**: Among compiled submissions, 70%~90% of failures stem from semantic expression divergence, whereas missing constants (CMiss) or kind mismatches (NMKind) are extremely rare, confirming models learn the visual skeleton while missing the exact mathematical invariants.

## Highlights & Insights
- **First stand-alone theory-scale benchmark without Mathlib reliance**: Rather than treating an external library as an omniscient backdrop, LCS-Bench formalizes a complete logic textbook entirely from scratch in 85K lines of Lean 4, setting an uncompromising standard for theory-scale synthesis.
- **Sandboxed DefEq equivalence checker**: The development of `Check.lean` provides the formal methods community with an automated, kernel-grounded metric capable of evaluating definitions, inductive types, and theorems without conflating all true propositions.
- **Systematic identification of formalization failure modes**: Cataloging 13 classes of formalization loopholes (L1–L13) and deploying counter-example generation establishes an essential methodology for preventing LLM-generated formal proofs from quietly drifting into vacuity.

## Limitations & Future Work
- **Unproved meta-theorems in the underlying artifact**: Approximately 45% of textbook theorems (notably deep completeness and termination proofs for first-order cut elimination) remain as verified `sorry` stubs, awaiting future breakthroughs in neural automated theorem proving.
- **Single textbook coverage**: Scoped exclusively to Gallier's logic text; extending this semi-automated pipeline across software verification, compiler correctness, and distributed protocols remains an open challenge.
- **Evaluation runtime overhead**: Running kernel-level transparency reduction and congruence closure within sandboxed Lean environments is computationally heavy, posing throughput challenges for online RL training loops.

## Related Work & Insights
- **vs MiniF2F / ProofNet / PutnamBench**: Prior benchmarks focus on competition and textbook exercises consisting of isolated, self-contained mathematical problems; LCS-Bench features deep transitive dependency graphs spanning hundreds of interdependent declarations.
- **vs LeanDojo / miniCTX**: Existing retrieval-augmented theorem-proving environments evaluate proof steps against fixed Mathlib environments; LCS-Bench benchmarks the synthesis of new foundational theories from natural language.
- **vs BEq+ / FormalAlign**: Existing equivalence metrics rely on logical equivalence of propositions ($\leftrightarrow$), which cannot evaluate data structures, inductive types, or computable functions; LCS-Bench introduces multi-kind definitional equivalence checking.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering theory-scale auto-formalization benchmark and sandboxed DefEq checking protocol.
- Rigor: ⭐⭐⭐⭐⭐ Backed by 6 person-months of expert review, 13 loophole categories, and counter-example validation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 14 models, 3 interaction modes, and 554 tagged items.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative elucidating the pitfalls of neural formal verification.
- Value: ⭐⭐⭐⭐⭐ Establishes a foundational milestone for evaluating autonomous mathematical theory engineering.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Computer Science Conferences Should Require Nonrepudiable Experimental Results](https://en.papernotes.org/NeurIPS2026/others/computer_science_conferences_should_require_nonrepudiable_experimental_results/)
- [\[NeurIPS 2026\] ScaLe-INR: Scale and Learn Implicit Neural Representations](https://en.papernotes.org/NeurIPS2026/generative_models/scale_inr_scale_and_learn_implicit_neural_representations/)
- [\[NeurIPS 2026\] Project Auto-World: Towards Automated Benchmarking of Neural Relational Reasoners](https://en.papernotes.org/NeurIPS2026/llm_evaluation/project_auto_world_towards_automated_benchmarking_of_neural_relational/)
- [\[NeurIPS 2026\] Random Matrix Theory of Early-Stopped Gradient Flow: A Transient BBP Scenario](../learning_theory/random_matrix_theory_of_early-stopped_gradient_flow_a_transient_bbp_scenario.md)
- [\[NeurIPS 2026\] RamanBench: A Large-Scale Benchmark for Machine Learning on Raman Spectroscopy](../others/ramanbench_a_large-scale_benchmark_for_machine_learning_on_raman_spectroscopy.md)

</div>

<!-- RELATED:END -->
