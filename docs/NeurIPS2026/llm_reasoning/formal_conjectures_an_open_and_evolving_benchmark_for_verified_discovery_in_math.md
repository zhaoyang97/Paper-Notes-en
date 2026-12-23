---
title: >-
  [Paper Note] Formal Conjectures: An Open and Evolving Benchmark for Verified Discovery in Mathematics
description: >-
  [NeurIPS 2026][Others/Formal Mathematics] Addressing data contamination, shallow numerical verification, and benchmark saturation, Google DeepMind, Imperial College London, and collaborators present Formal Conjectures, an evolving open-source benchmark of 2,615 Lean 4 mathematical statements (including 1,029 open research conjectures and 836 solved problems). Introducing the answer(sorry) mechanism, a three-level misformalization taxonomy, and frozen subsets (FC100), the benchmark delivers an uncompromised, climbable signal for autonomous mathematical reasoning and genuine scientific discovery.
tags:
  - "NeurIPS 2026"
  - "formal mathematics"
  - "automated theorem proving"
  - "Lean 4"
  - "mathematical discovery"
  - "benchmark"
content_hash: 7416b50c946b5527
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/formal_conjectures_an_open_and_evolving_benchmark_for_verified_discovery_in_math/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/formal_conjectures_an_open_and_evolving_benchmark_for_verified_discovery_in_math/) for clean math rendering, diagrams, and cross-venue search.

# Formal Conjectures: An Open and Evolving Benchmark for Verified Discovery in Mathematics

**Conference**: NeurIPS 2026  
**arXiv**: [2605.13171](https://arxiv.org/abs/2605.13171)  
**Paper**: [https://arxiv.org/abs/2605.13171](https://arxiv.org/abs/2605.13171) [https://openreview.net/forum?id=YcOzhUo7z3](https://openreview.net/forum?id=YcOzhUo7z3)  
**Code**: [https://github.com/google-deepmind/formal-conjectures](https://github.com/google-deepmind/formal-conjectures)  
**Area**: Reasoning  
**Keywords**: formal mathematics, automated theorem proving, Lean 4, mathematical discovery, benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/formal_conjectures_an_open_and_evolving_benchmark_for_verified_discovery_in_math/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/formal_conjectures_an_open_and_evolving_benchmark_for_verified_discovery_in_math/)  

## TL;DR

The paper introduces Formal Conjectures, an open and evolving benchmark of 2,615 mathematical statements formalized in Lean 4 and Mathlib (featuring 1,029 open research conjectures and 836 solved problems), utilizing an `answer(sorry)` mechanism and a multi-level statement auditing pipeline to establish an uncheatable, kernel-verified foundation for autonomous mathematical discovery.

## Background & Motivation

As automated reasoning systems, LLM-based provers, and neural automated theorem provers advance rapidly, the benchmarks used to gauge their capabilities are running into critical bottlenecks. Existing mathematical reasoning evaluations suffer from four structural vulnerabilities. First, data contamination is rampant: as solutions to competition problems in benchmarks like MiniF2F, PutnamBench, and FormalMATH proliferate across the web, models frequently succeed via memorization rather than multi-step deduction. Second, secretive evaluation has become common: to combat leakage, benchmarks like FrontierMath and Humanity's Last Exam maintain closed, private evaluation sets, hindering open and reproducible scientific inquiry. Third, success criteria are oversimplified: many benchmarks check only a final numeric or short string output, completely bypassing the intricate, multi-step structural validity of a rigorous proof. Fourth, benchmarks saturate rapidly: MiniF2F is now solved at over 99% by systems like AlphaProof, Seed-Prover, and Goedel-Prover, making competition-level math insufficient for measuring frontier AI capabilities.

The core tension lies in evaluating research-level mathematical reasoning without sacrificing automated, indisputable verification. Measuring real reasoning demands problems whose solutions do not exist anywhere in pretraining corpora (guaranteeing zero contamination), while rigorous verification requires full proofs that can be mechanically checked by a formal proof assistant kernel. Informal open problem lists lack automated grading, while naive formalization of cutting-edge research conjectures risks subtle semantic flaws that distort the underlying mathematics.

This paper tackles the challenge by formalizing real, unsolved research conjectures directly in Lean 4 and Mathlib, coupling open-source community contributions with AI-assisted proof auditing. **Core idea: formalize open mathematical conjectures and known theorems in Lean 4, decouple value discovery from formal verification via a custom `answer(sorry)` elaborator, and enforce benchmark fidelity through community collaboration and iterative AI-driven proof and disproof auditing.**

## Method

### Overall Architecture

Formal Conjectures is structured as an end-to-end framework encompassing problem curation, formal language elaboration, cooperative statement auditing, and kernel-enforced evaluation. The overall workflow proceeds through four primary stages:

1. **Problem Sourcing and Categorization**: Curating 2,615 mathematical statements from diverse literature—such as Erdős Problems, the Kourovka Notebook of group theory, IQOQI open quantum problems, OEIS, and recent arXiv preprints—categorized into a primary track of 1,029 open research conjectures, a secondary track of 836 solved problems for auto-formalization, and 750 foundational API and test statements, annotated with `@category` and AMS subject codes.
2. **Lean 4 Statement Modeling**: Modeling research problems in Lean 4 with a dedicated `answer(sorry)` syntax elaborator that decouples the discovery of concrete mathematical values or truth conjectures from kernel-level proof verification.
3. **Staging and Misformalization Auditing**: Maintaining a `FormalConjecturesForMathlib` staging directory for auxiliary definitions needed upstream, while classifying and correcting formalization inaccuracies across a three-level taxonomy (Translation, Underspecified, Source) supported by automated testing and theorem prover trial runs (e.g., AlphaProof).
4. **Frozen Subsets and Kernel Verification**: Establishing versioned releases alongside frozen evaluation subsets (FC100OpenSet1 and FC100SolvedSet1), verified directly by the Lean 4 kernel without allowing forbidden axioms like `sorry`.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Source Mathematical Problem Sourcing<br/>Erdős, Kourovka, Quantum, arXiv Preprints"] --> B["Problem Categorization & Definition Staging<br/>@[category], AMS Subject Tags, ForMathlib Repo"]
    B --> C["Lean 4 Formal Modeling<br/>answer(sorry) Decoupled Elaboration"]
    C --> D["Three-Level Misformalization Auditing Pipeline<br/>Unit Tests, Peer Review, AI Prover Falsification"]
    D --> E["Dual-Track Evaluation & Frozen Subsets<br/>FC100OpenSet1 (Discovery) / FC100SolvedSet1 (Auto-Formalization)"]
    E --> F["Lean 4 Kernel Verification<br/>Objective Binary Verdict Free of Forbidden Axioms"]
```

### Key Designs

**1. Problem Categorization and Metadata Architecture: Dual Tracks for Discovery and Auto-Formalization**

Rather than collapsing mathematical problem-solving into a single difficulty score, the benchmark introduces two clear tracks tailored to distinct automated reasoning capabilities. The primary track contains 1,029 open research conjectures (`research_open`). Because these problems remain unsolved by human mathematicians, they provide a strict zero-contamination testbed: no solution exists in any training dataset, ensuring that any kernel-accepted proof represents genuine mathematical discovery. The secondary track provides 836 solved research problems (`research_solved`) to benchmark proof auto-formalization—measuring a model's ability to translate complex, existing informal arguments into rigorous Lean 4 code.

To ensure navigational clarity and disciplined evaluation, statements are annotated with the `@[category]` attribute: in addition to open and solved research problems, the repository incorporates 128 textbook exercises (`textbook`), 155 definition development lemmas (`API`), and 467 boundary sanity checks (`test`). Each statement is also categorized under the AMS Mathematics Subject Classification, spanning number theory (1,545 statements), combinatorics (923), quantum theory (174), linear algebra (140), and algebraic geometry (80). This modular organization allows evaluators to assess both boundary discovery skills and core foundational proving fluency.

**2. The answer(sorry) Mechanism: Decoupling Mathematical Discovery from Proof Verification**

Many frontier mathematical problems do not ask merely to prove an already formulated proposition $P$, but require finding an extremal value, threshold, or structure (e.g., "What is the smallest natural number $n$ such that $P(n)$ holds?"), or settling an open question whose truth value is unknown ("Is proposition $P$ true?"). Hardcoding answers in theorem statements either leaks the solution or proves impossible for open problems. To solve this, the benchmark introduces a custom Lean term elaborator, `answer(sorry)`:

$$
\text{theorem smallest\_n} : \operatorname{IsLeast} \{n : \mathbb{N} \mid P(n)\} \ \mathbf{answer(sorry)} := \text{by sorry}
$$

This construct delivers three crucial benefits: first, it explicitly separates finding the mathematical object from verifying its correctness, enabling automatic masking of answers in solved problems (e.g., rewriting `answer(42)` back to `answer(sorry)`); second, it prevents unintended Lean elaboration ambiguities—for instance, in $1 / 2 * 2 = \text{sorry}$, Lean's bidirectional typing could accept either $(0 : \mathbb{N})$ or $(1 : \mathbb{Q})$ depending on the filled term, whereas `answer( )` postpones elaboration to freeze the equality's type independently of the candidate answer; third, it accommodates unknown truth values via propositional biconditionals:

$$
\text{theorem is\_P\_true} : \mathbf{answer(sorry)} \leftrightarrow P := \text{by sorry}
$$

Solvers must replace `answer(sorry)` with `True` (committing to prove $P$) or `False` (committing to disprove $P$).

**3. Three-Level Misformalization Taxonomy and Iterative Auditing Pipeline**

Formalizing advanced mathematics without existing machine-checked proofs inevitably risks misformalization—formal code that deviates from the intended mathematical assertion. The benchmark introduces a taxonomy across three distinct levels and six specific error categories:
1. **Translation Level**: The informal statement is unambiguous, but the formalization errs. This includes syntactic errors (e.g., misparenthesizing limit scopes), semantic errors (e.g., neglecting Lean's truncated subtraction on natural numbers or failing to restrict quantifiers to polynomial support), and misrepresentation errors (e.g., omitting necessary hypotheses or misplacing quantifier variable scopes).
2. **Underspecified Level**: The informal literature omits domain-specific conventions, such as implicit asymptotic assumptions ("for sufficiently large $N$") or unstated restrictions to induced subgraphs.
3. **Source Level**: Flaws originate in the literature itself, comprising historical reporting errors (typos repeated across publications) and true mathematical mistakes.

To maintain benchmark integrity, Formal Conjectures couples human review with automated audits: definition authors provide accompanying test statements (test and API statements constitute 23.8% of the repository), and automated theorem provers like AlphaProof run periodically across the benchmark. If a prover solves an open problem suspiciously easily or refutes an established theorem, it exposes an underlying misformalization, triggering iterative corrections that are upstreamed back to problem registries such as the Erdős problems database.

**4. Frozen Benchmark Subsets and Strict Lean Kernel Adjudication**

To guarantee reproducible, stable comparisons across evolving repository commits and upstream Mathlib upgrades, the benchmark adopts an immutable versioning scheme (`bench-vNN-lean4.XX.YY`), decoupling problem snapshot numbers from the Lean toolchain and Mathlib versions. Furthermore, two frozen subsets of 100 problems each are officially released:
- **FC100OpenSet1**: 100 randomly sampled open research statements, establishing an unambiguous 0% baseline frontier;
- **FC100SolvedSet1**: 100 randomly sampled solved research statements for benchmarking auto-formalization progress.

Correctness is verified exclusively by the Lean 4 kernel: a solution is valid if and only if it provides a proof term accepted by the kernel without invoking forbidden axioms such as `sorry`. This binary, machine-checked criterion eliminates subjective human grading and prompt-dependent evaluation ambiguities.

## Key Experimental Results

### Main Results

The benchmark evaluates leading formal reasoning systems on the frozen `FC100SolvedSet1` subset, comparing AlphaProof across varying tree-search simulation budgets on TPU v6e hardware against a development version of the DeepMind Prover Agent.

| Prover System / Configuration | Compute Budget / Search Scale | Estimated Compute / Financial Cost | FC100SolvedSet1 Solved (%) |
|---|---|---|---|
| AlphaProof (low compute) | 1,000 simulations (2 attempts) | ~0.1 TPU-hours (v6e) | 45.0% |
| AlphaProof (medium compute) | 16,000 simulations (2 attempts) | ~1.6 TPU-hours (v6e) | 50.0% |
| DM Prover Agent (dev) | Agentic multi-step reasoning | ~$100 / problem API equivalent | **66.0%** |
| Zero-contamination Baseline | Any standard or fine-tuned model | Zero-shot / Few-shot prompt | 0.0% (on FC100OpenSet1) |

### Misformalization and Proof Coverage Statistics

The authors provide a detailed audit of 291 corrected research-level misformalizations during repository development, alongside proof coverage across statement categories, highlighting the real-world dynamics of formal mathematical datasets.

| Misformalization Level | Category | Fixed Cases | Proportion (%) | Typical Failure Mode |
|---|---|---|---|---|
| Translation | Syntactic | 9 | 3.09% | Misplaced parentheses changing limit scope |
| Translation | Semantic | 103 | 35.40% | Missing behavior at 0 or truncated subtraction |
| Translation | Misrepresentation | 140 | **48.11%** | Missing hypothesis or wrong quantifier scope |
| Underspecified | Implicit conventions | 23 | 7.90% | Implicitly asymptotic bounds or induced subgraphs |
| Source | Reporting | 15 | 5.15% | Literature transcription typo across citations |
| Source | Mathematical | 1 | 0.34% | Erroneous claim in original informal paper |

### Key Findings

- **Search compute scales performance smoothly**: Increasing AlphaProof's search budget from 1,000 to 16,000 simulations boosts solve rate from 45.0% to 50.0% on FC100SolvedSet1, demonstrating that the benchmark provides an un-saturated, climbable signal sensitive to test-time compute.
- **Agentic reasoning outperforms pure tree search**: The DeepMind Prover Agent achieves a 66.0% solve rate, substantially exceeding AlphaProof's 50.0%, indicating that agentic workflows and advanced heuristic guidance yield significant advantages in multi-step theorem proving.
- **Robust zero-contamination frontier**: On FC100OpenSet1, all evaluated systems maintain a 0% solve rate, proving that the benchmark cannot be cracked through memorization. In the broader evolving repository, formalizations have already enabled genuine scientific discoveries (e.g., Boris Alexeev proving Erdős Problem 124 using Aristotle).
- **Dominance of semantic and misrepresentation errors**: Across 291 fixed errors, misrepresentation (48.11%) and semantic errors (35.40%) account for over 83.5% of all misformalizations, proving that translating informal math into Lean 4 fails primarily at the conceptual and type-theoretical level rather than simple syntax errors.

## Highlights & Insights

- **Zero-contamination research frontier**: By compiling 1,029 authentic open research conjectures, Formal Conjectures establishes an evaluation suite fundamentally immune to pretraining data leakage.
- **The answer(sorry) elaborator**: Decoupling the discovery of mathematical values and truth values from proof verification resolves bidirectional type inference pitfalls and provides a clean interface for evaluating discovery.
- **Bidirectional AI-driven auditing**: Prover systems (like AlphaProof) are not merely benchmark subjects; their rapid proofs and disproofs serve as automated linters to uncover subtle mathematical statement errors.

## Limitations & Future Work

- **Mathlib coverage bias**: Sourced statements remain concentrated in number theory (1,545) and combinatorics (923), reflecting Mathlib's current strengths while leaving areas like algebraic topology and differential geometry less represented.
- **Latent misformalization risks in open problems**: Without a complete proof, open conjectures remain susceptible to subtle formal inaccuracies that may necessitate future revisions.
- **High verification compute overhead**: Running deep tree search and kernel verification in Lean 4 requires substantial cluster resources, posing a barrier to low-resource academic reproduction.

## Related Work & Insights

- **vs FrontierMath / Humanity's Last Exam**: FrontierMath and HLE rely on private evaluation sets and final numeric answers, which cannot verify multi-step deduction; Formal Conjectures is fully open and verifies complete proofs via the Lean 4 kernel.
- **vs MiniF2F / PutnamBench**: MiniF2F is saturated (>99%) and PutnamBench focuses on undergraduate competitions; Formal Conjectures scales evaluation to genuine research-level open mathematics.
- **vs SorryDB / FATE**: SorryDB focuses on localized lemma completion in Mathlib and FATE benchmarks algebra; Formal Conjectures spans broader fields and pioneers open conjecture discovery.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ First large-scale Lean 4 formalization of authentic open conjectures with an innovative `answer(sorry)` mechanism.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive categorization across 2,615 statements, empirical study of 291 misformalizations, and rigorous baseline benchmarking.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition, sound mathematical definitions, and detailed appendix code diffs.
- Value: ⭐⭐⭐⭐⭐ A landmark contribution bridging mathematical research and automated formal reasoning, setting a new gold standard for AI discovery evaluation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] RealMath: A Continuous Benchmark for Evaluating Language Models on Research-Level Mathematics](../../NeurIPS2025/llm_reasoning/realmath_a_continuous_benchmark_for_evaluating_language_models_on_research-level.md)
- [\[NeurIPS 2026\] LLMs Improving LLMs: Agentic Discovery for Test-Time Scaling](llms_improving_llms_agentic_discovery_for_test_time_scaling.md)
- [\[ICLR 2026\] FATE: A Formal Benchmark Series for Frontier Algebra of Multiple Difficulty Levels](../../ICLR2026/llm_reasoning/fate_a_formal_benchmark_series_for_frontier_algebra_of_multiple_difficulty_level.md)
- [\[NeurIPS 2026\] ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities in ECG Interpretation](ecg_reasoning_benchmark_a_benchmark_for_evaluating_clinical_reasoning_capabiliti.md)
- [\[NeurIPS 2026\] TTCS: Test-Time Curriculum Synthesis for Self-Evolving](ttcs_test-time_curriculum_synthesis_for_self-evolving.md)

</div>

<!-- RELATED:END -->
