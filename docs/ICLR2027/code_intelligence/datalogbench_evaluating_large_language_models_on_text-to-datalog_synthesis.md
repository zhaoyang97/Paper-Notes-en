---
title: >-
  [Paper Note] DatalogBench: Evaluating Large Language Models on Text-to-Datalog Synthesis
description: >-
  [ICLR 2027][Code Intelligence][Text-to-Datalog] Curates 136 Souffle text-to-Datalog synthesis tasks with mutation-validated held-out oracles, showing direct prompting peaks at 75.7% EX with compile-time failures while coding agents reach 86.8% EX yet still struggle on recursive semantics and predicate decomposition.
tags:
  - ICLR 2027
  - Code Intelligence
  - Text-to-Datalog
  - Program Synthesis
  - Declarative Logic Programming
date: 2026-12-19
content_hash: fdcf21737f789042
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/code_intelligence/datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/code_intelligence/datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis/) for clean math rendering, diagrams, and cross-venue search.

# DatalogBench: Evaluating Large Language Models on Text-to-Datalog Synthesis

**Conference**: ICLR 2027  
**arXiv**: [2609.37233](https://arxiv.org/abs/2609.37233)  
**OpenReview**: [https://openreview.net/forum?id=gQNIsKfOh5](https://openreview.net/forum?id=gQNIsKfOh5)  
**Code**: [https://github.com/ZJU-PL/DatalogBench](https://github.com/ZJU-PL/DatalogBench)  
**Area**: Code Intelligence  
**Keywords**: Text-to-Datalog, Program Synthesis, Declarative Logic Programming, Recursive Reasoning, Code Benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/code_intelligence/datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis/](https://en.papernotes.org/ICLR2027/code_intelligence/datalogbench_evaluating_large_language_models_on_text-to-datalog_synthesis/)  

## TL;DR
This paper introduces DatalogBench, a 136-task Soufflé text-to-Datalog synthesis benchmark with mutation-validated held-out execution oracles, evaluating six LLMs and two coding agents to show that direct prompting peaks at 75.7% exact match (dominated by undeclared auxiliary predicate compile errors) while coding agents reach 86.8% and nearly eliminate compile failures yet remain challenged by recursive semantics and decomposition.

## Background & Motivation
Datalog is a declarative logic programming language over function-free Horn clauses with least-fixed-point semantics, widely used in static program analysis (e.g., Doop, Soufflé, CodeFuse-Query), network verification, distributed systems, and large-scale graph analytics. Writing Datalog programs by hand is notoriously demanding because developers must simultaneously reason about recursion, relational joins, and stratified negation. Symbolic Datalog synthesizers (such as ALPS, ProSynth, EGS, and GenSynth) offer strong semantic guarantees on small programs, yet they require users to specify intent via input–output fact tables (positive and negative examples) alongside rule templates or language biases—a specification burden that often constitutes most of the work on the very tasks where synthesis is supposed to help.

Natural language paired with a relational schema provides a far more accessible interface, and LLMs make direct text-to-Datalog synthesis plausible (as already attempted inside code-localization agents like LogicLoc). However, synthesis reliability has never been systematically evaluated. Mainstream code-generation benchmarks (HumanEval, EvalPlus, SWE-bench) target imperative languages where buggy programs typically still run and test strength governs error detection, whereas text-to-SQL benchmarks (Spider, BIRD, Spider 2.0) rarely exercise recursive queries and do not slice performance by auxiliary-predicate invention.

Rigorously evaluating whether probabilistic language models can satisfy Datalog's strict logical semantics requires accounting for three language-specific properties: grading recursive programs by executing their least fixed point, omitting auxiliary predicates from specifications so predicate invention is genuinely tested, and separating static compile failures (typing, safety, stratification) from semantic errors. **Core idea: curate and normalize 136 cross-domain text-to-Datalog tasks from real Datalog artifacts, separate demonstration instances from mutation-validated held-out evaluation variants, and combine declaration-repair diagnostics with structural slicing to expose the exact boundaries of LLMs and coding agents on compilation well-formedness, recursive fixed points, and predicate decomposition.**

## Method

### Overall Architecture
DatalogBench formulates each text-to-Datalog task as a tuple $\tau_i = (q_i, \mathcal{R}_i^{\mathrm{in}}, \mathcal{R}_i^{\mathrm{out}}, d_i, \mathcal{D}_i, \mathcal{T}_i)$ comprising a natural-language question, input and output relation signatures, optional relation descriptions, a single demonstration instance (for few-shot prompting or iterative agent feedback), and a disjoint set of held-out evaluation variants. The pipeline combines a four-phase upstream benchmark construction workflow with a multi-mode downstream execution harness: 136 tasks and 251 held-out variants are curated from four public Datalog artifacts, validated via Soufflé execution and mutation analysis, and used to grade 24 direct-prompting LLM configurations plus two multi-turn coding agents on compile pass, exact match, and declaration-repaired exact match.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Four Public Datalog Artifacts<br/>Soufflé / EGS / GenSynth / CodeFuse-Query"] --> B["Four-Phase Benchmark Construction<br/>Collect → Normalize → Verify → Annotate"]
    B --> C["Held-Out Variants & Mutation Audit<br/>251 Held-Out Variants + 8 Mutation Operators"]
    C --> D["Evaluation Input<br/>Question + Signatures/Descriptions + Optional Demo"]
    D -->|Direct Prompting| E["24 LLM Direct-Generation Cells"]
    D -->|Multi-Turn Feedback| F["Coding Agent Loop<br/>Demo-Only Compile & Tuple-Diff Feedback"]
    E --> G["Soufflé 2.5 Held-Out Execution Grading<br/>Separate CP / EX & Declaration Repair EX†"]
    F --> G
```

### Key Designs

**1. Four-Phase Benchmark Construction: Eliminating Upstream Memorization and Ensuring Determinate Specifications**

Evaluating LLMs directly on raw open-source Datalog programs risks name-based memorization and ambiguous or non-standard specifications. The authors collect 287 candidate tasks from Soufflé, EGS, GenSynth, and CodeFuse-Query (translating its Gödel queries into Soufflé), sanitize out complex types (records/ADTs) and non-core extensions, consolidate duplicates, and audit specifications to retain 136 tasks across four reasoning domains: program analysis (47), graph analytics (33), formal reasoning (29), and knowledge discovery (27). Structurally, 78 reference programs are recursive (with strongly connected components up to 9 mutually recursive predicates), 59 invent auxiliary predicates, 34 use stratified negation, and 22 use aggregation.

Normalization renames relations and enforces a strict type discipline—preferring opaque `symbol` identifiers unless a task genuinely requires arithmetic, aggregation, or ordering (`number`)—while storing the JSON specification, standalone `.dl` reference program, and input–output variant directories separately. Oracle verification executes every reference under Soufflé within a 30-second bound and enforces CI checks for zero unreachable rules and zero orphan outputs. Finally, human authors write natural-language questions that explicitly name all output relations and use precise quantifiers while deliberately omitting all auxiliary predicates from the schema so models must invent decompositions themselves; 15 tasks requiring specialized domain vocabulary include concise knowledge notes that never hint at program structure.

**2. Held-Out Variants & Mutation Audit: Guarding Against Overfitting and Bounding Oracle Discrimination**

Execution-based grading on finite inputs can suffer from false positives—wrong programs agreeing with the reference on weak tests, or iterative agents overfitting a single feedback instance. DatalogBench strictly isolates the demonstration instance $\mathcal{D}_i$ from the held-out evaluation variants $\mathcal{T}_i$ (251 variants total, mean 1.85 and range 1–7 per task): prompts and coding agents may only inspect $\mathcal{D}_i$, and all scores are computed on $\mathcal{T}_i$ after the candidate program is frozen. Fact counts preserve a heavy tail (medians of 10 input and 5 output tuples vs. means of 82 and 1,517) so workloads like pointer analysis and large-graph reachability expose scaling and logic errors.

To quantify oracle discrimination, the benchmark runs mutation analysis over all 136 reference programs. Three primary operators (rule deletion, body-atom deletion, and join-variable rebinding) yield 1,521 compilable mutants, of which the held-out variants distinguish 1,440 (94.7% raw mutation score, +12.8 points over using only the first variant at 81.9%). Because those three operators guided variant selection, the authors apply five additional operators (negation removal, aggregate replacement, grouping change, comparison bound shift, and constant perturbation), distinguishing 693 of 800 compilable mutants (86.6%). Independently generating 499 new inputs for the 58 single-variant tasks and retesting all 3,434 accepted programs uncovers only 6 genuinely wrong programs (all from DeepSeek V4 Flash non-thinking), confirming that the main empirical conclusions are robust.

**3. Soufflé 2.5 Held-Out Execution Grading & Declaration Repair: Decoupling Dialect Mechanics from Logical Semantics**

Because Soufflé statically checks the entire program before execution, a single undeclared predicate, type clash, ungrounded variable, or stratification violation prevents a program from ever running. DatalogBench therefore separates Compile Pass (CP) from Exact Match (EX): letting $C_i = 1$ if task $i$'s candidate compiles and $M_i = 1$ if it matches the expected output on all $m_i$ held-out variants,

$$\mathrm{CP}(\mathcal{T})=\frac{1}{|\mathcal{T}|}\sum_{i\in\mathcal{T}}C_{i},\qquad \mathrm{EX}(\mathcal{T})=\frac{1}{|\mathcal{T}|}\sum_{i\in\mathcal{T}}M_{i}$$

Because Soufflé mandates explicit typed `.decl` statements for every invented auxiliary predicate—a dialect-specific requirement rather than a logical task property—the paper introduces a diagnostic metric, repaired exact match ($\mathrm{EX}^{\dagger}$). Without adding, removing, or altering any rule, the harness automatically infers missing auxiliary `.decl` lines from the argument types of schema relations binding each variable in the model's own rules, then recompiles and executes the program. Contrasting raw EX with $\mathrm{EX}^{\dagger}$ isolates how much accuracy is lost purely to omitted declarations versus flawed rule logic.

**4. Multi-Axis Evaluation Matrix & Structural Slicing: Isolating Prompting, Reasoning Modes, and Agent Loops**

The evaluation spans six LLMs from four providers—GPT 5.6 Sol, Claude Opus 5, Gemini 3.8 Flash, DeepSeek V4 Pro, and DeepSeek V4 Flash in thinking (FT) and non-thinking (FNT) modes—across 24 direct-prompting cells varying schema format (signatures only vs. signatures plus descriptions) and example presence (zero-shot vs. one input–output example), each run 3 times with task-level percentile bootstrap confidence intervals and two-sided sign-flip tests. Two coding agents—Codex CLI (with GPT 5.6 Sol) and Claude Code (with Claude Opus 5)—are evaluated under the signature-only, zero-example prompt for four interactive turns with local file and shell access, receiving compile errors or bounded tuple-diff samples on the demonstration instance only. Outcomes are further sliced by recursion and auxiliary-predicate usage, with stratified Mantel–Haenszel and logistic regression adjustments controlling for program complexity covariates.

## Key Experimental Results

### Main Results

Table 1 summarizes zero-shot direct prompting across all six LLMs (mean ± std over 3 runs) alongside four-turn coding agents (signature-only, no example):

| Model / Agent | Setting | CP (%) | EX (%) | EX† (%) | Note |
|---|---|---|---|---|---|
| GPT 5.6 Sol | Zero-shot · Signature | 74.3 ± 0.7 | 53.2 ± 1.5 | 59.8 | +6.6 pts from declaration repair |
| GPT 5.6 Sol | Zero-shot · Description | 75.5 ± 1.7 | 55.4 ± 2.1 | 61.3 | Marginal gain from descriptions |
| Claude Opus 5 | Zero-shot · Signature | 85.5 ± 1.1 | 64.2 ± 0.4 | 64.2 | Reaches best direct EX of 75.7% with 1 example |
| Claude Opus 5 | Zero-shot · Description | 83.8 ± 2.7 | 63.0 ± 2.4 | 63.0 | No extra gain from declaration repair |
| Gemini 3.8 Flash | Zero-shot · Signature | **87.5 ± 0.0** | **65.7 ± 1.1** | 69.9 | Highest zero-shot CP and signature EX |
| Gemini 3.8 Flash | Zero-shot · Description | **86.3 ± 0.4** | **67.2 ± 2.4** | 69.9 | Best overall zero-shot EX |
| DeepSeek V4 Pro | Zero-shot · Signature | 62.5 ± 2.2 | 45.6 ± 2.5 | 54.7 | +9.1 pts from declaration repair |
| DeepSeek V4 FT | Zero-shot · Signature | 60.0 ± 1.1 | 45.3 ± 2.6 | 57.1 | Thinking mode omits more `.decl` (+11.8 pts repaired) |
| DeepSeek V4 FNT | Zero-shot · Signature | 67.9 ± 2.2 | 43.4 ± 1.5 | 43.4 | Higher CP than FT but weaker semantics |
| Codex / GPT 5.6 Sol | Agent · 4-turn · Signature | **99.8 ± 0.4** | 83.1 ± 1.3 | — | +29.9 pts over matched Direct (84.6% at 8 turns) |
| CC / Claude Opus 5 | Agent · 4-turn · Signature | 99.3 ± 1.3 | **86.8 ± 2.2** | — | +22.5 pts over matched Direct (86.8% at 8 turns) |

For reference, symbolic example-based synthesizers evaluated under a protocol that favors them (learning directly from the first evaluation variant with declarations auto-supplied) reach at most 36.0% EX for EGS, 25.4% for GenSynth, and 8.1% for ProSynth.

### Ablation Study

Table 2 summarizes prompting ablations, structural slices (recursion and auxiliary predicates), and agent error-mode shifts:

| Analysis Dimension | Config / Task Slice | Key Metric Shift (EX) | Note |
|---|---|---|---|
| Prompting | +1 input–output example (Sig / Desc) | +6.9 / +5.7 pts | 95% CIs [3.1, 10.6] and [2.3, 9.1]; statistically significant |
| Prompting | Signatures → Natural-language descriptions | +1.4 pts | 95% CI [-0.1, 3.0], p = 0.0879; not significant |
| Declaration Repair | Pooled 24 Direct cells (EX → EX†) | +5.5 pts | Of 885 programs missing only `.decl`, 856 compile and 534 become exact |
| Structure (Direct) | Recursive (78) vs. Non-recursive (58) | 23.5%–51.3% vs. 67.8%–85.1% | Stratified gap remains -27.8 pts after complexity control |
| Structure (Direct) | Auxiliary pred. (59) vs. None (77) | 20.9%–53.1% vs. 60.2%–75.3% | Stratified gap remains -18.1 pts after complexity control |
| Combined (Agents) | Both recursive & auxiliary (47) vs. Neither (46) | Codex 68.8% vs. 97.8%; CC 74.5% vs. 97.1% | Agents narrow gaps but combined tasks remain far from saturated |
| Error Shift (Agents) | Compile fail / Compiled-wrong (tasks/run) | Codex: 35.0→0.3 / 28.7→22.7; CC: 19.7→0.3 / 29.0→17.0 | Compile failures nearly vanish; residual semantic errors concentrate in recursion (19.0/22.7 & 14.7/17.0) |

### Key Findings
- **Incomplete predicate invention dominates direct-prompting failures**: Across 9,792 direct evaluations, 27.2% fail to compile and 14.8% compile yet compute wrong relations. Of 2,665 compile failures, 53.7% stem from incomplete predicate invention (37.0% undeclared auxiliary predicates and 16.7% untypable rules defining them), followed by Soufflé dialect syntax errors (25.8%, such as head aggregates or using `not` instead of `!`), typing errors (12.8%), and safety/stratification violations (5.8%).
- **Examples outperform descriptions, and thinking mode trades declarations for decomposition**: Adding a single input–output example boosts EX by ~6 points on average, whereas relation descriptions add only an insignificant +1.4 points. DeepSeek V4 FT (thinking mode) barely beats FNT on raw EX, yet jumps +11.8 points under declaration repair (57.1% vs. 43.4%), indicating that reasoning tokens encourage auxiliary decomposition while more frequently omitting `.decl` boilerplate.
- **Single-instance execution feedback suffers from overfitting**: Of the candidates that Codex and CC declare exact on the demonstration instance (129.0 and 131.7 per run), held-out variants reject 16.7 and 15.0, validating the strict separation between feedback and scoring instances.
- **Models recognize recursion but misconstruct its semantics**: Parseable candidates on recursive tasks almost always include recursive cycles, meaning errors stem not from missing recursion altogether, but from faulty base cases, mis-bound inductive variables, unwarranted symmetry assumptions, or transposed built-in arguments (e.g., `contains(sub, str)`).

## Highlights & Insights
- **Clean separation of dialect boilerplate via `EX†`**: Inferring missing auxiliary `.decl` lines strictly from variable bindings without altering any rule cleanly decouples Soufflé syntax friction from genuine logical reasoning, revealing hidden decomposition differences across models.
- **Rigorous oracle self-auditing via mutation analysis**: Applying two tiers of 8 mutation operators (94.7% and 86.6% discrimination) alongside independent input generation on single-variant tasks sets a reusable methodological bar for execution-grounded synthesis benchmarks.
- **Actionable blueprint for neuro-symbolic division of labor**: Mechanical well-formedness failures (declarations, types, safety, stratification) can be eliminated almost completely by deterministic checks or compiler-in-the-loop feedback, freeing neural models and symbolic search to concentrate on the genuinely hard core—recursive fixed-point construction and auxiliary predicate decomposition—a paradigm directly transferable to SMT, proof assistants, and recursive SQL synthesis.

## Limitations & Future Work
- **Single Datalog dialect**: DatalogBench targets Soufflé 2.5 exclusively; transferability to other Datalog engines with different typing, negation, or aggregation semantics (such as DDlog, Flix, or Scallop) is not measured.
- **Bounded rather than complete oracle equivalence**: Execution on finite variants cannot prove semantic equivalence; although mutation scores are high, the eight operators do not cover every conceivable error, and the benchmark focuses on individual queries rather than industrial-scale analyses with hundreds of rules and millions of facts.
- **Coupled agent intervention and static specifications**: Coding agents receive both demonstration execution feedback and an interactive file/shell scaffold simultaneously without a feedback-only ablation, leaving their individual contributions unseparated; furthermore, all tasks use fixed specifications rather than evaluating interactive user clarification.

## Related Work & Insights
- **vs. Symbolic Datalog Synthesizers (ALPS, ProSynth, EGS, GenSynth, Möbius)**: Symbolic tools rely on input–output examples and language biases to guarantee soundness on small search spaces, whereas DatalogBench shifts to natural-language specifications, showing LLMs solve many tasks unreachable by example-driven search while still needing symbolic validation for soundness.
- **vs. Text-to-SQL Benchmarks (Spider, BIRD, Spider 2.0)**: Text-to-SQL emphasizes schema grounding, joins, and aggregations without dedicated recursion evaluations or auxiliary-predicate tracking; DatalogBench fills this gap by centering recursive fixed-point reasoning, stratified negation, and predicate invention.
- **vs. Imperative Code Benchmarks (HumanEval, EvalPlus, SWE-bench)**: Imperative code errors usually manifest at runtime and depend primarily on test-suite strength; DatalogBench adopts EvalPlus's insistence on audited oracles while explicitly separating static compilation failures from runtime semantic errors.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First systematic execution-grounded benchmark for text-to-Datalog synthesis, directly targeting recursion and predicate invention.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 6 LLMs, 24 prompting cells, 2 coding agents, 3 symbolic baselines, mutation audits, declaration repair, and complexity-controlled statistical tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous, transparent, and well-structured, with thorough contamination checks, failure case studies, and explicit caveats.
- Value: ⭐⭐⭐⭐⭐ Establishes a durable, reproducible benchmark and clear neuro-symbolic research agenda for declarative program synthesis.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Database Context Compression for Text-to-SQL on Real-World Large Databases](database_context_compression_for_text-to-sql_on_real-world_large_databases.md)
- [\[ACL 2025\] DynaCode: A Dynamic Complexity-Aware Code Benchmark for Evaluating Large Language Models in Code Generation](../../ACL2025/code_intelligence/dynacode_a_dynamic_complexity-aware_code_benchmark_for_evaluating_large_language.md)
- [\[ACL 2025\] Personality-Guided Code Generation Using Large Language Models](../../ACL2025/code_intelligence/personality_guided_code_gen.md)
- [\[ACL 2025\] CodeReviewQA: The Code Review Comprehension Assessment for Large Language Models](../../ACL2025/code_intelligence/codereviewqa_the_code_review_comprehension_assessment_for_large_language_models.md)
- [\[ICLR 2026\] CrossPL: Systematic Evaluation of Large Language Models for Cross Programming Language Interoperating Code Generation](../../ICLR2026/code_intelligence/crosspl_systematic_evaluation_of_large_language_models_for_cross_programming_lan.md)

</div>

<!-- RELATED:END -->
