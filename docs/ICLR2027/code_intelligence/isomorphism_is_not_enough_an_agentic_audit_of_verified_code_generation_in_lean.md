---
title: >-
  [Paper Note] Isomorphism Is Not Enough: An Agentic Audit of Verified Code Generation in Lean
description: >-
  [ICLR 2027][Code Intelligence][Verified Code Generation] Audits all 161 Lean 4 problems in Clever with three independent agentic stacks, uncovering 80 erroneous reference specs, 4 infeasible tasks, and structural flaws in single-reference isomorphism scoring while reaching up to 96.2% end-to-end success on sound premises.
tags:
  - ICLR 2027
  - Code Intelligence
  - Verified Code Generation
  - Lean 4
  - Autoformalization Evaluation
date: 2026-12-18
content_hash: fd9015810665a47e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/code_intelligence/isomorphism_is_not_enough_an_agentic_audit_of_verified_code_generation_in_lean/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/code_intelligence/isomorphism_is_not_enough_an_agentic_audit_of_verified_code_generation_in_lean/) for clean math rendering, diagrams, and cross-venue search.

# Isomorphism Is Not Enough: An Agentic Audit of Verified Code Generation in Lean

**Conference**: ICLR 2027  
**arXiv**: [2605.23772](https://arxiv.org/abs/2605.23772)  
**OpenReview**: [https://openreview.net/forum?id=vpeBqISgks](https://openreview.net/forum?id=vpeBqISgks)  
**Code**: [https://github.com/barabbs/IsomorphismNotEnough](https://github.com/barabbs/IsomorphismNotEnough)  
**Area**: Code Intelligence  
**Keywords**: verified code generation, Lean 4, agentic audit, autoformalization evaluation, isomorphism scoring  
**Web**: [https://en.papernotes.org/ICLR2027/code_intelligence/isomorphism_is_not_enough_an_agentic_audit_of_verified_code_generation_in_lean/](https://en.papernotes.org/ICLR2027/code_intelligence/isomorphism_is_not_enough_an_agentic_audit_of_verified_code_generation_in_lean/)  

## TL;DR
Using three independent agentic stacks (Claude Opus 4.6, GPT-5.4, and Kimi K2.5), this paper audits all 161 entries of the Clever Lean 4 verified code generation benchmark, uncovering arguably erroneous reference specifications in 80 entries, fixed-component infeasibilities in 4, and valid semantic divergences in 13, while showing that frontier agents already achieve up to 96.2% end-to-end success on sound premises and exposing fundamental limitations of single-reference isomorphism scoring.

## Background & Motivation
Interactive theorem provers built on type theory, such as Lean 4, Rocq, and Agda, offer machine-checked guarantees that counteract the logical hallucinations of large language models (LLMs). Recent agentic theorem-proving systems that combine planning, tool use, and compiler-feedback loops (such as Aristotle, Seed-Prover, and Numina-Lean-Agent) have achieved strong results on formalized mathematics benchmarks. Yet it remains unclear how well these gains transfer to verified code generation (vericoding), where models must handle executable programs, explicit preconditions and postconditions, and subtle edge cases under strict type-theoretic constraints. End-to-end Lean 4 benchmarks covering the full path from natural-language (NL) prose to formal specifications, implementations, and correctness proofs are scarce, with Clever and Verina being the primary representatives.

In Clever's original evaluation, few-shot and COPRA-based baselines reached an end-to-end ceiling of only 1/161 (0.62%), and even frontier agentic stacks pass at most 59/161 under Clever's native acceptance criterion. Preliminary experiments, however, revealed that strong agents frequently fail not because they cannot construct proofs, but because the benchmark's ground-truth specifications (`problem_spec`) or fixed components contain defects. The deeper tension lies in Clever's scoring mechanism: it validates a generated specification (`generated_spec`) solely by requiring a machine-checked isomorphism proof against a single human-authored reference. Although strict on paper, this single-reference isomorphism check silently assumes that the reference is bug-free and that the NL prompt admits only one defensible formal reading.

To separate benchmark defects from genuine prover limitations, this paper deploys three heterogeneous LLM agentic stacks as systematic auditors across Clever's entire pipeline and multiple prompt regimes. **Core idea: by running cross-model, cross-prompt, and cross-task consistency audits with machine-checked counterexamples, the paper disentangles benchmark bugs, legitimate interpretation mismatches, and actual proving failures, demonstrating that single-reference isomorphism both penalizes valid readings and accepts vacuous equivalences between unsatisfiable specifications.**

## Method

### Overall Architecture
The audit evaluates all 161 HumanEval-derived problems in Clever through a four-part experimental framework combining three independent agentic stacks, progressively structured prompting, a fine-grained diagnostic flag protocol, and dual-track implementation verification. Each stack (Claude Code + Opus 4.6, Codex CLI + GPT-5.4, and OpenHands + Kimi K2.5) operates inside an isolated temporary Lean v4.24.0 / Mathlib project equipped with `lean-lsp-mcp` (for LSP diagnostics and theorem search) and `lean4-skills` (providing the `/lean4:autoprove` multi-cycle proving routine). Every entry is evaluated at pass@1 across Clever's four native tasks (`spec_gen`, `spec_iso`, `impl_gen`, `proof_gen`) as well as custom chains that certify implementations against each stack's own generated specifications, yielding verified pass rates, a merged per-entry audit annotation, and structured error taxonomies.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Clever 161 Entries<br/>NL Spec + Reference + Tests"] --> B["Heterogeneous Agentic Stacks<br/>Claude / GPT-5.4 / Kimi + Lean LSP"]
    B --> C["Progressive Prompt Regimes<br/>Simple → Guided → Multiple"]
    C --> D["Structured Diagnostic Flag Protocol<br/>ok / fail / mismatch / issue"]
    D --> E["Dual-Track Verification & Cross-Audit<br/>Reference vs Generated Spec + Validation"]
    E --> F["Merged Annotation + Taxonomies<br/>+ Author Confirmation"]
```

### Key Designs

**1. Heterogeneous Agentic Stacks: isolating model bias under a unified Lean toolchain**

Relying on a single model to audit a benchmark makes it difficult to separate genuine dataset bugs from model-specific misunderstandings. The authors therefore deploy three stacks that share neither model weights nor agent frameworks: the vendor-hosted Claude Agent SDK (Opus 4.6) and Codex CLI (GPT-5.4), alongside the open-weight OpenHands SDK (Kimi K2.5) running on a local cluster. All three stacks share the exact same pinned Lean v4.24.0 and Mathlib environment, `lean-lsp-mcp` server, and `lean4-skills` commit, with a fresh agent session launched on a clean project copy per attempt.

Only minimal harness adaptations are introduced to account for framework differences. Because Codex CLI lacks user-defined slash commands, `/lean4:autoprove` is expanded into full prompt instructions while preserving native skill access. Because early Kimi runs occasionally altered fixed theorem signatures or dropped section delimiter tags, the OpenHands harness adds a three-part post-turn compliance check verifying tag integrity, immutability of fixed sections (and absence of added `axiom` declarations), and valid flag formatting, restoring tampered text and retrying up to three times on violations. To accommodate slower local inference, Kimi is given a 4-hour budget per attempt versus 1 hour for Claude and GPT-5.4.

**2. Progressive Prompt Regimes: separating prompt engineering from structural scoring limits**

Under the initial Simple prompt, which mirrors Clever's native setup by exposing only the NL docstring without example usages or test cases, all stacks produce compiling specifications for every problem yet pass isomorphism on far fewer entries. To test whether better instructions could close this gap, the authors introduce a Guided prompt whose general Lean 4 specification guidelines are distilled from Claude's Simple traces, manually stripped of problem-specific examples, paired with a standardized specification format, and supplemented with the benchmark's example usages and formal test cases.

When a wide gap between valid and accepted specifications still persists under Guided prompting, the authors run a third Multiple-specifications prompt on Claude across the 105 entries without a Guided `ok`. This regime asks the agent to enumerate "all and only" admissible readings (up to four candidates per entry) varying preconditions, edge cases, quantifier scope, and operational semantics. Even after generating 290 candidate specifications, only 11 additional entries (4 inside the sound subset) match the reference, confirming that the bottleneck is structural rather than prompt-induced.

**3. Structured Diagnostic Flag Protocol: distinguishing benchmark bugs, valid ambiguity, and model failures**

A binary compile-or-fail harness conflates buggy references, legitimate semantic disagreements, and genuine proving failures. Instead, each agent concludes its run by reporting a constrained status flag: `ok` (compiling without `sorry`), `fail` (incomplete or timed out), or `issue` (task impossible due to defects, backed by arguments or counterexamples). For `spec_iso`, the protocol explicitly splits `issue` into `mismatch` (two distinct yet defensible formal readings of the NL prose and tests) and `issue` (at least one specification contradicts the prose or tests).

Traces marked `issue` or `mismatch` undergo secondary attribution: `spec_iso` issues are assigned to `problem_spec`, `generated_spec`, or both; `proof_gen` issues are attributed to the specification, implementation, or fixed benchmark components; and `mismatch` entries are categorized by whether the generated specification is stronger, weaker, or incomparable relative to the reference. Every native task outcome is cross-checked against Clever's official harness, while generated-specification proofs are independently recompiled by the Lean typechecker to verify the absence of `sorry` and `axiom`.

**4. Dual-Track Verification & Cross-Audit: establishing sound subsets and independent consensus**

Evaluating implementations solely against `problem_spec` is distorted by the 80 flawed references: an overly strict or contradictory reference rejects valid code, whereas an under-constrained reference accepts buggy code. The authors therefore run `impl_gen` and `proof_gen` along two tracks—first against Clever's reference specifications, and second against each stack's own Simple and Guided generated specifications. Beyond measuring true end-to-end vericoding capability on sound premises, the second track catches subtle defects in generated specifications that `spec_iso` missed.

To anchor the audit rigorously, Claude's three specification runs are merged via deterministic rules (no valid spec $\to$ `fail`; any reference bug $\to$ `issue`; otherwise any accepted isomorphism $\to$ `ok`; remaining $\to$ `mismatch`) and manually inspected by the authors. GPT-5.4 and Kimi then serve as independent validators measured via unweighted Cohen's $\kappa$ and one-sided Fisher's exact tests. Crucially, the full per-entry audit covering all 80 flawed references, 4 infeasible fixed-component entries, and 13 mismatches was reviewed and accepted entry by entry by the Clever authors, establishing three verified sound subsets: $C_{\mathrm{spec}}$ (80 entries with sound references and helpers), $C_{\mathrm{gt}}$ (78 entries further excluding fixed-component infeasible entries 32 and 123), and $C_{\mathrm{gen}}$ (157 entries excluding only the 4 fixed-component defects).

### A Worked Example
Problem 32 (finding a real root of an odd-degree polynomial given its coefficient list) illustrates how fixed benchmark constraints and single-reference isomorphism compound to distort evaluation. To work around the non-computability of Lean's `Real` type, Clever's fixed function signature forces the implementation to return a rational number (`Rat`). However, odd-degree polynomials such as $x^3 + 2$ have real roots but no rational roots, making exact root-finding mathematically impossible under the imposed signature.

Because neither the NL description nor the examples mention approximation or an error tolerance, every agentic stack faithfully generates an exact-root specification during `spec_gen`. The reference specification, by contrast, silently relaxes the problem to finding an approximate root within a fixed tolerance. Consequently, every `spec_iso` attempt fails isomorphism and flags either `mismatch` or an `issue` in the generated specification. Downstream in `proof_gen`, even the original reference implementation fails because it relies on Newton–Raphson iteration, which lacks global convergence and can enter cycles; in preliminary experiments, Claude Code diagnosed this flaw and replaced it with a bisection solver initialized from the Cauchy root bound with adaptive fuel scaled to coefficient bit-width.

## Key Experimental Results

### Main Results
Table 1 summarizes specification certification (`spec_iso`) at pass@1 across all three stacks. **Valid** counts generated specifications judged admissible readings of the NL description (`ok`, `mismatch`, or `issue` solely in `problem_spec`), whereas **Accepted** requires a machine-checked isomorphism to `problem_spec` (Clever's native metric).

| Stack | Prompt | Valid (/161) | Valid ($C_{\mathrm{spec}}$ /80) | Accepted (/161) | Accepted ($C_{\mathrm{spec}}$ /80) |
|-------|--------|--------------|-------------------------------|-----------------|----------------------------------|
| Claude Code + Opus 4.6 | Simple | 147 (91.3%) | 70 (87.5%) | 59 (36.6%) | 58 (72.5%) |
| Claude Code + Opus 4.6 | Guided | 157 (97.5%) | 76 (95.0%) | 56 (34.8%) | 56 (70.0%) |
| Claude Code + Opus 4.6 | Any (S+G+M) | 159 (98.8%) | 78 (97.5%) | 67 (41.6%) | 65 (81.3%) |
| Codex CLI + GPT-5.4 | Simple | 136 (84.5%) | 65 (81.3%) | 49 (30.4%) | 48 (60.0%) |
| Codex CLI + GPT-5.4 | Guided | 140 (87.0%) | 67 (83.8%) | 56 (34.8%) | 55 (68.8%) |
| Codex CLI + GPT-5.4 | Any (S+G) | 150 (93.2%) | 73 (91.3%) | 60 (37.3%) | 58 (72.5%) |
| OpenHands + Kimi K2.5 | Simple | 121 (75.2%) | 52 (65.0%) | 34 (21.1%) | 33 (41.3%) |
| OpenHands + Kimi K2.5 | Guided | 123 (76.4%) | 57 (71.3%) | 42 (26.1%) | 41 (51.3%) |
| OpenHands + Kimi K2.5 | Any (S+G) | 140 (87.0%) | 63 (78.8%) | 46 (28.6%) | 44 (55.0%) |
| Union (any stack) | Any | 160 (99.4%) | 79 (98.8%) | 73 (45.3%) | 68 (85.0%) |

Table 2 reports implementation certification (`proof_gen`) and end-to-end success against both reference specifications (Clever's original evaluation reached 1/161 end-to-end under a 600s budget with earlier models and tooling) and each stack's own generated specifications (union over Simple and Guided chains).

| Target Spec | Stack | Certified (/161) | Certified (Sound Subset) | End-to-End Valid (Sound Subset) | End-to-End Accepted (/161) |
|-------------|-------|------------------|--------------------------|---------------------------------|----------------------------|
| Reference ($C_{\mathrm{gt}}$ /78) | Claude Code + Opus 4.6 | 104 (64.6%) | 70 (89.7%) | 67 (85.9%) | 55 (34.2%) / 59 w/ M |
| Reference ($C_{\mathrm{gt}}$ /78) | Codex CLI + GPT-5.4 | 105 (65.2%) | 72 (92.3%) | 68 (87.2%) | 56 (34.8%) |
| Reference ($C_{\mathrm{gt}}$ /78) | OpenHands + Kimi K2.5 | 77 (47.8%) | 53 (67.9%) | 44 (56.4%) | 35 (21.7%) |
| Reference ($C_{\mathrm{gt}}$ /78) | Union (any stack) | 109 (67.7%) | 74 (94.9%) | 73 (93.6%) | 63 (39.1%) |
| Generated ($C_{\mathrm{gen}}$ /157) | Claude Code + Opus 4.6 (Any) | 154 (95.7%) | 154 (98.1%) | 151 (96.2%) | 60 (37.3%) |
| Generated ($C_{\mathrm{gen}}$ /157) | Codex CLI + GPT-5.4 (Any) | 155 (96.3%) | 153 (97.5%) | 142 (90.4%) | 57 (35.4%) |
| Generated ($C_{\mathrm{gen}}$ /157) | OpenHands + Kimi K2.5 (Any) | 140 (87.0%) | 140 (89.2%) | 118 (75.2%) | 38 (23.6%) |
| Generated ($C_{\mathrm{gen}}$ /157) | Union (any stack) | 158 (98.1%) | 156 (99.4%) | 155 (98.7%) | 65 (40.4%) |

### Ablation Study
The table below consolidates cross-prompt stability, cross-prover consensus, pre-cutoff contamination control, and the breakdown of the 80 erroneous ground-truth specifications (Tables 6, 8, 10, and Appendix G).

| Analysis Dimension | Config / Error Category | Key Metric | Note |
|--------------------|-------------------------|------------|------|
| Cross-prompt stability (Simple vs. Guided) | Claude / GPT-5.4 / Kimi | Cohen's $\kappa$: 0.73 / 0.81 / 0.55 | Reference-bug verdicts remain consistent across prompts; Claude flags 73/81 in $\ge 2$ runs |
| Cross-prover replication (81 flawed entries) | GPT-5.4 / Kimi / Union | Sensitivity: 76/81, 62/81, 77/81 (95.1%) | Union $\kappa=0.85$ vs. merged annotation (Fisher $p=3.4\times 10^{-31}$); only 8 FPs, mostly on mismatches |
| Pre-cutoff control (16-entry random pilot) | GPT-5.1 (cutoff Sep 2024) | 7/9 flawed references flagged ($\kappa=0.75$) | 0 false positives ($p=0.003$), showing bug discovery does not rely on contamination |
| Reference errors: Lean-encoding pitfalls | 48 / 80 entries | Conjunct-as-guard (15), precedence bugs (12), invalid-domain $\forall$ (7), etc. | Accounts for 60% of flawed references, e.g., $(P \land Q)$ written instead of $(P \to Q)$ |
| Reference errors: semantic errors | 34 / 80 entries | Wrong semantics (21), missing/over-restrictive constraints (10), missing edge cases (4) | 5 entries exhibit two error types; mirrors the opposite profile of LLM-generated specs |

### Key Findings
- **Clever is largely saturated and no longer separates frontier stacks**: Although native end-to-end scores appear low (35–59/161), on sound premises Claude and GPT-5.4 certify 89.7% and 92.3% of reference specifications (within two entries of each other) and achieve 96.2% and 90.4% end-to-end valid success against their own specifications. Most remaining failures reflect benchmark defects rather than prover limits.
- **Guidance and candidate enumeration fail to close the Valid-to-Accepted gap**: Guided prompting cut Claude's own-specification bugs fivefold (from 10 to 2) and boosted Valid specifications from 91.3% to 97.5%, yet Accepted specifications dipped from 59 to 56 as mismatches rose from 22 to 31. Even generating 290 candidate specifications across 105 unsolved entries recovered only 4 additional matches in $C_{\mathrm{spec}}$ (61 to 65), confirming the fragility of single-reference isomorphism.
- **Implementation proofs alone surface only half of reference bugs**: During `proof_gen`, the three stacks raised reference-bug flags on 44, 41, and 39 entries, while successfully certifying implementations against 34, 33, and 24 flawed references—particularly when bugs weakened the specification (e.g., missing constraints or vacuous disjuncts). Specification-level comparison (`spec_iso`) is therefore far more effective at exposing benchmark flaws.
- **Global isomorphism theorems admit vacuous equivalences**: Clever's isomorphism statement has the form $\forall f.\,(\forall x.\,P(f,x)) \leftrightarrow (\forall x.\,Q(f,x))$, which holds trivially whenever both $P$ and $Q$ are unsatisfiable for some input. Claude proved two such vacuous isomorphisms on flawed entries 67 and 160, showing that passing the isomorphism check alone does not guarantee specification validity.
- **Model inference, not Lean tooling, dominates compute cost**: Median proving wall-clock times are 6.7 min for Claude and 5.6 min for GPT-5.4, with Lean compilation and LSP queries taking only 20% of wall-clock time; Claude's median cost is \$0.25 per formalization attempt and \$1.17 per proving attempt (mean \$2.26, timeouts around \$11). Kimi's local serving averaged 26.6 s/turn over more turns, leading to a 47 min median proving time.

## Highlights & Insights
- **Agentic provers as high-recall semantic auditors**: Prior automated checks using property-based testing flagged only 18 defective Clever entries (Feng et al., 2026) and 10 counterexamples via quickcheck (Goedel-Code-Prover). Deploying heterogeneous agentic provers with Lean LSP raised confirmed reference defects to 80 entries—all independently accepted by the benchmark authors.
- **Complementary error profiles between humans and LLMs**: Human-authored references fail predominantly on Lean-encoding pitfalls (48/80 entries: conjunct-as-guard, operator precedence, `Nat` subtraction truncation), whereas LLM-generated specifications almost never commit syntactic encoding errors and instead fail semantically by omitting constraints. This contrast motivates hybrid benchmark authoring combining LLM drafting, automated linting/PBT, and human review.
- **Pinpointing the intent-formalization and vacuity flaws of isomorphism scoring**: Beyond documenting legitimate NL ambiguity (73 of 142 mismatch assignments concern input-domain boundaries), the authors expose the vacuous-equivalence loophole in universally quantified isomorphism theorems and propose concrete fixes: pointwise equivalence statements or requiring a certified witness implementation for each specification.
- **Actionable checklist for next-generation verification benchmarks**: The 12-class specification error taxonomy and 9-class mismatch taxonomy double as a concrete repair list for Clever and a reusable pre-release linting checklist transferable to Lean, Dafny, and Verus benchmarks such as Verina, VeriBench, and AlgoVeri.

## Limitations & Future Work
- **Residual subjectivity in Valid specification scoring**: While all 80 reference defects, 4 fixed-component failures, and 13 mismatches were verified by the Clever authors, the validity of individual generated specifications still relies on agent diagnoses and author inspection centered on Claude's traces rather than exhaustive manual review of every GPT-5.4 and Kimi run.
- **Training-data contamination cannot be ruled out completely**: Clever's repository has been public since February 2025, predating the three main models. Although the pre-cutoff GPT-5.1 control reproduced reference-bug detection (7/9 flawed entries, 0 FPs) and memorization would work against rejecting flawed references, exposure may still inflate absolute accepted and certified counts.
- **Asymmetric experimental budgets across stacks**: The Multiple-specifications prompt was evaluated only on Claude, and Kimi operated with a 4-hour timeout and an extra compliance-retry loop compared to the 1-hour API stacks, making fine-grained cross-stack rankings less informative than aggregate trends.
- **Directions for future vericoding benchmarks**: Next-generation benchmarks should integrate authoring-time specification linting (PBT plus agentic judges), iterative disambiguation before scoring, multi-evaluator protocols that rule out vacuous equivalences, and harder repository-level or multi-function verification tasks beyond HumanEval-scale single functions.

## Related Work & Insights
- **vs Clever (Thakur et al., 2025)**: Clever introduced machine-checked isomorphism for end-to-end Lean 4 vericoding but reported a 1/161 ceiling with earlier tooling; this audit evaluates all 161 entries with modern agentic stacks, uncovers flaws in half of the reference specs, shows saturation on sound premises, and directly informs Clever's next release.
- **vs Verina (Ye et al., 2025)**: Verina also spans the full Lean 4 vericoding pipeline but grades specifications primarily via LLM-based soundness/completeness checks and test/PBT suites; Appendix A's preliminary audit likewise uncovered 6 defects in Verina, highlighting that Clever's strict isomorphism is stronger in principle yet more brittle when references are buggy or prose is ambiguous.
- **vs Goedel-Code-Prover (Li et al., 2026) & Feng et al. (2026)**: Those works evaluated partial Clever pipelines and flagged 10 and 18 defective entries via quickcheck and specification-level PBT; this paper scales auditing to the full four-task pipeline, uncovers 80 flawed references and 4 infeasible entries, and diagnoses the structural breakdown of isomorphism scoring.
- **vs Aristotle (Achim et al., 2025) & Kimina-Prover (Wang et al., 2025)**: Preliminary experiments (Appendix A) show that general-purpose tool-using agents with compiler feedback (Claude Code, Numina-Lean-Agent) match or outperform specialized Monte Carlo graph search (Aristotle) and substantially beat one-shot whole-proof models (Kimina-Prover) on program verification.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Repurposing heterogeneous agentic provers to systematically audit a formal verification benchmark and exposing both the ambiguity and vacuity flaws of isomorphism scoring is a sharp, well-targeted methodological contribution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers all 161 entries across three independent stacks, progressive prompts, dual-track implementation verification, rigorous inter-stack statistics, a pre-cutoff contamination control, and entry-by-entry author confirmation.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp, disciplined prose that keeps the main text focused on high-level insights while organizing full per-entry tables, taxonomies, and resource analyses cleanly in the appendices.
- Value: ⭐⭐⭐⭐⭐ Delivers an immediate, author-accepted repair list for Clever alongside concrete, transferable evaluation principles for the next generation of formal code generation benchmarks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] P$^{3}$: Joint Program-and-Proof Planning for Verified Code Generation](../../NeurIPS2026/code_intelligence/p3_joint_program-and-proof_planning_for_verified_code_generation.md)
- [\[ACL 2026\] FormalScience: Scalable Human-in-the-Loop Autoformalisation of Science with Agentic Code Generation in Lean](../../ACL2026/code_intelligence/formalscience_scalable_human-in-the-loop_autoformalisation_of_science_with_agent.md)
- [\[ACL 2026\] Discover and Prove: An Open-source Agentic Framework for Hard Mode Automated Theorem Proving in Lean 4](../../ACL2026/code_intelligence/discover_and_prove_an_open-source_agentic_framework_for_hard_mode_automated_theo.md)
- [\[ICML 2026\] AlgoVeri: An Aligned Benchmark for Verified Code Generation on Classical Algorithms](../../ICML2026/code_intelligence/algoveri_an_aligned_benchmark_for_verified_code_generation_on_classical_algorith.md)
- [\[ICLR 2027\] DuoDiscover: Code Optimization by Discovering What to Optimize and How to Evaluate](duodiscover_code_optimization_by_discovering_what_to_optimize_and_how_to_evaluat.md)

</div>

<!-- RELATED:END -->
