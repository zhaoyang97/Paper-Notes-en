---
title: >-
  [Paper Note] Aligning Faithfulness for Theory-Scale Autoformalization
description: >-
  [ICLR 2027][LLM Reasoning][Autoformalization] Reformulates theory-scale faithfulness evaluation as context-aware phrase-level align-then-label with FaithAlign and FaithAlign-Gap benchmarks, showing top LLMs reach only 47.8% defect F1 and 28.2% undecidable-item recognition.
tags:
  - ICLR 2027
  - LLM Reasoning
  - Autoformalization
  - Faithfulness Evaluation
  - Lean 4
date: 2026-12-19
content_hash: 3c503c3fd881233b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_reasoning/aligning_faithfulness_for_theory-scale_autoformalization/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_reasoning/aligning_faithfulness_for_theory-scale_autoformalization/) for clean math rendering, diagrams, and cross-venue search.

# Aligning Faithfulness for Theory-Scale Autoformalization

**Conference**: ICLR 2027  
**arXiv**: [2610.18498](https://arxiv.org/abs/2610.18498)  
**OpenReview**: [https://openreview.net/forum?id=dLw1nYoV9l](https://openreview.net/forum?id=dLw1nYoV9l)  
**Area**: Reasoning  
**Keywords**: Autoformalization, Faithfulness Evaluation, Phrase-Level Alignment, Lean 4, Underspecification Recognition  
**Web**: [https://en.papernotes.org/ICLR2027/llm_reasoning/aligning_faithfulness_for_theory-scale_autoformalization/](https://en.papernotes.org/ICLR2027/llm_reasoning/aligning_faithfulness_for_theory-scale_autoformalization/)  

## TL;DR
This paper reformulates theory-scale autoformalization faithfulness evaluation as a context-aware align-then-label task, introduces FaithAlign (460 full-context items, 4,982 annotated phrase-level links) and FaithAlign-Gap (146 context-omitted items), and shows across 8 frontier models that the strongest model (GPT-6 Astra) achieves only 47.8% defect F1, 4.5% all-defects recall on multi-defect items, and 28.2% undecidable-item recognition.

## Background & Motivation
Autoformalization (AF) translates informal mathematical writing into formal statements and definitions verifiable by proof assistants such as Lean, yet passing compilation is far from sufficient—formalizations must preserve the source semantics, a property known as faithfulness. In realistic theory-scale formalization, a target theorem or definition draws its meaning from earlier textbook definitions, notational conventions, standing hypotheses, and referenced formal library declarations (e.g., Mathlib). A formalization that appears reasonable in isolation can subtly narrow a scalar field (such as restricting a vector space over $\mathbb{R}$ or $\mathbb{C}$ to $\mathbb{C}$ alone) or drop a standing assumption, triggering cascading failures across downstream theorems in the dependency graph.

Existing faithfulness evaluators—including FormalAlign, MA-Align, AriaScorer, and FormalRx—largely operate at the statement level and output a scalar score or binary verdict. Such coarse judgments neither reveal how individual informal and formal expressions correspond under surrounding context nor verify whether every defect has been localized. More fundamentally, binary labels cannot represent underspecified inputs: when missing context leaves multiple mathematically reasonable interpretations that yield opposite faithfulness outcomes, forcing a definite verdict commits to an unstated assumption unsupported by the supplied material.

To address both fine-grained localization and underspecification recognition, the authors argue that faithfulness judgments should be grounded in explicit context and decomposed into traceable phrase-level correspondences. **Core idea: formulate theory-scale faithfulness evaluation as a context-aware align-then-label problem—given informal and formal targets alongside source context, formal dependencies, and explicit implicit assumptions, evaluators must align phrase-level regions (including one-sided omissions or additions) and assign faithful, unfaithful, or undecidable labels from which item verdicts are derived, backed by the FaithAlign and FaithAlign-Gap benchmarks.**

## Method

### Overall Architecture
The paper builds an end-to-end evaluation framework spanning task formulation, dual benchmark construction, and fine-grained overlap-weighted scoring. Each item bundles an informal target, informal context, implicit assumptions, a Lean target, and Lean dependencies into a structured document packet; the evaluator uses exact text-search and JSON-validation tools to output a set of labeled phrase-level links (findings), from which the whole-item verdict is deterministically inferred and scored via label-blind one-to-one matching.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Five-Component Input<br/>NL/Lean Targets + Context + Assumptions"] --> B["Context-Aware Align-Then-Label Formulation<br/>Phrase-Level Links (Incl. One-Sided) & 3-Way Labels"]
    B --> C["FaithAlign & FaithAlign-Gap Benchmarks<br/>460 Full-Context + 146 Gap Items & Opposite-Verdict Triplets"]
    C --> D["Label-Blind One-to-One Matching & Stratified Scoring<br/>Geometric-Mean Dice Weights + Defect/Joint/ND F1"]
    D --> E["Fine-Grained Diagnostics & Verdict Inference<br/>All-Defects Rate / Context Alignment / Underspecification"]
```

### Key Designs

**1. Context-Aware Align-Then-Label Formulation: Decomposing Whole-Item Verdicts into Traceable Links and Three-Way Labels**

To overcome the inability of binary statement-level metrics to localize multiple defects or flag underspecified inputs, each item is represented as a five-tuple $x = (T_N, C_N, I, T_F, C_F)$, where $T_N$ and $T_F$ are the informal and Lean formal targets, $C_N$ quotes relevant definitions, notation, and standing assumptions from the source text, $C_F$ collects referenced formal declarations (e.g., Mathlib definitions), and $I$ explicitly specifies implicit assumptions needed to fix a single reading when the source leaves an interpretive choice open. Rather than emitting a single label, the evaluator outputs a set of findings, each pairing a link $a = (\sigma, \tau)$ with a faithfulness label $\ell \in \{1, 0, \bot\}$.

Each nonempty endpoint region may combine multiple disjoint character spans drawn from a single document role (target, context, or assumption), and either endpoint—though not both—may be empty: $(\sigma, \varnothing)$ captures informal conditions missing from Lean or benign commentary that need not be formalized, whereas $(\varnothing, \tau)$ captures extraneous formal restrictions or acceptable auxiliary structure. Links are categorized by endpoint role into target, context, and implicit links, and labeled faithful ($1$), unfaithful ($0$), or undecidable ($\bot$). The whole-item verdict is deterministically inferred from the finding set: unfaithful if any finding is unfaithful, otherwise undecidable if any finding is undecidable, and faithful otherwise—ensuring every verdict is traceable while allowing an established defect to decide an item even when another part is underspecified.

**2. FaithAlign & FaithAlign-Gap Benchmarks: Multi-Source Theory Dependencies and Opposite-Verdict Triplets**

To evaluate models across heterogeneous formalization styles, the authors draw target pairs from five sources—ProofNet-Verified, LCS-Bench, MA-Align, and LeanEuclid plus Pistis (reported jointly as LeanEuclid–Pistis)—and manually curate textbook contexts, formal dependencies, and fine-grained alignments with four graduate-level Lean and mathematics experts over roughly eight person-months. Annotation proceeds in three stages (broad region alignment, narrowing unfaithful spans to isolate the exact discrepancy, and attaching supporting contexts and assumptions), followed by a second expert's full review of every item (retaining 81.9% labeled link overlap and 93.5% span overlap with initial drafts). The resulting FaithAlign benchmark contains 460 full-context items (164 faithful, 296 unfaithful) and 4,982 annotated links (4,232 faithful, 750 unfaithful), ranging from 2 to 34 links per item, with 25.5% involving context or implicit assumptions.

To test whether evaluators recognize when missing information prevents a definite judgment, the companion benchmark FaithAlign-Gap keeps $(T_N, T_F, C_F)$ for 146 items while withholding $C_N$ and $I$. It pairs 85 undecidable items with 61 decidable controls (12 faithful, 49 unfaithful) that remain unambiguous under standard mathematical conventions, preventing trivial abstention strategies. Crucially, for every one of the 85 undecidable items, the authors construct an opposite-verdict full-context counterpart by supplying an alternative $C_N$ or $I$, forming triplets (original full-context, opposite-verdict full-context, and context-omitted) that cleanly separate mathematical misunderstanding from failure to notice missing context.

**3. Label-Blind One-to-One Matching & Stratified Scoring: Isolating Localization, Overmerging, and Labeling Errors**

Fine-grained alignment evaluation must discourage overly broad spans while keeping correctly localized but mislabeled links matched for diagnostic clarity. After trimming non-mathematical boilerplate (`import`, scope commands, theorem title prefixes, and `sorry` placeholders—leaving 4,768 full-context and 1,443 Gap reference links), endpoint similarity is computed via character-set Dice overlap (with empty-to-empty overlap defined as 1), and each eligible predicted-reference link pair receives a geometric-mean weight:

$$w(\widehat{y}, y) = \sqrt{D(\widehat{\sigma}, \sigma)\, D(\widehat{\tau}, \tau)}$$

Within each item, predicted and reference links are matched one-to-one by maximizing total overlap weight via exact linear assignment (`linear_sum_assignment`) while ignoring labels. Credits are then summed across items for matching labels to compute Joint F1 ($S=\{0,1,\bot\}$), Defect F1 ($S=\{0\}$), and Undecidable-Link F1 ($S=\{\bot\}$), alongside a stricter Defect F1@0.5 requiring at least 50% character precision and recall at every nonempty endpoint. Complemented by item-level All-Defects rate, prediction splitting, reference grouping, and selected-region counterpart identification, the protocol dissects failures into unmatched omissions, overmerged spans, disconnected endpoints, and label errors.

### A Worked Example
Consider the isosceles triangle theorem from LeanEuclid–Pistis (Proposition 1.05): the informal target $T_N$ proves base-angle equality for an isosceles triangle with $AB = AC$, while the Lean target $T_F$ encodes the hypothesis as `|(a b)| = |(a c)|`. Under the inclusive assumption $I^{\mathrm{F}}$ ("isosceles means at least two equal sides, including equilateral triangles"), the formalization is faithful, and GPT-6 Astra predicts faithful across all three runs (F, F, F). Under Euclid's exclusive convention $I^{\mathrm{U}}$ ("exactly two equal sides, excluding equilateral triangles"), the formalization omits the third-side inequality and is unfaithful, and Astra again gets all three runs right (U, U, U). Yet in FaithAlign-Gap where both $C_N$ and $I$ are withheld—making the item genuinely undecidable (ND)—Astra commits to a definite faithful verdict in all three runs (F, F, F), illustrating how models silently inject a default convention rather than recognizing underspecification.

## Key Experimental Results

### Main Results
Eight frontier models are evaluated via Amazon Bedrock (32,768-token output limit, three repetitions per main task, equipped with `find_text` and `validate_answer` tools that provide no mathematical correctness feedback). The table below summarizes full-context alignment on FaithAlign (460 items) and context-omitted alignment on FaithAlign-Gap (146 items, 85 undecidable):

| Model | Full-Context Defect F1 (%) | Full-Context Joint F1 (%) | All-Defects pass@3 (%) | Gap ND-Link F1 (%) | Gap ND-Item Recognized (%) | Paired Full-Context Correct (%) |
|-------|----------------------------|---------------------------|------------------------|--------------------|----------------------------|---------------------------------|
| GPT-6 Astra | **47.8 ± 0.5** | **47.6 ± 0.4** | 37.8 | **17.4 ± 0.1** | **28.2 ± 2.0** | **96.9 ± 0.7** |
| GPT-5.6 Sol | 42.7 ± 1.1 | 45.5 ± 0.1 | 39.5 | 11.5 ± 0.6 | 16.5 ± 1.2 | 93.7 ± 1.8 |
| Kimi K3 | 38.7 ± 2.3 | 44.1 ± 0.8 | **40.2** | 5.9 ± 0.6 | 8.6 ± 0.7 | 94.9 ± 1.4 |
| Opus 5 | 31.9 ± 0.2 | 44.6 ± 0.3 | 27.7 | 1.7 ± 0.8 | 2.4 ± 2.0 | 94.9 ± 0.7 |
| Opus 4.8 | 26.4 ± 0.5 | 44.3 ± 0.1 | 23.3 | 0.4 ± 0.5 | 1.6 ± 0.7 | 91.4 ± 0.7 |
| DeepSeek V3.2 | 18.7 ± 0.7 | 28.4 ± 0.6 | 20.6 | 4.3 ± 0.9 | 25.9 ± 5.1 | 63.1 ± 5.8 |
| GLM-5 | 13.5 ± 0.9 | 28.6 ± 0.4 | 18.6 | 2.9 ± 0.6 | 14.5 ± 0.7 | 65.1 ± 2.4 |
| MiniMax M2.5 | 7.1 ± 0.7 | 12.4 ± 0.2 | 12.2 | 0.3 ± 0.2 | 1.6 ± 0.7 | 82.4 ± 4.1 |

### Ablation Study
To isolate whether low scores stem from wrong labels, coarse alignment granularity, or genuine localization misses, the authors run oracle-label, relaxed-matching, and fixed-anchor diagnostic ablations on full-context alignment:

| Diagnostic Protocol / Config | GPT-6 Astra | GPT-5.6 Sol | Opus 5 | Kimi K3 | Note |
|------------------------------|-------------|-------------|--------|---------|------|
| Standard One-to-One (Defect / Joint F1) | 47.8% / 47.6% | 42.7% / 45.5% | 31.9% / 44.6% | 38.7% / 44.1% | Primary scoring protocol |
| Label-Oracle Joint F1 | 50.5% (+2.9) | 49.2% (+3.7) | 49.6% (+5.0) | 48.3% (+4.2) | Fixing all matched labels adds only +4.2 pp on average |
| Prediction Splitting (Defect / Joint F1) | 49.6% / 50.4% | 45.9% / 49.1% | 33.1% / 48.2% | 41.0% / 47.5% | Allowing multiple predictions per reference yields modest gains |
| Reference Grouping (Defect / Joint F1) | 55.8% / 67.5% | 49.3% / 63.7% | 35.7% / 56.5% | 45.1% / 60.5% | Allowing coarse predictions lifts Joint F1, but Defect F1 stays low |
| Selected-Region: Informal Anchor (Defect / Joint F1) | 52.2% / 69.3% | 45.6% / 66.4% | 41.6% / 67.8% | 33.2% / 64.8% | Only 24.7% of anchors recover exact counterpart sets across models |
| Selected-Region: Formal Anchor (Defect / Joint F1) | 56.9% / 69.0% | 45.6% / 65.3% | 46.8% / 67.1% | 38.5% / 62.5% | Reverse Lean-to-NL lookup still misses many counterparts |

### Key Findings
- **High whole-item verdict accuracy conceals severe multi-defect misses**: GPT-6 Astra achieves 93.1% balanced whole-item verdict accuracy, yet identifies every defect in only 34.3% of defective items—and just 4.5% of items with two or more defects. On two-defect items, Astra finds exactly one defect 68% of the time (versus 48% expected under independent detection at the same per-defect rate), indicating premature stopping once a single error is spotted.
- **Missing alignments—not mislabeling—drive most lost credit**: Roughly 60% of annotated links go unmatched on average (55.2% for Astra), and 64.0% of defects are never identified in any of three repetitions. Even with a label oracle on matched links, Joint F1 rises by only 4.2 percentage points on average. Among unmatched links, about one-third are overmerged into overly broad predictions (40.8% for Astra, 45.0% for GPT-5.6 Sol), while the rest miss one or both endpoints or leave them disconnected.
- **Contextual and formal dependencies remain a major blind spot**: Across all models, context links score 15.7 percentage points below overall Joint F1, and 74.9% of contextual defects are never aligned (68.6% for Astra). Defects involving formal context $C_F$ are especially neglected, with 94.1% remaining unaligned even though the Lean declarations are explicitly provided in the prompt.
- **Models understand both interpretations yet fail to abstain when context is missing**: On the 85 triplets, GPT-6 Astra judges the faithful and unfaithful full-context versions correctly at 96.9% and 100.0%, respectively, yet recognizes only 28.2% of the corresponding Gap items as undecidable (committing to faithful on 25.5% and unfaithful on 46.3%). For 52 of the 85 triplets, Astra gets both full-context versions right in all three runs yet outputs a definite verdict in every Gap run, proving the bottleneck is underspecification recognition rather than mathematical comprehension.

## Highlights & Insights
- **Auditable phrase-level alignment turns faithfulness checking into structured evidence**: Allowing one-sided empty endpoints, multi-span disjoint regions, and explicit context/assumption roles decomposes semantic equivalence into verifiable correspondences, exposing multi-defect blind spots hidden by scalar metrics and supplying actionable localization for repair loops.
- **Opposite-verdict triplets cleanly separate reasoning skill from abstention awareness**: Pairing each undecidable Gap item with both faithful and unfaithful full-context realizations rules out domain-knowledge failure as a confounder and pinpoints silent assumption-filling as a core weakness of current LLMs.
- **Transferable evaluation blueprint for specification-to-code verification**: The combination of dependency-aware align-then-label scoring and counterfactual context-omission triplets translates naturally to auditing informal requirements against formal specifications or code contracts (e.g., Coq, TLA+, or Rust specifications), distinguishing true bugs from underspecified requirements and benign implementation details.

## Limitations & Future Work
- **High annotation cost and restricted textbook redistribution**: Curating 460 full-context and 146 Gap items required roughly eight person-months from four Lean experts, and verbatim textbook context excerpts are available only on request to researchers with access to the cited books due to copyright constraints.
- **Statement-level scope rather than full proof faithfulness**: The benchmark targets theorem and definition statements rather than step-by-step proof alignment, leaving open how to trace unfaithful proof steps or silent error repairs during proof autoformalization.
- **Diagnostic benchmark without a dedicated evaluator method**: The paper focuses on formulation, dataset creation, and empirical diagnosis rather than proposing a specialized dependency-tracing agent or fine-tuned aligner; future work should explore structured dependency traversal, iterative multi-defect search, and explicit missing-assumption identification.

## Related Work & Insights
- **vs FormalAlign / MA-Align / AriaScorer**: Prior evaluators output whole-statement binary verdicts or scalar scores; even AriaScorer, which retrieves formal definitions, does not evaluate contextual correspondence coverage or represent undecidable cases, whereas FaithAlign exposes 68.6%–94.1% contextual defect omissions beneath high whole-item accuracy.
- **vs FormalRx**: FormalRx localizes faulty formal code snippets without explicitly linking them back to informal phrases, source context, or implicit assumptions, and uses binary labels that cannot capture underspecification; FaithAlign anchors every judgment to paired informal–formal regions and their disambiguating context.
- **vs ProcessBench / Fine-Grained Hallucination Benchmarks (FActScore, RAGTruth)**: Step-level math verifiers and hallucination detectors localize errors within a single text stream, whereas align-then-label must align multi-span, discontinuous regions across heterogeneous natural language and Lean code under theory-scale external dependencies.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic formulation of theory-scale autoformalization faithfulness as context-aware phrase-level align-then-label, paired with opposite-verdict triplets for underspecification.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 8 frontier models across three repetitions with label-oracle, grouping/splitting, anchor-lookup, and triplet diagnostics that pin down every failure mode.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation via a concrete ProofNet error, clean formal notation, transparent scoring rules, and well-structured empirical analysis across main text and appendices.
- Value: ⭐⭐⭐⭐⭐ Exposes the illusion of high statement-level verdict accuracy and establishes a high-signal testbed for next-generation dependency-aware autoformalization verifiers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale](multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult.md)
- [\[ICLR 2026\] Divide and Abstract: Autoformalization via Decomposition and Abstraction Learning](../../ICLR2026/llm_reasoning/divide_and_abstract_autoformalization_via_decomposition_and_abstraction_learning.md)
- [\[ICLR 2026\] LoC-Decomp: LLM Autoformalization via Logical Concept Decomposition and Iterative Feedback Correction](../../ICLR2026/llm_reasoning/loc-decomp_llm_autoformalization_via_logical_concept_decomposition_and_iterative.md)
- [\[ICLR 2026\] ProofFlow: A Dependency Graph Approach to Faithful Proof Autoformalization](../../ICLR2026/llm_reasoning/proofflow_a_dependency_graph_approach_to_faithful_proof_autoformalization.md)
- [\[ICLR 2026\] ReForm: Reflective Autoformalization with Prospective Bounded Sequence Optimization](../../ICLR2026/llm_reasoning/reform_reflective_autoformalization_with_prospective_bounded_sequence_optimizati.md)

</div>

<!-- RELATED:END -->
