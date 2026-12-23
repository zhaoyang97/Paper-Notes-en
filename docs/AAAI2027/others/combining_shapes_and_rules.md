---
title: >-
  [Paper Note] Combining Shapes and Rules
description: >-
  [AAAI 2027][Others][Graph Data Validation] A joint semantics for SHACL-style shapes and Datalog-style rules establishes the complexity of model existence and identifies two tractable fragments in data complexity.
tags:
  - AAAI 2027
  - Others
  - Graph Data Validation
  - SHACL
  - Stable Models
date: 2026-12-09
content_hash: 359b4e001bbe64b5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/others/combining_shapes_and_rules/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/others/combining_shapes_and_rules/) for clean math rendering, diagrams, and cross-venue search.

# Combining Shapes and Rules

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.11016](https://arxiv.org/abs/2612.11016)  
**Code**: [https://github.com/cem-okulmus/shawellRules](https://github.com/cem-okulmus/shawellRules)  
**Area**: Others  
**Keywords**: graph data validation, SHACL, stable models, semantic layering, computational complexity  
**Web**: [https://en.papernotes.org/AAAI2027/others/combining_shapes_and_rules/](https://en.papernotes.org/AAAI2027/others/combining_shapes_and_rules/)  

## TL;DR

The paper makes SHACL-style shapes and Datalog-style rules constrain the same candidate interpretation, proves that general model existence is NP-complete in data complexity, and identifies two ways to recover polynomial data complexity.

## Background & Motivation

A graph database need not contain all the facts required for validation. For example, an enrollment policy may require students to hold credit for prerequisite courses, but those credits might have to be inferred from passing records and rules for recognizing equivalent courses. Completing the graph before validating it is enough in that case. If a rule instead grants credit only when a student does not yet satisfy a shape, the added credit can change the very validation result that triggered the rule. Swapping the order of the two steps does not settle what that interaction means.

The difficulty is not just recursion, but recursion across two languages that serve different purposes. Rules determine which facts are derivable, while shapes determine which nodes meet structural conditions. Each component may be stratified on its own and still participate in a cycle when combined. Treating shapes as facts that rules can write directly would also conflate requiring a student to be compliant with showing that the student meets the definition.

**Core idea: Check the same candidate interpretation under both semantics, treating shape membership in rules as a condition to query or an obligation to meet, not as a fact that rules can create directly.**

## Method

### Overall Architecture

A shaped knowledge base (SKB) takes a data graph, a rule set, and a shape schema. In the general case, a candidate interpretation undergoes a shape-aware reduct and a shape conformance check. Only a candidate that passes both is a joint model, and validity asks whether such a model exists. When syntactic stratification holds, layerwise evaluation can construct the candidate directly and then check the remaining constraints instead of searching over candidates.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Data graph, rules, schema"] -->|General case| B["Candidate interpretation"]
    B --> C["Shape-aware reduct"]
    B --> D["Shape conformance check"]
    C --> E["Joint model existence"]
    D --> E
    A -->|Syntactically stratified| F["Layerwise evaluation"]
    F --> E
```

### Key Designs

**1. Shape-aware reduct: a rule can require a shape but cannot establish it in place of the schema**

Rules can refer to binary graph predicates, unary shape predicates, and other auxiliary predicates. To check a candidate interpretation, first add the input edges to the rule set as facts, then ground the safe rules over the constants in the resulting program. Discard a ground rule if the candidate lacks a positive shape atom in its body or contains any atom that the body negates by default. Also discard a rule whose head is a shape atom already present in the candidate: its obligation has been met. In the remaining rules, remove the shape conditions and default-negated conditions that have already evaluated to true.

If a remaining rule still has a shape atom in its head, removing that atom leaves a denial constraint: if the body holds, the candidate fails. This prevents a requirement for compliance from becoming a declaration of compliance. The candidate's non-shape part must be a minimal model of the resulting positive program: compute the least closure of the positive rules and check that it triggers no denial constraints. The candidate therefore cannot pass shape validation by listing extra edges without support from the input or rules. Appendix Definitions 22–23 separate shape reduction from ordinary rule semantics: the former removes only shape atoms, leaving default negation over ordinary predicates to the latter.

**2. Shape conformance check: verify definitions and targets on the completed graph**

The schema cannot see auxiliary predicates; it sees only the candidate's graph edges and shape memberships. A shape expression can examine nodes reachable along a path, count successors that satisfy a condition, or compare the successor set of a path with that of an edge predicate. Supported models semantics (SuMS) requires each shape's members to be exactly the nodes satisfying its defining expression in the candidate. Least fixed point (LFP) and greatest fixed point (GFP) semantics apply only to stratifiable shape schemas: with the graph and lower-stratum results fixed, they respectively choose the least and greatest fixed points of the current stratum's shape definitions. All three semantics also require each target node to belong to the relevant shape; they coincide when shapes are nonrecursive.

A joint model requires the same candidate interpretation to satisfy both the shape schema and the shape-aware stable model condition. These checks do not form a fixed infer-then-validate pipeline: the rules read the membership that the schema must check, and the schema reads edges whose derivation the rules must justify. Example 9 shows that this mutual support can leave two incomparable models, even with nonrecursive shape definitions and no negation in either component. Those properties alone do not ensure a unique joint model.

**3. Layerwise evaluation: use settled lower-layer results as input to the next layer**

Semantic layering partitions the predicates into layers. For a fixed input graph, rule models that agree on the lower layers must agree on the current layer's non-shape part. A parallel condition applies to the shape part of conforming interpretations. Comparing both parts from the first layer onwards shows that a joint model, if one exists, must be unique. Uniqueness does not make the model easy to compute: recognizing semantic layering for general rule sets is itself undecidable. A PTime-layering additionally requires that, with the rules and schema fixed, every layer's extension be computable in time polynomial in the size of the graph.

Syntactic stratification provides a sufficient condition. Shape definitions read graph predicates only from lower strata, but positive recursion among shapes can remain in the same stratum. Rules deriving non-shape facts read shapes only from lower strata; positive non-shape dependencies can stay within a stratum, whereas negated dependencies must point down. The prototype translates the rule set and the SHACL shapes into separate logic programs, running the rule program before the shape program in each stratum. It checks all targets, including those imposed by rules, only after the final stratum. Stratification justifies this order; the order does not define the general joint semantics.

### A Worked Example

In Example 6, a node with an outgoing `p` edge satisfies `s`, and an outgoing `q` edge makes `s` mandatory. The rules turn every `q` edge into a `p` edge with the same endpoints and require the endpoint of every `p` edge to satisfy `s`. Starting with `q(a,b)`, the rules derive `p(a,b)`. This makes `a` satisfy `s` while imposing the same requirement on `b`.

If the input also contains `p(b,b)`, that self-loop witnesses the obligation on `b`, and a joint model exists. Without it, a candidate that omits `s(b)` violates the denial constraint triggered by `p(a,b)`. A candidate that includes `s(b)` fails the shape definition because `b` has no outgoing `p` edge. The second input has no joint model. What matters is not whether the candidate lists a label, but whether the graph and definition support it.

## Key Experimental Results

### Main Results

Data complexity counts only the input graph size, holding the rules and schema fixed. Combined complexity counts all three input components. The table reports theoretical results for deciding model existence, not measured runtimes.

| Setting | Data complexity | Combined complexity | Source |
|---|---|---|---|
| General SKBs, all three shape semantics | NP-complete | NExpTime-complete | Theorem 8 |
| General SKBs with bounded predicate arity | NP-complete | $\mathrm{NP}^{\mathrm{NP}}$-complete | Theorem 8 |
| Monotone SKBs, all three shape semantics | PTime-complete | ExpTime-complete | Theorem 12 |
| Syntactically stratified SKBs with shape LFP or GFP | Polynomial time, at most one model | Not bounded here | Theorems 18 and 21 |

The general lower bounds already hold with an empty schema. Bounding predicate arity shrinks the space of candidate atoms, not the space of ground rule instances, since the number of variables per rule can still be unbounded. The monotone fragment does not mean the same thing as syntactic stratification: it retains positive cross-component cycles, but fixes the targets from the input graph and excludes denial rules, shape heads, shape negation, and path equality. The proof computes the greatest joint fixed point over pairs of shape memberships and non-shape facts, then tests target coverage. The outer greatest fixed point does not require GFP as the inner shape semantics.

### Ablation Study

The paper does not report a module ablation. The table selects representative scales from Table 2, which summarizes one run for each of 19 stratified SKBs at each scale. The data came from LUBM. The full experiment used 10 scales and a 90-second timeout per validation instance.

| Departments | Mean (s) | Min (s) | Max (s) | Std. dev. (s) | Timeouts |
|---|---|---|---|---|---|
| 1 | 1.9 | 0.5 | 4.5 | 0.8 | 0 |
| 8 | 12.2 | 3.0 | 24.9 | 6.0 | 0 |
| 16 | 26.7 | 5.9 | 63.1 | 16.0 | 0 |
| 18 | 30.8 | 6.5 | 73.7 | 19.0 | 0 |
| 20 | 31.8 | 7.2 | 83.6 | 18.9 | 6 |

### Key Findings

- Under all three shape semantics, general SKB model existence is NP-complete in data complexity and NExpTime-complete in combined complexity.
- The 3-colorability reductions in Proposition 10 show that restoring any one of denial rules, shape heads, targets that depend on derived predicates, or path equality while retaining the other restrictions can bring back NP-hardness in data complexity under LFP/GFP. Removing negation alone does not ensure tractability.
- Figure 2 describes the mean runtime trend as roughly linear within the tested range, but the largest scale had 6 timeouts. The reported 31.8 seconds does not mean all 19 tasks completed in roughly that time, nor does it establish scalability for general SKBs.

## Highlights & Insights

- A shape in a rule head becomes an obligation; a shape in the body is a query condition. The distinction separates what requires a shape from what establishes it.
- Semantic layering specifies where candidate models must agree, while syntactic stratification gives a usable sufficient condition. Separating them makes room for programs with negative cycles but deterministic behavior, without mistaking determinism for a complexity guarantee.

## Limitations & Future Work

- The prototype covers only the stratified fragment. Its generated cases have at most two strata, with no real workload or comparison across implementations. The experiments do not establish performance for deeper stratifications or the general case.
- LFP/GFP for recursive shapes require the shape schema itself to meet the relevant stratification conditions. The paper analyzes an abstract SHACL-like language under selected semantics, not compatibility with every construct in a future SHACL standard.
- The paper does not evaluate incremental maintenance after data updates. In the stratified fragment, one could identify the predicate layers affected by changed edges and compare the cost of recomputing them with that of full validation.

## Related Work & Insights

- **vs Rosati's DL+log**: Both approaches allow shared predicates. DL+log combines description logics and rules and may involve fresh values, whereas SKBs use paths and counting over finite interpretations. The tractable fragments are not directly comparable.
- **vs Eiter et al.'s dl-programs**: dl-programs use designated dl-atoms in rule bodies to query a description logic knowledge base. SKBs share graph and shape predicates directly and let rule heads impose shape obligations.
- **vs SHACL validation after ontology reasoning**: A fixed infer-then-validate sequence is a two-layer special case. SKBs also let validation results feed another layer of rule derivation and distinguish cycles that cannot be evaluated in that order.

## Rating

- Novelty: 4/5. Distinguishes shape obligations from fact derivation and accommodates dependencies in both directions.
- Experimental Thoroughness: 2/5. The prototype demonstrates feasibility but lacks deeper instances, real workloads, and comparative results.
- Writing Quality: 4/5. The examples distinguish no model, a unique model, and multiple models clearly.
- Value: 4/5. Gives language designers explicit semantic boundaries and testable complexity conditions for combining shapes and rules.
