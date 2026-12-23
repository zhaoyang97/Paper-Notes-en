---
title: >-
  [Paper Note] Answer Set Programs with Intensional Functions and Aggregates
description: >-
  [AAAI2027][Others][Answer Set Programming] A stable-model semantics and an answer-preserving translation for programs with user-defined functions and aggregates, evaluated with funasp on nine competition tasks.
tags:
  - AAAI2027
  - Others
  - Answer Set Programming
  - Intensional Functions
  - Aggregates
content_hash: e4efbb7661146563
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/others/answer_set_programs_with_intensional_functions_and_aggregates/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/others/answer_set_programs_with_intensional_functions_and_aggregates/) for clean math rendering, diagrams, and cross-venue search.

# Answer Set Programs with Intensional Functions and Aggregates

**Conference**: AAAI2027 (acceptance reported by the authors only)  
**arXiv**: [2612.08207](https://arxiv.org/abs/2612.08207)  
**Code**: [https://github.com/krr-uno/funasp](https://github.com/krr-uno/funasp)  
**Area**: Others  
**Keywords**: answer set programming, intensional functions, partial functions, aggregates, stable models  
**Web**: [https://en.papernotes.org/AAAI2027/others/answer_set_programs_with_intensional_functions_and_aggregates/](https://en.papernotes.org/AAAI2027/others/answer_set_programs_with_intensional_functions_and_aggregates/)  

## TL;DR

The paper defines a stable-model semantics for answer set programming (ASP) with user-defined functions and aggregates, proves that the language can be compiled into ordinary ASP without losing answers, and uses funasp to show that this notation incurs no overall runtime penalty on nine competition tasks.

## Background & Motivation

Ordinary ASP uses rules to determine which predicates hold. Arithmetic functions compute numbers, and Herbrand constructors build terms from existing terms, but neither gets its value from rules in the program. A binary predicate for someone's mother makes the programmer establish which position is the input and which is the output. If each input is to have at most one output, that constraint must be encoded. Looking up two generations also takes an intermediate variable to join the two relations, whereas function terms can be nested directly.

An unknown mother, however, need not be represented by a special value. When a record is missing, the function should be undefined; once a new fact supplies the missing value, a reminder inferred from its absence can be withdrawn. Aggregates add a second requirement: counting and summation operate over tuples selected by rules. An undefined function call should not become an ordinary member, and the aggregate's set should not be frozen at its candidate-model value during the stability check.

**Core idea**: Define partial functions and aggregates in a two-world logic where terms need not denote, then encode function values as ordinary predicates from which an existing solver's answers can be decoded.

## Method

### Overall Architecture

The input is an ASP program with assignments, comparisons, and aggregates. The semantic path defines standard stable models through Partial-Function Semantics and Aggregate-Set Semantics. The execution path expands choice-rule abbreviations, then uses Plain-Form Rewriting and Relational Encoding to compile the program to ordinary ASP. After clingo solves it, funasp converts auxiliary predicate atoms back to function equations and returns the original program's answer sets. The semantic translation is a specification, not a runtime step.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["ASP with functions"] --> B["Partial-Function Semantics"]
    B --> C["Aggregate-Set Semantics"]
    C --> H["Project standard stable models"]
    A --> D["Plain-Form Rewriting"]
    D --> E["Relational Encoding"]
    E --> F["Solve with clingo and decode"]
    H --> G["Original answer sets"]
    F --> G
```

### Key Designs

**1. Partial-Function Semantics: Allow missing values without assigning a sentinel**

Quantified Here-and-There (HT) uses two interpretations with shared domains: the candidate world $I$ (there) and a world $H$ (here) that can challenge its stability. Extensional symbols are fixed across worlds, and extensions of intensional predicates can only shrink in $H$. For intensional functions, the base framework requires only that the domain of definition in $H$ be contained in that in $I$; it does not yet require the values to agree where both are defined. In one world, a predicate atom or equation can hold only if the relevant terms have values. In HT, an atom has to hold in both worlds. Implication also has to be checked in $I$ itself, so default negation is not a failure test limited to $H$. A candidate interpretation is stable if it satisfies the theory and there is no distinct, admissible $H$ for which the pair also satisfies it.

The language uses rigid partial functions for symbols defined by user assignments: $H$ may omit some inputs but cannot change a retained value. A self-equation holding in both worlds requires a value in each; an existential variable equated to the call, by contrast, must name the same value in both. The rigidity axiom makes the former imply the latter, allowing missing values but not silent changes. To translate an assignment rule, the arguments and right-hand value are equated to fresh variables before the head asserts a function equation. An evaluation failure therefore does not produce an assignment to a placeholder. The answer set retains only the program's predicate atoms and equations for defined function values.

**2. Aggregate-Set Semantics: Establish membership before counting or summing**

The first-order translation distinguishes three sorts: program terms, tuples, and sets. Each aggregate element gets a set-valued function indexed by the rule-global variables that occur in the element; its remaining variables are existentially quantified in the membership condition. Once the global variables are fixed, a tuple belongs to the set when some choice of local variables both satisfies the conditions and yields a defined tuple. The aggregate operates on distinct tuples rather than witnesses. The sum takes its weight from the first component, with a nonnumeric first component contributing zero. The set function is total: an empty set is still a value, but the two worlds can return different sets.

The membership biconditional alone is insufficient. Since an HT atom must hold in both worlds, the biconditional alone cannot rule out a member appearing only in $H$. The additional nonmembership axiom says that if membership fails in $I$, the explicit nonmembership atom must hold in both worlds. This makes the set in $H$ a subset of its counterpart in $I$, without forcing equality. The fixed counting or summation operation is then applied to each world's own set and compared with the guard. Proposition 8 in Appendix E gives this persistence property; Appendix F uses it to recover the Abstract Gringo treatment of aggregates in regular programs.

**3. Plain-Form Rewriting: Unnest evaluation without changing scope**

The compiler replaces rigid function calls not on the left of an assignment or equation with fresh variables and adds equations linking the calls to those variables. It repeats this until rigid functions occur only in the permitted positions, with no such calls left in their arguments or on the right. Proposition 2 explains why the added equation matters: if an atom with a rigid term holds in HT, the term must have a value that can serve as a witness in both worlds. Rewriting with that witness preserves truth.

Inside an aggregate element, the new binding stays in the element's local conditions; inside single negation, it stays inside the negated conjunction. For a doubly negated atom, the new equation is also doubly negated. For a rule head, positive atom, or aggregate guard, the equation is added to the rule body. Moving every binding into the positive body would incorrectly block a default-negated condition that should succeed when a call is undefined. Each step removes one occurrence that needs rewriting and adds a variable and an equation. The resulting linear-size bound concerns the translated program, not subsequent grounding or search.

**4. Relational Encoding: Enforce uniqueness so functions can be recovered**

After plain-form rewriting, each assignment or equation for a $k$-ary rigid function becomes an atom of the same fresh predicate. Its first $k$ arguments are the inputs and its last argument is the value. For each input tuple, a counting constraint rules out more than one distinct value. Zero values are allowed and correspond to undefinedness. Rigidity means that deleting a mapping in the smaller world amounts to deleting a relational tuple, not substituting a new output. Appendix I uses the uniqueness constraint to reconstruct the function and preserve the strict comparison used in the stability test, giving the bijection in Theorem 4. With the clingo 6 Python API, funasp rewrites the syntax tree, invokes the ordinary ASP backend, and decodes function equations; it does not implement a separate backend for functions.

### A Worked Example

In the graph-coloring example from Section 4.1, a function maps vertices to colors. A choice rule supplies candidate values, and a constraint excludes equal colors on adjacent vertices. If the set of colors is nonempty, both a braced choice with lower bound 1 and a `#some` choice require a color, while the function itself rules out assigning two colors to one vertex.

If the set of colors is empty and there is a vertex, the rule with lower bound 1 is unsatisfiable. The `#some` rule does not require an assignment because its nonempty-candidate condition fails. In the absence of other constraints or assigning rules, the color can be undefined. Plain-form rewriting introduces a value variable for each endpoint and retains the original comparison. Relational encoding then binds the values through two predicate lookups before testing equality. This both implements the edge constraint and explains why two missing values do not count as the same color.

## Key Experimental Results

### Main Results

Section 6 selects 9 tasks with function-like predicates from the 2011 and 2014 ASP competitions and runs 20 instances per task. clingo uses the original encodings; funasp uses rewritten encodings with intensional functions. The timeout is 600 seconds, and a timeout contributes 600 seconds to the average. The experiments use an Intel Core i7-7700T (2.90 GHz) and 32 GB of RAM. The table shows selected tasks and the aggregate reported in the paper.

| Task | clingo time (s) | clingo timeouts | funasp time (s) | funasp timeouts |
|---|---:|---:|---:|---:|
| Disj. Scheduling | 480.89 | 16 | 369.15 | 11 |
| Graceful Graphs | 340.04 | 9 | 353.53 | 10 |
| Graph Colouring | 356.27 | 10 | 352.18 | 10 |
| Ricochet Robots | 0.04 | 0 | 0.09 | 0 |
| Weighted Seq. | 185.21 | 4 | 60.22 | 0 |
| Overall (all 9 tasks) | 277.37 | 70 | 244.15 | 61 |

### Ablation Study

No module ablation is reported. The table separates the proven results from the conditions under which they hold; it does not explain the runtime differences.

| Source anchor | Condition | Result |
|---|---|---|
| Section 3, Theorem 1; Appendix D | Add the appropriate axioms for intensional functions | Recovers the semantics of denoting functions with shared values everywhere, rigid partial functions, and total functions with potentially different values across worlds |
| Section 4, Proposition 1; Appendix E, Proposition 8 | A standard HT interpretation satisfies the aggregate membership and nonmembership axioms | The element's conditions determine membership, and a member cannot appear only in $H$ |
| Section 4, Theorem 2; Appendix F | Regular programs in the formal fragment, with no assignment rules | Answer sets coincide with stable models as defined by Abstract Gringo |
| Section 5, Theorem 3; Appendix H | Introduce fresh variables and equations according to the context of each occurrence | Plain-form rewriting preserves the answer sets |
| Section 5, Theorem 4; Appendix I | Each auxiliary predicate is constrained to at most one output per input | Answer sets of the source and relationally encoded programs are in one-to-one correspondence |

### Key Findings

- On these benchmarks, funasp timed out on 9 fewer instances than clingo. The timeout-inclusive mean fell from 277.37 seconds to 244.15 seconds, a reduction of about 12%.
- The gains are not uniform. On Graceful Graphs, both mean runtime and timeouts increased. Neither system timed out on Ricochet Robots, where funasp took 0.05 seconds more in absolute terms.
- Both configurations use the same solver backend but different encodings. The authors suggest the uniqueness constraints may help, but no controlled comparison isolates their contribution to the overall difference.

## Highlights & Insights

- Being allowed to leave a value undefined and being required to retain the candidate value when it is defined are separate conditions. Distinguishing them lets the semantics handle user-defined functions without forcing aggregate sets to be identical across worlds.
- The uniqueness constraint is not a coding convention: it gives the auxiliary relation its functional meaning. The bijection provides both a readable decoding and a criterion for compiler correctness.
- Aggregates operate on tuples rather than on the number of witnesses. To preserve separate contributions from objects with equal weights, the tuple should include an identifier that distinguishes them.

## Limitations & Future Work

- The formal language covers only the constructs explicitly defined in the paper. funasp accepts intervals and subtraction in the packing example in Section 4.1, but these are outside the formal core. Theorem 4 therefore cannot automatically be applied to every clingo construct the implementation accepts.
- The evaluation selects tasks with function-like predicates. It counts timeouts in the mean and does not break down runtimes by phase. The measured gains need not carry over to large domains, other encodings, or the solve phase in isolation.
- The authors plan to exploit functional representations to improve solving on large domains. One follow-up experiment could vary redundant uniqueness constraints in semantically equivalent relational encodings and time rewriting, grounding, and solving separately.

## Related Work & Insights

- **vs Cabalar (2011)**: Rigid partial functions and relational encoding already had a foundation. This paper extends plain-form rewriting and relational encoding to a language with aggregates and proves compatibility using two-world conditions on sets.
- **vs Fandinno and Hansen (2025)**: The paper continues the treatment of recursive aggregates as intensional set functions, adds user-defined partial functions and arithmetic functions, and reconnects the semantics to ordinary ASP.
- **vs fasp, clingof, and ASPMT**: Earlier systems focus on using non-Herbrand functions for large numerical domains. Here the focus is on nested functions and arbitrary term values in ordinary ASP encodings. Section 6 compares feature coverage with those systems but uses clingo alone as the runtime baseline.

## Rating

- Novelty: 4/5. Unifies several function semantics and gives an answer-preserving translation with aggregates.
- Experimental Thoroughness: 3/5. Includes 9 tasks and timeout counts, but does not isolate encoding changes or report timings by phase.
- Writing Quality: 4/5. The choice-rule example and the empty-candidate counterexample are clear; axiom numbering is best checked against the appendix.
- Value: 4/5. Useful for applications that need explicit partial functions and want to reuse ordinary ASP tooling.
