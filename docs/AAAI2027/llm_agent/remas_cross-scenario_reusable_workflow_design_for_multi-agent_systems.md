---
title: >-
  [Paper Note] ReMAS: Cross-Scenario Reusable Workflow Design for Multi-Agent Systems
description: >-
  [AAAI 2027][LLM Agent][Workflow topology] ReMAS searches for a shared workflow and adapts its nodes by scenario, reaching 85.8% on MMLU-Pro and 92.2% on MATH Level-5.
tags:
  - AAAI 2027
  - LLM Agent
  - Workflow topology
  - Evolutionary search
  - Trace feedback
content_hash: b1028ac70a7a2791
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_agent/remas_cross-scenario_reusable_workflow_design_for_multi-agent_systems/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_agent/remas_cross-scenario_reusable_workflow_design_for_multi-agent_systems/) for clean math rendering, diagrams, and cross-venue search.

# ReMAS: Cross-Scenario Reusable Workflow Design for Multi-Agent Systems

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.03298](https://arxiv.org/abs/2612.03298)  
**Code**: [https://github.com/cheikh025/AAAI_ReMAS](https://github.com/cheikh025/AAAI_ReMAS)  
**Area**: LLM Agent  
**Keywords**: multi-agent systems, workflow topology, evolutionary search, trace feedback, cross-scenario reuse  
**Web**: [https://en.papernotes.org/AAAI2027/llm_agent/remas_cross-scenario_reusable_workflow_design_for_multi-agent_systems/](https://en.papernotes.org/AAAI2027/llm_agent/remas_cross-scenario_reusable_workflow_design_for_multi-agent_systems/)  

## TL;DR

ReMAS searches for a compact workflow graph shared by related question-answering scenarios, then revises the node configurations for each scenario, achieving mean accuracies of 85.8% on MMLU-Pro and 92.2% on MATH Level-5 while using slightly more search tokens than AFlow on MMLU-Pro.

## Background & Motivation

Designing a multi-agent workflow for question answering involves two decisions: should one agent draft and another check, or should several solutions run in parallel before being combined? What should each step read, write, and be asked to do? ADAS and AFlow search over both choices together. Scoring a candidate requires running the entire configured workflow on validation questions, so repeated execution can dominate search cost. Prompt optimization on a fixed graph avoids that cost of structural search, but cannot add a missing verification step.

Moving from physics to engineering may change what nodes pass along, from a tentative answer and its reasoning to explicit intermediate calculations. Yet the same revise-then-verify pattern may still work. Conversely, a compact graph that works for physics alone is not necessarily a good default for the whole family. Reuse depends on whether the same graph performs well after separate adaptation to several scenarios, not on whether the same prompt can be copied verbatim.

**Core idea: search for graphs that work after separate instantiation in multiple scenarios, reusing control flow rather than a fully configured workflow.**

## Method

### Overall Architecture

Search takes a task family, its scenario descriptions, and search examples. The outer loop proposes candidates through Topology evolution within the constraints of the Topology DSL. The inner loop uses Trace-guided refinement to configure the nodes separately for each scenario; validation scores flow back to the outer loop for ranking and further mutation. At deployment, the executable workflow for a scenario produces the final answer without searching for a graph on each question. For an unseen scenario without examples, its description can supply the initial instantiation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["QA family and search examples"] --> B["Topology DSL"]
    B --> C["Topology evolution"]
    C -->|Candidate graph| D["Trace-guided refinement"]
    D -->|Mean validation score| C
    C -->|Selected graph| E["Scenario workflow"]
    D -->|Selected node configuration| E
    Q["Test question"] --> E
    E --> F["Final answer"]
```

### Key Designs

**1. Topology DSL: specify how nodes cooperate, not what they say**

The domain-specific language (DSL) separates executable nodes from control-flow combinators. A node has an identifier and an operator type. A `cot` node produces reasoning before an answer, `predict` emits the target fields directly, and `reduce` combines fields from multiple upstream nodes. Combinators for sequencing, parallel execution, and bounded loops govern how those calls fit together; `reduce` is itself an executable call, not a way of wiring nodes. Identifiers make data flow traceable without assigning domain-specific roles such as physics verifier. Search can therefore change ordering and dependencies without also choosing wording and fields for each subject.

Candidates must pass checks for grammar, permitted operators and combinators, arity, and the structural budget before validation execution. The budget limits executable nodes, nesting depth, and loop bounds, with $\tau=5$ in the paper. This is not a limit of five model calls per question: loops can execute a node repeatedly. The best graphs found for MMLU-Pro and MATH Level-5 each have two executable nodes.

**2. Topology evolution: select graphs by cross-scenario validation performance**

The population starts with one `cot` node and retains at most five graphs. A large language model (LLM) mutator receives the parent graph, its overall fitness, and its scores by scenario, then proposes a child within the DSL constraints. After inner-loop evaluation, the child competes with the existing population on fitness. Rather than receiving only a low overall score, the mutator can see where poor scores are concentrated. Both the MMLU-Pro and MATH Level-5 experiments use ten generations.

Let $\widehat Q(G,s_i)$ be the best validation score after inner-loop selection for graph $G$ in scenario $s_i$, and let $N$ be the number of search scenarios. Fitness is:

$$
\widehat F(G)=\frac{1}{N}\sum_{i=1}^{N}\widehat Q(G,s_i).
$$

The score thus pools results from separate node configurations evaluated in their respective scenarios, not from one prompt shared by every subject. The paper treats this equal-weight average over a finite set of scenarios as a heuristic. It gives no worst-case guarantee and does not establish a global optimum for the ideal two-stage problem.

**3. Trace-guided refinement: change node semantics while preserving control flow**

A candidate topology is first instantiated for each scenario: the compiler writes each node's role, instruction, and typed input–output contract, which defines the fields the node consumes, produces, and passes on. Each node execution corresponds to one LLM call. Node identifiers, operator types, execution order, and dependencies remain fixed, but field mappings and instructions can differ by scenario. Refinement can give a verifier the intermediate calculations it was missing, but cannot turn a two-node workflow into a three-node one.

The system runs the initial configuration on the scenario's search examples, then gives the refiner summaries of low-scoring execution traces, the current configuration, and its score. The main experiments make one revision ($T=1$) and retain whichever configuration scores higher on validation; a rewrite does not automatically count as an improvement. The inner loop repeats for every candidate graph in every search scenario, so the outer loop compares how well each graph can adapt rather than how well its initial prompts were written.

### A Worked Example

The best MMLU-Pro graph in Appendix F runs the same reasoning node twice. The first pass develops reasoning and a tentative answer from the question. The second receives the question and the first pass's outputs, then revises them. A separate prediction node verifies or selects the final answer. In engineering, the second pass can receive an explicit field for intermediate calculations; in physics it receives reasoning and a tentative answer. Both instances use the same two-node graph and produce one final choice, not two candidate answers.

## Key Experimental Results

### Main Results

The results below cover benign question answering and mathematical reasoning only. The four search scenarios in MMLU-Pro are physics, economics, philosophy, and engineering; the three in MATH Level-5 are number theory, precalculus, and counting and probability. Each scenario uses 20 search examples and a disjoint test set of 400 and 100 questions per scenario, respectively. DeepSeek-V4-Flash is the default optimizer and executor. Tables 1 and 3 report mean accuracy and standard deviation across three runs. The comparison uses the highest-scoring evaluated baseline on each dataset, not a claim about all methods.

| Dataset | ReMAS accuracy (%) | Strongest evaluated baseline (%) | Difference (points) | Inference tokens/question (ReMAS / baseline) |
|---|---:|---|---:|---:|
| MMLU-Pro | 85.8 ± 0.7 | LLM Debate: 85.0 ± 0.8 | +0.8 | 3,423 / 13,321 |
| MATH Level-5 | 92.2 ± 0.6 | LLM Debate: 90.6 ± 0.8 | +1.6 | 6,590 / 27,893 |

On MMLU-Pro, ReMAS averages 85.8% accuracy against 85.0% for LLM Debate, the strongest baseline in that table. The paper reports item-level paired-bootstrap differences of +1.77 and +2.06 points against AFlow and ADAS, respectively (both $p<0.01$); this does not establish significance against LLM Debate.

### Ablation Study

Appendix B.1 applies the same Stage-2 refinement to a fixed single `cot` node using the same examples and evaluation protocol. Differences below are calculated from the rounded means in Table 8. This tests the benefit of the searched topology over a single node, but does not separate added inference compute from the effects of specific control-flow choices.

| Dataset | Single node + Stage 2 (%) | ReMAS (%) | Difference (points) |
|---|---:|---:|---:|
| MMLU-Pro | 83.2 | 85.8 | +2.6 |
| MATH Level-5 | 86.7 | 92.2 | +5.5 |

Table 5 counts optimization tokens for one search per task family. Workflow-search methods share a budget of 2,000 validation evaluations. Executor tokens come from running candidates on search examples and exclude test-time inference.

| Dataset | ReMAS total / executor (millions) | ADAS total / executor (millions) | AFlow total / executor (millions) |
|---|---:|---:|---:|
| MMLU-Pro | 5.79 / 4.83 | 23.50 / 22.43 | 5.49 / 5.32 |
| MATH Level-5 | 6.86 / 6.17 | 22.57 / 21.78 | 17.39 / 17.09 |

### Key Findings

- On MATH Level-5, most token savings come from candidate execution. On MMLU-Pro, ReMAS also spends fewer executor tokens than AFlow, but additional optimizer overhead raises the total from 5.49 million to 5.79 million. Lower search cost and lower test-time inference cost are distinct claims.
- In the unseen-scenario evaluation (Table 6), ReMAS scores 67.3% on MMLU-Pro Law and 87.0% on Computer Science by instantiating the workflow from scenario descriptions alone; ADAS and AFlow reuse their workflows unchanged. When all three methods get one label-free adaptation step in Appendix B.2, ReMAS still leads on both. MATH Algebra is a counterexample to uniform gains: ReMAS scores 94.0%, versus 95.0% for ADAS.
- Table 7 transfers the MMLU-Pro workflow to GPQA-Diamond question answering in chemistry and physics. Each method gets three optimization iterations; ReMAS changes only the nodes. Its mean accuracy is 77.7%, below 78.0% for AFlow and 79.8% for ADAS, but it uses only 0.61 million search tokens, versus 1.04 and 6.24 million, respectively. An equal number of iterations does not mean equal search spaces or token budgets.
- With topology frozen, §6.8 tracks best-so-far search-set accuracy. By iteration three, refinement delivers 6.0 of the eventual 8.0 points in chemistry and 5.3 of 6.7 points in physics. These are marginal returns on the search set, not test-set gains.

## Highlights & Insights

- Reuse stops at dependencies and control flow, not at node names. In the example, an engineering calculation field can replace a physics reasoning field without moving the verification step. This makes it possible to test whether verification is needed separately from what it needs to read.
- Ranking graphs after adaptation avoids rejecting a reusable graph just because its initial prompts perform poorly. Cost reporting should likewise separate initial graph search, scenario-specific configuration, and per-question inference. Mean accuracy alone cannot establish that reuse is economical.

## Limitations & Future Work

- Equal weighting can hide weak scenarios. In Table 1, for example, ReMAS scores 80.9% in engineering, below GEPA at 84.0%. If errors have different costs across scenarios, the search could constrain worst-scenario performance and report budgets by scenario.
- A fixed graph cannot add a coordination step that a new scenario needs but the original graph lacks. The cross-benchmark comparison covers only two GPQA-Diamond subsets. Further work could test when it is worth reopening topology search and compare accuracy under matched inference-token budgets.
- This note draws on the cached main text, readable appendices, and captions; it does not reconstruct implementation from code images absent from the text extraction. Appendix A.4 states that the full optimization prompt templates are not provided in this version.

## Related Work & Insights

- **vs GEPA**: Prompt optimization on a fixed graph can improve instructions using execution feedback. ReMAS also searches for a shared graph, so it can add verification structure at the cost of outer-loop validation.
- **vs ADAS / AFlow**: Joint search can rewrite both topology and node configurations. ReMAS separates them so a new scenario can skip topology search, but zero-shot reuse still requires instantiation.
- **vs ResMAS**: Both separate topology from node configuration, but ReMAS targets the cost of reuse across scenarios in a family rather than resilience to agent failures.

## Rating

- Novelty: 4/5. The main contribution is selecting shared structure by cross-scenario performance after adaptation.
- Experimental Thoroughness: 4/5. The study includes a single-node control, unseen scenarios, and cross-benchmark transfer, but lacks a structural control under matched inference budgets.
- Writing Quality: 4/5. The paper distinguishes its ideal objective, validation fitness, and test protocols.
- Value: 4/5. The method offers a way to quantify reuse for systems repeatedly configured for related question-answering scenarios.
