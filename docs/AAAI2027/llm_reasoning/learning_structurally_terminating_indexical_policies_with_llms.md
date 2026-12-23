---
title: >-
  [Paper Note] Learning Structurally Terminating Indexical Policies with LLMs
description: >-
  [AAAI 2027][LLM Reasoning][Generalized Planning] An LLM synthesizes indexical policies with counterexample feedback, while a hybrid verifier certifies structural termination for the final policies across 15 domains.
tags:
  - AAAI 2027
  - LLM Reasoning
  - Generalized Planning
  - Indexical Policies
  - Structural Termination
content_hash: 54993a39ac1391f6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_reasoning/learning_structurally_terminating_indexical_policies_with_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_reasoning/learning_structurally_terminating_indexical_policies_with_llms/) for clean math rendering, diagrams, and cross-venue search.

# Learning Structurally Terminating Indexical Policies with LLMs

**Conference**: AAAI 2027 (author-reported, not independently verified)  
**arXiv**: [2612.08894](https://arxiv.org/abs/2612.08894)  
**Code**: [https://doi.org/10.5281/zenodo.24784529](https://doi.org/10.5281/zenodo.24784529)  
**Area**: Reasoning  
**Keywords**: generalized planning, indexical policies, structural termination, strongly connected components, counterexample-guided synthesis  
**Web**: [https://en.papernotes.org/AAAI2027/llm_reasoning/learning_structurally_terminating_indexical_policies_with_llms/](https://en.papernotes.org/AAAI2027/llm_reasoning/learning_structurally_terminating_indexical_policies_with_llms/)  

## TL;DR

A large language model (LLM) iteratively writes reusable indexical planning policies from counterexamples, and a hybrid verifier rules out infinite executions; the final policies for all 15 domains pass structural termination and solve all 1,500 held-out tasks.

## Background & Motivation

A classical planner constructs an action sequence after seeing a particular instance. Generalized planning instead seeks one policy for tasks sharing action schemas but differing in objects, initial states, and goals. Standard qualitative rules can express “while there are unmet goals, reduce their number,” but not as naturally “select an object and use it in the next several actions.” Encoding this constraint entirely in state features may require large expressions or fail to distinguish key transitions in the available language. Enumerating features before choosing rules also becomes costly as expression complexity grows.

Indexical policies already offer registers and operating modes for such local memory, but success on small instances does not show that a multiphase policy will stop on larger ones. Enumerating the global qualitative state space for every candidate, meanwhile, costs exponentially in the number of features. The paper separates construction from guarantees: the model proposes and revises policies, while symbolic tools identify concrete failures and check abstract control flow. **Core Idea**: discard rules that cannot recur indefinitely, check only the features that can affect the remaining recurrent regions, and feed interpretable termination diagnostics back into policy synthesis.

## Method

### Overall Architecture

The input is a shared PDDL domain and a way to generate task instances; the output is a reusable rule policy for that domain, not a one-off plan. During synthesis, candidate generation and revision produces policies, mode-aware abstraction supplies them to hybrid termination verification, and validation and counterexample feedback also checks closure on accumulated training tasks and looks for new counterexamples. On a new instance, the output policy runs without consulting the LLM.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Domain and initial tasks"] --> G["Candidate generation<br/>and revision"]
    G --> A["Mode-aware abstraction"]
    A --> H["Hybrid termination verification"]
    H --> V["Validation and<br/>counterexample feedback"]
    I --> V
    G -->|Concrete policy| V
    V -. Diagnostic or new counterexample .-> G
    V -->|End synthesis| O["Policy: greedy execution<br/>on new instances"]
```

### Key Designs

**1. Candidate generation and revision: remember the object and the current phase**

The generator builds description-logic expressions and rules on demand instead of selecting from an exhaustively enumerated pool. Concepts denote sets of objects, and roles denote sets of object pairs. Emptiness and cardinality tests can produce Boolean and numerical features, while goal versions of domain predicates let features refer to both current facts and desired ones. A policy state contains not only the planning state but also an operating mode and a register valuation. Modes determine which rules are available; concept and role registers start empty and retain selected objects and object pairs, respectively. Rules can refer to these registers to connect successive steps.

There are three kinds of rules. A transition rule allows state transitions fitting its qualitative condition and effects. A load rule writes one member of a set to a register without changing the underlying planning state. A do rule also specifies an action schema and the sets its arguments must come from. All three can specify source and destination modes. Do rules constrain the available actions rather than merely describing what those actions should change. The prompt favors simple features, small recurrent components, and do rules; these are synthesis preferences, not assumptions of the termination proof.

**2. Mode-aware abstraction: forget register contents without freezing dependent features**

The verifier retains the operating mode and a qualitative feature valuation: true or false for each Boolean feature, and zero or positive for each numerical feature. Rules supply the conditions, effects, and mode changes that determine graph edges. Load rules require particular care. The world does not change, but a feature such as “is the ferry already at the selected car's location?” can change with the selected car. Starting from the written register, the verifier follows transitive dependencies through feature definitions and marks every affected feature as free to change. An omitted effect, in contrast, means the feature stays unchanged.

Every concrete execution step therefore projects to an abstract edge, but the reverse need not hold for concrete actions or object selections. The abstraction also retains labels for strict increases and decreases. Even if successive values are both classified as positive, a strict decrease cannot continue forever on nonnegative integers. Using an unopposed strict increase as progress instead requires a bound within each task, not a uniform bound shared across tasks.

**3. Hybrid termination verification: remove rules that cannot recur indefinitely**

The hybrid verifier first eliminates rules that cannot recur indefinitely, then decomposes the remaining rules into strongly connected components of the operating modes, invoking Sieve only on local graphs that cannot be split further. An elimination witness can be strict numerical progress with no opposing change, a Boolean flip that cannot be reversed, or a progress witness whose opponents require the opposite value of an already marked feature. The third case relies on that feature stabilizing after earlier one-way progress, so a candidate rule and its opponents cannot both recur in the same infinite suffix.

If elimination reaches a nonempty fixed point, the remaining rules define strongly connected components (SCCs) through their source and destination modes. An infinite suffix must eventually stay inside one component, so edges between components do not have to be considered when ruling out cycles. Recursive calls inherit markings from ancestors, but siblings cannot borrow each other's conclusions. When the rules are not all eliminated and no further split is possible, Sieve iteratively deletes edges whose progress cannot be undone inside their SCC and recomputes SCCs. A feature that is neither tested nor changed in a component only creates duplicate copies of the same graph, so local valuations can omit it.

The global graph has $|M|2^{|\Psi|}$ vertices, where $M$ is the set of modes and $\Psi$ is the set of Boolean and numerical features. If Sieve is needed in $N$ components, the $i$th component involves modes $M_i$ and features $\Psi_i$, and $f_{\max}$ bounds the local feature count, the total number of local vertices satisfies:

$$
\sum_{i=1}^{N}|M_i|2^{|\Psi_i|}\le |M|2^{f_{\max}}.
$$

Theorem 6 shows that hybrid verification gives the same verdict as full-graph Sieve. The benefit comes from using fewer local features, or avoiding graph construction entirely, not from making the worst case polynomial. A negative verdict means the verifier did not rule out an abstract cycle; it need not exhibit an infinite run on a concrete task.

**4. Validation and counterexample feedback: distinguish looping from getting stuck**

Closure on a training task requires every finite maximal trajectory to end at a goal; structural termination addresses infinite trajectories. For a non-goal dead end, the checker can send the generator the trajectory, successors, feature valuation, and a witness plan for comparison. Structural verification can instead return residual rules or an abstract cycle. Each revision is checked against accumulated tasks so the latest fix does not undo earlier ones.

A second LLM searches for counterexamples during synthesis. On each entry it can try up to 3 rounds, and the orchestrator tries 30 seeds per task-generation setting to find a solvable instance the current policy fails. A discovered instance is added to the training set; a counterexample-free search can allow normal stopping. Exhausting a resource budget is inconclusive, neither a proof nor a counterexample. Held-out tasks do not feed back into synthesis. At test time the policy greedily takes compatible transitions and reports failure at a terminal non-goal state, without planning search.

### A Worked Example

The 7 Ferry rules are organized into 5 modes: select, approach, board, cross, and unload. The policy loads an undelivered car into a register so later phases can read both its boarding and destination locations. If the ferry is already at the relevant location, reloading the same car advances the mode without an unnecessary sailing action.

Unloading strictly decreases the undelivered-car count, and no other rule increases it, so the edge from unload back to select can be eliminated. Looking only at standard rules, the remaining 6 cannot be eliminated: the unknown Boolean effects of loading obscure other one-way progress witnesses. In the mode graph, however, removing the return edge leaves an acyclic path. Each singleton component has no internal rule and no Sieve graph is needed. Rules that survive elimination do not necessarily allow another trip around a loop.

## Key Experimental Results

### Main Results

The experiments run one main synthesis session in each of 15 IPC STRIPS domains with predicate arity at most 2, using 100 held-out tasks per domain. The table shows selected domains; each task has a limit of 30 minutes and 8 GB. Times are geometric means in seconds, including preprocessing, for tasks all three methods solve. The total is pooled over commonly solved tasks rather than averaged over domain rows.

| Dataset | Metric | Ours (IP) | LAMA | BFWS |
|---|---|---:|---:|---:|
| Barman | Solved / time (s) | 100 / 0.17 | 61 / 2.61 | 38 / 58.45 |
| Childsnack | Solved / time (s) | 100 / 5.78 | 74 / 4.02 | 69 / 5.48 |
| Goldminer | Solved / time (s) | 100 / 3.96 | 5 / 1.23 | 46 / 3.74 |
| Ferry | Solved / time (s) | 100 / 0.20 | 100 / 0.72 | 100 / 0.25 |
| Total (1,500 tasks) | Solved / time (s) | 1,500 / 0.39 | 1,263 / 1.03 | 1,177 / 1.45 |

All 15 final policies pass structural termination, but training validation establishes goal reachability on only 3,260 tasks, with 228 inconclusive under resource limits. Only 8 of 15 sessions meet the normal stopping criterion; the other 7 do not establish that the counterexample search was thorough. Held-out tasks do not inform revision. Appendix Table S1 shows that every domain's maximum held-out object count is at least 3 times the training maximum; Goldminer goes from 9 to 1,892.

### Ablation Study

Appendix Table S2 compares verifier configurations on 27 distinct candidates. All configurations give 21 positive and 6 negative verdicts without timing out. The comparison therefore measures which candidates can be certified before full Sieve, not final accuracy. Times follow the Table S2 convention and should not be directly compared with Table 2's startup-inclusive per-policy times.

| Config | Certified by rule elimination alone | Verification time (s, Table S2) |
|---|---:|---:|
| No rule elimination, no SCC decomposition | Not applicable | 0.12 |
| No rule elimination, SCC decomposition | Not applicable | 0.11 |
| Rule elimination, no SCC decomposition | 0 | 0.02 |
| Rule elimination, SCC decomposition | 20 | 0.02 |

### Key Findings

- Global rule elimination alone certifies none of the 21 accepted candidates; component-local elimination certifies 20. Gripper accounts for the remaining positive verdict, and full Sieve also supplies all 6 negative verdicts.
- Appendix Table S3 compares the full indexical language, a variant without do rules, and a further restriction to a single mode without registers. Total syntactic feature complexity across domains is 1,000, 1,052, and 1,653, respectively. The numbers of policies needing full Sieve are 1, 1, and 5. This is an observation from one session per domain and configuration, not a gain in every domain.
- IP leads coverage outright in 5 domains. On commonly solved tasks it is fastest in 9 domains and slowest in 3. The paper reports a median IP plan-cost ratio of 1.02 relative to the better baseline. Online runtimes omit the one-off cost of synthesis, which took up to 134 minutes.

## Highlights & Insights

- Modes are more than readable phase labels in a prompt. They constrain which rules can participate in the same cycle and hence which rules can undo the same progress.
- Register loads distinguish changing the world from changing what to look at next. The verifier relaxes only features that actually depend on the written register, preserving concrete transitions without unnecessarily widening unrelated dimensions.
- In Barman, emptying the hands decreases a held-object count in an inner loop, while finishing drinks decreases an unmet-goal count in the outer loop. Locating progress in the relevant cycles reflects the policy structure better than requiring a single global count to decrease at every step.

## Limitations & Future Work

- Structural termination rules out infinite execution but does not imply closure on all new tasks. The abstraction also forgets object identities, action feasibility, and semantic constraints among features, so rejection need not yield an instance-level counterexample.
- The evidence comes from selected low-arity STRIPS domains, one main session per domain, and checks and counterexample searches with inconclusive outcomes. Repeated independent synthesis on different task distributions could report coverage, resource use, and inconclusive rates instead of treating perfect held-out coverage as a proof of universal correctness.
- Appendix S1 provides the main proofs of abstraction and hybrid verification; the representation studied in the main paper omits module calls. An open question is whether termination and closure proofs can be reused for callable subpolicies without expanding every calling context together.

## Related Work & Insights

- **vs Bonet, Drexler, and Geffner (2024)**: The prior work provides a language with registers, modes, and calls. This paper takes the fragment without calls and focuses on synthesis and structural termination certification.
- **vs Srivastava et al. (2011) and Drexler, Seipp, and Geffner (2024)**: The former provides graph-based Sieve, and the latter's rule elimination can avoid building the full graph. This paper combines the tests through mode decomposition and local feature projection, with verdict equivalence established in Theorem 6.
- **vs LAMA and BFWS**: The baselines search separately for each task, whereas IP compiles domain-specific knowledge into reusable rules beforehand. This shows the online value of reuse, not superiority over general-purpose planning when synthesis cost is included.

## Rating

- Novelty: 4/5 — Combines mode-aware local verification with counterexample-guided synthesis; the policy representation comes from prior work.
- Experimental Thoroughness: 4/5 — Reports coverage, runtime, and two kinds of ablations; selected domains and limited independent replication constrain extrapolation.
- Writing Quality: 4/5 — The return edge in Ferry makes the difference between the two levels of verification concrete.
- Value: 4/5 — Explains why infinite executions are impossible in terms of identifiable rules and components, while separating termination from successful task completion.
