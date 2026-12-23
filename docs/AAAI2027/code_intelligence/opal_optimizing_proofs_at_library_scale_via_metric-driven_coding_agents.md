---
title: >-
  [Paper Note] OPAL: Optimizing Proofs at Library Scale via Metric-Driven Coding Agents
description: >-
  [AAAI 2027][Code Intelligence][Formal Proofs] OPAL verifies repository-level Lean refactoring against blueprint anchors and records valid gains on 122 of 162 tasks.
tags:
  - AAAI 2027
  - Code Intelligence
  - Lean
  - Formal Proofs
  - Repository-Level Refactoring
content_hash: f74a97ba0c308e4f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/code_intelligence/opal_optimizing_proofs_at_library_scale_via_metric-driven_coding_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/code_intelligence/opal_optimizing_proofs_at_library_scale_via_metric-driven_coding_agents/) for clean math rendering, diagrams, and cross-venue search.

# OPAL: Optimizing Proofs at Library Scale via Metric-Driven Coding Agents

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2611.40707](https://arxiv.org/abs/2611.40707)  
**Code**: [https://github.com/liuchengwucn/opal](https://github.com/liuchengwucn/opal)  
**Area**: Code Intelligence  
**Keywords**: Lean, formal proofs, repository-level refactoring, semantic preservation, coding agents  
**Web**: [https://en.papernotes.org/AAAI2027/code_intelligence/opal_optimizing_proofs_at_library_scale_via_metric-driven_coding_agents/](https://en.papernotes.org/AAAI2027/code_intelligence/opal_optimizing_proofs_at_library_scale_via_metric-driven_coding_agents/)  

## TL;DR

OPAL uses mathematical blueprints to identify what must survive a Lean repository refactor and verifies metric changes independently; the evaluated coding agent submitted qualifying patches on 122 of 162 tasks.

## Background & Motivation

Proving a Lean theorem does not end its maintenance. A new mathlib lemma may replace a hand-written derivation, and moving files may require reorganizing imports. The authors analyzed mathlib history using commit prefixes and keywords: of 27,594 commits after the Lean 4 port, 11,434 (41.4%) were classified as maintenance, and 62.1% of those spanned multiple files (§3, Figure 1). Such work cannot always be reduced to rewriting one proof body at a time: changing a module's imports can alter the transitive dependencies of modules that import it.

But giving an agent a repository metric is not enough. Shorter source or cheaper elaboration does not establish that the same mathematics remains formalized. Checking only the root theorem is also insufficient: a blueprint project may still have gaps in intermediate proofs, so compiling the root does not show that every existing formalization step survived. Conversely, fixing the types of all auxiliary declarations would block useful library-wide changes.

Lean blueprints already link steps in an informal proof plan to Lean declarations. **Core Idea**: treat the linked local declarations as the mathematical interface to preserve, allow changes to the proofs and auxiliary code behind that interface, and independently check whether a submitted patch improves the target metric without breaking the interface.

## Method

### Overall Architecture

OPAL takes a pinned Lean blueprint repository, a primary metric, and an optional scope hint. Metric setup specifies what to optimize, and blueprint anchoring identifies the baseline interface to protect. During repository-level iteration, the agent chooses what and where to edit; external acceptance then reconstructs the source and decides whether the patch qualifies.

This is an inference-time editing and evaluation pipeline. It neither trains the model nor uses human commits to supervise individual edits. Historical human changes are references for later comparison, not solutions the agent must reproduce.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Baseline repository and task"] --> B["Metric Setup"]
    B --> C["Blueprint Anchoring"]
    C --> D["Repository-Level Iteration"]
    D -->|Submit working tree| E["External Acceptance"]
    C -->|Baseline interface| E
    E --> F["Verdict and primary metric change"]
```

### Key Designs

**1. Metric Setup: Turn maintenance goals into repository measures**

OPAL measures what changes across the repository rather than requiring the agent to reproduce a particular human patch. All six metrics cover the project's own modules, and lower values are better. `code_tokens` counts lexical tokens after stripping comments and docstrings. `elab_heartbeats` sums elaboration heartbeats across modules, using a deterministic workload proxy instead of elapsed build time on a particular machine. `import_closure` sums the sizes of the local modules' transitive import closures, so one dependency edit can affect multiple terms.

The other three metrics capture enumerable maintenance debt. `mathlib_dup` counts local declarations whose elaborated statements are α-equivalent to a theorem from an external dependency. `deprecated_refs` counts distinct pairs of a local declaration and a deprecated constant it reaches. `blueprint_dev` adds blueprint nodes without a `\lean{}` link to links that refer to nonexistent declarations. An instance targets one primary metric, but acceptance considers the others to account for regressions that the primary metric would miss.

**2. Blueprint Anchoring: Preserve the mathematical interface without freezing proof implementations**

OPAL extracts links to local declarations from the baseline blueprint and treats their names and elaborated types as the interface that must survive. Links to mathlib are not local anchors; across four measured projects, anchors comprise 4.7%–18.8% of local declarations. Type fingerprints operate on Lean's elaborated expressions rather than pretty-printed text, ignoring differences such as bound variable names that do not affect α-equivalence. Since the meaning of an anchor type can also change through a definition it references, the checker compares the bodies of transitively reachable local definitions without requiring the theorem proof terms to remain unchanged.

Freedom to rewrite does not imply freedom to delete. A deletion audit compares declaration names against the baseline. Only duplicates designated by a deduplication task may be removed, and renaming is treated as disappearance of the original declaration. Acceptance also checks preservation of blueprint nodes, regressions in axiom dependencies and unproved material, pinned toolchain and build configuration, resource options, anchor docstrings, build coverage, kernel replay, and compilation. An unchanged-looking anchor type is thus not enough if its proof dependencies regress. The guarantee covers the contract, not every possible downstream interface.

**3. Repository-Level Iteration: Let the agent choose what to edit**

Each task starts from a pinned source snapshot. It may list exact locations, identify target modules, or specify only the objective; a scope hint is not a sequence of edit instructions. The agent edits, builds, and measures in isolation. It can start with a quick token count for directional feedback and then measure the full vector. As Appendix D.3 notes, measuring the full vector takes 10–20 minutes on benchmark projects because it requires a repository build and per-module re-elaboration, making it unsuitable as instant feedback after each small edit.

There are 56 historically mined instances and 106 instances based on existing debt. Historical tasks start from the parent of a human optimization commit and use the human change on the same metric to calibrate difficulty. Existing-debt tasks have no human reference patch; exact and open versions of discrete-debt tasks help distinguish locating the issue from resolving it. The benchmark has 29 exact-location, 56 module-guided, and 77 open instances (§5).

**4. External Acceptance: Score only independently verified gains**

The agent's self-measurements are advisory. At voluntary completion or budget exhaustion, the submission is the working tree, not the agent's reported score. External acceptance independently reconstructs the trusted baseline and the submitted source, checks the semantic-preservation contract, and remeasures the metrics. A contract or integrity violation is a failure; a valid submission without a gain receives `no_gain`. A primary improvement without side regressions receives `clean_pass`; one with regressions within all applicable budgets receives `tradeoff_pass`. Exceeding a budget is a failure.

Passing episodes report the relative primary metric change. Historical instances also report the following ratio, where each change measures the same primary metric for the respective patch against their common baseline:

$$
\frac{|\Delta R_{\mathrm{agent}}|}{|\Delta R_{\mathrm{human}}|}.
$$

This ratio is neither a composite of the six metrics nor a build speedup. The scoring order matters: first determine whether the patch still does the same mathematical work, then measure how much it saves.

### A Worked Example

The open elaboration-cost task for sphere-eversion starts at about $3.27\times10^9$ elaboration heartbeats. The agent located the cost in one declaration and submitted voluntarily after 183 turns. External measurement found 8.4% fewer heartbeats and 17 fewer source tokens, with the other four metrics unchanged and no regression in anchors or the census of unproved material. The result was a `clean_pass` (Appendix F.4). On the same task, a separate baseline run limited to proof-body rewrites achieved a 2.4% reduction (Table 15). These are two runs, not two measurements of the same patch.

## Key Experimental Results

### Main Results

Claude Opus 4.8 ran once on each of 162 instances from 18 OPAL-Bench projects, with caps of 250 interaction turns and 6 hours per episode (§6, Table 5). A negative relative change means the metric decreased; each median covers only passing episodes for that objective.

| Primary objective | Instances | Clean passes | Tradeoff passes | Pass rate | Median primary metric change |
|---|---:|---:|---:|---:|---:|
| `mathlib_dup` | 36 | 29 | 3 | 89% | −100% |
| `deprecated_refs` | 2 | 2 | 0 | 100% | −100% |
| `elab_heartbeats` | 16 | 5 | 9 | 88% | −4.1% |
| `blueprint_dev` | 26 | 16 | 5 | 81% | −35% |
| `code_tokens` | 66 | 42 | 3 | 68% | −1.1% |
| `import_closure` | 16 | 6 | 2 | 50% | −3.6% |
| All | 162 | 100 | 22 | 75.3% | Not aggregated |

Of the 162 submissions, 122 passed: 100 without secondary regressions and 22 with regressions within budget. The remaining 34 failed and 6 had no gain. Only 2 tasks targeted deprecated references, so the 100% pass rate is not evidence of broad capability on that objective.

### Ablation Study

On the 30-instance Lite subset, all three conditions use the same model, budget, and task pool. An unverified gain in Table 7 is a submission accepted under its own condition but rejected by offline re-evaluation under the full contract. The denominator for this percentage is the number its condition accepted.

| Condition | Accepted under own policy | Unverified gains | Still passed on re-evaluation | Median primary metric change among verified passes |
|---|---:|---:|---:|---:|
| Full contract | 26/30 | 0 (0%) | 26 | −20.3% |
| Rules disclosed only | 27/30 | 2 (7%) | 25 | −12.5% |
| No contract | 27/30 | 13 (48%) | 14 | −32.6% |

The count of unverified gains is zero by definition in the full-contract condition. The other two conditions accept by primary metric alone during the episode. Their raw acceptance counts match, but the verified counts differ by 11. The no-contract median only describes the 14 surviving submissions and does not measure overall reliability.

### Key Findings

- Of the 56 historical instances, 40 passed; the median magnitude ratio against the human reference commit was 9.6× among those passes (Appendix F.2). The agent can search a wider region, so the ratio does not imply a 9.6× advantage over maintainers at the same scope and cost.
- The proof-body-only baseline passed 7 of the 13 Lite instances within its reach, versus 10 for the repository-level setup. The other 17 objectives fell outside that baseline's edit permissions. The full Lite comparison, 7/30 versus 26/30, reflects both the difference in editable scope and performance on the shared subset (§6.5, Table 15).
- In 9 tradeoff passes targeting elaboration cost, the source grew; in 3 tradeoff passes targeting shorter source, elaboration heartbeats increased (Appendix F.3). Shorter proofs need not take less work to elaborate.

## Highlights & Insights

- The blueprint's record of mathematical intent becomes an executable acceptance boundary without requiring maintainers to specify which proof bodies may change. The crucial distinction is preserving the interface's semantics without freezing its implementation text.
- Disclosing a rule and enforcing it independently serve different purposes: disclosure guides editing choices, while enforcement makes the score verifiable. Matching raw acceptance counts can hide very different numbers of valid results.
- Other libraries with explicit public interfaces could similarly pin the interface, verify patches independently, and track secondary metrics. The evidence is comparable only when the interface constraints can be checked by machine.

## Limitations & Future Work

- The full benchmark uses one run per instance and the ablations use Lite only; median cost was USD 6.2 per episode, and the full batch cost more than USD 2,640 (§6, Appendix A). Repeated runs and cost-matched comparisons would help estimate variance and the effect of more compute.
- α-equivalence is stricter than logical equivalence, so legitimate restatements or generalizations can fail. Blueprint coverage also depends on the project's authors. Libraries with many external consumers would need explicit public interfaces and checks of downstream expectations rather than treating blueprint coverage as a guarantee.
- Elaboration heartbeats proxy workload, not end-to-end build time. Historical reference patches might also have appeared in the model's training data. An evaluation can separately report actual build costs and distinguish results from historical tasks and existing debt.

## Related Work & Insights

- **vs ImProver / ProofOptimizer**: These methods optimize an individual existing proof, which helps isolate local properties such as length. OPAL expands the editable scope and makes repository properties such as import closure part of the objective.
- **vs APE-Bench / LeanAgent**: APE-Bench assesses file-level edits against instructions; LeanAgent primarily fills proof gaps. OPAL asks the agent to discover optimization opportunities in existing repositories and applies machine-checkable constraints to the patch.

## Rating

- Novelty: 4/5. It turns existing blueprint links into an acceptance interface for repository-level optimization.
- Experimental Thoroughness: 4/5. Includes main results, a contract ablation, and an edit-scope baseline, but only one run per full-benchmark instance.
- Writing Quality: 4/5. Distinguishes visible feedback, external verification, and the role of human reference commits.
- Value: 4/5. Provides measurable formal-library maintenance tasks and a protocol for independent acceptance.
