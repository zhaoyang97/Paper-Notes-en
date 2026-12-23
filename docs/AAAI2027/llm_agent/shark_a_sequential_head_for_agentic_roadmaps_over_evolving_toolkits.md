---
title: >-
  [Paper Note] SHARK: A Sequential Head for Agentic Roadmaps over Evolving ToolKits
description: >-
  [AAAI 2027][LLM Agent][Tool Use] SHARK learns advisory tool sequences from a frozen executor's outcomes and adapts to new tools without replay, gaining 7.74 points in BFCL AULC.
tags:
  - AAAI 2027
  - LLM Agent
  - Tool Use
  - Sequential Planning
  - Continual Learning
content_hash: 56fef9b93e8c4cc0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_agent/shark_a_sequential_head_for_agentic_roadmaps_over_evolving_toolkits/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_agent/shark_a_sequential_head_for_agentic_roadmaps_over_evolving_toolkits/) for clean math rendering, diagrams, and cross-venue search.

# SHARK: A Sequential Head for Agentic Roadmaps over Evolving ToolKits

**Conference**: AAAI 2027 (acceptance reported by the authors, not independently verified)  
**arXiv**: [2612.05225](https://arxiv.org/abs/2612.05225)  
**Code**: [https://github.com/ManFenn/SHARK](https://github.com/ManFenn/SHARK)  
**Area**: LLM Agent  
**Keywords**: tool use, sequential planning, continual learning, recursive least squares  
**Web**: [https://en.papernotes.org/AAAI2027/llm_agent/shark_a_sequential_head_for_agentic_roadmaps_over_evolving_toolkits/](https://en.papernotes.org/AAAI2027/llm_agent/shark_a_sequential_head_for_agentic_roadmaps_over_evolving_toolkits/)  

## TL;DR

SHARK adds a sequential planning head to a frozen executor, trains it on routes that produced positive outcomes with that executor, and renders its predictions as revisable guidance; it leads five of six static settings and beats the strongest baseline by 7.74 percentage points in AULC on the continual BFCL stream.

## Background & Motivation

Multi-tool tasks require more than finding relevant tools: some calls have to precede others. For example, an appointment ID must be available before a tool can look up that appointment's details. ReAct can adapt to new observations at each turn, but it may not identify the whole dependency chain in advance. A global approach such as ReWOO can surface dependencies up front, but a fixed plan is harder to revise when exceptions arise; even a structurally valid route can fail with an executor that has weaker function-calling capabilities.

Staged tool releases raise a separate problem: the output vocabulary grows, and the target sequence has no fixed length. Gradient updates on new tasks alone can degrade previously learned routes, whereas workflow memory retains adaptation state as text. Analytic class-incremental learning can replace past examples with statistics, but its original single-label formulation does not answer which tool to choose next given the tools already selected.

Both problems meet at the planning interface: the planner should learn tool orders the target executor can realize, without taking observation-dependent decisions away from it. **Core idea: select routes by actual target-executor outcomes, turn sequence learning into prefix prediction with analytic updates, and pass the resulting route back to the native executor as advice.**

## Method

### Overall Architecture

The inputs are a user task and the currently visible tool schemas. During adaptation, Outcome Filtering uses the frozen target executor to evaluate teacher proposals; Analytic Fitting and Expansion updates only the auxiliary head and its statistics. At inference time, the Sequential Planning Head uses the same backbone to emit a variable-length sequence of tool identifiers. Adaptive Rendering turns it into a non-binding roadmap, while the native language model head makes the calls and produces the final response.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    T["Teacher proposals<br/>and execution outcomes"] --> A["Outcome Filtering"]
    A --> B["Analytic Fitting<br/>and Expansion"]
    B -.->|fitted parameters| C["Sequential Planning Head"]
    X["Task and tool schemas"] --> C
    C --> D["Adaptive Rendering"]
    X --> E["Native calls, observations,<br/>and final response"]
    D -->|append once| E
```

### Key Designs

**1. Outcome Filtering: a plausible teacher route is not necessarily feasible for the executor**

The teacher proposes routes from the visible tool schemas, the target executor tries them in the benchmark environment, and the evaluator scores the resulting task outcomes. Positive-hard keeps only the best strictly positive candidate. The static experiments use three proposal rounds and canonicalize and deduplicate candidates; ties favor an earlier round and then a fixed lexical key. ToolSandbox resets the environment before every candidate rollout and scored episode so the preceding run cannot change the next starting state.

Each retained route yields a one-hot next-action target per prefix: the empty prefix predicts the first tool, and the full prefix predicts END. Tasks without a positive result contribute no examples to the shared fit; this does not mean they bypass the fitted head at inference time. Filtering rewards the outcome achieved under the candidate's guidance, without requiring the executor to follow every step. It cannot recover useful routes that the teacher never proposes.

**2. Analytic Fitting and Expansion: retain the effect of earlier prefixes in statistics**

The paper calls this recursively updatable approach to prefix prediction Analytic Sequential Learning (ASL). The head is a linear map $W$ from frozen prefix features to action scores. Fitting brings scores toward one-hot targets while penalizing departures from a semantic prior. Each new tool gets a stable action identifier and a prior-initialized column appended to $W$. Existing indices stay fixed, and the inverse information matrix $P$ does not grow because it operates in feature space rather than action space. BFCL uses a zero prior scale, so its new columns start at zero.

Recursive least squares (RLS) does more than refit on the newest data alone. The prediction residual determines the direction of the correction, and $P$ determines its size given the accumulated feature geometry. For one prefix feature $h$ and row-vector target $y$, after applying the batch discount, the update is:

$$
\kappa=\frac{Ph}{1+h^\top Ph},\qquad
W^+=W+\kappa(y-h^\top W),\qquad P^+=P-\kappa h^\top P.
$$

At the start of a batch, $P$ is divided by the discount $\gamma$; if $\gamma<1$, older information receives less relative weight. The paper guarantees equivalence to joint ridge fitting only for fixed features, a fixed action vocabulary, and $\gamma=1$, not for discounted vocabulary expansion. The retained state contains $O(d|A_k|+d^2)$ scalars, where $d$ is the feature dimension and $A_k$ is the stage's action vocabulary. Replay-free does not mean storage-free.

**3. Sequential Planning Head: rescore the next tool after each selected action**

At each step, the Sequential Planning Head selects the next tool identifier given the task, current tool schemas, and predicted action prefix, until END or the action budget. It appends a plan-start token and the current action tokens to the native chat serialization, takes the last-position feature from the frozen backbone's final layer, normalizes it, and adds a bias feature. It masks inactive tools and selects the highest-scoring action. The readout is linear, but the encoded features change with the prefix, so the head is not ranking an inventory by one fixed set of relevance scores.

Action tokens belong only to planning, and identifiers stay stable across tool increments. Prior columns are derived from frozen action-token embeddings, initialized from the pretrained subword embeddings of tool names. The plan carries no arguments and does not guarantee that the same call sequence will appear during execution.

**4. Adaptive Rendering: guide execution without locking it to a script**

The renderer maps identifiers back to tool names and appends the roadmap once. The native language model head still generates function arguments, receives observations, and decides when to stop. It can skip, repeat, or reorder suggested steps when the observed state warrants it. Deployment needs no online teacher, and auxiliary action tokens are not passed as native function calls.

The shared task-and-schema prefix only needs to be encoded once. The planning branch continues from its saved KV cache with action-prefix tokens. The execution branch then restores the shared-prefix cache and appends the rendered roadmap rather than inheriting the planning context with its action tokens. Observations extend only the native execution branch.

### A Worked Example

Consider a fictional calendar lookup: the user wants the location of their next appointment, so the route may suggest listing appointments and then looking up the details by ID. The first tool is predicted from an empty prefix; only after adding its identifier does the second prediction see that a list step is already planned. Once the roadmap is rendered, the executor actually reads the list and gets the ID from the result, not from the planning head.

If the list already contains the location, the executor can skip the detail lookup. If the list is empty, the executor should not invent an ID. This is an illustration, not an experimental record, and shows why the roadmap need not match the execution trace.

### Loss & Training

Given stacked prefix features $H$, one-hot targets $Y$, and prior $W_0$, the analytic head fits a prior-centered ridge objective:

$$
\min_W\ \lVert HW-Y\rVert_F^2+\lambda\lVert W-W_0\rVert_F^2.
$$

Outcome scores select training targets; they are not back-propagated through the frozen executor. Both the static experiments and continual BFCL use $\lambda=10^{-3}$. The static prior scale and action limit are 0.1 and 8; BFCL uses 0 and 12, respectively. The main BFCL experiment uses $\gamma=0.9$ per increment, selected on validation data (Appendix Table 10).

## Key Experimental Results

### Main Results

Scores are percentages, reported as mean ± population standard deviation over three decoding seeds. Differences are in percentage points. Static results are from Table 1 and use the strongest baseline in each column. The continual result is from Table 2, with the BFCL comparator selected by AULC.

| Dataset / Frozen executor | Metric | SHARK | Strongest baseline | Difference |
|---|---|---:|---|---:|
| ToolHop / Qwen3-4B | Answer accuracy | 52.90 ± 0.21 | ReWOO 46.26 ± 0.22 | +6.64 |
| ToolHop / Granite-4.1-3B | Answer accuracy | 51.08 ± 0.31 | EAGLET 50.03 ± 0.55 | +1.05 |
| ToolHop / Llama-3.2-3B-Instruct | Answer accuracy | 27.07 ± 0.16 | ReWOO 24.98 ± 0.45 | +2.09 |
| ToolSandbox / Qwen3-4B | Similarity | 38.93 ± 1.36 | Tool-Planner 35.61 ± 1.53 | +3.32 |
| ToolSandbox / Granite-4.1-3B | Similarity | 45.70 ± 0.36 | ReWOO 40.25 ± 2.11 | +5.45 |
| ToolSandbox / Llama-3.2-3B-Instruct | Similarity | 13.99 ± 0.50 | ReWOO 27.16 ± 1.48 | −13.17 |
| BFCL continual stream / Qwen3-4B | Execution accuracy AULC | 60.50 ± 4.29 | Tool-Planner 52.76 ± 9.68 | +7.74 |

Static adaptation is transductive: the 91 ToolSandbox scenarios and 990 ToolHop tasks belong to both the adaptation and scoring populations of their respective benchmarks. Reference labels are reserved for scoring, while environment outcomes are used for adaptation. This differs from testing on unseen tasks. BFCL splits training and held-out examples by whole conversation; each checkpoint scores all released held-out conversations, with the final checkpoint covering 128 tools and 30 held-out conversations per seed.

AULC is the trapezoidal area under checkpoint accuracy against active tool count, divided by the difference between the first and last tool counts; it is not a simple average. The main BFCL table measures conversation-level exact execution accuracy, which is not directly comparable to turn-level reference-plan exact match in the head diagnostic.

### Ablation Study

The table selects Qwen3-4B controls from Figure 5 and Appendix Tables 13, 15, and 16. Each row is compared against the full model on the same benchmark; the changes are not successive removals from one configuration.

| Dataset / Metric | Config | Score (%) | Difference from full model (pp) |
|---|---|---:|---:|
| ToolSandbox / Similarity | Full model | 38.93 ± 1.36 | 0.00 |
| ToolSandbox / Similarity | No filtering; retain all valid candidates | 36.30 ± 1.17 | −2.63 |
| ToolSandbox / Similarity | Same predicted plan, full-plan rendering | 34.96 ± 0.09 | −3.97 |
| ToolHop / Answer accuracy | Full model | 52.90 ± 0.21 | 0.00 |
| ToolHop / Answer accuracy | No prefix conditioning; rank by empty-prefix scores | 48.08 ± 0.41 | −4.82 |
| ToolHop / Answer accuracy | Unordered top-k | 47.21 ± 0.24 | −5.69 |
| ToolHop / Answer accuracy | Shuffle predicted order, preserving the tool multiset | 45.08 ± 0.19 | −7.82 |

### Key Findings

- On ToolHop with Qwen3-4B, shuffling the predicted order while preserving the tool multiset lowers accuracy from 52.90% to 45.08%. This shows more directly than a score-only comparison why tool order cannot be treated as incidental to retrieval.
- The ToolSandbox crossed experiment holds the renderer fixed, and both executors do better with their matched roadmap generator. Llama's lower positive support and action realization, and higher incidence of no successful calls, indicate that a roadmap cannot make up for limited native execution capability (Figure 3).
- The BFCL head diagnostic shares the same incremental evidence across 3, 16, and 76 updates. ASL's final turn-level plan match goes from 51.05% to 49.55%, whereas BP-Linear goes from 41.14% to 24.02% (Table 6). This study uses training reference prefixes instead of the outcome-filtered targets from the main experiment, and the discount per nonempty update is not rescaled for release granularity.

## Highlights & Insights

- Separate teacher coverage from executor compatibility. A larger teacher can propose more possible routes, but selecting by target-executor outcomes respects what the function-calling interface can realize better than treating teacher plans as ground truth.
- Measure plan match separately from task completion. Multiple routes can solve the same task and useful execution can depart from the plan, so exact match helps diagnose the head but cannot replace downstream scoring.
- Varying update frequency reveals more about earlier evidence than looking only at the last increment. With the inverse information matrix retained, new prefixes do not change decisions solely according to the feature distribution of the latest batch.

## Limitations & Future Work

- Static results do not establish generalization to unseen tasks, and continual results come mainly from one controlled BFCL release protocol. A stronger test would hold out unseen task types within a fixed tool environment and vary which new tools are released together.
- A weak frozen executor can leave too few positive examples for adaptation and still struggle to realize roadmaps at deployment. Tracking proposal usability and call success separately can help locate the bottleneck.
- The retained $P$ grows quadratically with feature dimension: at BFCL's $d=2561$, it contains 6,558,721 scalars (Appendix C). The appendix gives operators for tool retirement and renaming, but does not validate those release scenarios experimentally.

## Related Work & Insights

- **vs ReWOO**: ReWOO writes a fixed evidence program before worker execution. SHARK supplies a tool-order suggestion and allows observation-driven revisions, at the cost of the predictability of a fixed program.
- **vs AWM**: AWM distills successful trajectories into reusable textual workflows. SHARK retains a fitted head and statistics, then generates a route per task. Neither needs to replay past training conversations, but the state they preserve is different.
- **vs ACIL**: ACIL retains analytic state for class-incremental prediction over fixed features. SHARK applies a related update to next-action prediction, conditions each step's features on prior actions, and uses END to represent sequence length.

## Rating

- Novelty: 4/5. The key combination is filtering supervision by target outcomes and retaining analytic state for variable-length routes.
- Experimental Thoroughness: 4/5. Matched baselines, crossed execution, structural ablations, and continual diagnostics are included; cross-task generalization evidence is limited.
- Writing Quality: 4/5. The main text separates planning and execution clearly, and the appendix specifies the release protocol and metrics.
- Value: 4/5. It provides a testable design for expanding the toolkit of a frozen executor, though the benefits depend on native execution capability.
