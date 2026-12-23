---
title: >-
  [Paper Note] COMPAS: Difficulty-Aware Joint Search for Optimizing Code Generation
description: >-
  [AAAI 2027][Code Intelligence][Code Generation] COMPAS searches code-generation configurations by difficulty group, raising LiveCodeBench Pass@1 from 45.9% to 52.8% against the strongest baseline in the primary run.
tags:
  - AAAI 2027
  - Code Intelligence
  - Code Generation
  - Difficulty Grouping
  - Joint Search
content_hash: bc589a3fdd43dc63
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/code_intelligence/compas_difficulty-aware_joint_search_for_optimizing_code_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/code_intelligence/compas_difficulty-aware_joint_search_for_optimizing_code_generation/) for clean math rendering, diagrams, and cross-venue search.

# COMPAS: Difficulty-Aware Joint Search for Optimizing Code Generation

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2608.04336](https://arxiv.org/abs/2608.04336)  
**Code**: [https://github.com/gjz78910/COMPAS](https://github.com/gjz78910/COMPAS)  
**Area**: Code Intelligence  
**Keywords**: code generation, difficulty grouping, joint search, Pareto front, model routing  
**Web**: [https://en.papernotes.org/AAAI2027/code_intelligence/compas_difficulty-aware_joint_search_for_optimizing_code_generation/](https://en.papernotes.org/AAAI2027/code_intelligence/compas_difficulty-aware_joint_search_for_optimizing_code_generation/)  

## TL;DR

COMPAS groups programming tasks by difficulty, selects models and jointly searches prompts and decoding settings offline, then routes new tasks to their group’s quality–cost front; in the primary LiveCodeBench run it raises Pass@1 from the strongest baseline’s 45.9% to 52.8% while cutting total API cost from $36.57 to $4.92.

## Background & Motivation

To generate a function or write a patch for a repository issue, a system must decide not only which model to use but also how to describe the task and how to sample the output. RouteLLM can switch models across requests but leaves the latter two choices unchanged; GEPA revises prompts based on feedback but does not simultaneously tune decoding settings. A global tuner can leave every task with the same configuration. In code generation, meeting the required interface and solving the algorithmic problem both affect test outcomes, so a function task and a standard-input task of similar difficulty need not benefit from the same prompt.

In an exploratory study outside the primary LiveCodeBench test set, the best observed prompt-only and decoding-only choices reached 64.3% and 64.9% Pass@1, respectively, versus 72.2% for the joint choice (Figure 2a). The same tuning update raised DeepSeek-V3 from 76.3% to 77.2%, but lowered DeepSeek-V3.2 from 74.0% to 72.1% (Figure 2b). Figure 2c reports group means of 54.1% for the default, 53.4% for the single global choice, and 62.4% for group-specific choices. These are exploratory results; the 53.4% should not be read as the optimum of a search space that includes the default point.

Searching separately for each task is expensive, but combining the independently “best” model, prompt, and decoding settings offers no assurance that their individual gains will carry over. **Core Idea**: Probe models cheaply within each task group, jointly revise prompts and decoding settings on the selected model, and at deployment select from the group’s existing quality–cost front.

## Method

### Overall Architecture

Offline inputs are programming tasks with difficulty labels, same-family candidate models, and a search token budget. Task Grouping sets the evaluation scope and budget, Fast Model Probing fixes a model per group, and Joint Reflective Search builds its front. Online Front Routing chooses a configuration for a new task; the generator produces a program, or a fixed agent harness produces a repository patch. There is no new configuration search for that task.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Offline: tasks and budget"] --> B["Task Grouping"]
    B --> C["Fast Model Probing"]
    C --> D["Joint Reflective Search"]
    D -->|Group fronts| E["Online Front Routing"]
    X["Online: new programming task"] --> E
    E --> F["Generate program or patch"]
```

### Key Designs

**1. Task Grouping: Allocate budgets and configurations by group**

The offline phase reuses the benchmark’s three difficulty labels: LiveCodeBench uses contest problem difficulty, and SWE-bench uses an engineer’s estimated fix time. Easy, Medium, and Hard receive budget weights of 1:2:3, reserving more search for harder tasks rather than letting the largest group consume the budget. LiveCodeBench further splits each difficulty group by functional versus standard-input interface, yielding up to six groups; SWE-bench uses difficulty alone.

The interface changes what counts as a correct answer: a script that reads from standard input is not a substitute for the function the test harness expects to call, even if the algorithm is correct. Separate fronts let prompts reflect each interface contract, at the price of fewer examples per group for estimating configuration performance.

**2. Fast Model Probing: Narrow the joint search first**

If multiple models are available, COMPAS probes them on the same random sample of up to 8 tasks per group, using the same initial prompt and decoding settings. It scores them using normalized pass rate and inverse cost. Easy, Medium, and Hard weight quality at 0.2, 0.5, and 0.8, with the remaining weight going to inverse cost. This step is skipped when only one model is available. Figure 1 depicts 10% of the budget for probing and 90% for joint search; the method text also emphasizes the small sample cap.

The probe does not estimate how well each model would do after full tuning. It compares models from a common starting point so that the more expensive second stage only has to search one. When the sample is too small to separate the models, the cost term can eliminate the stronger option, and the later search cannot undo that choice.

**3. Joint Reflective Search: Check paired updates against execution feedback**

COMPAS fixes the model picked for each group and asks a reflection model to propose a candidate update to the prompt and decoding settings in the same round. The decoding dimensions include temperature, top-p, and frequency penalty. Offline tasks in each group are split 80/20 into search and held-out pools. The reflection context retains up to 10 failures and 10 successes and summarizes the search history, current front, and quality and cost metrics. Including successes as well as failures keeps the proposal from being informed only by the latest failure.

The current and proposed configurations are compared on the same search minibatch. The gate described in the text checks that the score does not fall and takes into account repaired failures, cost, and a secondary quality signal in ties. When a nonempty held-out minibatch is available, the candidate must pass the same gate there. An accepted candidate replaces the current point but joins the front only if it is not dominated: no other candidate can have at least its quality and no higher cost while strictly improving at least one objective. Updating the current search point and preserving a deployment option are therefore separate decisions.

The paper describes both round-robin coverage of the search pool and fresh minibatch sampling each round, without making clear how they fit together (Offline Search Phase, before Eq. 2). The paired comparison and held-out gate are clear; this note does not infer a specific sampling implementation. Resampling from a finite held-out pool is also not the same as obtaining fresh independent data.

**4. Online Front Routing: Select an evaluated configuration by group**

The task label first determines group membership. Each point on the matching front specifies a model, prompt, and decoding settings, with offline estimates of quality and cost. Let $\widetilde{Q}(c)$ and $\widetilde{I}(c)$ denote quality and inverse cost after min–max normalization on the group front. The method reuses the probe’s quality weight $\alpha_g$; using this notation, Eq. 3 is:

$$
c^*(x)=\arg\max_{c\in F_{g(x)}}\left[\alpha_{g(x)}\widetilde{Q}(c)+(1-\alpha_{g(x)})\widetilde{I}(c)\right].
$$

If the matching front is empty, the system falls back to a coarser difficulty front, then to the fixed default. The main experiments use official difficulty labels to avoid confounding configuration search with prediction errors. The sensitivity experiments test difficulty prediction from task embeddings separately. Online work consists of grouping and selecting a point; the reflection model does not run again for each new task.

### A Worked Example

Consider an easy function task that returns the number of distinct elements in an integer list. This is a hypothetical illustration, not a paper example. The offline optimizer compares candidate configurations on tasks of this kind, not on the online test task itself. Suppose the reflection model proposes emphasizing that the function signature must be preserved while also changing the sampling temperature. The two configurations are compared on the same minibatch; if the search batch passes but the held-out batch does not, the update is rejected.

At deployment, the new task belongs to the Easy/functional group, with weights of 0.2 for quality and 0.8 for inverse cost. The system uses the highest-scoring configuration from that front to generate the function. It does not reflect again or retune temperature for this task.

## Key Experimental Results

### Main Results

Pass@1 is computed by first taking the fraction of outputs that pass tests for each task, then averaging across tasks. LiveCodeBench uses one output per task during search and ten during final evaluation; at zero temperature, a single deterministic output is counted ten times. The temporal split uses 880 v5 tasks for offline search and 175 newly added v6 tasks for testing. The independent random split uses 90 tasks for search and 90 for testing. On SWE-bench, search uses 44 deduplicated tasks and evaluation generates one patch per task on the 50 Verified-mini tasks.

| Dataset and setting | Metric | COMPAS | Strongest quality baseline in the same setting | Gap (percentage points) | Total API cost (USD, ours / baseline) |
|---|---|---:|---|---:|---:|
| LiveCodeBench v6-only primary run | Pass@1 | 52.8% | EcoTune 45.9% | +6.9 | 4.92 / 36.57 |
| LiveCodeBench independent random split | Pass@1 | 62.2% | PromiseTune 59.6% | +2.6 | 1.09 / 12.94 |
| LiveCodeBench v6-only five seeds | Pass@1 (mean ± SD) | 51.6 ± 1.6% | RouteLLM 44.8 ± 1.7% | +6.8 | 11.84 / 39.09 |
| SWE-bench Verified-mini | Resolve rate | 76.0% (38/50) | RouteLLM and PromiseTune both 70.0% (35/50) | +6.0 | 37.37 / 8.82, 25.90 |

Data are from Tables 3 and 5. In the primary LiveCodeBench run, the paired Wilcoxon comparison with EcoTune gives $p=0.0167$, with Vargha–Delaney effect size $A_{12}=0.544$. The two benchmarks cap offline search at 1 million and 4 million tokens, respectively; the dollar totals also include deployment, which is not subject to that cap. Five-seed costs are summed, not averaged per run. These controlled results are not leaderboard scores.

### Ablation Study

| LiveCodeBench v6-only configuration (Table 6) | Pass@1 | Gap from full configuration (percentage points) |
|---|---:|---:|
| Full COMPAS | 52.8% | 0.0 |
| No decoding search | 46.3% | −6.5 |
| No prompt search | 41.7% | −11.1 |
| No history pack | 41.1% | −11.7 |
| No history compaction | 50.3% | −2.5 |
| No task grouping | 39.4% | −13.4 |
| No model selection, fixed DeepSeek-V4-Flash | 44.0% | −8.8 |

Removing task grouping lowers Pass@1 from 52.8% to 39.4% in the LiveCodeBench v6-only ablation, the largest decrease in Table 6. Variants use different models in practice, so API cost differences cannot be attributed directly to the removed component.

### Key Findings

- Over five seeds, Easy/functional tasks reach 97.6% versus 30.6% for the strongest baseline, but RouteLLM still leads on Medium/stdin and Hard/stdin (Table 4). Difficulty-only grouping reaches 46.9% in the primary-run setting, below 52.8% when grouping also uses the interface (Table 7).
- Verified-mini gains come mainly from Easy and Medium tasks: COMPAS solves 17/19 and 19/23, respectively, but only 2/8 Hard tasks. Quality is higher and cost is higher here, so the LiveCodeBench cost advantage does not carry over directly (Table 5).
- On Qwen3.5, COMPAS achieves the highest Pass@1 and lowest cost in that comparison, at 40.6% and $1.01. On Devstral, 27.1% still trails EcoTune’s 29.3%. The authors attribute that gap to a small probe that could not reliably distinguish the two candidate models (Table 5 and discussion).
- XGBoost difficulty prediction reaches 49.7%, a 3.1-point gap from official labels ($p=0.4732$); a failure to detect a difference is not evidence of equivalence. The run with 2 million offline tokens instead of 1 million reaches only 46.6%. The authors identify two overfit groups in that run, not a general rule that more budget is harmful (Table 7).

## Highlights & Insights

- Configurations should not be assumed to transfer. The same update helped one model generation and hurt another, so even related models can benefit from measuring interactions before reusing a configuration.
- Keeping the front until deployment preserves more information than retaining a single offline winner. It only covers points explored and accepted by the optimizer, but allows group-specific quality preferences without generating new candidates.
- Interface contracts offer a reusable signal for splitting programming tasks. For ordinary data-processing code generation, one could separate function return values from command-line output, then measure whether more specific prompts justify the smaller sample sizes per group.

## Limitations & Future Work

- Each search compares only two same-family candidates, and a cheap probe can mistake sampling noise for a genuine difference. When the probe scores are close, evaluating a few additional tasks could be preferable to always selecting the cheaper model within a fixed cap.
- Main results rely on known difficulty labels, and predicted routing is tested in a limited setting. Further work should measure how misclassification affects pass rates and total cost under distribution shift and assess the stability of small-group fronts across seeds.
- Verified-mini contains only 50 curated tasks, and the fixed harness and API prices further limit extrapolation. This note covers the arXiv v2 main text; the local cache does not include a separate appendix or reproducibility artifact, so finer details of the acceptance gate were not verified.

## Related Work & Insights

- **vs RouteLLM**: RouteLLM primarily selects models. COMPAS also changes prompts and decoding settings offline, but requires representative tasks in each group to estimate separate fronts.
- **vs GEPA**: Both use feedback for reflection. COMPAS couples prompt and decoding updates in a single proposal rather than evolving prompts alone. GEPA is a methodological reference here, not a controlled baseline in the main results table.
- **vs EcoTune / PromiseTune**: The controlled comparison gives these tuners access to the same configuration dimensions. The key distinction is not which knobs they can touch, but whether they produce a global configuration or retain separate fronts for different task groups.

## Rating

- Novelty: 4/5; the contribution combines model probing, joint reflective search, and group-specific fronts, with grouping tailored to code tasks.
- Experimental Thoroughness: 4/5; the paper compares splits, seeds, model families, and ablations, but the repository-level test set is small.
- Writing Quality: 4/5; search and deployment are clearly separated, but the relationship between round-robin coverage and resampling is not specified.
- Value: 4/5; the method provides a testable configuration strategy under limited budgets, although cost savings need to be verified for each workload.
