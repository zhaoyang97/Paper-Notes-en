---
title: >-
  [Paper Note] TOPAS: Workflow-Aware Prefix-State Scheduling for Multi-Agent LLM Serving
description: >-
  [AAAI 2027][LLM Agent][LLM Serving] TOPAS jointly schedules resident prefixes and requests under a shared KV budget, reducing mean and p99 task completion time by up to 39.8% and 49.4% on synthetic DAG workloads.
tags:
  - AAAI 2027
  - LLM Agent
  - LLM Serving
  - KV Cache
  - Workflow Scheduling
content_hash: 7fed3665e4b7c6a1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_efficiency/topas_workflow-aware_prefix-state_scheduling_for_multi-agent_llm_serving/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_efficiency/topas_workflow-aware_prefix-state_scheduling_for_multi-agent_llm_serving/) for clean math rendering, diagrams, and cross-venue search.

# TOPAS: Workflow-Aware Prefix-State Scheduling for Multi-Agent LLM Serving

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2608.25523](https://arxiv.org/abs/2608.25523)  
**Area**: LLM Efficiency  
**Keywords**: LLM serving, KV cache, prefix residency, workflow scheduling, task completion time  
**Web**: [https://en.papernotes.org/AAAI2027/llm_efficiency/topas_workflow-aware_prefix-state_scheduling_for_multi-agent_llm_serving/](https://en.papernotes.org/AAAI2027/llm_efficiency/topas_workflow-aware_prefix-state_scheduling_for_multi-agent_llm_serving/)  

## TL;DR

TOPAS jointly selects resident prefixes and admitted requests under a shared GPU KV-cache budget, scoring states by expected workflow progress, downstream reuse, and switching costs; on synthetic DAGs, it reduces mean and p99 job completion time by up to 39.8% and 49.4% relative to the strongest baseline for each metric.

## Background & Motivation

Multi-agent applications often use a fixed prompt for each role. Requests from different tasks can share that role's static-prefix KV cache, avoiding redundant prefill. The same GPU memory must also hold dynamic suffixes and decoding state for individual requests. In the first-come, first-served (FCFS) diagnostic in §2, each of two roles had 200 equal-length requests. Grouping by role instead of alternating increased the mean running batch size from 5.0 to 11.5 and cut makespan from 4079.1 to 2143.5 seconds. That is a reduction in time to drain the whole workload, not in average workflow latency.

Grouping can go too far once requests have dependencies. Longest Prefix Match (LPM) keeps admitting work that can reuse the current prefix. If new tasks keep entering a chain, older tasks that have already passed the entry stage may struggle to reach the exit. Shortest Remaining Processing Time (SRPT) pushes nearly finished tasks forward, but each stage transition may require a different prefix. Both policies make locally defensible choices without asking whether the saved prefill is worth the extra task waiting, or whether the progress is worth a cache switch.

**Core Idea**: Treat a prefix and the requests sharing it as part of the same candidate GPU state, then use the workflow critical path to decide where scarce memory is best spent.

## Method

### Overall Architecture

The scheduler observes a known workflow directed acyclic graph (DAG), ready requests, the current batch, and the memory budget. Joint State Modeling defines feasible allocations, and Hierarchical State Search generates candidates. Critical-Path Progress and Reuse and Switching Score rank those candidates to select the resident prefixes and running requests; completion events update the history for the next decision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["DAG and ready requests"] --> B["Joint State Modeling"]
    B --> C["Hierarchical State Search"]
    C --> D["Critical-Path Progress"]
    D --> E["Reuse and Switching Score"]
    E --> F["Resident prefixes and running requests"]
    F -. "Completions update history" .-> A
```

### Key Designs

**1. Joint State Modeling: one budget pays for both prefixes and requests**

After a task arrives, each stage becomes ready only when all predecessors finish. A stage can issue multiple LLM requests; the scheduler does not know in advance when tools will return or how many rounds remain. The objective is to minimize mean job completion time (JCT), measured from task arrival to the completion of its last stage rather than to the completion of any individual request.

A candidate state consists of the resident-prefix set $R'$ and the running-request set $Q'$. The former contains exactly the roles used by the latter: idle prefixes are not retained. Each role pays its static KV cost once, while each request pays separately for its dynamic suffix, generated tokens, and decode reservation. TOPAS selects resident prefixes and running requests jointly within this KV budget. New requests are admissions, and unfinished requests dropped from the batch are preemptions. Natural completions do not count as preemptions.

**2. Hierarchical State Search: propose prefix sets before packing requests**

Enumerating all combinations of prefixes and requests is too expensive. Given a prefix set, GreedyPack keeps running requests whose prefixes are covered and then greedily packs requests by age-weighted conditional progress per unit of additional request-specific KV reservation. It reserves a slot and memory for each prefix that has yet to be covered and rejects sets that cannot be covered. It records every feasible intermediate allocation, not just the fullest one. Packing can continue through zero marginal gains so that complementary branches can be considered together.

Active roles come from ready and running requests. TOPAS enumerates all prefix subsets when the role count is at most $M$, but it still packs each subset greedily rather than trying every request allocation. With more roles, it starts from the resident set and repeatedly tests single-role additions, tries pairs once at the first stall, and tests single-role removals and swaps around the initial and final sets. Admissions and preemptions each have a separate cap $K$; §S2 reports $M=5$ and $K=10$ across the experiments. The scheduler selects the highest-scoring generated state, with no guarantee of optimality even for the current event, let alone for online mean JCT.

**3. Critical-Path Progress: estimate how much finishing a request advances the task**

An expensive request on one branch need not be holding up a join. TOPAS estimates the total LLM service distribution for each role–stage pair from completed executions. This includes all LLM rounds within the stage but excludes tool waits. For a started, unfinished stage, it conditions total service on being greater than the service already observed, then subtracts that observed service to obtain a residual distribution. Unstarted stages use the total distribution and completed stages have zero residual. Profiling supplies the cold-start values; without request history, the contribution of a request is estimated by adding its input prefill time and the decode time for its maximum generation length.

For a set of hypothetical request completions $H$, the scheduler subtracts each request's expected contribution from its stage residual and clips the result at zero. It treats unfinished-stage residuals as conditionally independent, computes the longest path in reverse topological order for each residual realization, and then takes the expectation, denoted $\widehat L_i(H,t)$. This allows the bottleneck branch to vary by realization, unlike computing the longest path from mean stage durations. The progress from adding request $r$ is:

$$
\Delta_{\mathrm{task}}(r\mid H,t)=\widehat L_i(H,t)-\widehat L_i(H\cup\{r\},t).
$$

Updating $H$ one request at a time makes the marginal gains add up to joint progress for a task; simply adding gains computed in isolation would not do so. Actual request completions provide service observations, and stage completions update the total service distribution for the corresponding pair. The quantity used during packing is a progress signal, not a prediction of future queueing time.

**4. Reuse and Switching Score: value downstream prefixes while charging for state changes**

Task aging increases only admission progress. Its weight grows logarithmically with time since task arrival, normalized by an observed service-time scale. Preemption withdraws the weighted credit stored at admission, rather than repricing it at the task's current age. This prevents a single unfinished request from repeatedly earning progress. A separate penalty values discarded generated tokens at the profiled per-token decode time. This is a proxy, not the actual rebuild latency: the runtime reconstructs KV from known tokens on resumption. CPU–GPU prefix movement is charged separately. The scheduler multiplies the serialized time for incoming and outgoing prefixes by the number of distinct tasks waiting for an incoming prefix; admissions on resident prefixes can overlap the transfers.

One-hop reuse counts downstream stages by role when their only unfinished predecessor is running. Multiple fork children can count separately, while a join counts only after all its other predecessors finish. For each prefix resident in the candidate, the count is multiplied by estimated reload time and by the reuse coefficient. This values near-term demand among feasible active states rather than prefetching idle prefixes. The full score is age-weighted admission progress minus prefix movement, the KV rebuilding proxy, and revoked admission credit, plus one-hop reuse value. The terms are expressed in seconds (§4.2–4.4). Packing uses the progress signal, but final candidate selection uses the full score rather than a gain-per-capacity ratio.

### A Worked Example

Consider an idealized fork in DAG-4, not a reported measurement. The entry stage has finished, branches B and C are ready, and exit D waits for both. Ignore aging and transfers for the moment, and let B and C each have 4 seconds of residual service and one remaining request. Hypothetically finishing only B leaves C on the longest path to the join, at 4 seconds, so B has zero marginal progress. Hypothetically finishing C next makes that residual zero and earns 4 seconds of progress. This is why packing does not stop at the first zero-gain request.

Whether both branches can be admitted together still depends on fitting their static prefixes and dynamic KV. In actual execution, D does not count toward one-hop reuse while B and C are both unfinished. It starts to count when B has finished and C is running. If D's prefix is already resident for another active request, retaining it can then add value to a candidate state.

## Key Experimental Results

### Main Results

The experiments run Qwen2.5-32B-Instruct on one NVIDIA A100 80GB with SGLang v0.5.3. Policies share a sampled Poisson arrival trace at each load. Synthetic workflows use fixed inputs and per-stage generation lengths. MetaGPT-SOP replays multi-turn traces spanning five roles, while MetaGPT-TL unrolls alternating visits to the TeamLeader and four specialists into a nine-stage chain. Mean and 99th-percentile (p99) JCT are averaged across the reported operating points; the baseline with the lowest average is selected separately for each workflow and metric (§5.1–5.2, Figures 3–4).

| Workflow | Mean JCT reduction | p99 JCT reduction | Comparator |
|---|---:|---:|---|
| Chain-3 | 27.5% | 31.7% | Best baseline per metric |
| DAG-4 | 39.8% | 49.4% | Best baseline per metric |
| DAG-10-Wide | 27.7% | 30.8% | Best baseline per metric |
| MetaGPT-SOP | 5.6% | No improvement | KVFlow has lower p99 |
| MetaGPT-TL | 22.0% | 26.6% | SPF for mean, Parrot-FCFS for p99 |

On DAG-4, TOPAS reduces mean and p99 JCT by 39.8% and 49.4% relative to the respective best baselines. Against SPF on MetaGPT-SOP, it reduces mean/p99 JCT by 9.8%/4.5% and raises request throughput by 6.7%; KVFlow still has lower tail latency. KVFlow uses a repaired public SGLang v0.5.2rc1 implementation rather than the same backend binary as TOPAS. §S4 also notes that the final TL comparison point in Figure 4 is labeled 0.0175 but actually runs at 0.018 task/s.

### Ablation Study

Two high-load points from Table S1 give absolute measurements. Request-first preserves task scoring, aging, and reuse but evaluates only one request-induced prefix set. The variants use a common recovered implementation; Full TOPAS values come from the original evaluation rather than reruns on that implementation. The gaps therefore include implementation and scheduling overhead differences and do not isolate the effect of removing a component.

| Workflow (task/s) | Config | Mean JCT (s) | p99 JCT (s) |
|---|---|---:|---:|
| DAG-4 (0.15) | Full TOPAS | 201.31 | 277.54 |
| DAG-4 (0.15) | Request-first | 308.10 | 480.97 |
| DAG-4 (0.15) | No aging | 367.55 | 564.12 |
| DAG-4 (0.15) | No one-hop reuse | 247.79 | 383.35 |
| DAG-10 (0.30) | Full TOPAS | 184.22 | 245.49 |
| DAG-10 (0.30) | Request-first | 422.98 | 471.10 |
| DAG-10 (0.30) | No aging | 409.98 | 500.68 |
| DAG-10 (0.30) | No one-hop reuse | 397.51 | 494.23 |

The TL ablation in Figure 5 uses the point labeled 0.0175 task/s. Relative to TOPAS-base, which keeps hierarchical search and base utility but removes both reuse and aging, the full policy reduces mean/p99 JCT by 60.5%/53.6%. The respective reductions against the two single-component variants are 44.9–51.0% and 44.2–48.5%. The main text reports ranges across both variants, not an exact reduction for each individual component.

### Key Findings

- Mean latency, tail latency, first-task completion, and throughput capture different outcomes. In §S3, SPF and Parrot-FCFS finish the first TL task earlier, while TOPAS has the highest throughput in that supplementary comparison group. LPM usually has the highest SOP throughput without obtaining the lowest mean JCT.
- Sensitivity is tested one parameter at a time. With reuse disabled, an aging coefficient of 10 produces lower mean JCT than smaller values. With aging disabled, light loads favor a reuse coefficient of 1, while heavy loads favor 10. The arrival-rate axes in Figures S5–S6 differ from the main TL experiment, so these points should not be directly aligned or used to infer a jointly optimal setting.
- A separate SOP overhead run at 0.15 task/s reports 1.9 ms per scheduling decision and cumulative scheduling time of 0.31% of experiment wall time. This does not establish overhead for wider workflows or for the recovered implementation.

## Highlights & Insights

- Prefix reuse has two kinds of value. Present-day memory sharing is already reflected in the budget constraint; only potential reuse at the next stage earns an extra reward. This separates memory savings already realized from prospective demand.
- At a join, the value of advancing one branch depends on whether the other branch is also advancing. This explains why packing recomputes within-task marginals and why it cannot discard every zero-gain choice.
- Revoking the original admission credit solves a problem that charging for lost tokens alone cannot address. A request can be admitted and preempted before it generates any tokens, but the cycle should not accumulate fictitious progress.

## Limitations & Future Work

- Tasks share a known DAG, stage durations are approximated from historical observations, and tool waits affect only readiness. With mixed graphs or critical paths dominated by tool waits, both the independent residual model and one-hop estimate may be inaccurate. Trace replays stratified by load and tool waiting could help quantify the error.
- One GPU, one model, and a limited workflow suite do not establish effectiveness under multi-GPU placement, tenant isolation, or heavy-tailed arrivals. Aging reduces the chance of being overtaken, but greedy online selection is not a starvation-freedom proof.
- Expanded ablations should rerun the full policy and its variants on the same backend and report scheduling overhead separately. Repeating arrival traces would also help quantify uncertainty in both mean and p99 improvements.

## Related Work & Insights

- **vs KVFlow**: KVFlow uses a workflow step graph to manage KV residency and prefetching. TOPAS searches joint prefix and request states. The SOP p99 result shows that this is not a comprehensive replacement for cache prefetching.
- **vs Parrot / Autellix**: Parrot exposes application dataflow, and Autellix schedules calls using program-level service progress. TOPAS asks how that progress can inform control over both shared prefix residency and GPU batch occupancy. The benchmark's Parrot-FCFS and Autellix-LAS are specific ordering policies, not all possible implementation configurations.

## Rating

- Novelty: 4/5. Jointly choosing static-prefix residency and request admission gives the scheduler direct control over a specific systems problem.
- Experimental Thoroughness: 3/5. The experiments cover synthetic topologies and application traces, but the single platform and mismatched implementations in the expanded ablation limit attribution.
- Writing Quality: 4/5. The diagnostics motivate the mechanisms clearly, though some load labels need to be checked against the supplement.
- Value: 4/5. The paper provides a useful scheduling baseline for inference services with long static prefixes and DAG dependencies.
