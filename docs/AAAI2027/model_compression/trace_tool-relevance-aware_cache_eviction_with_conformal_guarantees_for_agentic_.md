---
title: >-
  [Paper Note] TRACE: Tool-Relevance-Aware Cache Eviction with Conformal Guarantees for Agentic Inference
description: >-
  [AAAI 2027 (acceptance self-reported by the authors; not independently verified)][Model Compression][KV cache] TRACE filters out tool schemas irrelevant to the current turn before prefill and calibrates the keep budget offline; at an expected task-instance net degradation budget of 0.10, it selects a compressed policy in all four BFCL model–context settings, with a projected 3.9–6.2× reduction in prefix KV cache size.
tags:
  - "AAAI 2027 (acceptance self-reported by the authors; not independently verified)"
  - "Model Compression"
  - "KV cache"
  - "cache eviction"
  - "tool schemas"
  - "conformal risk control"
content_hash: 306c96bfeeb772c0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/model_compression/trace_tool-relevance-aware_cache_eviction_with_conformal_guarantees_for_agentic_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/model_compression/trace_tool-relevance-aware_cache_eviction_with_conformal_guarantees_for_agentic_/) for clean math rendering, diagrams, and cross-venue search.

# TRACE: Tool-Relevance-Aware Cache Eviction with Conformal Guarantees for Agentic Inference

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2611.34954](https://arxiv.org/abs/2611.34954)  
**Area**: Model Compression  
**Keywords**: KV cache, cache eviction, tool schemas, conformal risk control  
**Web**: [https://en.papernotes.org/AAAI2027/model_compression/trace_tool-relevance-aware_cache_eviction_with_conformal_guarantees_for_agentic_/](https://en.papernotes.org/AAAI2027/model_compression/trace_tool-relevance-aware_cache_eviction_with_conformal_guarantees_for_agentic_/)  

## TL;DR

TRACE filters out tool schemas irrelevant to the current turn before prefill and calibrates the keep budget offline; at an expected task-instance net degradation budget of 0.10, it selects a compressed policy in all four BFCL model–context settings, with a projected 3.9–6.2× reduction in prefix KV cache size.

## Background & Motivation

Tool-using agents read their tool catalog before decoding. Each tool schema describes a name, purpose, and parameters, and once it enters the prefix it occupies KV cache even if the agent never uses that tool in the turn. On the BFCL base and long-context splits, schemas account for about 92% and 79% of the prefix, whereas tool results account for just 1% and 17%. Compressing historical tool results alone therefore preserves success but saves little memory. Lowering precision uniformly tends to undermine task performance once compression reaches the schema-dominated portion. The paper calls this empirical bottleneck the tool-schema wall.

Demand is much narrower than the catalog: about 28 tools are available on average, while reference calls use only 1.7. In hindsight, keeping just the complete schemas used by those calls removes 77%–86% of the prefix with essentially no loss in the success point estimates. Randomly keeping the same number is much more damaging. The challenge is not finding a sufficiently small token budget, but identifying the complete schemas worth retaining without seeing the answers. Output legality can hide failures too: a call may be well-formed and still produce the wrong result.

**Core Idea: retain complete, relevant tool schemas for each turn before prefill, then calibrate the keep budget against changes in actual task success relative to the uncompressed baseline.**

## Method

### Overall Architecture

Offline, TRACE compares compression settings on complete tasks, and conformal calibration supplies the keep budget for the model and workload. Online, relevance prediction scores tools from the current request and catalog, whole-schema retention filters the prefix, and the original agent generates its calls from that shorter prefix. Serving neither reads reference calls nor repeats calibration.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Offline: tasks and baseline results"] --> B["Conformal Calibration"]
    C["Online: request and tool catalog"] --> D["Relevance Prediction"]
    B -->|Fixed keep budget| E["Whole-Schema Retention"]
    D -->|Candidate order| E
    E --> F["Prefill and generate calls"]
```

### Key Designs

**1. Conformal Calibration: select the keep budget using task-level loss**

The main BFCL protocol replays reference history to restore the state before each turn, then executes the model and current-turn reference calls in isolated backends and compares their states and responses. This measures the effect on one turn given the same history, not on a full trajectory with self-generated history. Calibration uses complete task instances because turns of the same task are not independent samples. Let $T_j$ denote the turns of instance $j$, and let $b_i$ and $c_i(k)$ be binary success indicators for the uncompressed baseline and the policy with keep budget $k$. The primary certificate uses the following instance-level net degradation:

$$
N_j(k)=\max\left(0,\frac{1}{|T_j|}\sum_{i\in T_j}(b_i-c_i(k))\right).
$$

Within one task, a repaired turn can offset a newly broken turn. An overall improvement in that task is clipped to zero, so it cannot offset losses on other tasks. The stricter breakage metric counts the fraction of baseline-correct turns that compression breaks: it applies only to tasks with at least one baseline-correct turn and gives no credit for repairs. A separate reporting metric, signed regret, averages $b_i-c_i(k)$ directly across all evaluated turns. It is expressed in percentage points, can be negative, and is not the quantity controlled by the primary certificate.

An instance's measured loss can rise as $k$ increases, even with nested keep sets. For each instance, the authors take the maximum loss over the current and all more permissive settings as a monotone upper envelope. Averaging these envelopes over $n$ calibration instances gives $\widehat R_n(k)$. The order matters: forming the envelope before averaging ensures that each random loss function satisfies the monotonicity requirement of conformal risk control (CRC). The keep budget is:

$$
 k_\alpha=\min\left\{k\in K:\frac{n\widehat R_n(k)+1}{n+1}\le\alpha\right\}.
$$

The 1 in the numerator is a finite-sample correction tied to the upper bound of the loss. If no candidate satisfies the condition, TRACE keeps all schemas; this setting incurs zero loss relative to itself. For the fixed policy family and exchangeable tasks, the guarantee is expected net degradation at most $\alpha$, with expectation over both the calibration sample and a fresh task from the same distribution. It does not apply to every task, every held-out split, or conditional on a given calibration sample, and it does not carry over automatically to a different model or workload.

**2. Relevance Prediction: use a small model to estimate which schemas the current turn needs**

BM25 matches the request against tool names and descriptions and supplies a denser comparison grid. Qwen2.5-1.5B-Instruct proposes candidates from the request and a short catalog. The paper distinguishes two prompting modes: full ranking may emit only the head of the catalog and is used in the best-effort frontier; calibration uses a fixed prompt in select mode. On BFCL, this mode evaluates $k=3,5,8$ and keep-all, truncating the same selection at different caps.

The current request helps rule out many irrelevant schemas, but implicit procedural steps remain hard to predict. Appendix A.7 defines all-reference-tools recall as the share of turns where the keep set covers every tool used in the reference calls. This helps diagnose omissions but cannot replace the task metric: the state checker allows different call sequences with equivalent results, and having a schema available does not ensure the model generates the right arguments.

**3. Whole-Schema Retention: shorten the prefix before prefill**

TRACE compresses at the granularity of complete tool schemas. It removes every token of each excluded schema before prefill and keeps the non-schema prefix. Schema boundaries come from the chat template actually used by the model, with token IDs checked against a decode-and-retokenize round trip. A fixed $k$ budgets tools rather than tokens; the same number of schemas can occupy substantially different amounts of cache.

For quality evaluation, attention masking with position reindexing simulates the compacted prefix, and paired runs check that its output matches physical prefix compaction. Serving builds the KV cache from the shorter prefix rather than carving a span out of an existing cache. The latter would leave retained KV entries that depend on the removed content and is outside the evaluation. At fixed precision, the ratio of original to retained prefix token counts projects the prefix cache reduction, not a whole-device memory or latency ratio.

## Key Experimental Results

### Main Results

BFCL v4 uses Qwen2.5-Instruct 7B and 14B, greedy decoding, and the official state checker. The base split has 386 decision points and the long-context (LC) split has 310 that are actually generated; 19 additional long prefixes count only toward composition statistics. The primary net-degradation calibration uses 140 base and 120 LC task instances.

At $\alpha=0.10$, all four BFCL settings select a compressed policy, with a projected 3.9–6.2× reduction in prefix KV cache size from eviction alone.

| Setting | $k$ | Prefix retained | Projected reduction | Corrected calibration risk | Mean held-out net degradation |
|---|---:|---:|---:|---:|---:|
| 7B base | 3 | 16.1% | 6.2× | 0.099 | 0.077 |
| 7B LC | 3 | 24.7% | 4.1× | 0.090 | 0.081 |
| 14B base | 5 | 16.9% | 5.9× | 0.097 | 0.071 |
| 14B LC | 8 | 25.8% | 3.9× | 0.098 | 0.066 |

The $k$, retained fractions, and corrected risks come from the full-data calibration in Table 5. The final column separately averages held-out results across 400 repeated 80/20 task-level splits; it is not an independent test of the full-data policy. At a budget of 0.05, all four settings fall back to keeping every schema.

### Ablation Study

Table 3 compares the hindsight reference set with same-count random retention to separate how many schemas are removed from which ones are removed. Matching the tool count does not necessarily match the prefix token count. Regret below is in percentage points, with positive values indicating lower success.

| Setting | Uncompressed success | Hindsight retention | Reference set plus one random tool | Same-count random retention |
|---|---:|---:|---:|---:|
| 7B base | 49.2% | −1.3 | −1.8 | +43.0 |
| 7B LC | 40.3% | −3.2 | −2.6 | +35.5 |
| 14B base | 49.5% | −1.3 | −1.0 | +43.5 |
| 14B LC | 43.2% | −1.3 | −1.3 | +40.6 |

### Key Findings

- The task-level resampling intervals for 7B hindsight retention are compatible with zero regret, so they do not establish that compression improves success. Random retention costs 35.5–43.5 points. In the 7B base comparison in Table 4, schema-level SnapKV-style scoring retains 19% at a cost of 10.2 points, whereas best-effort TRACE select mode retains 17% at a cost of 4.7 points. The backends use their own baselines, so this is only an approximate comparison.
- On API-Bank, the three models show projected reductions of 4.0–5.6× at the same net-degradation budget, with regret of 0.8–3.6 points. Each dialogue is a calibration unit, and the candidate family differs from BFCL's, so the results do not demonstrate direct transfer of the original keep setting.
- In the self-generated-history check in Appendix A.6, $k=3$ yields net degradation of 0.096, but no conformal guarantee is claimed on this shifted distribution. In the per-turn fresh-prefill test in Appendix A.11, latency including selection is 397 ms versus 540 ms for the baseline; with prefix caching enabled, they are roughly on par.

## Highlights & Insights

- Hindsight retention is a diagnostic for compression headroom, not a deployable baseline. The same-count random control shows that schema relevance matters beyond the number of schemas removed.
- The predictor orders candidates, while CRC constrains the operating point using the final task metric; a weak predictor can still yield a more conservative setting. The same idea could work for benign document retrieval, using complete documents as retention units and selecting a budget by task-level answer correctness rather than retrieval hits.

## Limitations & Future Work

- The primary certificate controls net degradation, not protection of each baseline-correct turn. Appendix A.4 reports that at the Table 5 settings, 16.8%–20.5% of baseline-correct turns break, while the stricter instance-averaged breakage loss is 0.197–0.245. The two calculations weight turns differently.
- Reference replay does not capture errors accumulating across successive turns. In the self-generated-history evaluation, the uncompressed baseline succeeds on only 6 complete episodes. Supporting closed-loop deployment would require separately defining and calibrating end-to-end loss on representative self-generated trajectories.
- Section 5.4 gives hindsight breakage of 7.8%/6.0% and summarizes the remaining budget as 0.014. Appendix A.4 ties that margin specifically to the corrected threshold of 0.092 on 7B base; it should not be applied to LC.

## Related Work & Insights

- **vs H2O / SnapKV**: These methods use attention signals for retention; TRACE exploits the semantic boundary of a tool schema. The comparisons use attention-style adaptations, not official implementations, so they do not establish general superiority over the originals.
- **vs prompt-side tool filtering**: Both approaches can reduce the schemas passed to the model. TRACE additionally reports a prefix cache budget and uses task net degradation rather than tool recall to select the operating point. Describing prefill filtering as modification of an existing cache would overstate its mechanical difference from prompt filtering.

## Rating

- Novelty: 4/5. Whole-schema retention and task-level net-degradation calibration jointly target an operating point for cache compression.
- Experimental Thoroughness: 4/5. Matched controls, cross-benchmark tests, and serving measurements are useful, but the closed-loop evidence does not support the same guarantee.
- Writing Quality: 4/5. The argument is clear once net degradation, stricter breakage, and signed regret are kept distinct.
- Value: 4/5. The paper shows how much cache can be saved and when the evidence supports a more aggressive setting.
