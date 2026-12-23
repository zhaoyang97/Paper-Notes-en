---
title: >-
  [Paper Note] JouleShare: Request-Level Energy Attribution for Batched LLM Serving
description: >-
  JouleShare measures Shapley energy shares by replaying request subsets and calibrates a lightweight model to allocate measured GPU energy at serving time.
tags:
  - AAAI 2027
  - Request-Level Energy Attribution
  - Batched Inference
  - Shapley Value
content_hash: 01a5b45271b636b9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_efficiency/jouleshare_request-level_energy_attribution_for_batched_llm_serving/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_efficiency/jouleshare_request-level_energy_attribution_for_batched_llm_serving/) for clean math rendering, diagrams, and cross-venue search.

# JouleShare: Request-Level Energy Attribution for Batched LLM Serving

**Conference**: AAAI 2027 (acceptance self-reported by the authors)  
**arXiv**: [2608.00026](https://arxiv.org/abs/2608.00026)  
**Code**: [https://github.com/rocky-lq/LLM-Energy-Attribution](https://github.com/rocky-lq/LLM-Energy-Attribution)  
**Area**: LLM Efficiency  
**Keywords**: Request-Level Energy Attribution, Batched Inference, Shapley Value, GPU Power Telemetry, Ridge Regression  
**Web**: [https://en.papernotes.org/AAAI2027/llm_efficiency/jouleshare_request-level_energy_attribution_for_batched_llm_serving/](https://en.papernotes.org/AAAI2027/llm_efficiency/jouleshare_request-level_energy_attribution_for_batched_llm_serving/)  

## TL;DR

JouleShare replays request subsets offline to measure Shapley energy allocations, then uses JCalib to estimate request shares at serving time, reducing mean normalized L1 error from 0.440 and 0.458 for token-proportional attribution to 0.116 and 0.177 under static and continuous batching, respectively.

## Background & Motivation

Batching lets requests share model execution resources and amortizes overhead that would otherwise recur. GPU telemetry measures energy for the device as a whole, but cost allocation and workload analysis need a breakdown by request. Splitting by token count is convenient but assumes that an additional prefill token and an additional decode token warrant the same charge, regardless of which requests share the batch.

Running each request in isolation does not solve the problem either. An isolated measurement gives the standalone cost but cannot tell whether adding the request to a particular group would extend execution or mostly reuse overhead the batch already incurs. Production logs normally show only the group that ran, not the counterfactual energy after some requests are removed.

Small groups can be replayed exhaustively, but that is too expensive for large batches or live traffic. **Core Idea**: Measure requests' average marginal energy across different coalitions offline, then use those shares to teach a lightweight estimator to allocate the observed energy online.

## Method

### Overall Architecture

Offline, JouleShare takes request groups and a fixed serving protocol, performs subset replay and metering, constructs a Shapley reference, and uses the reference shares for JCalib fitting. Online, window-level allocation combines token statistics with the active GPU energy measured for the current accounting window to output request charges in joules. The offline parameters are used only for scoring; requests are not replayed.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Offline request groups"] --> B["Subset Replay<br/>and Metering"]
    B --> C["Shapley Reference"]
    C -->|target shares| D["JCalib Fitting"]
    D -->|fixed parameters| E["Window-Level Allocation"]
    W["Online token counts<br/>and active window energy"] --> E
    E --> F["Request charges in joules"]
```

### Key Designs

**1. Subset Replay and Metering: Define which energy enters the ledger**

vLLM reruns each nonempty subset with greedy decoding. Static batching places the subset in one batch; continuous batching injects requests into an iteration-level scheduler at fixed 0.5-second intervals. JouleShare samples GPU power every 100 ms through NVML, subtracts idle power on the same GPU, and integrates over the measurement window to obtain active energy. Idle power is measured separately with no model loaded; repeated measurements of a subset are averaged first.

The serving protocol is fixed, not the replies. Even with greedy decoding, batch composition can change generated lengths. A subset's energy therefore reflects the prompts and outputs realized in that run rather than forcing each output length to match the full-group run. The reference depends on the replay protocol and incorporates interactions within the batch.

**2. Shapley Reference: Define shares by energy differences across coalitions**

A request's Shapley value is the active energy it adds to different subsets, averaged over all hypothetical joining orders. For the request set $N$, let $n$ denote its size and $E(S)$ denote the active energy of subset $S$, with $E(\varnothing)=0$. The reference charge for request $i$ is

$$
\phi_i(N)=\sum_{S\subseteq N\setminus\{i\}}\frac{|S|!(n-|S|-1)!}{n!}\left[E(S\cup\{i\})-E(S)\right].
$$

The hypothetical orders only weight marginal differences; they do not change physical arrival order in continuous-batching replays. The marginal differences telescope along each order to the full group's active energy, so the reference charges sum to the measured total. Exact computation requires measuring $2^n-1$ nonempty subsets. For larger groups, the paper samples permutations, replays prefix subsets along them, and averages marginal differences. This avoids exhaustive enumeration but still requires offline measurement and introduces sampling noise.

**3. JCalib Fitting: Learn shares instead of predicting the batch meter reading**

JCalib targets each request's Shapley energy divided by the group's active energy. It encodes prefill, decode, and total token counts as raw counts, log counts, within-group shares, and ratios to group means. Keeping the two phases separate lets the model learn different effects on allocations; it does not mean the meter measures phase-level energy separately.

The authors standardize features and fit ridge regression with $\lambda=1$, leaving the intercept unpenalized. Group-relative features describe each request's size relative to its peers, while share supervision directly says how much energy should be assigned to that request. A model fitted only to batch totals can predict those totals without identifying marginal costs within each batch. JCalib does not use isolated-request energy as a feature.

**4. Window-Level Allocation: Reconcile predicted charges with the measured total**

The online design uses a fixed wall-clock window or scheduler epoch and scores active requests from token counts accumulated in that window. It clips negative scores to zero and allocates the measured active energy in proportion to the clipped scores. With a positive normalization denominator, the charges sum to the window's measured energy. This guarantees conservation, not the accuracy of individual estimates. The main text does not specify what happens when all clipped scores are zero.

A request spanning multiple windows is charged the sum of its window-level allocations, and scoring does not require feature history from earlier windows. The evaluation uses a single window covering a fixed group's full lifetime. The continuous-batching runs include staggered arrivals and departures but do not validate cross-window accounting on live traffic.

### A Worked Example

In the extreme Qwen2.5-14B LongBench group from Appendix A.3, one request has 8254 prefill tokens. Under static batching the group consumes 3601.2 J, of which Token assigns 2527.6 J to that request, versus a Shapley reference of 974.6 J from subset replays.

Under continuous batching the same group consumes 4088.3 J. The Token charge for that request rises to 2858.1 J, but its reference charge is only 980.1 J. A change in the group's total need not imply a corresponding change in an individual request's marginal charge. This is an extreme case, not a typical bill, and the case-study tables do not include JCalib's individual predictions.

## Key Experimental Results

### Main Results

The main evaluation runs vLLM 0.8.2 on one NVIDIA A800 80 GB GPU, with prefix caching disabled, greedy decoding, and a 512-token generation cap. Four model variants are each paired with Chat, LongBench, Reasoning, and Synthetic workloads. Each pairing has five eight-request groups, with 255 nonempty subsets replayed per group per regime and 40,800 replays overall.

Normalized L1 is the sum of absolute differences between predicted and exact Shapley charges in a group, divided by its measured active energy; lower is better. When both allocations conserve energy, overcharges and undercharges are counted once each, so half this metric is the fraction of a group's energy that must be reassigned across requests.

| Attribution rule | Static batching | Continuous batching | Information used |
|---|---:|---:|---|
| Token | 0.440 | 0.458 | Total prefill and decode tokens from the full batch |
| Solo | 0.163 | 0.207 | Measured energy from running each request in isolation |
| JCalib (within-run held-out group) | 0.116 | 0.177 | Token features and offline calibration parameters |

JCalib has lower mean error than both Token and Solo in both batching regimes, without isolated replays at serving time. The reported cost of about 0.003 ms per request covers model scoring, not end-to-end metering (§5.3, Appendices A.2/A.4).

### Ablation Study

The evaluation holds out one group within a model/workload pairing to compare training signals and feature sets (§5.3, Appendix A.5, Table 8):

| Config | Static batching L1 | Continuous batching L1 |
|---|---:|---:|
| Fit two phase coefficients to full-batch energy | 0.367 | 0.335 |
| Fit full-batch energy with a uniformly split overhead intercept | 0.536 | 0.431 |
| Same two counts with Shapley-share supervision | 0.129 | 0.199 |
| Shapley-share supervision with full JCalib features | 0.116 | 0.177 |

Changing the training signal recovers most of the accuracy. The intercept variant performs worse: the authors note that each fold has only four full-batch energy equations, making the intercept hard to estimate reliably, and splitting it evenly pushes heterogeneous groups toward uniform charges.

### Key Findings

- Combining prefill and decode into one total raises leave-model-out error from 0.127 to 0.395 for static batching and from 0.190 to 0.383 for continuous batching. These Appendix A.4 results are not the within-run held-out-group scores.
- The 16-request H100 groups use a sampled Shapley reference. JCalib transfers unchanged from eight-request A800 groups trained in the matching regime and scores 0.197 and 0.283 against sampling floors of 0.079 and 0.044, respectively. Differences across group sizes cannot be attributed entirely to the model (§5.4).
- A lower mean error does not imply a win in every group. For the 16-request continuous-batching Chat subset on H100, Token scored 0.269 and JCalib 0.282. The difference is smaller than the overall sampling floor reported for that regime (Appendix A.7, §5.4).

## Highlights & Insights

- Measuring counterfactuals offline makes it possible to calibrate cheap token features against an empirical reference. Constraining online allocations to the measured total means the regression need not predict batch energy as well.
- Metering and allocation answer different questions: a good meter reveals group consumption, not how much each request should be charged. With the same two counts, the ablation shows that changing the target helps more than changing the inputs alone.
- For a different scheduling policy, one could remeasure marginal shares on small groups and test whether the existing calibrator transfers rather than treating an old policy's allocations as physical constants.

## Limitations & Future Work

- Measurements cover active energy on one GPU, excluding the idle baseline, CPU, network, and facility costs. Energy for interleaved prefill and decode is not metered separately.
- Exact references cover up to eight requests, sampled references extend to 16, and the largest model is 14B. Fixed replays on one GPU do not establish that the approach transfers to multi-GPU or high-concurrency production clusters.
- A next step is to compare fixed windows with scheduler epochs on real arrival traces, report the window boundaries, the fallback for all-zero scores, and replay costs, then check whether charges are stable for requests spanning windows.

## Related Work & Insights

- **vs ML.ENERGY**: ML.ENERGY measures inference energy and reports token-normalized figures. JouleShare tests how far token-based splits of measured batch energy depart from marginal allocations.
- **vs Li et al. on carbon accounting for LLM serving**: The prior work motivates Shapley allocation with principles and examples. JouleShare measures subset energy in vLLM to build an empirical reference, though the reference still depends on the replay protocol.

## Rating

- Novelty: 4/5. The contribution is a measured reference for batched inference based on an existing Shapley principle, not a new cooperative-game solution.
- Experimental Thoroughness: 4/5. The paper tests workloads, hardware, and group sizes but does not validate windowed attribution on production traces.
- Writing Quality: 4/5. It distinguishes measurement, supervision, and deployment clearly but leaves a degenerate case in online normalization unspecified.
- Value: 4/5. It offers an auditable request-level allocation metric for serving efficiency analysis without directly reducing inference energy.
