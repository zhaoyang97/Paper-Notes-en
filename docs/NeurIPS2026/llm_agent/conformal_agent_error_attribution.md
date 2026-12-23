---
title: >-
  [Paper Note] Conformal Agent Error Attribution
description: >-
  [NeurIPS 2026][Others][Conformal Prediction] Conformal sequential filtration provides finite-sample distribution-free contiguous prediction sets for agent error attribution, enabling provable and cost-effective automated recovery.
tags:
  - NeurIPS 2026
  - Others
  - Conformal Prediction
  - Multi-Agent Systems
  - Error Attribution
date: 2026-10-29
content_hash: 00227591aa601ac5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/conformal_agent_error_attribution/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/conformal_agent_error_attribution/) for clean math rendering, diagrams, and cross-venue search.

# Conformal Agent Error Attribution

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06788](https://arxiv.org/abs/2605.06788)  
**OpenReview**: [https://openreview.net/forum?id=fvwWOlglCS](https://openreview.net/forum?id=fvwWOlglCS)  
**Code**: [https://github.com/layer6ai-labs/conformal-agent-error-attribution](https://github.com/layer6ai-labs/conformal-agent-error-attribution)  
**Area**: LLM Agent  
**Keywords**: LLM agents, error attribution, conformal prediction, contiguous prediction sets, automated state rollback  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/conformal_agent_error_attribution/](https://en.papernotes.org/NeurIPS2026/llm_agent/conformal_agent_error_attribution/)  

## TL;DR
Addressing the challenge of locating the root-cause failure in long multi-agent trajectories, this paper introduces a sequential filtration-based conformal prediction framework that guarantees finite-sample, distribution-free coverage of decisive error steps using contiguous prediction intervals to guide minimal-cost automated recovery.

## Background & Motivation
The integration of large language models (LLMs) with tool-use ecosystems has propelled multi-agent systems (MAS) into complex, long-horizon workflows across software engineering, automated scientific discovery, and autonomous planning. However, the extended length of interaction trajectories coupled with intricate coordination between agents makes MAS inherently susceptible to compounding mistakes. Intermediate deviations or subtle coordination breakdowns easily cascade into catastrophic task-level failures. While detecting an overall task failure is straightforward, pinpointing the exact decisive error step—the earliest point after which recovery becomes impossible—remains the fundamental bottleneck for system debugging and autonomous self-correction.

Existing error attribution paradigms, ranging from naive LLM-as-a-judge approaches to hierarchical reasoning pipelines and fine-tuned classifiers, commit exclusively to point predictions. In execution traces spanning dozens of steps, point predictions suffer from poor accuracy and provide no principled uncertainty quantification. Relying on an uncalibrated point estimate to initiate state rollback introduces severe operational risks: either the rollback fails to reach the true decisive error, or it rewinds excessively far, wasting substantial test-time computation. Conformal prediction (CP) provides a rigorous framework for distribution-free uncertainty quantification with finite-sample coverage guarantees. Nonetheless, conventional CP algorithms for multiclass classification output arbitrary, non-contiguous subsets of candidate classes, while hierarchical tree-based methods impose rigid split structures. Neither is compatible with the contiguous sequential nature of agent trajectories.

To resolve the mismatch between discrete prediction sets and temporal execution traces, this work formulates sequential filtrations directly within the conformal prediction paradigm. **Core idea: by constructing directional and bidirectional temporal filtrations, the framework generates contiguous prediction intervals that hold finite-sample, distribution-free coverage guarantees for the decisive error step, providing a calibrated boundary for efficient agent state rollback and self-healing.**

## Method

### Overall Architecture
The framework processes a failed multi-agent trajectory formulated as a temporal sequence of execution steps $x = (c_1, \dots, c_\ell)$, containing an unknown decisive error step $y^* = c_{j^*}$. The pipeline decouples into two interchangeable components: an underlying step-level scoring model aggregated into a monotonic set score $g$, and sequential conformal filtration algorithms (including directional and bidirectional variants). During calibration, nonconformity scores are computed over held-out trajectories to establish an empirical quantile threshold $\hat{q}$. During inference on a newly failed trajectory, the algorithm prunes uninformative steps along the sequence to construct a contiguous prediction interval $C(x_{n+1}; \hat{q})$ satisfying the marginal coverage requirement $1-\alpha$. For automated recovery, the system rolls back the agent's environment and memory state to the earliest step in the predicted interval and restarts execution with failure context.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Failed Agent Trajectory<br/>x = (c_1, ..., c_ℓ)"] --> B["Step-level Scoring & Monotonic Aggregation<br/>LLM scoring mapped to monotonic interval score g(·)"]
    B --> C["Sequential Filtration CP Algorithms<br/>Left / Right / Two-Way filtration matched to error distribution"]
    C --> D["Contiguous Interval Generation<br/>Contiguous set satisfying P(y* ∈ C(x)) ≥ 1 - α"]
    D --> E["Automated Agent State Rollback<br/>Rollback to earliest step in interval with trace context"]
```

### Key Designs

**1. Step-level Scoring & Monotonic Aggregation: transforming model outputs into ordered interval metrics**
Efficient inference under sequential conformal filtration requires the scoring function to satisfy monotonicity with respect to set inclusion, ensuring that larger intervals cannot yield smaller scores than their sub-intervals. The pipeline evaluates each step $c_i$ independently using an LLM evaluator (such as a naive prompted judge, a multi-role context-engineered ensemble, or a fine-tuned small model) to obtain an error likelihood $\text{LLM}(c_i)$. To eliminate sensitivity to variable trajectory lengths $\ell$ while maintaining strict monotonicity, the framework computes a length-normalized summation over the interval:
$$g(c_{j:k}) = \frac{1}{\ell} \sum_{i=j}^{k} \text{LLM}(c_i)$$
This formulation naturally enforces monotonicity $c_{b:c} \subseteq c_{a:d} \implies g(c_{b:c}) \leq g(c_{a:d})$. Crucially, monotonicity reduces the calculation of the conformal nonconformity score to evaluating only the suffix or prefix anchored at the true error step, avoiding combinatorial searches over sub-intervals.

**2. Directional Sequential Filtration: prefix and suffix pruning for calibrated intervals**
Traditional conformal classification outputs disjoint sets of indices that cannot guide contiguous physical rollbacks. Left Filtration (LF) and Right Filtration (RF) explicitly exploit temporal sequentiality. For Left Filtration, consider the set of nested suffixes $\mathcal{I}_{\text{LF}} := \{c_{j:\ell}\}_{j=1}^{\ell+1}$. Under threshold $q$, the filtering function $F_{\text{LF}}(x; q)$ prunes steps from the left to return the longest suffix whose monotonic score remains bounded by $q$:
$$F_{\text{LF}}(x; q) := \arg\max_{c_{j:\ell} \in \mathcal{I}_{\text{LF}}} \big(|c_{j:\ell}| \;\big|\; g_{\text{LF}}(c_{j:\ell}) \leq q\big)$$
By virtue of suffix nesting and score monotonicity, the conformal nonconformity score for a calibration sample is simply the score of the suffix starting at the ground-truth step: $S_{\text{LF}}(x, y^*) = g_{\text{LF}}(c_{j^*:\ell})$. Given calibration quantile $\hat{q}$, inference sequentially scans suffixes from the right until the score exceeds $\hat{q}$, guaranteeing contiguous interval generation with both lower and upper coverage bounds. Left Filtration naturally suits trajectories where errors accumulate late in the trace, while Right Filtration prunes from the right to preserve a prefix, ideal for early-stage failures.

**3. Two-Way Filtration: dual-intersection constraints and duality of nonconformity scores**
When a decisive error resides near the middle of an execution trace, single-direction filtration retains an excessively wide interval extending all the way to one boundary. Two-Way Filtration (TWF) addresses this limitation by taking the intersection of independent left and right filtrations:
$$F_{\text{TWF}}(x; q) := F_{\text{LF}}(x; q) \cap F_{\text{RF}}(x; q)$$
The paper establishes that the corresponding conformal score collapses to the maximum of the respective directional nonconformity scores: $S_{\text{TWF}}(x, y^*) = \max\big(S_{\text{LF}}(x, y^*), S_{\text{RF}}(x, y^*)\big) = \max\big(g_{\text{LF}}(c_{j^*:\ell}), g_{\text{RF}}(c_{1:j^*})\big)$. This theoretical equivalence converts what appears to be a three-level nested optimization problem into two direct evaluations of monotonic scores, providing sharp localization for middle-phase errors while retaining finite-sample validity.

**4. Automated Agent State Rollback: closed-loop recovery bounded by prediction intervals**
Once a contiguous conformal prediction interval $C(x) = (c_j, \dots, c_k)$ is constructed, the autonomous framework eliminates the unreliability of restarting from a single point prediction. Instead, the agent's execution environment, tool state, and memory are reverted to step $c_j$. Because the theoretical coverage guarantee ensures $\mathbb{P}(y^* \in [c_j, c_k]) \geq 1-\alpha$, this strategy guarantees with high confidence that the rollback rewinds strictly before the decisive fault occurred. Upon resumption, the agent is provided with an augmented prompt describing the failure trajectory and the specific failure mode, enabling it to replan and circumvent prior mistakes at minimal re-execution cost.

## Key Experimental Results

### Main Results
Evaluation was conducted on both the real-world Who&When benchmark (184 human-annotated traces) and large-scale synthetic traces (4,800 trajectories on GSM8k and MATH using MACNET and DyLAN frameworks). At a target coverage of $1-\alpha = 0.8$, algorithms were evaluated on Removal Rate (RR, measuring the fraction of the trajectory successfully pruned; higher indicates a more compact interval) and Number of Function Evaluations (NFE) of the scoring model at test time.

| Dataset / Architecture | Conformal Method | Contiguous | Cov. Upper Bound | Removal Rate (RR ↑) | Average NFE ↓ |
|---|---|---|---|---|---|
| Who&When (Real-world) | Vanilla CP (Baseline) | No | Yes | 0.20 ± 0.06 | $\ell$ |
| Who&When (Real-world) | CRSVP (Tree Baseline) | Yes | No | 0.21 ± 0.04 | $\ell$ |
| Who&When (Real-world) | **Right Filtering (RF)** | **Yes** | **Yes** | **0.31 ± 0.04** | **0.36 $\ell$** |
| GSM8k Left-Dense (Early) | **Right Filtering (RF)** | **Yes** | **Yes** | **0.65 ± 0.01** | **3.08 (vs 8.50)** |
| GSM8k Mid-Dense (Middle) | **Two-Way (TWF)** | **Yes** | **Yes** | **0.63 ± 0.02** | 8.50 |
| GSM8k Right-Dense (Late) | **Left Filtering (LF)** | **Yes** | **Yes** | **0.60 ± 0.01** | **3.70 (vs 8.50)** |

### Ablation Study: Recovery Success Rate vs. Rollback Overhead
On GSM8k variants using MACNET and the fine-tuned Qwen3-1.7B scoring model, automated rollback driven by Left Filtration (LF) was compared against single-step point prediction (Top-1) and Vanilla CP (VCP) at 80% target coverage:

| Dataset Distribution | Method | Success Rate (↑) | Decisive Error Coverage (Target 0.80) | Cost (Redone Steps Ratio ↓) | Note |
|---|---|---|---|---|---|
| Left-Dense | Top-1 Point Prediction | 0.76 ± 0.05 | 0.92 ± 0.03 | 0.83 ± 0.02 | Uncalibrated coverage; high overhead |
| Left-Dense | Vanilla CP | 0.73 ± 0.05 | 0.85 ± 0.03 | 0.79 ± 0.02 | Requires expanding scattered indices |
| Left-Dense | **Left Filtering (LF)** | **0.77 ± 0.04** | **0.81 ± 0.05** | 0.90 ± 0.00 | Exact coverage calibration achieved |
| Mid-Dense | Top-1 Point Prediction | 0.67 ± 0.04 | 0.86 ± 0.04 | 0.56 ± 0.02 | No rigorous uncertainty guarantee |
| Mid-Dense | Vanilla CP | 0.59 ± 0.05 | 0.95 ± 0.02 | 0.65 ± 0.01 | Overcoverage wastes execution steps |
| Mid-Dense | **Left Filtering (LF)** | **0.68 ± 0.05** | **0.81 ± 0.03** | 0.65 ± 0.01 | Highest recovery rate with 81% coverage |
| Right-Dense | Top-1 Point Prediction | 0.71 ± 0.05 | 0.86 ± 0.04 | 0.50 ± 0.02 | Substantial variance across splits |
| Right-Dense | Vanilla CP | 0.70 ± 0.05 | 1.00 ± 0.00 | 0.66 ± 0.02 | 100% overcoverage wastes compute |
| Right-Dense | **Left Filtering (LF)** | **0.75 ± 0.04** | **0.82 ± 0.04** | **0.40 ± 0.01** | Lowest cost with optimal success rate |

### Key Findings
- **Alignment between filtration direction and error distribution**: In real-world multi-agent traces (Who&When), errors concentrate heavily in the earliest stages. Right Filtering achieves a superior removal rate of 0.31, pruning nearly a third of the steps. Conversely, Left Filtration excels on right-dense errors, requiring only 3.7 evaluations on average (under 45% of trajectory length) before early-stopping.
- **Robustness across scoring function capacities**: While point prediction and unconstrained CP collapse when using weak evaluators (naive zero-shot accuracy is merely 0.110 vs. 0.731 for fine-tuned Qwen3-1.7B), sequential filtrations maintain high removal rates even with simple prompting schemes, demonstrating practical value in low-data regimes where fine-tuning is infeasible.
- **Overcoming the overcoverage penalty of discrete sets**: Applying point prediction or non-contiguous VCP sets to rollback requires taking the earliest predicted index, which inflates empirical coverage to 95%-100% and forces agents to redo extensive correct work. Contiguous filtration holds coverage precisely at the nominal 81%-82% level, reducing re-execution cost by up to 39% in late-error regimes.

## Highlights & Insights
- **First principled extension of conformal prediction to contiguous sequences**: While standard conformal prediction yields discrete subsets, this work formalizes monotonic temporal filtrations that guarantee contiguous interval outputs with valid finite-sample upper and lower coverage bounds.
- **Principled bridge between uncertainty quantification and agent fault-tolerance**: The methodology transforms abstract confidence intervals into actionable checkpoint markers for automated rollback, providing autonomous systems with a mathematically grounded self-healing mechanism.

## Limitations & Future Work
- **Single decisive error assumption**: The formal coverage guarantee is established for a single decisive error step. In intricate multi-agent workflows, task failures often stem from accumulated, distributed errors across multiple interacting agents. Extending this framework to set-level recall bounds over multiple fault locations represents a critical next step.
- **Exchangeability requirement under environmental drift**: Valid coverage relies on the standard exchangeability assumption between calibration and test distributions. In production environments where agents encounter continuous distribution shifts or dynamic tool updates, online adaptive conformal methods must be integrated.

## Related Work & Insights
- **vs ECHO [3] / RAFFLES [33]**: These methods rely on multi-agent consensus debates or iterative retrieval to output a single step point prediction, incurring high inference cost without confidence guarantees. The conformal filtration framework is model-agnostic and acts as an uncertainty layer on top of any existing scoring mechanism.
- **vs Hierarchical Conformal Prediction (CRSVP) [21]**: CRSVP maps sequences to binary trees, lacking an upper coverage bound and suffering from rigid interval splits (e.g., adjacent middle steps cannot be isolated without including the entire tree). Directional and two-way filtrations achieve compact intervals without tree constraints and feature tight two-sided bounds.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates directional and bidirectional temporal filtrations in conformal prediction to achieve provable contiguous interval guarantees for agent error attribution.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously tested across human-annotated and large-scale synthetic benchmarks, validating theoretical bounds, scoring robustness, computational efficiency, and downstream rollback.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear theoretical expositions, rigorous proofs, and well-structured empirical demonstrations.
- Value: ⭐⭐⭐⭐⭐ Offers an essential, mathematically grounded uncertainty framework for reliability engineering and automated error recovery in autonomous LLM agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Aegis: Automated Error Generation and Attribution for Multi-Agent Systems](https://en.papernotes.org/ICLR2026/llm_agent/aegis_automated_error_generation_and_attribution_for_multi-agent_systems/)
- [\[NeurIPS 2026\] CLIFT: Conformal Self-Verification for Web Agent Training and Test-Time Scaling](https://en.papernotes.org/NeurIPS2026/llm_agent/clift_conformal_self_verification_for_web_agent_training_and_test_time_scaling/)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)
- [\[NeurIPS 2026\] Beyond LLM-Based Reasoning: Lightweight GNNs for Agent Failure Attribution](https://en.papernotes.org/NeurIPS2026/llm_agent/beyond_llm_based_reasoning_lightweight_gnns_for_agent_failure_attribution/)
- [\[NeurIPS 2026\] Control Charts for Multi-Agent Systems](https://en.papernotes.org/NeurIPS2026/llm_agent/control_charts_for_multi_agent_systems/)

</div>

<!-- RELATED:END -->
