---
title: >-
  [Paper Note] LLMs Improving LLMs: Agentic Discovery for Test-Time Scaling
description: >-
  [NeurIPS 2026][LLM Reasoning][Test-Time Compute] Formulates test-time scaling strategy design as controller synthesis over an offline replay environment with beta parameterization and execution trace feedback, cutting inference tokens by ~70% while improving reasoning accuracy.
tags:
  - NeurIPS 2026
  - LLM Reasoning
  - Test-Time Compute
  - Agentic Discovery
  - Offline Replay Environment
date: 2026-10-30
content_hash: 62ac604543e5873e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/llms_improving_llms_agentic_discovery_for_test_time_scaling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/llms_improving_llms_agentic_discovery_for_test_time_scaling/) for clean math rendering, diagrams, and cross-venue search.

# LLMs Improving LLMs: Agentic Discovery for Test-Time Scaling

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08083](https://arxiv.org/abs/2605.08083)  
**OpenReview**: [https://openreview.net/forum?id=oH6xObXkeJ](https://openreview.net/forum?id=oH6xObXkeJ)  
**Code**: [https://github.com/zhengkid/AutoTTS](https://github.com/zhengkid/AutoTTS)  
**Area**: Reasoning  
**Keywords**: test-time compute scaling, agentic discovery, offline replay environment, policy search, width-depth control  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/llms_improving_llms_agentic_discovery_for_test_time_scaling/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/llms_improving_llms_agentic_discovery_for_test_time_scaling/)  

## TL;DR
AutoTTS introduces an environment-driven framework that casts test-time scaling strategy design into code-level controller synthesis over an offline replay MDP, utilizing scalar beta parameterization and execution trace feedback to automatically discover inference allocation algorithms that outperform strong handcrafted baselines at minimal search cost.

## Background & Motivation
Test-time scaling (TTS) has emerged as a cornerstone for enhancing large language model performance on complex multi-step reasoning by allocating additional compute during inference. How effectively a model reasons depends not merely on the gross compute budget allocated, but critically on how that budget is distributed dynamically across exploration width and reasoning depth. However, existing TTS strategies are overwhelmingly handcrafted: researchers manually devise branching, probing, pruning, and stopping heuristics based on intuition, leaving vast territories of the computation-allocation space unexplored and demanding costly trial-and-error hyperparameter tuning.

Viewed through a structured search space lens, both width-expanding methods (such as majority voting over parallel rollouts in Self-Consistency) and depth-expanding approaches (such as iterative step extension) represent isolated, manually fixed policies within a broader width-depth control space. Yet, automating the discovery of optimal control policies with LLM coding agents encounters two fundamental roadblocks: evaluating candidate controllers via live model sampling incurs prohibitive inference costs during multi-round search, and automated coding agents tend to expose excessive hyperparameters that quickly overfit the search benchmarks through brittle, over-aggressive pruning thresholds while coarse scalar accuracy-cost metrics fail to provide diagnostic causal feedback.

To address this challenge, this paper fundamentally reframes the research paradigm: shifting human effort from manually hand-crafting specific heuristics to constructing discovery environments. **Core idea: formulate width-depth test-time scaling as controller synthesis over an offline replay environment of pre-collected reasoning trajectories and intermediate probe signals, enforcing monotone single-scalar $\beta$ parameterization and execution trace feedback to empower coding agents to discover superior Pareto-optimal allocation controllers.**

## Method

### Overall Architecture
AutoTTS operationalizes test-time compute allocation as a controller synthesis task within an offline replay Markov Decision Process (Replay MDP). In the preparation phase, an offline dataset of reasoning trajectories is sampled from the base LLM on a search benchmark with fixed token intervals, pre-generating intermediate probe answers so that any subsequent controller evaluation requires zero online LLM calls.

In the discovery loop, Claude Code acts as the explorer agent across multiple iterative rounds. In each round, the agent inspects the accumulated exploration history—comprising previous controller implementations, empirical accuracy-cost scaling curves, and fine-grained execution decision traces—to diagnose failure modes such as premature pruning or idle overthinking. The agent proposes updated Python controller code; the environment verifies it across a continuous sweep of the trade-off scalar $\beta$ on the search set without online generation; and the Pareto-optimal controller is selected and deployed to held-out test benchmarks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Offline Data Collection<br/>Fixed-interval trajectories and intermediate probe signals"] --> B["Offline Replay Environment<br/>Zero-LLM-cost deterministic execution of control actions"]
    B --> C["Single-Scalar Beta Parameterization<br/>Monotone mapping constraint preventing hyperparameter overfitting"]
    C --> D["Execution Trace Diagnostic Feedback<br/>Logging fine-grained branch expansion/pruning/stopping dynamics"]
    D --> E["Claude Code Controller Synthesis Loop<br/>Proposing and evolving Confidence Momentum Controllers"]
    E -->|Update history and Pareto frontier| B
    E --> F["Discovered Controller Deployment (CMC)<br/>Zero-shot evaluation on held-out benchmarks and cross-model setups"]
```

### Key Designs

**1. Offline Replay Environment: Zero-Inference-Cost Deterministic Simulation**
Evaluating proposed controllers via live generation is computationally prohibitive for iterative discovery. AutoTTS pre-collects $N$ independent reasoning trajectories from the base LLM for each problem, partitioning each rollout into fixed-length segments of $\Delta$ tokens and pre-extracting intermediate probe answers $\omega_{i,k}$. At any decision state $s_t$, the controller selects an atomic action from:
$$\mathcal{A}(s_t)=\{\texttt{BRANCH}\} \cup \{\texttt{CONTINUE}(i)\} \cup \{\texttt{PROBE}(i)\} \cup \{\texttt{PRUNE}(i)\} \cup \{\texttt{ANSWER}\}$$
Every action is resolved deterministically by reading pre-stored buffers: $\texttt{PROBE}$ looks up the cached intermediate answer without inference cost, and $\texttt{BRANCH}$ activates another pre-sampled trajectory index. This design cuts online LLM inference to zero during search, making rapid iterative exploration and multi-parameter sweeps practically feasible.

**2. Single-Scalar Beta Parameterization: Constraining Search Space to Prevent Overfitting**
Initial unconstrained exploration showed that coding agents frequently introduce up to 10 independent hyperparameters, rapidly collapsing onto brittle edge-case heuristics on the search set (such as overly aggressive pruning thresholds) that fail to generalize. AutoTTS restricts each controller candidate to expose exactly one tunable scalar parameter $\beta \in [0, 1]$, requiring the controller to implement a strictly monotone mapping function from $\beta$ to all internal operational parameters (where larger $\beta$ strictly grants a higher token budget). This collapses a chaotic high-dimensional search space into a coherent one-dimensional Pareto curve and prevents discovery agents from overfitting to task-specific thresholds.

**3. Execution Trace Feedback: Actionable Diagnostic Signals Beyond Scalar Metrics**
Scalar accuracy and token counts indicate *whether* a candidate controller performed well, but reveal nothing about *why* it failed. AutoTTS equips the discovery history with step-by-step Execution Traces, logging active branch counts, depth distributions, probe consensus values, and individual branch lifespans over time. When an explorer agent sees accuracy plummet at low budgets, the trace reveals whether valid reasoning paths were prematurely pruned or whether termination was triggered on transient consensus, enabling targeted algorithmic improvements such as trend momentum in subsequent proposals.

**4. Confidence Momentum Controller (CMC): Four-Way Coordinated Inference Allocation**
The optimal controller synthesized by AutoTTS, termed the Confidence Momentum Controller (CMC), features four organically interconnected mechanisms that would be difficult to engineer manually:
- **Trend-based Stopping**: Instead of halting upon hitting an instantaneous confidence threshold, CMC tracks an Exponential Moving Average (EMA) of candidate pool confidence and only terminates when the EMA level is sufficiently high and its derivative momentum is non-negative, effectively guarding against premature exits caused by transient consensus spikes.
- **Coupled Width-Depth Control**: Branching and deepening are dynamically coordinated through confidence momentum differentials: sharp confidence gains suppress the spawning of new branches to conserve tokens, whereas stagnation or regression immediately triggers width expansion.
- **Alignment-Aware Depth Allocation**: In each execution cycle, branches whose intermediate answers align with the current pool majority receive burst depth probe allocations, concentrating compute on promising consensus trajectories while keeping alternative hypotheses alive.
- **Conservative Branch Abandonment**: Branches are pruned only after deviating from the consensus for a sustained patience window, and at least two active branches are strictly preserved to eliminate premature single-chain collapse.

### A Worked Example
Consider an explorer solving an olympiad-level AIME problem with CMC under budget $\beta=0.5$:
Initially, the controller triggers $\texttt{BRANCH}$ to spawn 4 candidate branches, stepping each forward by 500 tokens to invoke $\texttt{PROBE}$. The revealed answers are divergent, yielding a low pool EMA confidence and negative momentum, which automatically prompts the controller to spawn 2 additional branches.
At depth 1500 tokens, branches 1, 2, and 4 converge on a common candidate answer $X$, generating a sharp positive EMA delta. CMC immediately allocates burst depth steps ($\texttt{CONTINUE}$) to these three aligned branches, while stalling depth progression on deviant branches 3 and 5.
By depth 2500 tokens, branches 3 and 5 exceed their deviation patience limit and are cleanly $\texttt{PRUNE}$d, while branch 6 is preserved as a safeguard. The pool consensus is robust, EMA confidence crosses the termination threshold with non-negative momentum, and CMC triggers $\texttt{ANSWER}$ to return the majority answer. Total token expenditure is reduced by nearly 70% compared to full parallel sampling while reliably preserving reasoning accuracy.

## Key Experimental Results

### Main Results
Evaluation was conducted across four model scales of Qwen3 (0.6B, 1.7B, 4B, and 8B). The controller was discovered exclusively on AIME24 over 5 search rounds and evaluated zero-shot on held-out benchmarks AIME25 and HMMT25 against standard Self-Consistency (SC@64), Adaptive Consistency (ASC), Early-Stopping SC (ESC), and Parallel-Probe.

| Benchmark & Base Model | Strategy Type | Accuracy (%) | Total Tokens | Relative Token Savings vs SC@64 |
|------------------------|---------------|--------------|--------------|---------------------------------|
| **Qwen3-1.7B / AIME25 (Held-out)** | | | | |
| SC @ 64 | Handcrafted | 44.4 | 1054.1k | - |
| ASC | Handcrafted | 44.4 | 600.9k | 43.0% |
| ESC | Handcrafted | 44.4 | 913.8k | 13.3% |
| Parallel-Probe | Handcrafted | 44.7 | 775.8k | 26.4% |
| **AutoTTS ($\beta=0.5$)** | **Discovered** | **46.7** | **327.9k** | **68.9%** |
| **AutoTTS ($\beta=1.0$)** | **Discovered** | **49.0** | **612.6k** | **41.9%** |
| **Qwen3-4B / HMMT25 (Held-out)** | | | | |
| SC @ 64 | Handcrafted | 43.6 | 1168.3k | - |
| ASC | Handcrafted | 44.0 | 388.9k | 66.7% |
| ESC | Handcrafted | 43.6 | 990.2k | 15.2% |
| Parallel-Probe | Handcrafted | 44.7 | 872.3k | 25.3% |
| **AutoTTS ($\beta=0.5$)** | **Discovered** | **45.7** | **365.0k** | **68.8%** |
| **AutoTTS ($\beta=1.0$)** | **Discovered** | **46.5** | **686.8k** | **41.2%** |
| **Cross-Model Average / Held-out Avg.** | | | | |
| SC @ 64 | Handcrafted | 45.2 | 1107.9k | - |
| **AutoTTS ($\beta=0.5$)** | **Discovered** | **45.3** | **338.2k** | **69.5%** |
| **AutoTTS ($\beta=1.0$)** | **Discovered** | **47.1** | **646.6k** | **41.6%** |

### Ablation Study
The ablation study validates the core design components averaged across all four Qwen3 model scales on AIME24, AIME25, and HMMT25.

| Experimental Configuration | AIME24 Acc. (%) | AIME25 Acc. (%) | HMMT25 Acc. (%) | Overall Avg. Acc. (%) | Avg. Token Usage | Search Cost ($) |
|----------------------------|-----------------|-----------------|-----------------|----------------------|------------------|-----------------|
| **AutoTTS (Full Model)** | **65.2** | **57.6** | **36.5** | **53.1** | 575.5k | **$39.9** |
| w/o Beta Parameterization | 60.7 | 54.4 | 31.9 | 49.0 | 93.3k | $46.4 |
| w/o Execution Traces | 64.0 | 56.7 | 34.1 | 51.6 | 824.3k | $30.9 |

### Key Findings
- **Beta parameterization prevents severe search overfitting**: Without beta parameterization, the agent introduced an unconstrained set of hyperparameters that overfit to AIME24 with extreme pruning rules (reducing tokens to 93.3k), causing held-out test accuracy to collapse by 4.1% (from 53.1% to 49.0%).
- **Execution traces are essential for diagnostic synthesis**: Deprived of execution traces, the agent could not identify where computation was wasted, resulting in bloated token expenditures (824.3k vs. 575.5k) and degraded accuracy (51.6% vs. 53.1%).
- **Surpassing handcrafted Pareto frontiers**: At low budgets ($\beta=0.5$), CMC matches or exceeds full SC@64 accuracy while reducing token usage by 69.5%; at higher budgets ($\beta=1.0$), it suppresses unproductive reasoning noise and pushes absolute accuracy beyond all handcrafted baselines in 5 out of 8 benchmark setups.
- **Cross-model and cross-domain generalization**: When evaluated on DeepSeek-R1-Distill-Llama-8B on HMMT25, CMC ($\beta=1.0$) attained 27.2% accuracy (surpassing SC@64 at 26.7%) using nearly 45% fewer tokens. On the graduate-level multidisciplinary benchmark GPQA-Diamond, CMC ($\beta=0.5$) achieved 41.6% accuracy using just 151.0k tokens (vs. 41.3% and 510.0k tokens for SC@64).

## Highlights & Insights
- **Paradigm shift toward environment construction**: AutoTTS proves that the most productive investment of human research effort is constructing tractable, informative discovery environments rather than manually tuning brittle stopping thresholds.
- **Replay MDP resolves the evaluation bottleneck**: By decoupling controller execution from online token generation, the framework reduces the search cost of discovering state-of-the-art TTS controllers to $39.9 and 160 minutes.
- **Synergistic multi-mechanism coordination**: The discovered EMA trend momentum coupled with alignment-aware depth bursts exemplifies emergent algorithmic complexity that is practically unattainable through manual heuristics alone.

## Limitations & Future Work
- **Restricted atomic action set**: The current environment is limited to fixed token-interval slicing and branch-level pruning, without yet accommodating variable-interval generation, tree back-tracking, or dynamic prefix rewriting.
- **Reliance on frontier proprietary coding agents**: Discovery currently relies on Claude Code; exploring whether open-source coding agents can replicate this level of iterative controller synthesis remains an open question.
- **Static trajectory sampling distribution**: Because replay buffers are generated at a fixed temperature and prompt setup, the framework cannot evaluate interactive TTS algorithms that dynamically adapt decoding temperature or prompt conditioning mid-rollout.

## Related Work & Insights
- **vs Parallel-Probe**: While Parallel-Probe pioneered 2D probing with handcrafted pruning rules, AutoTTS uses the same probing primitives to automatically synthesize CMC, discovering momentum smoothing and depth-burst allocation that significantly outperform Parallel-Probe's heuristics.
- **vs FunSearch & Meta-Harness**: Inheriting the spirit of LLM-driven program evolution and execution trace feedback, AutoTTS extends automated algorithm discovery to test-time compute allocation for the first time, addressing evaluation cost through offline replay.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates test-time scaling as an algorithmic search problem over an offline replay MDP, pioneering environment-driven TTS discovery.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously evaluated across 4 model scales, held-out math benchmarks, cross-architecture models (Llama-based), and cross-domain reasoning (GPQA).
- Writing Quality: ⭐⭐⭐⭐⭐ Formulates the control space clearly and provides thorough analysis of the discovered algorithmic mechanisms.
- Value: ⭐⭐⭐⭐⭐ Highly cost-effective ($39.9 discovery budget) with immediately practical deployment value for cost-effective inference serving.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] ExComm: Exploration-Stage Communication for Error-Resilient Agentic Test-Time Scaling](https://en.papernotes.org/NeurIPS2026/llm_reasoning/excomm_exploration_stage_communication_for_error_resilient_agentic_test_time_sca/)
- [\[NeurIPS 2026\] Consilience for Verifier-Free Test-Time Scaling](https://en.papernotes.org/NeurIPS2026/llm_reasoning/consilience_for_verifier_free_test_time_scaling/)
- [\[NeurIPS 2026\] Predicting and Improving Test-Time Scaling Laws via Reward Tail Guided Search](https://en.papernotes.org/NeurIPS2026/llm_reasoning/predicting_and_improving_test_time_scaling_laws_via_reward_tail_guided_search/)
- [\[NeurIPS 2026\] Test Time Scaling with Diffusion Language Models via Reward Guided Stitching](https://en.papernotes.org/NeurIPS2026/llm_reasoning/test_time_scaling_with_diffusion_language_models_via_reward_guided_stitching/)
- [\[NeurIPS 2026\] Provable Test-Time Scaling for Beam Search in LLM Reasoning](https://en.papernotes.org/NeurIPS2026/llm_reasoning/provable_test_time_scaling_for_beam_search_in_llm_reasoning/)

</div>

<!-- RELATED:END -->
