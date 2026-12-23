---
title: >-
  [Paper Note] Automata from Agent Traces: Failure and Next-Step Prediction
description: >-
  [NeurIPS 2026][LLM Agent][Finite-State Machine] This paper demonstrates that collapsing unstructured LLM-agent execution traces into a compact finite-state machine (7–43 states) in milliseconds provides a hyperparameter-free structural substrate that unifies workflow memory, next-step prediction, and early failure monitoring.
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "Finite-State Machine"
  - "Runtime Monitoring"
  - "Failure Prediction"
  - "Next-Step Prediction"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_agent/automata_from_agent_traces_failure_and_next_step_prediction/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_agent/automata_from_agent_traces_failure_and_next_step_prediction/) for clean math rendering, diagrams, and cross-venue search.

# Automata from Agent Traces: Failure and Next-Step Prediction

**Conference**: NeurIPS 2026  
**arXiv**: [2608.23670](https://arxiv.org/abs/2608.23670)  
**OpenReview**: [https://openreview.net/forum?id=taEDHOLbwW](https://openreview.net/forum?id=taEDHOLbwW)  
**Paper**: [https://arxiv.org/abs/2608.23670](https://arxiv.org/abs/2608.23670)  
**Area**: LLM Agent  
**Keywords**: LLM Agent, Finite-State Machine, Runtime Monitoring, Failure Prediction, Next-Step Prediction  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_agent/automata_from_agent_traces_failure_and_next_step_prediction/](https://en.papernotes.org/NeurIPS2026/llm_agent/automata_from_agent_traces_failure_and_next_step_prediction/)  

## TL;DR
This paper demonstrates that collapsing unstructured LLM-agent execution traces into a compact finite-state machine (7–43 states) in milliseconds provides a hyperparameter-free structural substrate that unifies workflow memory, next-step prediction, and early failure monitoring.

## Background & Motivation
Autonomous agents powered by large language models (LLMs) are increasingly deployed in real-world environments to execute complex multi-step tasks such as software engineering, web navigation, and tool orchestration. Despite their remarkable capabilities, the behavioral structure of these agents remains largely opaque. Raw agent traces interleave extended chain-of-thought reasoning with tool invocations, resisting both formal safety auditing and real-time anomaly detection during production deployments.

The fundamental difficulty in recovering this latent behavioral structure stems from the limitations of existing abstraction paradigms. Prior techniques either analyze individual traces locally with prompt-based reflection, or extract rigid, linear workflows strictly from successful runs, thereby discarding the cross-run topology that governs agent dynamics. Conversely, classical grammatical inference algorithms such as RPNI and k-Tails operating in positive-only regimes suffer from Gold's theorem, leading either to over-generalized single-state acceptors or catastrophic state explosion with tens of thousands of states and sparse observations.

To overcome these obstacles, this paper observes that agent behavior is strongly constrained by the system prompt and predefined tool interfaces, yielding execution traces over small, bounded alphabets of only 6 to 42 action symbols. **The core idea is to leverage the bounded action alphabet of LLM agents and fold the trace prefix tree via a last-activity right congruence into a compact, deterministic finite-state machine (FSM), establishing a single structural substrate for workflow memory, next-step prediction, and sub-linear regret runtime failure prevention.**

## Method

### Overall Architecture
The framework casts behavioral recovery as an inverse problem that reconstructs a deterministic finite-state machine $\mathcal{M}=(Q, \mathcal{A}, \delta, q_0, Q)$ from positive execution traces alone. The pipeline begins by extracting activity symbols from heterogeneous message logs via deterministic, prioritized parsing rules (tool calls, action tags, command tokens). All activity sequences are then inserted into a prefix tree (Trie). Next, states sharing the same incoming activity are merged via a last-activity right congruence quotient, followed by the filtering of isolated, singular transitions. The resulting directly-follows automaton serves as a unified substrate to compute transition probabilities for next-step prediction and extract per-state statistical metrics for early runtime monitoring.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Agent Trajectories<br/>Role / Content / Tool Calls"] --> B["Activity Mapping & Alphabet Discretization<br/>Priority: Tool Call / Action Tag / Command"]
    B --> C["Trie Construction & Last-Activity Congruence Merge<br/>Quotient Folding to |A|+1 States"]
    C --> D["Rare-Transition Pruning & Directly-Follows FSM<br/>Filter Single-Occurrence Transitions"]
    D --> E["Unified Structural Substrate"]
    E --> F["Next-Step Prediction via Minimal Context<br/>Transition Probabilities + Top-15 Continuations"]
    E --> G["Online Monitor & Early Termination<br/>Cumulative Log-Likelihood Ratio & Cycle-Rate"]
```

### Key Designs

**1. Compact Quotient Folding via Last-Activity Right Congruence: Hyperparameter-Free Construction without State Explosion**

In the absence of negative examples, classical automata learning algorithms struggle to strike a balance between over-merging and state bloat. This work exploits the structural reality that agent actions are determined by the immediate execution context, defining a right congruence relation over trie states based on their incoming activity:
$$q \sim q' \iff \kappa(q) = \kappa(q')$$
where $\kappa(q)$ denotes the activity labeling the incoming transition into state $q$ (with $\kappa(q_\varepsilon) = \mathrm{init}$ for the root). Merging states within the same congruence class collapses the prefix tree into a deterministic directly-follows automaton with exactly $|Q| = |\mathcal{A}| + 1$ states in linear time $\mathcal{O}(N\bar{T}\cdot|\mathcal{A}|)$. This construction guarantees complete preservation of training replay fitness while executing in milliseconds without any hyperparameter tuning.

**2. Transition Estimator Concentration and Likelihood-Ratio Optimality: Statistical Guarantees for Failure Detection**

Because the state space is compact and aggregates dense observations per state, the empirical transition distribution $\hat{P}(a\mid q)$ enjoys a total-variation concentration bound:
$$\Pr\left(\|\hat{P}(\cdot\mid q) - P^*(\cdot\mid q)\|_{\mathrm{TV}} \geq \epsilon + \frac{\alpha|\mathcal{A}|}{n_q + \alpha|\mathcal{A}|}\right) \leq 2|\mathcal{A}|\exp\left(-\frac{n_q\epsilon^2}{2}\right)$$
Modeling successful and failing traces as FSM-structured mixture distributions over the shared state space, the per-trace surprise difference $\mathrm{CE}^-(\tau) - \mathrm{CE}^+(\tau)$ emerges as a Neyman–Pearson-optimal statistic for separating successes from failures up to $\mathcal{O}(1/\sqrt{n_q})$ estimation error. Combining per-state visit frequencies, message length dynamics, error rates, and temporal entropy allows lightweight classifiers to capture complex execution failures without black-box neural overhead.

**3. Online Monitoring with Cumulative Log-Likelihood Ratios: Sub-Linear Regret Early Stopping**

To detect runtime anomalies before full sequence rollout, an online monitor tracks the cumulative log-likelihood ratio $L_t(\tau) = \sum_{s\le t}[\log \hat{P}^-(a_s\mid q_s) - \log \hat{P}^+(a_s\mid q_s)]$ along with the empirical cycle-rate. The online decision rule satisfies a sub-linear regret bound against the optimal hindsight state-dependent threshold policy:
$$\mathrm{Regret}(T) \leq B\sqrt{2T\log|Q|} + \frac{T|\mathcal{A}|}{\sqrt{n_q}}$$
Because $|Q|$ is compact (7–43 states), the $\sqrt{\log|Q|}$ term remains negligible. Operating with a replay latency of only $0.006\,\mathrm{ms}$ per step, the monitor detects pathological loops and triggers early termination before severe token and API waste occur.

**4. Minimal Context Prompting (ASG-minimal): Preventing Information Overload in Next-Action Prediction**

When supplying FSM structural knowledge to prompt an LLM predictor, providing a comprehensive serialization of all graph nodes and edge lists (ASG-full) causes prompt bloat and distracts the model from local decisions. The authors propose a minimal context format (ASG-minimal) that provides only the dominant next-action probabilities from the current state alongside the top-15 most frequent multi-step continuation paths. This provides precise directional priors without degrading reasoning capacity.

### A Worked Example / Execution Flow
Taking a software development task from SWE-agent as an illustrative scenario:
1. **Trajectory Parsing**: The agent initiates debugging, and its raw tool messages are mapped to a structured sequence of actions: `[search, navigate, edit, execute, submit]`.
2. **State Transition**: The agent traverses the compact 25-state automaton, updating its current state $q_t$ at each step based on the emitted action.
3. **Runtime Monitoring in Action**: In a failing trajectory, the agent becomes trapped in a tight loop oscillating between `search` and `edit`. The cycle-rate metric spikes past the decision threshold of 0.778 at 32% of trace progress. The monitor immediately triggers early termination, preserving 68% of the remaining compute budget. In contrast, a successful trajectory explores the search-edit-execute path and terminates at `submit`.

## Key Experimental Results

### Main Results
The proposed FSM was evaluated across 12 diverse public datasets spanning coding, web browsing, operating system automation, and safety benchmarks against grammatical inference (RPNI, Alergia, k-Tails), hidden Markov models (HMM), and workflow mining baselines:

| Dataset | Alphabet $|\mathcal{A}|$ | Ours $|Q|$ (Fit) | RPNI $|Q|$ (Fit) | Alergia $|Q|$ (Fit) | Compression (vs. RPNI) |
|---|---|---|---|---|---|
| SWE-agent | 24 | 25 (0.999) | 59,510† (0.646) | 35 (0.999) | 2,380× |
| WebArena | 24 | 25 (1.000) | 382 (1.000) | 149 (1.000) | 15× |
| AgentNet | 24 | 25 (1.000) | 62,495† (0.742) | 45 (1.000) | 2,500× |
| tau2-bench (air) | 17 | 18 (1.000) | 6,506† (0.844) | 23 (0.999) | 361× |
| tau2-bench (ret) | 18 | 19 (1.000) | 14,249† (0.837) | 25 (1.000) | 750× |
| tau2-bench (tel) | 42 | 43 (1.000) | 63,897† (0.491) | 75 (0.999) | 1,486× |
| ATBench | 14 | 15 (1.000) | 899† (0.984) | 15 (1.000) | 60× |
| OSWorld | 26 | 27 (0.997) | 38,232† (0.706) | 31 (0.999) | 1,416× |

*(Note: † indicates RPNI reached the 120-second execution timeout.)*

In LLM-based next-step action prediction using GPT-4.1-mini, providing the FSM minimal context outperforms the state-of-the-art Agent Workflow Memory (AWM) across all evaluated benchmarks:

| Dataset | Sample Size $N$ | AWM Top-1 (%) | Ours FSM Top-1 (%) | Gain ($\Delta$) |
|---|---|---|---|---|
| WebArena | 4,800 | 65.5 | 81.2 | +15.7pp |
| SWE-smith | 300 | 74.7 | 100.0 | +25.3pp |
| SWE-agent | 1,200 | 67.7 | 70.5 | +2.8pp |
| tau2-bench (tel) | 1,095 | 28.5 | 45.6 | +17.1pp |
| tau2-bench (ret) | 1,095 | 52.9 | 65.1 | +12.2pp |
| tau2-bench (air) | 480 | 56.5 | 57.3 | +0.8pp |
| ATBench | 600 | 47.8 | 62.5 | +14.7pp |
| OSWorld | 1,286 | 55.0 | 70.7 | +15.7pp |

### Ablation Study

**FSM Context Formatting Ablation (tau2-bench retail, $N=1,095$, GPT-4.1-mini Top-1 %)**

| Context Format Config | Top-1 Accuracy (%) | Note |
|---|---|---|
| No memory (raw trace prefix only) | 27.6 | Unconditioned baseline |
| AWM (linear success workflows) | 52.9 | Longest common subsequence of successes only |
| ASG-full (full state + transition graph) | 52.2 | Overly verbose graph prompt dilutes attention |
| ASG++ (ASG-full + multi-step continuations) | 49.2 | Excessive context exacerbates hallucination |
| ASG-success (success-only graph structure) | 50.3 | Lacks coverage over recovery and failure paths |
| **ASG-minimal (Ours: local probabilities + top-15 paths)** | **65.1** | **Optimal balance of guidance and compactness** |

### Key Findings
- **State-Decomposed Features Outperform Raw Aggregates**: In failure prediction, raw trace length achieves only 0.659 AUROC on SWE-agent, whereas FSM per-state features achieve 0.790 AUROC (and up to 0.941 on telecom tasks). Successful trajectories concentrate tightly on 9 out of 25 states along the `search` $\to$ `edit` $\to$ `submit` backbone, whereas failures disperse across all 25 states.
- **Compute Savings via Early Stopping**: On SWE-agent, the online monitor intercepts failures at 32% mean trace completion with 85.9% precision and 95.5% recall, saving 68% of unneeded inference compute. At a higher threshold (cycle-rate > 0.957), it achieves 100% precision with zero false alarms.
- **Model-Agnostic Behavioral Topology**: Across tau2-bench suites evaluated with four different foundation models (GPT-4.1, Claude 3.7 Sonnet, GPT-4.1-mini, o4-mini), an FSM extracted across all models achieves 1.000 replay fitness on each individual model. The cross-model failure prediction AUROC averages 0.786, demonstrating that behavioral topology is governed primarily by task and environment harnesses rather than model identity.

## Highlights & Insights
- **Remarkable Empirical Compactness**: Despite the wide perception that open-ended agent traces are chaotic, collapsing traces via last-activity equivalence bounds state spaces to between 7 and 43 states across 12 realistic benchmarks, retaining $\ge 99.7\%$ replay fitness.
- **Unified Mathematical Foundation**: The approach bridges classical formal language theory and non-parametric statistical estimation, proving that a single deterministic FSM can concurrently optimize workflow memory, next-token cross-entropy, and runtime martingale anomaly detection.
- **Minimalist Prompt Engineering**: Demonstrates that raw graph dumps harm downstream LLM performance; providing localized transition probabilities alongside top continuation snippets delivers the highest predictive fidelity.

## Limitations & Future Work
- **Reliance on Format-Specific Extractors**: The activity extraction function $\phi$ requires manual specification of regex rules for tools and commands. Automated, unsupervised symbol discovery from raw natural language traces remains an open problem.
- **Vulnerability to Distribution-Preserving Adversaries**: Because the automaton enforces the directly-follows binary closure, crafted adversarial traces that maintain valid local bigram frequencies will be accepted despite global semantic divergence.
- **Cross-Model Probability Calibration Gap**: Although structural topology is model-invariant, quantitative transition probabilities still exhibit a model-specific gap (0.786 cross-model AUROC vs. 0.877 self-model AUROC).

## Related Work & Insights
- **vs. Agent Workflow Memory (AWM)**: AWM relies strictly on success labels and linear string alignments, failing on cyclical behaviors or low-success benchmarks; the proposed FSM models both successes and failures as branching graphs with state-level distributions.
- **vs. Classical Automata Learning (RPNI / Alergia)**: Traditional methods suffer quadratic time complexity and state explosions ($>50,000$ states); this approach builds in linear time ($\le 110\,\mathrm{ms}$) with deterministic $|\mathcal{A}|+1$ state bounds.
- **vs. Guardrail Systems (AgentSpec / ShieldAgent / ProbGuard)**: Previous monitors require manually authored policy rules or costly neural inference; this FSM executes in $0.006\,\mathrm{ms}$ per step with formal sub-linear regret guarantees.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant formalization of the last-activity congruence that solves the positive-only inference dilemma for LLM agents.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 12 datasets, 9 baseline paradigms, ablation studies, and theoretical regret proofs.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation, rigorous theorems, and compelling experimental narrative.
- Value: ⭐⭐⭐⭐⭐ Offers immediate engineering utility for real-time safety auditing and cost reduction in production agent systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems](agentforesight_online_auditing_for_early_failure_prediction_in_multi_agent_syste.md)
- [\[NeurIPS 2026\] Tracing Agentic Failure from the Flow of Success](tracing_agentic_failure_from_the_flow_of_success.md)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)
- [\[NeurIPS 2026\] Beyond LLM-Based Reasoning: Lightweight GNNs for Agent Failure Attribution](https://en.papernotes.org/NeurIPS2026/llm_agent/beyond_llm_based_reasoning_lightweight_gnns_for_agent_failure_attribution/)
- [\[NeurIPS 2026\] TIER: Trajectory-Invariant Execution Rewards for Multi-Step Tool Composition](https://en.papernotes.org/NeurIPS2026/llm_agent/tier_trajectory-invariant_execution_rewards_for_multi-step_tool_composition/)

</div>

<!-- RELATED:END -->
