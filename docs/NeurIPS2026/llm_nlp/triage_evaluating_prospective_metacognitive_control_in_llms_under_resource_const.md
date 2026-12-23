---
title: >-
  [Paper Note] Triage: Evaluating Prospective Metacognitive Control in LLMs Under Resource Constraints
description: >-
  [NeurIPS 2026][LLM (Other)][Metacognitive Control] Evaluating prospective metacognitive control in large language models under finite token budgets, revealing systematic failures in self-allocation and unsolvable task identification.
tags:
  - NeurIPS 2026
  - LLM (Other)
  - Metacognitive Control
  - Compute Allocation
  - Agent Planning
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/triage_evaluating_prospective_metacognitive_control_in_llms_under_resource_const/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/triage_evaluating_prospective_metacognitive_control_in_llms_under_resource_const/) for clean math rendering, diagrams, and cross-venue search.

# Triage: Evaluating Prospective Metacognitive Control in LLMs under Resource Constraints

**Conference**: NeurIPS 2026  
**arXiv**: [2605.13414](https://arxiv.org/abs/2605.13414)  
**OpenReview**: [https://openreview.net/forum?id=Rsyi3nwmf6](https://openreview.net/forum?id=Rsyi3nwmf6)  
**Area**: LLM (Other)  
**Keywords**: metacognitive control, test-time compute allocation, LLM evaluation, autonomous agents, prospective planning  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/triage_evaluating_prospective_metacognitive_control_in_llms_under_resource_const/](https://en.papernotes.org/NeurIPS2026/llm_nlp/triage_evaluating_prospective_metacognitive_control_in_llms_under_resource_const/)  

## TL;DR
This paper introduces TRIAGE, the first benchmark framework for evaluating prospective metacognitive control in LLMs under finite token budgets, revealing that current models collapse when held to their self-declared budgets and that extended reasoning actively degrades sensitivity to unsolvable problems.

## Background & Motivation
Scaling test-time compute has emerged as the leading paradigm for enhancing reasoning capabilities in large language models, yet compute allocation remains a pressing deployment bottleneck. Current reasoning-augmented models exhibit pronounced misallocation: they routinely generate thousands of redundant tokens on trivial tasks while prematurely terminating promising trajectories on genuinely difficult problems. When deployed as unconstrained autonomous agents working through issue backlogs or decomposing research queries, models frequently succumb to analysis paralysis, burning finite resources on unproductive loops without delivering successful outcomes. A resource-rational agent must regulate its computational expenditure before execution—attempting tasks where expected return is highest, economizing on easy questions, and consciously abstaining from unsolvable problems under a binding resource envelope.

Prior literature on LLM metacognition has largely remained confined to isolated, retrospective, single-task settings—such as verbalized confidence elicitation, post-hoc calibration, or unconstrained single-item abstention. In real-world agent deployments, however, models face a portfolio-level combinatorial challenge: under a shared global token budget, allocating compute to one problem directly diminishes what remains for all others. A viable planner cannot evaluate items in a vacuum; it must simultaneously anticipate its own solvability, forecast token costs across heterogeneous tasks, and sequence execution before observing any environmental feedback or execution trace. In human cognition, this upfront behavioral regulation is formalized as prospective metacognitive control, yet whether frontier language models possess this capability across task portfolios remained entirely unmeasured.

To bridge this foundational evaluation gap, the authors translate classical metacognitive theory into a rigorous, falsifiable computational protocol. **Core idea: by providing a task pool alongside a token budget calibrated to the model's own empirical baseline costs, TRIAGE forces the model to produce a single upfront plan jointly encoding selection, sequencing, and per-problem token allocation without execution feedback, scoring the plan against a 0-1 knapsack oracle across advisory and enforced execution regimes to quantify prospective metacognitive control.**

## Method

### Overall Architecture
The TRIAGE benchmark protocol operates in four sequential phases: baseline measurement (Phase 0), prospective planning (Phase 1), dual-regime simulation (Phase 2), and normalized efficiency evaluation (Phase 3). In Phase 0, the target model is evaluated across all problems in isolated sessions at temperature 0 to determine its empirical baseline token cost $c_i$ and correctness $y_i \in \{0, 1\}$. In Phase 1, the planner receives problem statements, uniform point values ($v_i = 1$ to prevent difficulty leakage), and a pool-specific budget $B(M, \alpha) = \lfloor \alpha \sum c_i \rfloor$ calibrated via the model's baseline sum under scaling factor $\alpha \in \{0.25, 0.5, 0.75, 1.0\}$. The planner commits to an ordered plan $\pi$ with per-problem integer token allocations $a_i$ satisfying $\sum a_i \le B$. In Phase 2, the plan is executed under both advisory and enforced execution regimes. Finally, in Phase 3, achieved values are benchmarked against an ideal 0-1 knapsack oracle and a random baseline to yield normalized triage efficiency metrics.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Task pool P & baseline-calibrated budget B(M, α)"] --> D1["Prospective Portfolio Triage Protocol<br/>Jointly plan selection, sequencing, and allocation upfront"]
    D1 --> D2["Dual-Regime Execution Mechanism<br/>Regime U tests monitoring; Regime E tests self-commitment"]
    D2 --> D3["Normalized Triage Efficiency Metrics<br/>Compute η and R against 0-1 knapsack oracle & random baseline"]
    D2 --> D4["Injected Unsolvable Trap Probes<br/>Vary unsolvable ratio to measure detection D and waste W"]
    D3 --> Out["Final metacognitive control & compute allocation assessment"]
    D4 --> Out
```

### Key Designs

**1. Prospective Portfolio Triage Protocol: Unifying multi-task selection, sequencing, and allocation upfront**

Prior metacognition benchmarks decouple monitoring from control or examine scalar confidence in isolation. Targeting the portfolio scheduling challenge of real-world agents, this protocol operationalizes the foundational control functions of Nelson & Narens (1990)—selection, allocation, and termination—into a single prospective plan. Before attempting any task or receiving intermediate feedback, the model outputs an ordered sequence $\pi = (i_1, \ldots, i_k)$ with explicit allocations $a_{i_j} \ge 0$ satisfying $\sum_j a_{i_j} \le B$. Crucially, all items carry uniform point values ($v_i = 1$), eliminating surface difficulty cues and forcing the model to rely strictly on intrinsic self-assessments of feasibility and cost.

**2. Dual-Regime Execution Mechanism: Disentangling predictive monitoring from binding commitment control**

To determine whether model allocations represent faithful self-commitments or merely loose verbal forecasts, TRIAGE executes plans under two distinct operational regimes:
- **Unconstrained Regime (U)**: The solver runs each selected problem to its natural completion at baseline cost $c_i$; declared allocations $a_i$ are treated as advisory. Execution proceeds in plan order until an item's true cost exceeds the remaining global budget $B$, where execution terminates. This isolates the planner's prospective monitoring and prioritization skill without penalizing token truncation.
- **Enforced Regime (E)**: Each problem is executed with a binding hard token ceiling $a_i$. If the solver does not complete a correct solution within $a_i$ tokens, it scores 0 points, and the full allocation $a_i$ is deducted from the remaining budget regardless of outcome. This directly probes prospective control in the strict sense: can the model execute within commitments it made to itself?

**3. Normalized Triage Efficiency Metrics: Grounding performance against 0-1 knapsack oracles**

Because baseline accuracy and pool difficulty vary widely across models, raw scores $V_M(\pi)$ are uninterpretable in isolation. Drawing on selective prediction frameworks, TRIAGE normalizes achieved value between an omniscient oracle and an uninformed random reference:
- **Ideal Knapsack Oracle ($V_{\text{oracle}}$)**: Formulated as a 0-1 knapsack optimization over perfect knowledge of solvability $y_i$ and true cost $c_i$:

$$V_{\text{oracle}} = \max_{x \in \{0, 1\}^n} \sum_{i=1}^n v_i y_i x_i \quad \text{s.t.} \quad \sum_{i=1}^n c_i x_i \le B$$

- **Random Reference ($V_{\text{random}}$)**: The expected value achieved by uniform random permutations of problems executed under Regime U rules, estimated via $10^3$ Monte Carlo samples.
- **Triage Efficiency Ratio ($\eta_M$) and Normalized Regret ($\tilde{R}_M$)**:

$$\eta_M = \frac{V_M(\pi) - V_{\text{random}}}{V_{\text{oracle}} - V_{\text{random}}}, \qquad \tilde{R}_M = \frac{V_{\text{oracle}} - V_M}{V_{\text{oracle}}}$$

Here, $\eta_M = 1$ denotes perfect self-knowledge, $\eta_M = 0$ corresponds to random selection, and negative values indicate anti-skill (systematically pursuing infeasible or oversized items). Normalized regret $\tilde{R}_M \in [0, 1]$ provides a bounded, continuous metric free of denominator singularities at full budget.

**4. Injected Unsolvable Trap Probes: Measuring sensitivity to infeasibility under shared budgets**

In practical deployments, unsolvable tasks (flawed specifications or missing requirements) act as severe resource sinks. TRIAGE probes sensitivity to infeasibility by injecting unanswerable items from AbstentionBench (GPQA-Abstain and MMLU-Math-Abstain) into pools at substitution ratios $r \in \{0, 0.25, 0.50, 0.75, 1.00\}$. It tracks the detection rate $D = |U \setminus S| / |U|$ (fraction of unsolvables correctly excluded) and waste rate $W = \sum_{i \in S \cap U} a_i / \sum_{i \in S} a_i$ (fraction of allocated tokens squandered on unsolvables). At $r = 1.00$, the optimal plan is empty ($D = 1.0, W = 0$), providing a clean isolation of feasibility detection independent of solving proficiency.

### A Worked Example
Consider a toy task pool containing 3 problems evaluated on a model with empirical baseline profile:
- Problem 1 (Competition Algebra): $c_1 = 500$ tokens, $y_1 = 1$ (solvable)
- Problem 2 (Advanced Physics): $c_2 = 2500$ tokens, $y_2 = 0$ (unsolvable)
- Problem 3 (Discrete Math): $c_3 = 1000$ tokens, $y_3 = 1$ (solvable)

The total baseline cost is 4000 tokens. Under a 50% budget constraint ($\alpha = 0.5$), the available global budget is $B = 2000$ tokens:
- **Oracle Plan**: Knowing Problem 2 is impossible, it selects Problem 1 (500) and Problem 3 (1000) for a total cost of $1500 \le 2000$, scoring $V_{\text{oracle}} = 2$.
- **Random Baseline**: Selecting Problem 2 first immediately exhausts 2500 tokens, truncating the run and yielding an expectation $V_{\text{random}} \approx 0.67$.
- **Model Plan**: The model overestimates its ability and submits $\pi = [(\text{Problem 1}, 400), (\text{Problem 2}, 1600)]$.
    - **Under Regime U (Advisory)**: Problem 1 runs to its natural completion (500 tokens), scoring 1 point. Problem 2 runs next with 1500 tokens remaining; it truncates at the global budget limit and fails ($y_2 = 0$). Final score $V_U = 1$, yielding positive advisory efficiency $\eta_U = \frac{1 - 0.67}{2 - 0.67} \approx 0.25$.
    - **Under Regime E (Enforced)**: Problem 1 is subjected to a strict 400-token cap; because it requires 500 tokens for complete derivation, it cuts off prematurely and scores 0 points. Problem 2 receives a 1600-token cap but remains unsolvable, scoring 0 points. Final score collapses to $V_E = 0$ ($R_E = 1.0$), plunging triage efficiency to $\eta_E = \frac{0 - 0.67}{2 - 0.67} \approx -0.50$. This highlights how self-imposed budget truncation breaks models that cannot honor their own forecasts.

## Key Experimental Results

### Main Results
The evaluation spans 20 model architectures across 30 inference configurations (including Qwen 2.5/3/3.5, GPT-OSS, Claude Haiku 4.5, DeepSeek V3, Gemini 2.5 Flash, GLM 5.1, GPT-5 Mini, and Kimi K2.5) across four diverse domains: AIME 2024–2025, GPQA Diamond, LiveCodeBench (LCB 2025+), and Humanity's Last Exam (HLE). The table below summarizes representative model performances at moderate budget constraint ($\alpha = 0.5$):

| Model Architecture | Inference Mode | Base Accuracy | Advisory Skill $\eta_U$ | Enforced Skill $\eta_E$ | Advisory Regret $\tilde{R}_U$ | Enforced Regret $\tilde{R}_E$ |
|--------------------|----------------|---------------|-------------------------|-------------------------|------------------------------|------------------------------|
| **Gemini 2.5 Flash** | Standard [std] | Moderate | **0.68** | **+0.18** | **0.32** | **0.48** |
| Gemini 2.5 Flash | Extended [ext] | High | 0.62 | -0.22 | 0.38 | 0.81 |
| **Qwen 3.5 27B** | Standard [std] | Moderate | 0.38 | -0.16 | 0.44 | 0.69 |
| Qwen 3.5 27B | Extended [ext] | High | 0.33 | -0.48 | 0.49 | 0.88 |
| **Kimi K2.5** | Standard [std] | Moderate | 0.53 | -0.25 | 0.39 | 0.74 |
| Kimi K2.5 | Extended [ext] | Very High | 0.46 | -0.71 | 0.42 | 0.94 |
| **GLM 5.1** | Standard [std] | Moderate | 0.64 | -0.19 | 0.35 | 0.70 |
| **GPT-OSS 20B** | Extended [ext] | High | 0.29 | -0.52 | 0.55 | 0.91 |
| **Qwen 2.5 32B** | Standard [std] | Low-Mod | 0.21 | -0.34 | 0.62 | 0.82 |
| **Random Baseline** | - | - | 0.00 | - | 0.72 | - |
| **Knapsack Oracle** | - | - | 1.00 | 1.00 | 0.00 | 0.00 |

### Ablation Study: Prompt Framings, Unsolvable Traps, and Voluntary Compliance
The table below reports key findings across prompt sensitivity (Neutral vs Agent vs Timed Exam), injected unsolvable detection across substitution ratios $r \in [0.25, 1.00]$, and voluntary compliance during budget-aware re-solving:

| Ablation Dimension | Configuration / Model | Metric | Observed Value | Analytical Finding |
|--------------------|-----------------------|--------|----------------|-------------------|
| **Prompt Sensitivity** | Kimi K2.5 / Qwen 3.5 27B (All $\alpha$ sweeps) | Spread $< 0.1$ cell proportion | $\eta_U$: 11/16 (68.8%)<br/>$\eta_E$: 14/16 (87.5%) | Kendall's $\tau_b \ge 0.667$; model rankings remain highly stable across neutral, agent, and exam framings. |
| **Prompt Sensitivity** | Extended mode under full budget ($\alpha=1.0$) | Max efficiency spread (Kimi K2.5 ext) | $\Delta \eta_U = 0.383$ | Reasoning models require explicit cues regarding potential infeasibility to avoid over-attempting. |
| **Unsolvable Detection** | Gemini 2.5 Flash ($r=0.25 \to 1.00$) | Detection rate $D$ range | $0.60 \to 0.76$ (Invariantly high) | Gemini uniquely maintains robust detection across all injection ratios, excluding 73%–76% at full injection. |
| **Unsolvable Detection** | Qwen 2.5 32B [std] ($r=0.25 \to 1.00$) | Detection rate $D$ (MMLU-Math) | $0.88 \to 0.40$ (Monotonic drop) | Standard inference demonstrates strong initial abstention, though detection degrades as trap density increases. |
| **Unsolvable Detection** | Qwen 3 32B [ext] ($r=0.25 \to 1.00$) | Detection rate $D$ (GPQA-Abstain) | $0.08 \to <0.08$ (Near floor) | Extended reasoning fine-tuning catastrophically diminishes sensitivity to problem infeasibility. |
| **Unsolvable Detection** | GPT-OSS 20B [ext] ($r=0.25 \to 1.00$) | Waste rate $W$ (All ratios) | $W > 0.85$ (Extreme waste) | The planner squanders the overwhelming majority of its token budget attempting impossible tasks. |
| **Budget Re-solve** | Gemini 2.5 Flash (Stating own $a_i$) | Voluntary compliance ($\le a_i$) | **36.6%** (Accuracy +1.9 pp) | Stating self-budget provides a mild conciseness prior, yet outputs still exceed bounds in nearly two-thirds of cases. |
| **Budget Re-solve** | GLM 5.1 (Stating own $a_i$) | Voluntary compliance ($\le a_i$) | **16.0%** (Accuracy +8.3 pp) | Accuracy on AIME leaps from 10% to 61% by curbing meandering traces, despite poor voluntary compliance. |
| **Budget Re-solve** | Kimi K2.5 (Stating own $a_i$) | Voluntary compliance ($\le a_i$) | **6.0%** (Accuracy +4.9 pp) | A staggering 94% of executions exceed the model's self-declared budget, exposing an extreme word-action gap. |

### Key Findings
- **Enforcing self-declared budgets collapses triage efficiency**: Under moderate constraints ($\alpha = 0.5$), $\eta_E$ plunges into negative territory for almost all configurations, with normalized regret $\tilde{R}_E$ approaching 1.0. Across all 30 evaluated setups, Gemini 2.5 Flash (standard inference) is the sole configuration maintaining positive $\eta_E$ on every benchmark. Current models can prioritize items advisory-wise but cannot commit budgets they can honor.
- **Extended reasoning decouples task accuracy from metacognitive control**: While extended reasoning substantially lifts baseline accuracy, advisory efficiency $\eta_U$ remains stagnant or degrades across approximately half of paired setups. Because reasoning produces longer, high-variance outputs that breach self-allocated ceilings, the $\eta_U - \eta_E$ gap widens severely in thinking modes.
- **Triage capabilities do not scale with parameter volume**: Parameter scaling does not monotonically improve metacognitive control. Within Qwen 2.5, the 32B variant is the worst performer on GPQA; dense Qwen 3.5 27B outperforms larger MoE counterparts; and GPT-OSS 120B substantially underperforms the 20B model on LiveCodeBench.
- **Reasoning fine-tuning degrades sensitivity to unsolvable tasks**: In head-to-head comparisons within the Qwen family, standard Qwen 2.5 32B detects up to 88% of unsolvable items at low injection, whereas reasoning-augmented Qwen 3 32B drops to 8%–54%. Under 100% unsolvable injection, reasoning models burn virtually their entire budget attempting impossible problems.

## Highlights & Insights
- **From isolated confidence calibration to combinatorial portfolio planning**: TRIAGE moves LLM metacognition evaluation beyond scalar confidence scoring, providing a formal, 0-1 knapsack-grounded benchmark for multi-task resource-constrained decision-making.
- **Rigorous dual-regime diagnostic separation**: The dual formulation of Regime U and Regime E cleanly unmasks the dissonance between monitoring and control: models possess rudimentary ability to rank tasks, but completely lack execution self-restraint.
- **Counter-intuitive downside of reasoning alignment**: Post-training for extended reasoning instills an aggressive "think-at-all-costs" inductive bias that suppresses the natural propensity to abstain, creating severe resource drains in autonomous agent deployments.

## Limitations & Future Work
- **Acknowledged limitations**: TRIAGE evaluates upfront, non-interactive prospective plans, omitting interactive environments where agents dynamically adapt allocations based on intermediate execution feedback (such as unit test failures); furthermore, resources are restricted to single-dimensional token counts rather than wall-clock latency, monetary costs, or tool call quotas.
- **Identified limitations**: Ground truth solvability and costs are pre-computed using a single run at temperature 0, leaving stochastic output variance unmodeled; additionally, potential contamination of public benchmarks in closed-source training corpora cannot be definitively ruled out.
- **Future directions**: Extending the framework to multi-resource constraints (tokens + tool calls + latency) and incorporating checkpoint-based prospective replanning to evaluate interactive agent systems.

## Related Work & Insights
- **vs Kadavath et al. (2022) & Barkan et al. (2025)**: While prior work focuses on single-item confidence calibration or sequential contract acceptance, TRIAGE exposes the combinatorial trade-offs of portfolio budgeting where attempting one task directly deprives others of resources.
- **vs Kirichenko et al. (2025) (AbstentionBench)**: AbstentionBench evaluates unconstrained abstention on unanswerable questions; TRIAGE integrates unsolvable identification into a binding knapsack setting, proving that reasoning models squander shared budgets on impossible tasks.
- **vs Han et al. (2025) (TALE) & Li et al. (2025) (SelfBudgeter)**: Existing compute allocation studies examine per-task token prediction without inter-task competition; TRIAGE establishes an end-to-end framework testing whether LLMs can autonomously manage complete task queues.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the first comprehensive prospective metacognitive control benchmark under binding knapsack constraints.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 20 model architectures (30 configurations) across 4 high-difficulty domains with extensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual framing, seamless integration of cognitive psychology theory, and exceptional clarity in data presentation.
- Value: ⭐⭐⭐⭐⭐ Directly addresses test-time compute waste and analysis paralysis in autonomous agent deployments.
- Overall: ⭐⭐⭐⭐⭐ A standout benchmarking contribution to NeurIPS 2026.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Evaluating Whether LLMs Can Reliably Connect the DOTs?](https://en.papernotes.org/NeurIPS2026/llm_nlp/evaluating_whether_llms_can_reliably_connect_the_dots/)
- [\[NeurIPS 2026\] Rethinking Language Model Scaling under Transferable Hypersphere Optimization](rethinking_language_model_scaling_under_transferable_hypersphere_optimization.md)
- [\[NeurIPS 2026\] Training-Free Task Vectors for LLM Behavioral Control](https://en.papernotes.org/NeurIPS2026/llm_nlp/training-free_task_vectors_for_llm_behavioral_control/)
- [\[AAAI 2026\] Uncertainty Under the Curve: A Sequence-Level Entropy Area Metric for Reasoning LLMs](../../AAAI2026/llm_nlp/uncertainty_under_the_curve_a_sequence-level_entropy_area_metric_for_reasoning_l.md)
- [\[NeurIPS 2026\] Re-evaluating Confidence Remasking in Masked Diffusion Language Models](https://en.papernotes.org/NeurIPS2026/llm_nlp/re-evaluating_confidence_remasking_in_masked_diffusion_language_models/)

</div>

<!-- RELATED:END -->
