---
title: >-
  [Paper Note] ParetoSaddler: Pareto-Guided Optimization of Agent Harnesses for Quality and Cost
description: >-
  [ICLR 2027][LLM Agent][Agent Harness Optimization] ParetoSaddler decouples Pareto-aware intermediate promotion with Bayesian bootstrap screening from final deployment selection, improving both quality and token cost on ClawMark and GAIA2.
tags:
  - ICLR 2027
  - LLM Agent
  - Agent Harness Optimization
  - Multi-Objective Optimization
  - Bayesian Bootstrap
date: 2026-12-19
content_hash: 896fe6c10ff405fa
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/paretosaddler_pareto-guided_optimization_of_agent_harnesses_for_quality_and_cost/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/paretosaddler_pareto-guided_optimization_of_agent_harnesses_for_quality_and_cost/) for clean math rendering, diagrams, and cross-venue search.

# ParetoSaddler: Pareto-Guided Optimization of Agent Harnesses for Quality and Cost

**Conference**: ICLR 2027  
**arXiv**: [2611.02079](https://arxiv.org/abs/2611.02079)  
**OpenReview**: [https://openreview.net/forum?id=pp7E0STAAK](https://openreview.net/forum?id=pp7E0STAAK)  
**Code**: [https://aka.ms/ParetoSaddler-website](https://aka.ms/ParetoSaddler-website)  
**Area**: LLM Agent  
**Keywords**: agent harness optimization, multi-objective optimization, Pareto frontier, Bayesian bootstrap, cost optimization  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/paretosaddler_pareto-guided_optimization_of_agent_harnesses_for_quality_and_cost/](https://en.papernotes.org/ICLR2027/llm_agent/paretosaddler_pareto-guided_optimization_of_agent_harnesses_for_quality_and_cost/)  

## TL;DR
ParetoSaddler decouples exploration-time Pareto promotion from final deployment selection in staged agent harness optimization, combining repeated rollouts with Bayesian bootstrap screening to simultaneously raise task quality and cut LLM token cost on ClawMark and GAIA2—even outperforming quality-only harness optimization on quality.

## Background & Motivation
An LLM agent's capability depends not only on its underlying model weights, but also on its surrounding harness: the prompts, tool specifications, middleware, and control logic mediating environment interaction. Automatic Harness Optimization (AHO) leverages an external optimizer to diagnose execution traces and iteratively patch this harness while keeping model weights fixed. However, existing AHO methods such as AutoSaddler and Meta-Harness optimize primarily for response quality, whereas practical deployment must jointly manage task quality and monetary token cost under diverse preferences (fixed trade-offs, quality-constrained cost minimization, or deferred selection over a Pareto set).

Extending staged AHO—where local updates undergo inexpensive screening before full development evaluation—to joint quality–cost optimization exposes two coupled obstacles. First, there is a **mismatch between intermediate promotion and final deployment selection**. In long-horizon agents, cost is tightly coupled with task progress: a harness can appear cheap simply because trajectories fail and terminate early, whereas a patch that fixes premature failure naturally raises cost through additional reasoning and tool calls. Applying the final deployment preference (such as strict cost reduction) as a local screening gate prematurely discards these stepping-stone updates before later patches can build on their capability gains and trim the newly exposed overhead. Second, **stochastic execution noise** is substantial: on the ClawMark development split, the mean within-task coefficient of variation reaches 18.8% for quality and 25.6% for cost, making single-run or naive mean comparisons prone to promoting weakly supported fluctuations.

This paper separates what is worth exploring during optimization from what is ultimately worth deploying. **Core idea: decouple local candidate promotion from deployment selection in staged AHO by collecting paired quality–cost evidence over repeated rollouts, promoting any update with statistically credible Bayesian bootstrap support on either quality or cost into a retained development archive, and applying the deployment preference only after the optimization budget is exhausted.**

## Method

### Overall Architecture
ParetoSaddler operates in an offline staged AHO setting with a fixed task LLM $m$ across domain-disjoint training, development, and test splits. At each iteration, an optimizer takes a parent harness, executes repeated rollouts on a training mini-batch to collect trajectories and paired quality–cost observations, diagnoses failures or inefficiencies, and proposes a candidate patch. Both parent and candidate are evaluated under a shared repeated-execution protocol, and a Bayesian bootstrap Pareto gate promotes candidates showing credible progress in either quality or cost. Promoted candidates receive full development evaluation and update both the retained candidate pool and the empirical Pareto archive, which softly guide subsequent iterations; once the budget is exhausted, the deployment preference is applied definitively to the retained pool to select the final harness or frontier.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Parent Harness + Training Mini-Batch"] --> B["Repeated Execution and Dual-Objective Evidence<br/>R rollouts/task, diagnose traces & patch"]
    B --> C["Bayesian Bootstrap Pareto Promotion<br/>Dirichlet reweighting for quality or cost gain"]
    C -->|support >= γ| D["Development Archiving and Deferred Deployment Selection<br/>Full dev eval, update pool V & archive A"]
    C -->|support < γ| E["Keep pool unchanged & update optimization state"]
    D --> E
    E -->|budget remaining: soft-guide via V, A, π| B
    D -->|budget exhausted: apply preference π| F["Return Final Harness or Pareto Set"]
```

### Key Designs

**1. Repeated Execution and Dual-Objective Evidence: Eliminating single-run blind spots with cold-start cost accounting**

Because long-horizon agent trajectories vary widely across runs, a single rollout conceals recurring defects and misrepresents both quality and cost. ParetoSaddler evaluates every task with $R$ independent executions ($R=3$ in experiments) during both local screening and development evaluation, recording normalized task quality alongside monetary LLM token cost. Cost accounting prices fresh-input, cached-input, and output tokens separately under a cold-start convention that charges cached-input tokens on each execution's first valid model call at the fresh-input rate, preventing pre-existing cache state from artificially discounting initial calls.

When candidate generation and screening share the same training mini-batch—as in the AutoSaddler instantiation—parent rollouts are reused directly as generation evidence at zero extra parent cost. Across repeated runs, the optimizer gains three diagnostic signals unavailable from a single trajectory: persistent failures that reveal systematic harness defects, mixed pass/fail outcomes that isolate unstable behaviors, and efficiency contrasts where all runs pass but differ sharply in cost (e.g., intermittent subagent spawning). This allows the optimizer to diagnose and eliminate waste even when local task quality is already saturated.

**2. Bayesian Bootstrap Pareto Promotion: Admitting credible stepping stones under execution uncertainty**

To prevent deployment preferences from prematurely pruning useful intermediate patches while avoiding naive mean gates that can be fooled by uneven per-task swings, ParetoSaddler estimates promotion support via the nonparametric Bayesian bootstrap. Across $J=10{,}000$ independent draws, it samples continuous $\operatorname{Dirichlet}(\mathbf{1}_R)$ weights per screening task and harness, applying the same weight jointly to each execution's paired quality and cost. Equal-weighted task aggregation yields resampled absolute quality differences $\Delta Q_t^{(j)}$ and relative cost changes $\Delta C_t^{(j)}$. Draw $j$ supports promotion when:

$$
E_t^{(j)} = \bigl[\Delta Q_t^{(j)} > 0 \land \Delta C_t^{(j)} \le \epsilon_C\bigr] \;\lor\; \bigl[\Delta C_t^{(j)} < 0 \land \Delta Q_t^{(j)} \ge -\epsilon_Q\bigr]
$$

The candidate is promoted if and only if its support score $\widehat{p}_t = \frac{1}{J}\sum_{j=1}^J \mathbf{1}\{E_t^{(j)}\}$ reaches the threshold $\gamma$ (default $\gamma=0.7$). A bounded quality-loss allowance ($\epsilon_Q=0.1$) guards against severe regressions during cost-saving steps, while the cost allowance is disabled ($\epsilon_C=+\infty$) because resolving premature termination can legitimately require unpredictable extra computation. Reusing recorded rollouts with zero extra LLM calls, this gate filters out weakly supported gains while preserving credible progress along either objective.

**3. Development Archiving and Deferred Deployment Selection: Soft search guidance with hard final selection**

Promoted candidates undergo full development evaluation ($R$ repeats per task) and are inserted into the development-evaluated set $\mathcal{V}_{t+1}$, updating the empirical Pareto archive $\mathcal{A}_{t+1}$. Crucially, $\mathcal{V}_{t+1}$ retains *all* development-evaluated candidates—including those currently dominated or outside a deployment constraint—so intermediate alternatives remain accessible for later refinement.

During subsequent iterations (instantiated on AutoSaddler's EvoDAG reflection and candidate-preparation sessions), $\mathcal{V}_{t+1}$, $\mathcal{A}_{t+1}$, and the deployment preference $\pi$ softly steer search toward deployment-relevant regions—supporting targeted regression repairs or localized mechanism transfers from archive donors—without acting as a hard exclusion filter. Only after the optimization budget is exhausted is $\pi$ enforced definitively on $\mathcal{V}$, cleanly supporting weighted-sum scalarization, quality-constrained cost minimization (PS-MinCost), or Pareto-set discovery (PS-Pareto).

### A Worked Example
Two ClawMark iterations illustrate how statistical screening and Pareto promotion interact in practice:

- **Filtering uneven cost savings (`I-12` in PS-Pareto)**: Over three training tasks with three repeats each, `I-12` lowers mean mini-batch quality from 90.74% to 85.19% ($-5.55$ pp, within $\epsilon_Q=10$ pp) while reducing mean cost from \$1.230 to \$1.142 ($-7.19\%$). A mean-based gate would promote it, yet per-task inspection shows that almost all savings come from `Research assistant 4`, where quality collapses by 44.33 pp, while the other two tasks actually become more expensive. Bayesian bootstrap reweighting assigns support $0.55 < 0.70$ and rejects `I-12`; retrospective development evaluation confirms it is 2.80 quality points worse and 10.66% costlier than its parent.
- **Preserving a stepping stone (`I-11` in PS-MinCost)**: Under quality-constrained cost minimization, search initially hits the same cost plateau as a local MinCost gate. Candidate `I-11` raises mini-batch quality from 83.65% to 87.62% at a 10.5% cost increase. A local MinCost gate rejects this move and stalls, whereas Pareto promotion advances `I-11` to development evaluation, enabling later refinements (`I-14` and `I-16`) that break through to lower cost and higher quality.

## Key Experimental Results

Experiments are conducted on two long-horizon agent benchmarks with domain-disjoint splits: **ClawMark** (92 stage-0 rubric tasks; 50 train / 20 dev / 22 test across unseen E-commerce, Journalist, and Legal Assistant scenarios; OpenClaw with GPT-5.4 high) and **GAIA2** (dynamic asynchronous environments; 75 train / 65 dev / 300 test across three unseen Universes; default ReAct harness with GPT-5.5 medium). All methods use GitHub Copilot SDK with GPT-5.5 (xhigh reasoning) as the optimizer, evaluated over $R=3$ test repeats.

### Main Results
Held-out test results (mean ± sample std across three test repeats; quality in %, cost in USD/task; superscripts $Q$ and $C$ denote development-selected quality- and cost-extreme Pareto solutions):

| Method | ClawMark Qual. ↑ | ClawMark Cost ↓ | GAIA2 Qual. ↑ | GAIA2 Cost ↓ |
|--------|------------------|-----------------|---------------|--------------|
| Default Agent | 70.86 ± 2.29 | 1.17 ± 0.17 | 56.22 ± 1.07 | 0.78 ± 0.08 |
| AS-Quality (quality-only) | 73.86 ± 3.54 | 1.24 ± 0.04 | 57.33 ± 0.67 | 0.61 ± 0.03 |
| MH-MinCost | 70.02 ± 2.35 | 1.16 ± 0.05 | 39.78 ± 0.96 | 0.62 ± 0.03 |
| MH-Pareto$^C$ | 70.50 ± 3.92 | 0.97 ± 0.05 | 55.44 ± 1.50 | 0.80 ± 0.01 |
| MH-Pareto$^Q$ | 73.25 ± 5.88 | 1.06 ± 0.06 | 54.33 ± 2.03 | 0.83 ± 0.04 |
| **PS-MinCost** | 75.16 ± 2.44 | **0.82 ± 0.07** | 56.11 ± 1.71 | **0.44 ± 0.01** |
| **PS-Pareto$^C$** | 79.60 ± 2.43 | 0.92 ± 0.08 | 62.11 ± 2.46 | 0.47 ± 0.00 |
| **PS-Pareto$^Q$** | **81.35 ± 3.11** | 1.01 ± 0.02 | **62.89 ± 2.14** | 0.45 ± 0.02 |

### Ablation Study
Controlled end-to-end ablations on ClawMark under PS-Pareto comparing single-run vs. three-run optimization and mean-based vs. Bayesian bootstrap screening:

| Config | Endpoint | ClawMark Qual. ↑ | ClawMark Cost ↓ | Note |
|--------|----------|------------------|-----------------|------|
| Single-run ($R=1$) | $C$ / $Q$ | 76.95 ± 5.50 / 75.71 ± 2.10 | 0.95 ± 0.06 / 0.97 ± 0.05 | Lacks variance contrast and robust screening |
| Mean screening ($R=3$) | $C$ / $Q$ | 76.86 ± 5.41 / 76.53 ± 2.12 | 1.09 ± 0.09 / 1.15 ± 0.04 | Promotes uneven single-task cost drops |
| **Full PS-Pareto ($R=3$, Bayesian)** | **$C$ / $Q$** | **79.60 ± 2.43 / 81.35 ± 3.11** | **0.92 ± 0.08 / 1.01 ± 0.02** | Dominates at both Pareto extremes |

In the PS-MinCost local-gate ablation on ClawMark, Pareto promotion advances 11 candidates versus only 3 under a deployment-aligned MinCost gate, escaping an early local cost wall. Retrospective sensitivity analysis shows $\gamma=0.7$ sits in a locally stable regime on both benchmarks, and an independent second GAIA2 optimization run confirms stability (61.44%–62.22% quality at \$0.44–\$0.46/task).

### Key Findings
- **Joint quality–cost optimization outperforms quality-only optimization**: PS-Pareto$^Q$ beats AS-Quality by +7.49 quality points on ClawMark and +5.56 points on GAIA2 while also lowering cost (\$1.01 vs. \$1.24; \$0.45 vs. \$0.61). Case studies (ClawMark `I-7`, GAIA2 `I-9` and `I-17`) show that when local mini-batch quality saturates at 100%, a quality-only gate stalls, whereas cost provides an additional promotion signal that advances cleaner retrieval, batched lookups, and termination control—improving both quality and cost on harder unseen tasks.
- **Staged Pareto search outperforms full-set baselines even under smaller rollout budgets**: Although Meta-Harness receives 1.22×–1.37× larger maximum task-execution budgets, ParetoSaddler dominates every Meta-Harness variant on both benchmarks (MH-MinCost drops to 39.78% quality on GAIA2).
- **Higher offline optimizer cost pays off in deployment efficiency**: On GAIA2, PS-Pareto incurs \$9.62 per generated patch in estimated optimizer cost (vs. \$6.01 for AS-Quality and \$5.42 for MH-Pareto), but delivers a 42.3% reduction in per-task deployment cost alongside a +6.67 pp quality gain.

## Highlights & Insights
- **Cost acts as a productive auxiliary signal under local quality saturation**: On small training batches, agents frequently hit 100% quality, stalling single-objective optimization. Admitting cost-saving updates pushes cleaner tool access, bounded probing, and completion guards into development evaluation, which reduces context bloat and improves generalization quality on unseen domains.
- **Zero-LLM-overhead statistical screening for tiny repeat counts**: Continuous $\operatorname{Dirichlet}(\mathbf{1}_R)$ Bayesian bootstrap weighting preserves paired quality–cost correlation within each rollout and avoids discrete resampling degeneracy at $R=3$, reliably rejecting deceptive mean cost reductions caused by isolated task collapses.
- **Protocol-level modularity**: Because ParetoSaddler wraps staged AHO with repeated evaluation, statistical Pareto promotion, and deferred selection, the same wrapper transfers directly to other multi-objective agent targets such as latency, tool-call count, or safety compliance.

## Limitations & Future Work
- **Evaluation cost and task-sampling uncertainty**: The authors note that $R=3$ rollouts increase evaluation cost yet may still miss rare failure modes, and the Bayesian bootstrap models execution variance on fixed screening tasks rather than task-sampling uncertainty. Moreover, the $R=3$ vs. $R=1$ ablation is not compute-matched.
- **Scope and safety boundaries**: Evaluation is restricted to ClawMark stage-0 rubric tasks and simulated GAIA2 environments without assessing fairness, safety, or privacy; appendix inspection also notes minor harness artifacts (e.g., an unimplemented tool reference in a PS-MinCost hook reminder).
- **Future directions**: Adaptive allocation of rollout counts and screening tasks for borderline candidates near $\gamma$, as well as richer local gates (instance-level breakthroughs, novelty preservation, or trace-aware LLM judges) to capture promising updates hidden by aggregate metrics.

## Related Work & Insights
- **vs AutoSaddler**: AutoSaddler introduces staged offline harness learning via trace diagnosis and EvoDAG evolution, but optimizes only for quality; ParetoSaddler instantiates directly on top of it, adding repeated execution, Bayesian Pareto promotion, and dual-objective archiving to overcome quality saturation and cost blindness.
- **vs Meta-Harness**: Meta-Harness evaluates every proposed harness on the full search set without staged screening, limiting the number of explored iterations under a fixed rollout budget; ParetoSaddler's statistical mini-batch screening explores more patches with lower total task-execution budget and stronger held-out results.
- **vs Classical Multi-Objective & Noisy Evolution (PAES / SPEA2 / Multi-objectivization)**: This work brings the evolutionary principle that search guidance need not match the final selection objective into expensive long-horizon LLM agent optimization, paired with Bayesian bootstrap uncertainty estimation tailored to $R=3$ noisy rollouts.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clearly identifies the exploration-promotion vs. deployment-selection mismatch in staged multi-objective AHO and addresses it with a clean Bayesian Pareto gate.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Domain-disjoint dual benchmarks, controlled ablations (gate, repeat count, mean vs. Bayesian), multi-run stability check, and complete trajectory appendices.
- Writing Quality: ⭐⭐⭐⭐⭐ Sharp problem framing, tight coupling between case studies and ablations, and notably candid about statistical and causal boundaries.
- Value: ⭐⭐⭐⭐⭐ Directly actionable framework for production LLM agent engineering where quality gains and token-cost control must be pursued together.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] RRSI: Regularized Recursive Self-Improvement of Agent Harnesses](rrsi_regularized_recursive_self-improvement_of_agent_harnesses.md)
- [\[ICML 2026\] Towards Pareto-Optimal Tool-Integrated Agents with Pareto Ranking Policy Optimization](../../ICML2026/llm_agent/towards_pareto-optimal_tool-integrated_agents_with_pareto_ranking_policy_optimiz.md)
- [\[ICLR 2027\] Learning What to Remember: Long-horizon Counterfactual Memory Optimization](learning_what_to_remember_long-horizon_counterfactual_memory_optimization.md)
- [\[ICLR 2027\] Learning from Research: Toward Lifelong Agent Harness Evolution](learning_from_research_toward_lifelong_agent_harness_evolution.md)
- [\[ICLR 2027\] Personal AI Agent for Camera Roll VQA](personal_ai_agent_for_camera_roll_vqa.md)

</div>

<!-- RELATED:END -->
