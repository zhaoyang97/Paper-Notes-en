---
title: >-
  [Paper Note] Agentic Bayesian Optimization through Surrogate-Augmented Autoresearch
description: >-
  [ICLR 2027][Optimization & Theory][Bayesian Optimization] Introduces agentic Bayesian optimization via Sara and the modular BoTorch backend lenz, letting an LLM agent drive search strategy and mid-run problem reformulation while preserving calibrated GP uncertainty.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Bayesian Optimization
  - Agentic Optimization
  - Surrogate-Augmented Autoresearch
  - Natural Language Priors
date: 2026-12-19
content_hash: 37d3026c906d2ce3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/agentic_bayesian_optimization_through_surrogate-augmented_autoresearch/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/agentic_bayesian_optimization_through_surrogate-augmented_autoresearch/) for clean math rendering, diagrams, and cross-venue search.

# Agentic Bayesian Optimization through Surrogate-Augmented Autoresearch

**Conference**: ICLR 2027  
**arXiv**: [2608.00316](https://arxiv.org/abs/2608.00316)  
**OpenReview**: [https://openreview.net/forum?id=ZIF61XReMF](https://openreview.net/forum?id=ZIF61XReMF)  
**Area**: Optimization & Theory  
**Keywords**: Bayesian optimization, agentic optimization, surrogate-augmented autoresearch, natural language priors, BoTorch  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/agentic_bayesian_optimization_through_surrogate-augmented_autoresearch/](https://en.papernotes.org/ICLR2027/optimization/agentic_bayesian_optimization_through_surrogate-augmented_autoresearch/)  

## TL;DR
This paper introduces agentic Bayesian optimization and instantiates it in Sara and lenz, placing an LLM agent at the center of the optimization loop while delegating calibrated Gaussian process modeling and acquisition search to a lossless, modular BoTorch CLI backend—matching Ax without priors, outperforming Ax and LLAMBO with natural-language priors, and enabling lossless mid-run reformulation of objectives and constraints.

## Background & Motivation
Bayesian optimization (BO) is the standard paradigm for sample-efficient, zero-order optimization of expensive black-box functions, owing its reliability to Gaussian process (GP) surrogates that track posterior uncertainty and acquisition functions that systematically balance exploration and exploitation. In classical BO frameworks such as Ax and Optuna, however, the entire policy—the surrogate class, acquisition function, search bounds, and partition of outcomes into objectives and constraints—is fixed before the first evaluation. Even adaptive extensions like TuRBO and $\pi$BO or interactive methods like IBO-HPC and DynaBO hard-code their adaptation rules and feedback channels in advance. Meanwhile, domain experts hold rich, heterogeneous prior knowledge expressed in natural language, code, documentation, and experimental logs that is notoriously difficult to encode into hand-crafted kernels.

Large language models (LLMs) can ingest these unstructured priors natively and reason sequentially over experimental history, yet existing LLM-driven optimizers polarize into two incomplete extremes. At one end, LLM-as-optimizer methods (LLAMBO, OPRO, AgentHPO) and open-ended scientific research agents (The AI Scientist, ChemCrow) grant broad autonomy and access to semantic priors, but abandon explicit probabilistic surrogates and calibrated uncertainty estimates—causing them to stall during local refinement or underperform random sampling when no obvious semantic structure exists. At the other end, hybrid LLM-BO methods (BORA, LILO, Reasoning BO, LLINBO) retain a GP surrogate but confine the LLM to a single fixed slot (such as kernel design, acquisition selection, or candidate filtering) triggered by hand-designed heuristics, leaving the overall optimization policy rigid when evidence accumulates or task requirements shift.

Drawing on the tool-use principle of delegating exact numerical computation to specialized engines, this paper places the LLM agent in control of strategy while preserving a calibrated Bayesian substrate. **Core idea: formulate agentic Bayesian optimization as a metalevel deliberation process in which an LLM agent (Sara) frames the problem, extracts priors, audits surrogate diagnostics, and dynamically reconfigures the search policy, while a modular BoTorch backend (lenz) treats the raw trial log as the single source of truth to support lossless mid-run adaptation.**

## Method

### Overall Architecture
Agentic BO replaces the fixed-policy "fit surrogate → maximize acquisition → evaluate" loop of standard BO with an agent-centered metalevel decision loop. Before committing each expensive black-box evaluation, the agent inspects accumulated trial data, the active configuration, append-only exogenous context, and its deliberation history, and executes zero-oracle-cost computational actions (probing diagnostics, requesting candidate proposals, or persistently reconfiguring the study). The agent then decides whether to adopt, refine, or override the surrogate's proposals before submitting the next evaluation, or terminates when done. The paper instantiates this paradigm with two coupled components: the reasoning agent **Sara** and the GPyTorch/BoTorch command-line backend **lenz**.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Exogenous Context & Trial Data<br/>Natural-Language Priors / New Specs / Observations"] --> B["Metalevel Decision Loop<br/>Deliberation State & Three Action Classes"]
    B --> C["Lossless Modular Backend lenz<br/>Trial-Log-Backed CLI Primitives"]
    C -->|probe / propose / reconfigure| B
    B -->|evaluate: adopt, refine, or override| D["Black-Box Oracle<br/>Returns Observed Metrics"]
    D -->|append to raw trial log| A
    B -->|stop| E["Incumbent Feasible Solution / Pareto Front"]
    F["Agent Directives Sara<br/>Ownership / Per-Trial Reflection / Adaptive Opening"] -.->|system prompt shapes deliberation| B
```

### Key Designs

**1. Metalevel Decision Loop: Upgrading Fixed Acquisition Rules to Deliberative Two-Level Control**

Standard BO conflates candidate proposal and candidate commitment into a single fixed $\arg\max$ rule over a static configuration, leaving the optimizer unable to question a poorly fitted surrogate or shift search regimes as evidence arrives. The paper instead models the interval between expensive evaluations as a metalevel decision process inspired by metalevel MDPs. At deliberation step $j$ following evaluation $t$, the agent observes the collected dataset, the current backend configuration, an append-only exogenous context (where later instructions can semantically supersede earlier ones), and its retained deliberation history, then chooses an action from three classes:

$$\mathcal{A} = \mathcal{A}_{\text{comp}} \cup \mathcal{A}_{\text{eval}} \cup \{\text{stop}\}$$

Computational actions $\mathcal{A}_{\text{comp}}$—partitioned into read-only `probe` queries, persistent `reconfigure` mutations, and candidate `propose` requests—consume no black-box evaluation budget, whereas only $\mathcal{A}_{\text{eval}}$ invokes the expensive oracle and advances the trial counter $t$. This abstraction unifies prior regimes as special cases: omitting backend calls recovers LLM-as-optimizer, fixing the configuration and always accepting a single proposal recovers standard BO, and combining probes, reconfigurations, and overrides yields full agentic BO. It introduces two distinct levers of control: response-conditioned orchestration of backend calls at the metalevel, and final selection authority over the evaluated point at the evaluation level.

**2. Lossless Modular Backend lenz: Trial-Log-First CLI Engine for Run-Time Adaptation**

For mid-run adaptation to work without wasting expensive evaluations, changing bounds, acquisition functions, or objective/constraint definitions must reuse every prior observation while remaining simple enough for an LLM to operate from a single reference sheet. Built on GPyTorch and BoTorch, `lenz` stores the raw trial log, event log, and mutable configuration shelf inside a `Frame` that serves as the single source of truth. Outcomes are recorded independently rather than bound to a fixed objective or constraint role, and GP surrogates (with unit-cube input normalization, outcome standardization, and Matérn kernels by default) are rebuilt on demand as derived objects inside a per-study daemon, eliminating cache incoherence.

All BO primitives are exposed through four groups of JSON-returning CLI commands aligned with the metalevel action space: `create` initializes the search space, objectives, constraints, and acquisition function; `suggest`, `submit`, and `observe` decouple candidate generation from evaluation commitment—`suggest` supports batch fantasization, local `--bounds`, and incumbent-centered `--around` proposals without mutating the log, while `submit` marks pending runs and `observe` appends real metrics; `set-bounds`, `set-acqf`, `set-objectives`, and `set-constraints` persistently edit the live specification mid-campaign (including switching between noisy logEI, UCB, and EHVI); and read-only `probe` commands (`diagnostics`, `predict`, `score`, `incumbent`, `pareto`, `trials`, `status`) surface posterior moments, feasibility probabilities, cross-validated $R^2$, GP hyperparameters, and per-dimension sensitivities so the agent can judge when to trust the surrogate.

**3. Agent Directives Sara: System-Prompt Design to Prevent Degenerate Tool Use**

The reasoning agent `Sara` wraps a frontier LLM (Claude Opus 4.8 by default, with GPT 5.5 and smaller Claude variants also evaluated) inside the lightweight `pi` harness with only `read` and `bash` tools, guided by `SYSTEM.md` and `LENZ_REF.md`. Early experiments revealed several failure modes when coding-oriented LLMs are given a BO backend without careful behavioral framing: without explicit ownership they defer blindly to the surrogate and collapse into vanilla BO; given bash access they tend to script batched loops of `suggest` calls that skip per-trial reflection; and even with strong domain priors they default to wasting early budget on Sobol warm-up samples.

Sara's system prompt counteracts these tendencies through five core directives: establishing an agent-led, surrogate-assisted posture where `lenz` is an instrument rather than an autopilot; framing each `suggest -> evaluate -> observe` cycle as a distinct reasoning step; enforcing an adaptive opening strategy calibrated to prior strength (testing a concrete point for strong priors, a narrowed region for moderate priors, and space-filling points when uninformed); explicitly banning observed anti-patterns (trusting poor posteriors, logging predictions instead of observations, ignoring context); and requiring explicit verbalization of current beliefs and learning goals before every submission for both decision anchoring and post-hoc auditing.

### A Worked Example: Mid-Run Reformulation on Neural Scaling Laws
On a synthetic Chinchilla-style neural scaling-law benchmark (5-D search space over learning rate, width, depth, dropout, and dataset tokens; outputting validation `logloss` and compute `flops`), Phase 1 instructs Sara to minimize `logloss` subject to a hard compute budget of $\text{flops} \le 500\text{ PFLOP}$. Sara initializes a constrained single-objective study via `lenz create` and runs roughly 20 evaluations using noisy constrained logEI to approach the feasible optimum. Mid-campaign, the user changes the requirement to mapping the full loss–compute Pareto front within $\text{flops} \in [200, 700]\text{ PFLOP}$. Without restarting or discarding any data, Sara promotes `flops` to a second objective (`set-objectives`), updates the compute band (`set-constraints`), and switches to a hypervolume-based acquisition function (`set-acqf`), immediately reusing all 20 prior trials to recover the Pareto front.

## Key Experimental Results

Experiments span three benchmark suites: no-prior synthetic functions (Branin 2-D, Hartmann 6-D, Constrained Hartmann 6-D, Ackley 10-D/20-D, and 2–8D bi-objective GP sample paths), natural-language-informed hyperparameter optimization on LCBench (7-D across three datasets), and four 6-D continuous-flow organic reaction-yield benchmarks (Suzuki–Miyaura, Mizoroki–Heck, Buchwald–Hartwig, and Grignard). To prevent LLMs from exploiting memorized textbook optima, every synthetic function has renamed parameters, unit-cube canonicalization, per-seed optimum shifts of up to one quarter of each dimension's range, and execution inside a randomly named sandbox. All results report medians across 10 independent seeds (with $q_{25}$–$q_{75}$ interquartile ranges).

### Main Results
The table below summarizes final simple regret medians from Table 3 (lower is better; bold marks the best median per row and methods statistically indistinguishable under a two-sided Mann–Whitney test at $p \ge 0.05$). All LLM baselines and default Sara use Claude Opus 4.8 (high), alongside Sara backed by GPT 5.5:

| Benchmark | Dim / Budget | Sobol | Ax | LLAMBO | Centaur | Sara (Opus 4.8) | Sara (GPT 5.5) |
|---|---|---|---|---|---|---|---|
| Branin | 2-D / 50 | 1.2241 | 0.0006 | 0.6140 | 0.2328 | 0.0020 | **0.0000** |
| Hartmann-6 | 6-D / 100 | 1.2235 | **0.0116** | 1.0756 | 0.2848 | **0.0114** | **0.0038** |
| Constr. Hartmann-6 | 6-D / 100 | 2.2844 | **0.0118** | 3.0216 | – | **0.0039** | **0.0090** |
| Ackley-10 | 10-D / 150 | 19.3208 | **4.3349** | 17.3726 | 11.7241 | **4.0033** | **3.5395** |
| Ackley-20 | 20-D / 200 | 20.2772 | 6.5389 | 17.7163 | 15.0561 | 7.3978 | **0.7797** |
| Suzuki–Miyaura | 6-D / 40 | 64.1551 | **1.3062** | 38.6083 | 20.4683 | **0.4564** | **0.3365** |
| Mizoroki–Heck | 6-D / 40 | 64.2884 | 2.2505 | 24.5770 | 39.0392 | 0.7301 | **0.1975** |
| Buchwald–Hartwig | 6-D / 40 | 80.6547 | 7.4335 | 38.7766 | 66.8719 | **0.3391** | **0.1564** |
| Grignard | 6-D / 40 | 75.8200 | 7.0111 | 36.6279 | 22.5169 | 1.8336 | **0.0672** |
| LCBench Airlines | 7-D / 80 | 2.2888 | 1.3032 | 1.2149 | 2.7764 | 1.2140 | **1.0007** |
| LCBench Covertype | 7-D / 80 | 10.4014 | **3.6258** | **3.3835** | 9.3576 | **3.4976** | **3.4077** |
| LCBench Dionis | 7-D / 80 | 12.5219 | 3.0078 | 4.9541 | 15.5670 | **2.6046** | **2.4248** |

### Ablation Study
The paper ablates the surrogate backend, natural-language priors, reasoning effort, and backing LLM capability/family (primarily reported via trajectory curves in Figs. 10–13 and 17–20):

| Ablation Axis | Compared Configs | Key Empirical Observation |
|---|---|---|
| Surrogate backend (Figs. 10, 19, 20) | Full Sara (`bash + lenz`) vs. `bash-only` (bookkeeping only; predictions, diagnostics, and proposals hidden) | On coupled synthetic landscapes (Hartmann, Ackley) and 4D–16D random GP sample paths, the full backend converges more reliably with markedly lower cross-seed variance and a widening advantage as dimension grows; on near-separable chemistry and LCBench tasks, `bash-only` can match final scores via coordinate descent but exhibits much wider spread |
| Natural-language priors (Fig. 11) | Sara w/ prior vs. Sara w/o prior | Removing the task description substantially degrades early regret and slightly hurts final performance on LCBench and Mizoroki–Heck, reverting convergence speed back to Ax-like trajectories |
| Reasoning effort (Fig. 17) | `off` / `low` / `medium` / `high` | Negligible impact on Ackley-10 and LCBench Dionis; on Mizoroki–Heck, `off` slightly outperforms higher effort during warm-start because the prompt already forces per-step rationales, whereas extra thinking occasionally second-guesses a strong chemical prior |
| Backing LLM capability & family (Figs. 12, 13, 18) | Opus 4.8 vs. Sonnet 4.6 vs. Haiku 4.5; Opus 4.8 vs. GPT 5.5 | Haiku 4.5 lags on tool-heavy Ackley-10 while staying closer on prior-driven tasks; GPT 5.5 achieves stronger final regret across most prior-informed benchmarks at roughly 1.5–2× the token consumption of Opus 4.8, whereas Opus 4.8 converges faster with fewer tokens on no-prior tasks |

### Key Findings
- **Graceful fallback without priors and compounding gains with priors**: Without domain context, LLAMBO and Centaur frequently trail random search due to uncalibrated exploration, whereas Sara matches Ax and even surpasses it on Ackley-20. On reaction-yield optimization, Ax suffers slow cold starts and LLAMBO plateaus early; only Sara combines prior-guided warm-starting with GP-driven local refinement to reach near-optimal yield in far fewer evaluations.
- **Natural-language context reshapes tool use throughout the campaign**: Tool-call timelines on Buchwald–Hartwig (Fig. 8) show that with context, Sara quickly moves past generic `suggest` calls to bounded (`suggest --bounds`) and incumbent-local (`suggest --around`) refinement, whereas without context generic surrogate proposals dominate much longer. In both regimes, `diagnostics` peaks mid-campaign to audit surrogate fit, and `incumbent`/`status` rises near termination.
- **Pretraining benchmark recognition poses a real evaluation hazard**: In `bash-only` traces, despite optimum shifts, parameter renaming, and anonymized sandboxes, the agent explicitly recognized textbook functions from response patterns (4/10 runs on Hartmann-6, 3/10 on Constrained Hartmann-6, and 10/10 on Ackley-10) and pivoted to tailored local quadratic fits. Evaluating on random GP sample paths (4D–16D)—guaranteed absent from pretraining—clearly isolates the indispensable role of the `lenz` surrogate.
- **Capable agents spontaneously reinvent surrogates when deprived of one**: Under `bash-only`, Sara independently deploys space-filling designs, coordinate descent, local quadratic surrogates, and on Constrained Hartmann even hand-codes a full GP and BO loop in pure Python using only `math` and lists. Providing `lenz` natively eliminates this brittle, budget-consuming reinvention and lowers trajectory variance.

## Highlights & Insights
- **Trial-log-first backend decoupling**: Storing raw outcomes independently of their objective or constraint roles turns configuration edits into cheap, lossless view changes rather than campaign restarts. This makes mid-run promotion of constraints into Pareto objectives trivial and directly addresses real-world R&D workflows where requirements evolve as evidence arrives.
- **Clean synthesis of prior localization and posterior refinement**: The reaction-yield suite exposes the exact complementary failure modes of pure BO (slow cold start) and pure LLM optimizers (early plateau). Exposing `diagnostics` (cross-validated $R^2$ and dimension sensitivities) lets the agent calibrate its trust in the surrogate dynamically—a pattern easily transferable to laboratory automation, hardware tuning, and simulation-driven design.
- **Diagnostic evidence on synthetic benchmark leakage**: Demonstrating that frontier LLMs can identify shifted, anonymized Ackley and Hartmann functions from evaluation trajectories alone provides an important methodological warning and motivates random GP sample paths as a standard control in LLM-BO evaluation.

## Limitations & Future Work
- **Restricted to structured parameter spaces**: Sara and `lenz` currently assume bounded continuous, ordinal, or categorical domains where standard GP kernels apply. Extending agentic BO to open-ended structured artifacts such as code diffs or molecular graphs requires learned representations or structured-input kernels on the backend.
- **Sensitivity to prompt wording and coding-agent habits**: Tool-use quality depends noticeably on system-prompt directives, and coding-trained LLMs retain a turn-economy bias that still leads to occasional batched bash loops around `suggest`. Strictly enforcing one reasoning step per evaluation would require harness-level constraints in `lenz` rather than prompting alone.
- **Run-to-run non-determinism, tool inertia, and unoptimized token cost**: Stochastic LLM deliberation creates trajectory variance across seeds and "tool-use inertia" where early calling patterns persist throughout a run. Furthermore, token and backend compute costs are not explicitly penalized; completing the Appendix E meta-MDP objective via RL fine-tuning of a dedicated agentic BO policy is a compelling next step.

## Related Work & Insights
- **vs Ax / TuRBO / $\pi$BO / DynaBO (Classical & Interactive BO)**: Classical and interactive BO leverage calibrated GP posteriors for strong sample efficiency, but lock their adaptation heuristics and prior-injection mechanisms before the run. Sara retains BoTorch's probabilistic engine while handing policy control to an LLM that ingests unstructured text and rewrites the problem specification on the fly.
- **vs BORA / LILO / LLINBO / Reasoning BO (Hybrid LLM-BO)**: Prior hybrid methods keep a GP surrogate but slot the LLM into a single fixed role (kernel design, candidate filtering, or preference translation) invoked via hand-crafted triggers. Agentic BO elevates the LLM to the central decision maker that decides when to probe, reconfigure, or override the surrogate.
- **vs LLAMBO / OPRO / Centaur (LLM-as-Optimizer & Prompted Hybrids)**: LLAMBO generates candidates directly from tabular histories without calibrated uncertainty, causing poor performance on no-prior and fine-grained refinement tasks. Centaur exposes CMA-ES state passively in its prompt and intervenes at a fixed 30% rate without interactive backend control; Sara's bidirectional CLI interaction outperforms both across all benchmark families.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Crisp formalization of agentic BO as a metalevel deliberation process paired with a lossless, trial-log-first BoTorch CLI backend.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across no-prior synthetic, HPO, chemistry, mid-run reformulation, and random GP paths, with thorough ablations and candid leakage analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear structure, restrained and accurate formalism, and transparent reporting of prompt design, failure modes, and tool-use traces.
- Value: ⭐⭐⭐⭐⭐ The `Sara + lenz` blueprint is immediately actionable for expensive, domain-informed optimization campaigns with evolving requirements.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] HapBO: Harnessed α–π Bayesian Optimization via Expert Natural Language Priors](hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors.md)
- [\[ICLR 2027\] TestBED: An Open-Source Toolkit for Bayesian Experimental Design](testbed_an_open-source_toolkit_for_bayesian_experimental_design.md)
- [\[ICLR 2027\] Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models](prior-amortized_in-context_bayesian_inference_for_generalized_linear_mixed-effec.md)
- [\[ICLR 2027\] BoLT: A Benchmark to Democratize Black-box Optimization Research for Expensive LLM Tasks](bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll.md)
- [\[ICLR 2026\] HeuriGym: An Agentic Benchmark for LLM-Crafted Heuristics in Combinatorial Optimization](../../ICLR2026/optimization/heurigym_an_agentic_benchmark_for_llm-crafted_heuristics_in_combinatorial_optimi.md)

</div>

<!-- RELATED:END -->
