---
title: >-
  [Paper Note] Beyond Scripted Search: Sample-Efficient Reward Discovery via Agentic Black-box Optimization
description: >-
  [ICLR 2027][Reinforcement Learning][Reward Discovery] Replaces scripted LLM reward search with ARBO, a tool-using agent over dual observation/belief workspace history that boosts Bi-DexHands success by 29.9% and power-grid score by 192.8%.
tags:
  - ICLR 2027
  - Reinforcement Learning
  - Reward Discovery
  - Agentic Black-box Optimization
  - LLM Agent
date: 2026-12-19
content_hash: d473d9526715260e
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/reinforcement_learning/beyond_scripted_search_sample-efficient_reward_discovery_via_agentic_black-box_o/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/reinforcement_learning/beyond_scripted_search_sample-efficient_reward_discovery_via_agentic_black-box_o/) for clean math rendering, diagrams, and cross-venue search.

# Beyond Scripted Search: Sample-Efficient Reward Discovery via Agentic Black-box Optimization

**Conference**: ICLR 2027  
**arXiv**: [2609.32394](https://arxiv.org/abs/2609.32394)  
**OpenReview**: [https://openreview.net/forum?id=JZSS6Stlhv](https://openreview.net/forum?id=JZSS6Stlhv)  
**Code**: [https://anonymous.4open.science/r/arbo-30C6/](https://anonymous.4open.science/r/arbo-30C6/)  
**Area**: Reinforcement Learning  
**Keywords**: Reward Discovery, Agentic Black-box Optimization, RL Control, Sample Efficiency, LLM Agent  
**Web**: [https://en.papernotes.org/ICLR2027/reinforcement_learning/beyond_scripted_search_sample-efficient_reward_discovery_via_agentic_black-box_o/](https://en.papernotes.org/ICLR2027/reinforcement_learning/beyond_scripted_search_sample-efficient_reward_discovery_via_agentic_black-box_o/)  

## TL;DR
This paper introduces ARBO (Agentic Reward Black-box Optimization), which replaces scripted LLM reward-search heuristics with a tool-using LLM agent that inspects the complete evaluation history at run time to iteratively propose reward code, improving mean Bi-DexHands manipulation success rate by 29.9% and power-grid operation score by 192.8% over baseline means under a shared evaluation budget.

## Background & Motivation
Designing dense reward functions is essential for low-level reinforcement learning (RL) control because native task metrics—such as binary manipulation success or grid blackout survival—are far too sparse to guide policy learning. Recent LLM-based automated reward design methods (including Eureka, REvolve, RF-Agent, $R^\star$, and ShinkaEvolve) generate executable reward code directly from environment specifications and refine it iteratively using training feedback, matching or surpassing hand-engineered rewards on robotic benchmarks. Yet every candidate reward can only be scored by running a full RL training job from scratch, which takes tens of minutes to hours per candidate in robotics and cyber-physical systems (CPS), turning sample efficiency into the dominant bottleneck.

The underlying tension is that reward discovery is an expensive black-box optimization problem over discrete executable programs where neither classical black-box accelerators nor scripted LLM search rules suffice. Classical zeroth-order estimators only perturb continuous constants, evolution strategies assume continuous spaces, and surrogate-based Bayesian optimization requires prohibitive upfront RL runs to fit a statistical model. Meanwhile, existing LLM reward searchers hard-code both their history selection rule (such as greedy best-of-batch, rank sampling, or UCT tree expansion) and their mutation templates prior to search, generating each new batch in a single forward pass. Empirical analysis on Bi-DexHands reveals that in an MCTS-style scripted search, 77% of evaluated candidates across seven tasks (and 79% on DoorCloseOutward) neither beat the incumbent nor ever enter a subsequent prompt—discarding rich diagnostic evidence in failed per-term reward curves and tracebacks. Learning an adaptive search policy via meta-black-box optimization (Meta-BBO) is equally impractical when each evaluation requires full RL training.

The authors approach this bottleneck by constructing the search strategy at run time rather than scripting it offline or meta-training it: keep the entire evaluation history intact in a persistent workspace, empower an LLM agent with shell and file tools to actively investigate past successes and failures, and externalize only the exploration-exploitation schedule and black-box evaluation. **Core idea: propose ARBO, an agentic black-box optimization framework that separates complete evaluation history into oracle-appended observations and agent-maintained beliefs, pairs them with a lightweight external explore/exploit schedule, and runs a tool-using LLM agent to diagnose past rollouts and commit higher-quality reward candidates.**

## Method

### Overall Architecture
ARBO formulates automated reward discovery as budgeted iterative black-box optimization: finding an executable reward function $R^\star = \arg\max_{R \in \mathcal{R}} F(A_{\mathcal{M}}(R))$, where $A_{\mathcal{M}}$ is the benchmark's fixed RL training algorithm and $F(\cdot)$ is the task acceptance metric. Four loosely coupled components drive each search round: an external exploration-exploitation schedule reads the binary acceptance record to choose the round's search mode; a dual-track observation and belief history stores the complete evaluation archive alongside the agent's rolling diagnoses in a persistent file workspace; a tool-driven agentic proposal operator inspects those files across multiple tool calls and commits the next candidate batch; and an isolated rich-feedback evaluation oracle trains each candidate outside the sandbox and appends scores, per-term curves, and tracebacks back to the history.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    T["Task Spec & Read-Only Env Code"] --> S["External Exploration-Exploitation Schedule<br/>Emits explore/exploit prompt from acceptance record"]
    S --> A["Tool-Driven Agentic Proposal Operator<br/>Multi-step bash/file/search diagnosis & commit"]
    H["Dual-Track Observation & Belief History<br/>Observations (append-only) + Belief (notes & Git lineage)"] <-->|Query evidence & update belief| A
    A -->|Git commit candidate batch| O["Isolated Rich-Feedback Evaluation Oracle<br/>External RL training returning curves & tracebacks"]
    O -->|Append evaluation logs| H
    O -->|Update incumbent acceptance| S
    O -->|Budget exhausted| OUT["Return Best Historical Reward"]
```

### Key Designs

**1. External Exploration-Exploitation Schedule: preventing local-optimum over-exploitation**

Left completely unconstrained, an LLM agent tends to over-exploit its current incumbent reward through incremental tweaks because its textual belief lacks calibrated uncertainty estimates. ARBO therefore retains a single scripted rule in the entire system—the external schedule $\psi$—and deliberately decouples it from candidate code content so it reads only the binary acceptance history and prior steering prompts.

At each round, the schedule computes whether the previous batch improved upon the incumbent, $a_t = \mathbf{1}[\max_k y_t^k > F(\hat{R}_{t-1})]$, and injects one of two fixed steering prompts into the agent's context: $m_{\mathrm{explore}}$ (directing the agent to start a fresh branch from scratch) or $m_{\mathrm{exploit}}$ (directing it to refine $\hat{R}_{t-1}$). Concretely, search begins with $n_0 = 5$ exploration rounds (extended until a valid incumbent exists), switches to exploitation once an incumbent is found, and triggers a re-exploration burst of at most $\nu = 5$ rounds whenever $\mu = 20$ consecutive exploitation rounds fail to improve the incumbent. This minimal external guardrail preserves full agent autonomy over code edits while guaranteeing global escape on sparse-feedback tasks.

**2. Dual-Track Observation & Belief History: preserving lossless evidence separately from revisable diagnoses**

To eliminate the ~77% information loss observed in scripted search, ARBO removes all upfront history compression and stores the full history $\mathcal{D}_t = \mathcal{H}_t \cup \mathcal{B}_t$ as two strictly separated components in the workspace filesystem.

The observations $\mathcal{H}_t$ are owned exclusively by the oracle and grown strictly by append-only union, preserving every candidate's code, scalar acceptance score, per-term training reward curves, and runtime error tracebacks; the agent has read-only access and cannot alter past evidence. The belief $\mathcal{B}_t = G_t \cup \Lambda_t$ is written exclusively by the agent: $G_t$ is a concise rolling analysis file overwritten each round to record failure diagnoses, hypotheses, and intended next steps, while $\Lambda_t$ is the Git commit lineage recording each candidate and its parent commit (appended to the best branch during exploitation or branched anew during exploration). Inspired by the separation of observations and posterior beliefs in Bayesian optimization, this design lets the agent iteratively refine its understanding of the reward landscape without fitting a statistical surrogate.

**3. Tool-Driven Agentic Proposal Operator: replacing single-pass templates with active evidence lookup**

Prior methods stuff a few filtered candidates into a rigid prompt template and sample new rewards in a single LLM call, making it difficult to cross-examine subtle per-term reward curve anomalies or trace recurring bugs across rounds. ARBO implements the proposal operator $g$ as a complete autonomous agent run: a frozen backbone $\mathrm{LLM}_\theta$ interacts with a sandboxed tool set $\mathcal{U}$ (bash, file operations, and search) conditioned on fixed instructions, the task specification, and the round's steering prompt $m_t$:

$$g\big(\{R_t^k\}_{k=1}^{N_t},\,\tau \mid \mathcal{T},\mathcal{D}_t,m_t\big) = \prod_{j \ge 0} \mathrm{LLM}_\theta(u_{j+1} \mid c_t, \tau_j)$$

In a typical round, the agent scans past scores, inspects per-term training curves of the incumbent to identify stalled or dominant reward components, checks tracebacks of failed attempts to avoid repeating structural bugs, updates its belief file $G_t$, and chooses its own batch size $N_t$ before committing $\{R_t^k\}_{k=1}^{N_t}$ via a final Git tool call. Turning history consumption from passive prompt stuffing into active tool-mediated investigation allows candidate quality to rise steadily over the search budget.

**4. Isolated Rich-Feedback Evaluation Oracle: combining budget integrity with diagnostic signals**

A classical zeroth-order oracle returns only a scalar objective, which is too uninformative for reward engineering—a zero score alone cannot distinguish a syntax crash from reward scale collapse or policy stagnation. ARBO's oracle $\mathcal{O}$ trains a fresh policy from scratch per committed candidate under each benchmark's official RL configuration (with server-enforced random seed) and returns a rich feedback triple:

$$\mathcal{O}(R) = \big(F(A_{\mathcal{M}}(R)),\; \ell(R),\; e(R)\big), \qquad \mathcal{O} \notin \mathcal{U}$$

comprising the task acceptance score $F$, per-term reward curves over training $\ell$, and any execution traceback $e$, appending all three directly to $\mathcal{H}_t$. Crucially, $\mathcal{O}$ resides outside the agent's tool set $\mathcal{U}$, preventing the agent from invoking unauthorized evaluations, bypassing the sample budget, or editing read-only environment code.

### A Worked Example
Consider the sparsest benchmark, power-grid operation on Grid2Op Case14. Starting from an empty history, the schedule injects $m_{\mathrm{explore}}$ for rounds $t = 1 \dots 5$, prompting the agent to inspect the read-only environment code (538-dimensional state, 273 discrete actions, and line thermal loading limits $\rho_{\ell,t}$) and commit diverse reward formulations across separate Git branches. For each candidate, the external oracle runs 10,240 PPO timesteps and evaluates on 16 held-out four-week scenarios, logging L2RPN scores, per-term curves, and any crash tracebacks into the append-only observations. Once a candidate surpasses the Do-Nothing reference (score 0), the schedule switches to $m_{\mathrm{exploit}}$; the agent queries per-term curves of the incumbent versus earlier blackout runs, diagnoses scale conflicts between thermal-margin shaping and switching penalties, updates its belief notes $G_t$, and commits refined batches onto the incumbent branch. If 20 consecutive rounds yield no gain, up to 5 rounds of $m_{\mathrm{explore}}$ force new structural hypotheses until the 128-sample budget concludes with a pure-RL reward that completes the most four-week scenarios.

### Loss & Training
ARBO performs zero fine-tuning on the underlying LLM, running a frozen reasoning backbone (MiniMax-M2.7 at temperature 0.7 in main comparisons). On the oracle side, every candidate reward is evaluated by training a policy from scratch using each domain's published RL setup: PPO (MLP 512-256-128, lr $3\times 10^{-4}$, 3,000 iterations) on Bi-DexHands; PPO (MLP 256-256, lr $3\times 10^{-4}$, 10,240 timesteps) on Grid2Op Case14; PPO (lr $1\times 10^{-3}$, 800 iterations) on Isaac Lab locomotion; and independent DQN (lr $1\times 10^{-3}$, 40 episodes) on RESCO traffic control. Sample budgets are 72 candidates for locomotion and 128 for the other three domains; search fixes seed 0 on the server, and selected best rewards are subsequently re-evaluated across seeds 1–5.

## Key Experimental Results

### Main Results
The authors benchmark ARBO against a Sparse reward reference and five automated LLM search baselines (Eureka, REvolve, RF-Agent, $R^\star$, and ShinkaEvolve) across four control domains under identical backbones and evaluation budgets.

Table 1 summarizes best-so-far success rates across all ten Bi-DexHands tasks within the 128-sample budget (bold denotes the best automated search method):

| Method | SwingCup | LiftUnderarm | DoorClose | Over | GraspPlace | BlockStack | BottleCap | Kettle | CatchUnderarm | CatchAbreast | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Sparse | 0.010 | 0.000 | 0.060 | 0.000 | 0.000 | 0.020 | 0.030 | 0.020 | 0.000 | 0.000 | 0.014 |
| $R^\star$ | **0.999** | 0.918 | 0.580 | 0.970 | 0.339 | 0.352 | 0.434 | 0.958 | **0.850** | 0.000 | 0.640 |
| REvolve | 0.920 | 0.906 | 0.606 | 0.947 | 0.510 | 0.323 | 0.695 | 0.970 | 0.298 | 0.372 | 0.655 |
| RF-Agent | 0.984 | 0.930 | 0.484 | 0.925 | 0.366 | 0.170 | 0.837 | 0.994 | 0.819 | 0.560 | 0.707 |
| ShinkaEvolve | 0.879 | 0.738 | 0.775 | 0.878 | 0.330 | **0.917** | 0.609 | 0.986 | 0.753 | 0.541 | 0.741 |
| Eureka | 0.994 | 0.889 | 0.972 | 0.939 | 0.527 | 0.529 | 0.873 | 0.965 | 0.676 | 0.558 | 0.792 |
| **ARBO (Ours)** | 0.994 | **0.979** | **1.000** | **0.971** | **0.984** | 0.812 | **0.988** | **0.999** | 0.849 | **0.603** | **0.918** |

Across all four control domains ordered from dense to sparse feedback, ARBO's relative advantage widens monotonically:

| Control Domain | Feedback Sparsity | Budget (Samples) | Gain vs. Baseline Mean | Note |
|---|---|---|---|---|
| RESCO Traffic Control | Densest (per-step delay feedback) | 128 | 0.95× | All methods converge to similar delay levels |
| Isaac Lab Locomotion | Moderate (velocity error + fall penalty) | 72 | Leads early & holds | Pulls ahead rapidly; baselines recover most of the gap later |
| Bi-DexHands Manipulation | Sparse (binary task success) | 128 | **+29.9%** (0.918 vs. 0.707) | Score at 64 samples already surpasses every baseline's 128-sample final score |
| Grid2Op Case14 Power Grid | Sparsest (4-week survival / blackout cost) | 128 | **+192.8%** (2.9×) | Completes the most 4-week scenarios; most baselines complete zero |

### Ablation Study
Ablations isolate the contributions of history access, the explore/exploit schedule, and the LLM backbone, alongside per-candidate LLM token usage on Bi-DexHands:

| Dimension | Variant Config | Performance Impact vs. Full ARBO | Key Takeaway |
|---|---|---|---|
| History Access | `w/o observations` (bounded memory only) | Largest drop across every tested task | Lossless raw observations are the primary driver of diagnosis |
| History Access | `w/o belief` (no rolling analysis file) | Clear drop, smaller than removing observations | Self-maintained belief aids continuity as a secondary contributor |
| History Access | `retrieval (embed)` / `retrieval (GA)` | Better than `w/o observations`, still trails full ARBO | Similarity or fixed-rule retrieval misses crucial failure evidence |
| Schedule | `w/o explore` / `w/o exploit` / `codex` (stock agent) | Parity on traffic; loses most gains on power grid | External schedule is dispensable on dense tasks, essential on sparse ones |
| Cross-Domain Mean | Average gain loss across 7 ablated variants | Traffic 6.0%, Locomotion 19.3%, Manipulation 35.3%, Grid 57.7% (Mean **29.6%**) | Component synergy grows sharply as feedback becomes sparser |
| LLM Backbone | MiniMax-Text-01 (non-reasoning) / Qwen3-32B (4-bit) | Near-zero gain or severe degradation on manipulation | Framework requires a capable reasoning-enabled backbone |
| LLM Token Cost | ARBO vs. Eureka / ShinkaEvolve (Bi-DexHands avg) | 176,961 prefill + 21,671 decode vs. 3,919+3,511 / 19,242+7,726 | 1–2 orders higher token usage, yet negligible relative to 23–134 min RL runs |

### Key Findings
- **Unfiltered observations drive the largest gain**: Removing read-only observations (`w/o observations`) degrades performance more than removing the agent's belief (`w/o belief`) on every task, and even interposing embedding or Generative Agents retrievers leaves gains on the table because score- or similarity-based filters omit informative low-scoring failures.
- **Higher sample efficiency and improving candidate distributions**: On Bi-DexHands, ARBO's best-so-far success rate at 64 samples already exceeds every baseline's final 128-sample result. Across all proposed candidates, ARBO exhibits the largest jump in mean candidate quality between the first and last budget quartiles, confirming that tool-based diagnosis actively converts early failures into better later proposals.
- **Sparse feedback and strong reasoning backbones define the sweet spot**: When per-step feedback is dense (RESCO traffic control), scripted search and even a stock coding agent match ARBO; when feedback is sparse and failure diagnosis is hard (power grid and manipulation), ARBO's full architecture yields decisive gains—provided the backbone supports strong reasoning.

## Highlights & Insights
- **Recasting black-box search as a workspace plus tools**: Rather than hand-crafting yet another evolutionary operator or tree heuristic, ARBO stores complete search state in files and Git branches and lets an agent run bash and search queries on demand. This cleanly bypasses fixed context-window bottlenecks and rigid parent-selection rules.
- **Bayesian-inspired split between append-only observations and revisable beliefs**: Giving the oracle sole write access to raw logs while letting the agent overwrite a compact diagnosis file prevents context bloat and hallucination drift without losing access to raw tracebacks and per-term curves.
- **Micro-autonomy paired with a minimal macro-guardrail**: Keeping the entire proposal process free-form while externalizing a tiny acceptance-driven explore/exploit trigger is an elegant division of labor that transfers directly to other expensive black-box optimization domains such as algorithm discovery, neural architecture search, and scientific simulation tuning.

## Limitations & Future Work
- **Text-only diagnostic blind spots**: As the authors acknowledge, ARBO inspects only textual scores, per-term curves, and tracebacks; it cannot detect pathologies visible only in non-textual media, such as policies achieving high reward via unnatural robot gaits or data-center controls judged by spatial thermal fields. Extending the agent with multimodal VLM inspection is a natural next step.
- **Dependence on strong reasoning backbones and higher token budgets**: Weak or non-reasoning models fail to benefit from the framework, and each candidate averages nearly 200k tokens (prefill + decode). While trivial compared to 23–134 minute RL simulations, this inference overhead would become a bottleneck in fast-evaluating black-box optimization problems.
- **Single-seed search and fixed schedule constants**: Main search runs lock training to seed 0 on the server (evaluating multi-seed robustness only on the final selected rewards), leaving cross-seed variance unmodeled during search; adapting the patience ($\mu=20$) and burst ($\nu=5$) constants to varying budgets also warrants investigation.

## Related Work & Insights
- **vs Eureka / REvolve / $R^\star$**: These methods wrap the LLM inside predefined greedy refinement, evolutionary populations, or staged mutation schedules that generate candidates in one pass from filtered history, discarding most failed trials. ARBO retains full history and actively queries it with tools, achieving substantially better sample efficiency on sparse tasks at the cost of higher per-candidate LLM token usage.
- **vs RF-Agent / ShinkaEvolve**: Both introduce structured search (UCT trees or multi-island program evolution with novelty checks and diff patches) and shine on individual tasks (e.g., ShinkaEvolve reaches 0.917 on BlockStack), yet still fix selection and expansion probabilities upfront. ARBO delegates history selection, edit style, and batch size to the runtime agent, yielding stronger cross-task consistency (never ranking below second across all ten Bi-DexHands tasks).
- **vs Meta-BBO (e.g., MetaBox)**: Meta-black-box optimization learns adaptive search policies via meta-training over many problem instances, which is computationally prohibitive when each evaluation is a full RL run. ARBO leverages the zero-shot reasoning and coding abilities of a frozen LLM to synthesize task-specific search strategies at run time with no meta-training overhead.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Reframes black-box reward discovery as a dual-track persistent workspace with a tool-using agent and minimal external schedule, directly addressing the 77% wasted-history flaw of scripted search.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates across four distinct robotics and CPS control domains against five strong baselines, backed by systematic ablations on history, scheduling, backbones, and token costs.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean problem formulation, compelling empirical motivation, crisp four-component architecture, and thorough appendices covering every environment, hyperparameter, and prompt.
- Value: ⭐⭐⭐⭐☆ Offers a highly transferable blueprint for expensive black-box program optimization, tempered mainly by its reliance on strong reasoning backbones and text-only feedback.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] When to Stop Reusing: Dynamic Gradient Gating for Sample-Efficient RLVR](when_to_stop_reusing_dynamic_gradient_gating_for_sample-efficient_rlvr.md)
- [\[NeurIPS 2025\] MetaBox-v2: A Unified Benchmark Platform for Meta-Black-Box Optimization](../../NeurIPS2025/reinforcement_learning/metabox-v2_a_unified_benchmark_platform_for_meta-black-box_optimization.md)
- [\[ICML 2025\] Meta-Black-Box-Optimization through Offline Q-function Learning (Q-Mamba)](../../ICML2025/reinforcement_learning/meta-black-box-optimization_through_offline_q-function_learning.md)
- [\[NeurIPS 2025\] Optimizing the Unknown: Black Box Bayesian Optimization with Energy-Based Model and Reinforcement Learning](../../NeurIPS2025/reinforcement_learning/optimizing_the_unknown_black_box_bayesian_optimization_with_energy-based_model_a.md)
- [\[ICLR 2027\] A Finite-Sample Analysis of Quantile Temporal-Difference Learning](a_finite-sample_analysis_of_quantile_temporal-difference_learning.md)

</div>

<!-- RELATED:END -->
