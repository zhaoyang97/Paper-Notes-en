---
title: >-
  [Paper Note] Online Automated Algorithm Design with Large Language Models
description: >-
  [ICLR 2027][Optimization & Theory][Online Automated Algorithm Design] Proposes online LLM-based automated algorithm design and the multi-agent OnDesign framework to synthesize state-conditioned executable optimizers during target optimization, ranking first across all 17 black-box benchmark configurations.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Online Automated Algorithm Design
  - Black-Box Optimization
  - LLM Multi-Agent
  - Bayesian Optimization
date: 2026-12-19
content_hash: 40cd718b1b9b654b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/online_automated_algorithm_design_with_large_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/online_automated_algorithm_design_with_large_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Online Automated Algorithm Design with Large Language Models

**Conference**: ICLR 2027  
**arXiv**: [2609.25325](https://arxiv.org/abs/2609.25325)  
**OpenReview**: [https://openreview.net/forum?id=mm4pTeeEST](https://openreview.net/forum?id=mm4pTeeEST)  
**Area**: Optimization & Theory  
**Keywords**: Online Automated Algorithm Design, Black-Box Optimization, LLM Multi-Agent, Bayesian Optimization, Evolutionary Computation  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/online_automated_algorithm_design_with_large_language_models/](https://en.papernotes.org/ICLR2027/optimization/online_automated_algorithm_design_with_large_language_models/)  

## TL;DR
This paper introduces online LLM-based automated algorithm design and the multi-agent framework OnDesign, which synthesizes state-conditioned executable algorithms (acquisition functions or offspring-generation operators) on the fly while co-evolving its state-analysis guideline, achieving the top average rank across all 17 configurations in Bayesian, continuous evolutionary, and mixed-variable evolutionary optimization.

## Background & Motivation
Large language models (LLMs) have advanced Automated Algorithm Design (AAD) by enabling algorithms to be discovered and refined through natural-language reasoning and code synthesis. Most existing LLM-based AAD frameworks—such as EoH, MEoH, ReEvo, and FunBO—nevertheless follow an offline workflow: candidate programs are evolved and evaluated on training optimization tasks before a single selected algorithm is frozen and deployed to the target problem. Although LLMs greatly broaden the space of discoverable heuristics, decoupling algorithm design from target execution creates two practical drawbacks. First, offline discovery requires a separate objective-evaluation budget, which becomes prohibitively expensive when evaluations rely on costly simulations or physical experiments. Second, the deployed algorithm stays static throughout the target run and cannot restructure its logic as the search evolves.

At the same time, black-box optimization is inherently dynamic: as evaluated solutions accumulate, surrogate fidelity, population diversity, stagnation streaks, and the remaining budget continuously shift, altering what search behavior is needed next. Conventional runtime adaptive optimizers (such as SHADE, SETUP-BO, SAHLPSO, and AutoEP) react to these shifts by tuning parameters, selecting operators, or switching among portfolios, yet every adaptation remains confined to a human-specified design space. Whenever progress stalls or surrogate models become miscalibrated in ways that demand new decision mechanisms outside that predefined pool, conventional adaptation runs out of room.

Prior methods therefore sit on opposite sides of a structural gap: offline LLM-based AAD offers open-ended program synthesis without runtime responsiveness, whereas conventional adaptive optimizers offer runtime responsiveness without open-ended algorithmic redesign. This paper bridges the gap by treating the algorithm itself as a state-dependent decision variable inside the target optimization loop, eliminating the separate offline pretraining stage. **Core idea: formulate online LLM-based AAD and instantiate it via OnDesign, a multi-agent framework that synthesizes new executable algorithm logic at each optimization stage from structured state reports and execution history while periodically evolving the State Analysis Guideline (SAG) that governs how runtime evidence is interpreted.**

## Method

### Overall Architecture
The paper formalizes target optimization and meta-level algorithm design as two coupled sequential decision processes. At stage $t$, executing the current program $\pi_t$ advances the optimization state $s_t \to s_{t+1}$ and yields an execution gain $r_t$; at the meta level, LLM agents condition on the design state $z_t$ (combining current-state evidence with prior algorithm outcomes) to synthesize the next executable algorithm $\pi_t \in \Pi$. OnDesign implements this closed loop through three interacting modules: State Analysis condenses heterogeneous runtime observations into a structured state report under the current State Analysis Guideline (SAG); Multi-Agent Deliberation reconciles competing proposals from role-specialized Proposers via an Arbiter to synthesize executable code; and SAG Evolution periodically updates the guideline itself using accumulated performance feedback so subsequent reports focus on the most informative signals.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Runtime observations o_t<br/>& current guideline SAG"] --> B["State Analysis<br/>Build structured state report q_t"]
    H["Algorithm archive H_t<br/>(prior programs & gains)"] --> C1
    H --> C2
    H --> C3
    subgraph MAD["Multi-Agent Deliberation"]
        direction TB
        C1["Exploration Proposer<br/>direction · rationale · advice"] --> C3["Arbiter<br/>Reconcile & synthesize code π_t"]
        C2["Exploitation Proposer<br/>direction · rationale · advice"] --> C3
    end
    B --> C1
    B --> C2
    B --> C3
    C3 --> D["Execute π_t & evaluate candidates<br/>Update incumbent & gain r_t"]
    D -->|"Archive (π_t, r_t)"| H
    D -->|"Every L_SAG stages"| E["SAG Evolution<br/>Refine guideline from scored history"]
    E -->|"Updated SAG φ_{t+1}"| A
```

### Key Designs

**1. State Analysis: Distilling heterogeneous runtime signals into decision-relevant evidence via an explicit guideline**

An optimization trajectory exposes many heterogeneous signals—stagnation length, Gaussian Process kernel lengthscales, minimum distance from candidates to observed points, population fitness spread, and remaining budget. Feeding raw diagnostics directly to a code-generating LLM buries critical anomalies and ignores how signal relevance shifts from early exploration to late refinement. OnDesign therefore introduces a State Analyst agent that follows an explicit State Analysis Guideline (SAG) $\phi_t$ to select, relate, and interpret the most salient runtime observations, producing a structured state report $q_t = \mathcal{P}(o_t; \phi_t)$.

Combining this report with the algorithm archive $\mathbb{H}_t = \{(\pi_j, r_j)\}_{0 \le j < t}$ forms the report-based design state $z_t = (q_t, \mathbb{H}_t)$. Separating state interpretation from code synthesis keeps downstream algorithm generation grounded in concise evidence and creates an explicit lever for reducing state-representation error ($\varepsilon_t$ in the theoretical analysis).

**2. Multi-Agent Deliberation: Reconciling competing search priorities into coherent executable code**

Even given an accurate state report, translating diagnostics into algorithmic edits involves genuine trade-offs—for example, whether an over-smoothed surrogate during stagnation warrants aggressive exploration or a bounded local correction. A single LLM generating code directly tends to collapse toward one habitual heuristic. Multi-Agent Deliberation instead deploys $K$ role-specialized Proposers (exploration-oriented and exploitation-oriented in the experiments) that inspect the same state report $q_t$ and archive $\mathbb{H}_t$ to produce structured proposals consisting of a design direction, evidence-based rationale, and concrete implementation advice.

An Arbiter agent then evaluates all proposals against current-state evidence and historical outcomes, reconciling supported mechanisms into a single executable program $\pi_t \in \Pi$ compliant with the task interface $\iota$ rather than simply picking one winner. In Bayesian optimization, $\pi_t$ is an acquisition function mapping the incumbent and GP posterior statistics to acquisition utility; in continuous and mixed-variable evolutionary optimization, $\pi_t$ is an offspring-generation operator acting on the parent population. This deliberation broadens the effective algorithmic structures reached per stage while curbing synthesis bias.

**3. SAG Evolution and Dual-Channel Feedback: Using execution gains to drive both algorithm synthesis and evidence interpretation**

An analysis guideline that works well during early space-filling search can become unhelpful once the search enters fine-grained local refinement. After executing $\pi_t$, OnDesign measures progress via the square root of the nonnegative relative incumbent improvement (zero if no improvement occurs):

$$r_t = \sqrt{\frac{\max\{b_t - b_{t+1}, 0\}}{d_t}}, \qquad d_t = \begin{cases} |b_t|, & b_t \neq 0, \\ \max\{|b_{t+1}|, 10^{-20}\}, & b_t = 0. \end{cases}$$

Here $b_t$ and $b_{t+1}$ are the best observed objective values before and after executing $\pi_t$. This scalar gain feeds two separate archives: $(\pi_t, r_t)$ is appended to the algorithm archive $\mathbb{H}_{t+1}$ to guide what algorithm to design next, while $r_t$ is simultaneously credited to the SAG $\phi_t$ that produced $q_t$, scoring each guideline by the arithmetic mean of all gains attributed to it. Every $L_{\mathrm{SAG}}$ completed stages (default $L_{\mathrm{SAG}} = 10$), the SAG Refiner reviews the scored SAG archive $\mathcal{H}^{\mathrm{SAG}}_{t+1}$ to generate an updated guideline $\phi_{t+1}$. In this way, execution feedback adapts both *what algorithm to generate* and *how runtime observations should be interpreted*.

**4. Performance-Gap Bound: Decomposing online design loss across the three modules**

To analyze where online algorithm design loses performance relative to an ideal online designer sharing the same evaluation budget, interface, and information constraints, the paper derives an expected terminal-utility gap bound (Proposition 1):

$$0 \leq V_0^{*} - V_0^{\mathrm{OnDesign}} \leq \mathbb{E}_{\mathrm{OnDesign}}\!\left[\sum_{t=0}^{T-1}\bigl(\kappa_t + 2\varepsilon_t + \eta_t\bigr)\right]$$

At each stage $t$, $\kappa_t$ captures the design-space error from restricting accessible algorithms, $\varepsilon_t$ captures the representation error in evaluating algorithm values from the state report and archive, and $\eta_t$ captures the synthesis error relative to the best accessible design under that representation. The bound maps cleanly onto OnDesign's architecture: State Analysis and SAG Evolution target current and future $\varepsilon_t$, whereas Multi-Agent Deliberation targets $\kappa_t$ and $\eta_t$ through diverse proposals and structured synthesis.

### A Worked Example
In a 10-dimensional BBOB F1 Bayesian optimization run (21 Sobol initial samples plus 100 sequential evaluations), the search reaches sequential evaluation FE56 after 29 consecutive steps without improvement, leaving the optimality gap at 0.123718. State Analysis flags three critical conditions from the runtime diagnostics: prolonged stagnation, a fitted GP lengthscale of 11.41 far exceeding the normalized space's maximum distance of 3.16 (indicating an over-smoothed posterior), and a zero minimum distance to observed points signaling duplicate-sampling risk. The Exploitation-oriented Proposer recommends retaining LogEI with a minor auxiliary correction ($\beta \in [0.1, 0.5]$), whereas the Exploration-oriented Proposer advocates a stronger bounded correction ($\beta \in [0.8, 1.3]$). Rather than choosing one side, the Arbiter synthesizes a gated acquisition function:

$$\alpha = \log\!\bigl(1 + \max\{\mathrm{EI}, 0\}\bigr) + 0.35\,\frac{\sigma}{\sigma + 10^{-8}}\,\operatorname{sigmoid}\!\left(\frac{b - \mu}{\sigma}\right)$$

This rule preserves expected improvement as its ranking backbone while activating a bounded correction gated by posterior-standardized predicted improvement, vanishing smoothly as $\sigma \to 0$. Executing this synthesized acquisition function lowers the incumbent from $-92.526282$ to $-92.612056$ in a single step—cutting the optimality gap by 69.33% to 0.037944—and logs a normalized gain of $0.030447$ back into the archive for subsequent stages.

### Loss & Training
OnDesign requires no LLM parameter fine-tuning and no separate offline algorithm-discovery phase; all agent interactions run online within the target task's evaluation budget. Both OnDesign and the offline LLM-based AAD baselines (EoH, MEoH, ReEvo) use DeepSeek-V4. Bayesian optimization uses a single-task GP with a scaled Matérn-5/2 kernel, $2D+1$ Sobol initialization samples, and 100 sequential evaluations ($FE_{\max} = 2D+101$). Continuous and mixed-variable evolutionary optimization use population size $N = 100$ and total budget $FE_{\max} = 5{,}000$, with one online operator synthesis per generation. The default SAG update interval is $L_{\mathrm{SAG}} = 10$ across all three scenarios.

## Key Experimental Results

### Main Results
OnDesign is evaluated across three black-box optimization scenarios, six benchmark suites (BBOB, CEC2020, CEC2022, CEC2026, MV-BBOB, EOPCCV), and 17 suite–dimension configurations over 10 independent runs each. Entries below report average function-wise rank (lower is better), with `+/-/=` denoting the number of functions where a baseline is better, worse, or tied relative to OnDesign:

| Scenario & Method | BBOB 10D | BBOB 30D | CEC2020 10D | CEC2020 20D | CEC2022 10D | CEC2022 20D | CEC2026 30D |
|-------------------|----------|----------|-------------|-------------|-------------|-------------|-------------|
| **Bayesian Optimization** | | | | | | | |
| LogEI (fixed) | 7.15 (4/20/0) | 7.17 (1/22/1) | 5.35 (3/7/0) | 7.30 (4/6/0) | 6.29 (4/8/0) | 6.88 (3/9/0) | 7.45 (4/25/0) |
| JES (fixed) | 4.58 (4/20/0) | 6.44 (2/21/1) | 6.20 (2/8/0) | 6.70 (2/8/0) | 5.13 (4/8/0) | 6.17 (3/9/0) | 4.66 (4/25/0) |
| SETUP-BO (adaptive) | 4.94 (4/20/0) | 8.17 (1/22/1) | 6.95 (2/8/0) | 5.20 (3/7/0) | 7.38 (3/9/0) | 5.46 (4/8/0) | 7.57 (5/24/0) |
| FunBO (offline LLM) | 6.75 (3/20/1) | 5.10 (3/21/0) | 6.90 (2/8/0) | 7.30 (2/8/0) | 9.08 (3/9/0) | 6.79 (3/9/0) | 6.81 (6/23/0) |
| EoH (offline LLM) | 5.75 (6/18/0) | 8.06 (1/22/1) | 4.80 (2/8/0) | 6.95 (3/7/0) | 4.75 (5/7/0) | 8.33 (2/10/0) | 7.24 (5/24/0) |
| ReEvo (offline LLM) | 5.38 (9/15/0) | 6.23 (2/21/1) | 5.00 (3/7/0) | 7.20 (2/8/0) | 6.25 (3/9/0) | 6.63 (3/9/0) | 4.93 (6/22/1) |
| **OnDesign (Ours)** | **2.94** | **2.02** | **3.65** | **3.80** | **4.54** | **3.58** | **2.84** |
| **Evolutionary Continuous** | | | | | | | |
| SAHLPSO (adaptive) | 4.31 (4/17/3) | 6.02 (3/21/0) | 5.45 (1/8/1) | 4.45 (3/7/0) | 6.71 (2/9/1) | 5.92 (3/8/1) | 5.64 (2/27/0) |
| AutoEP (adaptive) | 4.56 (5/17/2) | 4.35 (4/19/1) | 4.15 (1/8/1) | 3.95 (2/7/1) | 5.00 (0/8/4) | 3.88 (2/8/2) | 3.53 (5/23/1) |
| MEoH (offline LLM) | 4.00 (7/16/1) | 4.75 (2/20/2) | 3.70 (2/7/1) | 3.75 (1/9/0) | 4.38 (3/7/2) | 5.25 (2/9/1) | 4.84 (1/28/0) |
| ReEvo (offline LLM) | 3.46 (8/14/2) | 4.71 (4/17/3) | 3.70 (2/7/1) | 3.45 (0/10/0) | 3.67 (3/6/3) | 4.67 (2/9/1) | 4.55 (1/28/0) |
| **OnDesign (Ours)** | **3.06** | **2.52** | **2.05** | **1.85** | **2.83** | **2.42** | **1.60** |

In evolutionary mixed-variable optimization (continuous–integer MV-BBOB and continuous–categorical EOPCCV), OnDesign again ranks first in all three configurations and wins on all 30 EOPCCV functions (average rank 1.00):

| Method | MV-BBOB 10D | MV-BBOB 30D | EOPCCV 10D |
|--------|-------------|-------------|------------|
| IMI-GWO (fixed) | 4.54 (3/18/3) | 4.15 (7/17/0) | 3.38 (0/30/0) |
| SHADE (adaptive) | 3.60 (3/17/4) | 3.46 (3/18/3) | 4.33 (0/30/0) |
| EoH (offline LLM) | 4.65 (1/18/5) | 4.40 (6/18/0) | 3.55 (0/30/0) |
| MEoH (offline LLM) | 4.02 (1/17/6) | 3.42 (9/13/2) | 4.72 (0/30/0) |
| ReEvo (offline LLM) | 4.71 (4/16/4) | 4.25 (8/15/1) | 7.35 (0/30/0) |
| **OnDesign (Ours)** | **2.13** | **2.60** | **1.00** |

On a real-world engineering validation task—crashworthiness optimization of a multicell automotive energy-absorbing component with 9 continuous wall-thickness variables evaluated via LS-DYNA finite-element simulations (19 initial + 40 sequential evaluations)—the Bayesian optimization instantiation of OnDesign converges fastest and reaches the highest specific energy absorption (SEA) of approximately 40.95 kJ/kg among all compared baselines.

### Ablation Study
Module ablations on the 24 BBOB functions at $D \in \{10, 30\}$ in Bayesian optimization remove State Analysis (`w/o SA`, passing raw observations directly), Multi-Agent Deliberation (`w/o MAD`, removing Proposers and relying solely on the Arbiter), and SAG Evolution (`w/o SAGE`, freezing the initial guideline):

| Config | BBOB 10D Avg. Rank (↓) | BBOB 30D Avg. Rank (↓) | Note |
|--------|------------------------|------------------------|------|
| **OnDesign (full model)** | **1.92** | **2.06** | Best rank in both dimensions |
| w/o SA | 2.69 (6/15/3) | 2.60 (8/14/2) | Raw diagnostics increase representation noise; loses on 15/24 and 14/24 functions |
| w/o MAD | 2.56 (5/15/4) | 2.88 (7/16/1) | Largest degradation at 30D (+0.82 rank loss) without competing proposals |
| w/o SAGE | 2.83 (6/15/3) | 2.46 (8/14/2) | Largest degradation at 10D (+0.91 rank loss) with a frozen guideline |

### Key Findings
- **All three modules contribute complementarily, with dimension-dependent dominance**: Full OnDesign beats every ablated variant on 14–16 of the 24 BBOB functions. Disabling SAG Evolution hurts most at 10D (1.92 $\to$ 2.83), underscoring the value of adapting evidence interpretation during fine local search, whereas removing Multi-Agent Deliberation hurts most at 30D (2.06 $\to$ 2.88), where higher-dimensional landscapes demand explicit exploration–exploitation reconciliation.
- **Strongest margins in higher-dimensional and mixed-variable settings**: In BO on BBOB 30D, OnDesign achieves an average rank of 2.02 versus 5.10 for the best baseline (FunBO), outperforming it on 21/24 functions; in continuous evolutionary search on CEC2026 30D, it reaches 1.60 versus 3.53 for AutoEP; on continuous–categorical EOPCCV, it sweeps all 30 functions with a perfect 1.00 rank.
- **Online synthesis restructures decision logic rather than merely tuning scalars**: Trajectory inspection shows that synthesized acquisition functions retain an improvement backbone while repeatedly restructuring confidence-bound corrections, uncertainty normalizations, and improvement-dependent gates, switching search tendencies dynamically without a fixed schedule.
- **SAG update cadence balances responsiveness against evidence stability**: Sensitivity illustrations indicate that overly frequent updates react to noisy single-step gains, whereas infrequent updates (or $L_{\mathrm{SAG}} = \infty$) lag behind search-phase transitions; a moderate interval of $L_{\mathrm{SAG}} = 10$ works reliably across all three paradigms.

## Highlights & Insights
- **Elevating the algorithm itself to a runtime state-conditioned decision variable**: Rather than discovering one fixed heuristic offline or tuning parameters within a closed operator pool, OnDesign synthesizes new executable search mechanisms directly during target optimization without spending a separate offline evaluation budget.
- **Dual-level feedback loop (algorithm archive + SAG archive)**: Execution gains not only inform what code to write next, but also score and evolve the State Analysis Guideline that filters runtime observations. Learning *what evidence to look at* alongside *what algorithm to run* directly addresses context overload in long-horizon optimization.
- **Adversarial role-specialized proposals reconciled by an Arbiter**: Asking exploration- and exploitation-oriented Proposers to argue from the same state report and having an Arbiter synthesize composite structures (such as gated corrections) avoids single-agent myopia. This deliberation pattern transfers readily to online hyperparameter scheduling, dynamic neural architecture search, and online heuristic design in combinatorial optimization.

## Limitations & Future Work
- **Scope limited to low-to-moderate single-objective problems**: As the authors note, evaluation is restricted to noiseless, bound-constrained, single-objective tasks up to $D = 30$. Scaling state diagnostics and gain attribution to high-dimensional (hundreds or thousands of variables), noisy, constrained, or multi-objective optimization remains open.
- **Unquantified LLM latency and token overhead**: While online design avoids offline objective evaluations, invoking multiple LLM agents at every BO step or evolutionary generation incurs substantial inference latency and token cost. On cheap-to-evaluate objectives, meta-level LLM overhead can dominate wall-clock time; the paper does not report runtime, token usage, or code-execution failure rates.
- **Single backbone model and non-stationary SAG scoring**: All main results rely on DeepSeek-V4 without cross-model sensitivity analysis across smaller open-weights or alternative frontier models. Moreover, scoring SAGs by the unweighted arithmetic mean of relative gains can bias comparisons between early stages (where large relative gains are easier) and late stages; stage-normalized scoring or event-triggered redesign (invoking synthesis only upon stagnation or regime shifts) are promising directions.

## Related Work & Insights
- **vs EoH / MEoH / ReEvo / FunBO (Offline LLM-based AAD)**: These methods evolve or reflect on heuristics offline over training tasks and deploy a fixed program at test time. OnDesign embeds program synthesis directly into the target run with zero offline pretraining budget and outperforms all offline baselines across all 17 configurations, though fixed offline programs remain faster in wall-clock time when objective evaluations are negligible.
- **vs SHADE / SETUP-BO / AutoEP (Runtime Adaptive Optimizers)**: Conventional adaptive optimizers (including LLM-assisted parameter control such as AutoEP) adjust behavior online only within predefined parameter, operator, or portfolio spaces. OnDesign synthesizes new executable logic beyond predefined spaces at the cost of higher meta-level LLM inference overhead.
- **vs Learned Optimizers / RL-based Meta-BBO**: Learned control policies require offline training over task distributions and can struggle under paradigm or variable-type shifts. OnDesign leverages LLM priors and multi-agent deliberation for zero-shot online adaptation across Bayesian, continuous evolutionary, and mixed-variable evolutionary optimization.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly formalizes online LLM-based AAD as a coupled sequential decision process and introduces a well-motivated State Analysis + Multi-Agent Deliberation + SAG Evolution closed loop with a matching theoretical gap bound.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Extensive coverage across 3 paradigms, 6 benchmark suites (17 configurations), module ablations, an FE56 decision trace, and an LS-DYNA crashworthiness task; lacks LLM runtime/token accounting and multi-backbone comparisons.
- Writing Quality: ⭐⭐⭐⭐⭐ Tight alignment among problem formulation, module roles, theoretical error decomposition, and detailed appendices.
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, pretraining-free path for adaptive algorithm synthesis in expensive black-box optimization such as engineering simulation and scientific experimental design.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] BoLT: A Benchmark to Democratize Black-box Optimization Research for Expensive LLM Tasks](bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll.md)
- [\[ICLR 2027\] HapBO: Harnessed α–π Bayesian Optimization via Expert Natural Language Priors](hapbo_harnessed_απ_bayesian_optimization_via_expert_natural_language_priors.md)
- [\[NeurIPS 2025\] Automated Algorithm Design via Nevanlinna-Pick Interpolation](../../NeurIPS2025/optimization/automated_algorithm_design_via_nevanlinna-pick_interpolation.md)
- [\[ICLR 2027\] TestBED: An Open-Source Toolkit for Bayesian Experimental Design](testbed_an_open-source_toolkit_for_bayesian_experimental_design.md)
- [\[ICLR 2027\] PLADOS: A Parameter-free Landing Algorithm for Decentralized Optimization on the Stiefel Manifold](plados_a_parameter-free_landing_algorithm_for_decentralized_optimization_on_the_.md)

</div>

<!-- RELATED:END -->
