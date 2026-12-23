---
title: >-
  [Paper Note] TACIT: Optimization Models that Learn from Their Mistakes
description: >-
  [ICLR 2027][Optimization & Theory][Formulation Repair] TACIT combines bottom-up MILP cut contextualization and top-down LLM template calibration to repair misspecified LP/MILP formulations from historical user overrides, achieving 78.9% recoverability across 38 benchmark scenarios.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Formulation Repair
  - Inverse Optimization
  - Mixed-Integer Linear Programming
  - Large Language Models
date: 2026-12-19
content_hash: 26b5ddaf840ee198
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/tacit_optimization_models_that_learn_from_their_mistakes/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/tacit_optimization_models_that_learn_from_their_mistakes/) for clean math rendering, diagrams, and cross-venue search.

# TACIT: Optimization Models that Learn from Their Mistakes

**Conference**: ICLR 2027  
**arXiv**: [2609.38434](https://arxiv.org/abs/2609.38434)  
**OpenReview**: [https://openreview.net/forum?id=VCf1kb8ntA](https://openreview.net/forum?id=VCf1kb8ntA)  
**Area**: Optimization  
**Keywords**: formulation repair, inverse optimization, mixed-integer linear programming, large language models, cuts and templates  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/tacit_optimization_models_that_learn_from_their_mistakes/](https://en.papernotes.org/ICLR2027/optimization/tacit_optimization_models_that_learn_from_their_mistakes/)  

## TL;DR
TACIT pairs LLM semantic reasoning with mathematical optimization through bottom-up cut contextualization and top-down template parameter completion, automatically repairing misspecified LP/MILP formulations solely from historical model recommendations and user overrides to reach 78.9% recoverability across 38 scenarios (vs. 60.5% for the strongest baseline).

## Background & Motivation
Mathematical optimization—especially linear programming (LP) and mixed-integer linear programming (MILP)—underpins large-scale operational decision-making in supply chains, workforce scheduling, routing, and cloud resource allocation. Yet the quality of an optimization system hinges on how faithfully its mathematical formulation reflects operational reality. Because many operational requirements and preferences reside in domain experts' tacit knowledge, initial formulations routinely suffer from miscalibrated objective weights, missing or extraneous constraints, and omitted auxiliary variables. Even LLM-based autoformulation pipelines (such as OptiMUS or Chain-of-Experts) inherit these blind spots whenever requirements are absent from the natural-language specification. Once deployed, such misspecifications surface as frequent manual overrides by practitioners, forcing costly, ad hoc diagnostic iterations between domain and optimization experts.

Recovering the true underlying formulation directly from pairs of rejected recommendations and user-corrected solutions faces three fundamental obstacles. First, feedback is indirect: practitioners fix the decision rather than diagnosing which constraint or objective term failed. Second, the problem is severely non-identifiable: finite override data can be explained by many local tweaks, causing pure inverse optimization and constraint-learning methods to overfit. Worse still, Theorem 1 proves that embedding a learned ML correction function or adding constraints solely over the original decision variables cannot even represent structural repairs such as missing nonlinear objective terms that require auxiliary variables. Third, any deployed repair must remain explicit and human-inspectable rather than an opaque black-box mapping.

This paper bridges these gaps by pairing LLM semantic priors with formal optimization grounding: LLMs excel at proposing modeling structures and lifting noisy inequalities into symbolic rules, while optimization excels at calibrating numerical parameters and rigorously validating feasibility across instances. **Core idea: run a bottom-up pathway (sparse MILP cut search followed by LLM contextualization and extrapolation) alongside a top-down pathway (LLM structural templates completed via max-min constraint generation) inside a single iterative search loop, coupled with objective calibration and separation-loss evaluation to recover explicit, generalizable optimization formulations without human diagnosis.**

## Method

### Overall Architecture
TACIT takes a misspecified initial LP/MILP formulation $\mathcal{M}_0=(c_0,\mathcal{X}_0)$ and an offline dataset of historical overrides $\mathcal{D}=\{(d_i,x_i^0,x_i^\star)\}$, where $d_i$ is the instance data, $x_i^0$ is an optimal solution of $\mathcal{M}_0(d_i)$, and $x_i^\star$ is the user's target solution observed only on the primary variables. A preprocessing step first strips out any constraints from $\mathcal{M}_0$ that render at least one observed target $x_i^\star$ infeasible, initializing the incumbent formulation $\mathcal{M}'$. TACIT then executes up to $T$ search iterations until the separation loss $\mathcal{L}(\mathcal{M}';\mathcal{D})$ reaches zero or the budget is exhausted. Each iteration sequentially runs bottom-up cut search and contextualization, followed by top-down template generation and parameter completion; every candidate undergoes objective calibration and separation-loss evaluation, updating $\mathcal{M}'$ whenever a lower-loss formulation is found.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: initial model M0 + override dataset D"] --> B["Preprocessing: remove target-violating constraints<br/>initialize incumbent M'"]
    B --> C["Bottom-Up Cut Search & Contextualization<br/>sparse MILP cuts → LLM polishing & family extrapolation"]
    C --> D["Top-Down Template Generation & Completion<br/>LLM structural template → max-min parameter fitting"]
    D --> E["Objective Calibration & Separation Evaluation<br/>fit family-level weights & update M' by separation loss"]
    E -->|separation loss > 0 & budget left| C
    E -->|separation loss = 0 or budget hit| F["Output: explicit, interpretable repaired model M'"]
```

### Key Designs

**1. Bottom-Up Cut Search & Contextualization: lifting numerical boundaries into generalizable constraint families**

When a formulation is missing local or linear constraints, prompting an LLM to guess exact variable indices and thresholds from raw solution tables is brittle; conversely, purely numerical hyperplane separation overfits sparse data and produces opaque dense inequalities that fail across varying instance sizes. TACIT resolves variable-dimension generalization by introducing *variable families*: variables sharing a semantic role (for example, routing arcs across different customer sets) share affine feature weights, parameterizing linear cuts $a(d)^\top x \le b(d)$ that transfer across instance sizes. To discover candidate cuts, TACIT solves an $\ell_0$-regularized MILP ($\mathcal{P}_{\text{cut}}$) that stays valid for every target $x_i^\star$ while maximizing the fraction of incumbent optimal solutions $\hat{x}_i$ cut off by at least margin $\eta\ge\underline{\eta}>0$:

$$\max_{\alpha,\beta,z,\eta}\quad \frac{1}{|\mathcal{I}|}\sum_{i\in\mathcal{I}} z_i - \rho\bigl(\|\alpha\|_0 + \|\beta\|_0\bigr) + \varepsilon \eta$$

By sweeping the sparsity penalty $\rho\in\{2^7,\dots,2^{-7}\}$ downward, the solver collects a spectrum of cuts from the sparsest nonempty inequality to the unregularized separator.

Each numerical cut is then handed to an LLM contextualization agent alongside the full formulation $\mathcal{M}$ for two refinement stages. First, *polishing* uses domain semantics to round floating-point noise and prune negligible terms (turning a near-degenerate cut such as $0.9999z_0 - 0.0001z_1 - 0.9996z_3 \le 0$ into the clean implication $z_0 \le z_i$). Second, *extrapolation* generalizes accumulated single-instance cuts (such as an employee conflict observed only on day 7, $x_{3,7}+x_{5,7}\le 1$) into indexed constraint families ($\forall d\in D,\; x_{3,d}+x_{5,d}\le 1$). Crucially, the LLM never unilaterally commits a repair: every polished cut and extrapolated family is evaluated by the optimizer via separation loss, keeping only candidates that strictly improve fit.

**2. Top-Down Template Generation & Completion: structural repairs beyond the original variable space**

Linear cuts can only tighten the feasible region over existing variables, which Theorem 1 shows is fundamentally insufficient when the target model includes missing auxiliary variables or piecewise-linear/nonlinear penalties (such as long-route penalties in vehicle routing). The top-down pathway therefore asks an LLM agent to inspect the initial formulation, constraints removed during preprocessing, and up to 16 mismatched solution pairs $(\hat{x}_i, x_i^\star)$, and propose a parameterized structural template $\tau$. A template can introduce new auxiliary variables $z$ with domains $Z_\tau(d)$, revise existing variable domains, and add constraint families $g_j(y,z,w;d)\le 0$ that are bi-affine in $(y,z)$ and unspecified weights $w$, while leaving new objective coefficients at zero.

Decoupling structural hypothesis generation from numerical estimation prevents LLM arithmetic hallucinations. The template completion module instantiates $w$ by solving a max-min optimization problem ($\mathcal{P}_{\text{constr}}$) via constraint generation: every observed target $x_i^\star$ must admit a feasible lifting $(y_i^\star,z_i^\star)\in\mathcal{X}_\tau(d_i;w)$, while maximizing the worst-case (minimum over completions $\hat{z}_i$) total template violation $V_\tau$ incurred by the incumbent solutions $\hat{y}_i$:

$$\max_{w\in\mathcal{W},\,(y_i^\star,z_i^\star)_{i\in\mathcal{I}}}\quad \sum_{i\in\mathcal{I}} \min_{\hat{z}_i \in Z_\tau(d_i)} V_\tau(\hat{y}_i,\hat{z}_i,w;d_i)$$

Any template for which no parameter vector $w$ can feasibly lift all observed targets is immediately discarded, acting as a formal filter against implausible LLM proposals.

**3. Objective Calibration & Separation Evaluation: unified closed-loop verification of feasibility and optimality**

Both cuts and templates modify only the feasible set $\mathcal{X}$, whereas real-world misspecifications frequently involve miscalibrated cost weights or newly introduced auxiliary variables that must enter the objective to take effect. Consequently, every candidate formulation $\mathcal{M}=(c,\mathcal{X})$ with feasible target liftings undergoes objective calibration with $\mathcal{X}$ held fixed. Objective coefficients are parameterized at the variable-family level as $c_\theta(d_i)_k=\theta_{t(k)}^\top \phi_k(d_i)$, and weights $\theta$ are learned via constraint generation on the inverse-optimization program $\mathcal{P}_{\text{obj}}$:

$$\min_{\theta\in\Theta,\,(y_i^\star,\varepsilon_i)_{i\in\mathcal{I}}}\quad \sum_{i\in\mathcal{I}} \varepsilon_i - \lambda \sum_{i\in\mathcal{I}} c_\theta(d_i)^\top(\hat{y}_i - y_i^\star)$$

Here $\varepsilon_i \ge c_\theta(d_i)^\top(y_i^\star - y)$ for all $y\in\mathcal{X}(d_i)$ measures target suboptimality—allowing slack for noisy human decisions—while the second term widens the margin by which the lifted target $y_i^\star$ beats the current model solution $\hat{y}_i$. Candidates are scored before and after calibration using the separation loss $\mathcal{L}(\mathcal{M};\mathcal{D})$, which requires each target $x_i^\star$ to achieve relative optimality gap $\gamma_i(x_i^\star)\le\Delta$ and, whenever $x_i^0\neq x_i^\star$, to beat $x_i^0$ by at least $\delta$.

### A Worked Example
Two benchmark scenarios illustrate how the two pathways complement each other in practice:

- **Top-down pathway (TP Scenario 3: fixed shipment batch size $L=2$)**: The initial transportation model allows arbitrary shipment quantities $x_{i,j}$, whereas observed user overrides are always even multiples. Linear cuts over $x_{i,j}$ cannot express integrality divisibility. Inspecting mismatched pairs, the LLM proposes a template adding integer variables $y_{i,j}\in\mathbb{Z}$, an unknown batch constant $L$, and linking constraints $x_{i,j}=L y_{i,j}$. Template completion ($\mathcal{P}_{\text{constr}}$) then solves for the exact constant $L=2$, recovering the ground truth with zero separation loss.
- **Bottom-up pathway (WA Scenario 3: employees 3 and 5 cannot work on the same day)**: Because the hidden rule binds specific fixed indices, guessing the exact employee pair purely from solution tables is difficult for an LLM. Cut search ($\mathcal{P}_{\text{cut}}$) first isolates a sparse single-day cut $0.5x_{3,7}+0.5x_{5,7}-0.5\le 0$. Although this raw cut yields 0 test optimality on unseen days, the LLM contextualization agent preserves employees 3 and 5 as anchors and extrapolates across the day index $d$ to recover the exact family $x_{3,d}+x_{5,d}\le 1,\;\forall d\in D$.

### Loss & Training
- **Separation loss**: For tolerances $0\le\delta\le\Delta<1$, the separation loss $\mathcal{L}(\mathcal{M};\mathcal{D}) = 1 - \frac{1}{|\mathcal{I}|}\sum_{i\in\mathcal{I}} r_i(\mathcal{M})$ equals the fraction of unseparated instances, where $r_i(\mathcal{M})=\mathds{1}\{\gamma_i(x_i^\star)\le\Delta\}\cdot\mathds{1}\{\gamma_i(x_i^0)\ge \gamma_i(x_i^\star)+\delta\}$ if $x_i^0\neq x_i^\star$, and $\mathds{1}\{\gamma_i(x_i^\star)\le\Delta\}$ otherwise.
- **Two-tier LLM & solver setup**: TACIT runs for at most $T=5$ iterations with early stopping at $\mathcal{L}=0$. A large reasoning model (DeepSeek-V4-Flash, Kimi-K2.6, or GPT-5.6-sol with high reasoning effort) handles template generation and cut contextualization, while a smaller model (always DeepSeek-V4-Flash) parses templates into variables/constants/constraints and translates edits into `gurobipy` code. All MIPs run on single-threaded Gurobi (30s per-instance limit), taking a median of 2.1 hours per full run at $N=128$ (vs. 0.2h for LLM-only) and averaging 154k large-model tokens plus 346k small-model tokens.

## Key Experimental Results

### Main Results
The authors construct a 38-scenario benchmark spanning 9 LP/MILP problem classes (CFL, GPU allocation, MIS, MCF, MPP, SC, TP, CVRP, WA) covering objective, constraint, variable, domain, and constant misspecifications. Every method is run 5 times per scenario on $N=128$ training instances and evaluated on 256 held-out test instances. Test optimality requires target feasibility and $\le 1\%$ relative optimality gap; *recovery* requires optimality on all 256 test instances, and *recoverable* measures scenarios recovered in at least 1 of the 5 runs.

| Model / Backbone | Train $\mathcal{L}\downarrow$ | Train Sep. $\uparrow$ | Test Feas. $\uparrow$ | Test Opt. $\uparrow$ | Recovery $\uparrow$ | Recoverable $\uparrow$ |
|------------------|-------------------------------|-----------------------|-----------------------|----------------------|---------------------|------------------------|
| AOP linear ($c=16$) | 0.94 | 0.0% | 0.57 | 0.04 | 0.0% | 0.0% |
| AOP tree ($c=16$) | 0.93 | 0.0% | 0.57 | 0.07 | 0.0% | 0.0% |
| LLM-only (DeepSeek-V4-F) | 0.64 | 18.9% | 0.57 | 0.37 | 19.5% | 31.6% |
| LLM-only (Kimi-K2.6) | 0.56 | 29.5% | 0.66 | 0.47 | 30.0% | 36.8% |
| LLM-only (GPT-5.6-sol) | 0.40 | 47.9% | 0.75 | 0.59 | 46.8% | 60.5% |
| **TACIT (DeepSeek-V4-F)** | **0.19** | **57.4%** | **0.78** | **0.61** | **45.3%** | **63.2%** |
| **TACIT (Kimi-K2.6)** | **0.12** | **66.8%** | **0.85** | **0.73** | **55.3%** | **71.1%** |
| **TACIT (GPT-5.6-sol)** | **0.12** | **66.3%** | **0.88** | **0.76** | **64.2%** | **78.9%** |

### Ablation Study
Component ablation with DeepSeek-V4-Flash as the backbone (all variants share preprocessing and objective calibration; `Template` alone relies on LLM-guessed constants without optimization completion):

| Config | Train $\mathcal{L}\downarrow$ | Train Sep. $\uparrow$ | Test Feas. $\uparrow$ | Test Opt. $\uparrow$ | Recovery $\uparrow$ | Recoverable $\uparrow$ |
|--------|-------------------------------|-----------------------|-----------------------|----------------------|---------------------|------------------------|
| Obj. calibration only | 0.76 | 5.8% | 0.41 | 0.23 | 5.3% | 5.3% |
| Cuts | 0.35 | 33.2% | 0.54 | 0.27 | 14.7% | 21.1% |
| Cuts + contextualize | 0.35 | 33.2% | 0.57 | 0.30 | 17.9% | 26.3% |
| Template | 0.60 | 22.6% | 0.56 | 0.39 | 21.1% | 31.6% |
| Template + complete | 0.31 | 47.9% | 0.77 | 0.58 | 41.1% | 57.9% |
| **Full TACIT** | **0.19** | **57.4%** | **0.78** | **0.61** | **45.3%** | **63.2%** |

### Key Findings
- **Consistent gains across all LLM backbones, especially lifting weaker models**: On DeepSeek-V4-Flash and Kimi-K2.6, TACIT nearly doubles both recovery and recoverability (19.5%→45.3% / 31.6%→63.2%, and 30.0%→55.3% / 36.8%→71.1%), even enabling DeepSeek-V4-Flash to surpass LLM-only GPT-5.6-sol in recoverability (63.2% vs. 60.5%). With GPT-5.6-sol, TACIT still adds +17.4 and +18.4 percentage points.
- **Strong complementarity between optimization calibration and dual pathways**: Pure cuts or uncalibrated LLM templates cap out at 21.1% recovery; adding optimization-based template completion jumps recovery to 41.1%, and adding bottom-up cuts pushes it to 45.3%. Per-category breakdowns (Table B.1) show templates excel on missing variables (0.43) and global constraints (0.49), whereas adding cuts boosts local-constraint test optimality from 0.55 to 0.72.
- **Data efficiency and robustness to suboptimal overrides**: Across training sizes from 32 to 256, template completion stays steady (36.8%→40.5%) while cut contextualization improves by 12.6 percentage points (7.9%→20.5%), yielding strong full-system recovery even at $N=64$ (45.8%). Under up to 5% suboptimal user targets, test feasibility holds steady (0.78→0.79) and recovery drops by only 4.8 percentage points (45.3%→40.5%).
- **Failure mode of embedded ML baselines (AOP)**: Increasing AOP's penalty $c$ from 1 to 256 raises feasibility (0.51→0.62) only by pulling solutions toward average historical plans, collapsing optimality (0.13→0.01) with 0% recovery across all scenarios.

## Highlights & Insights
- **Clean neuro-symbolic division of labor**: Rather than asking an LLM to rewrite solver code end-to-end, TACIT restricts the LLM to structural hypothesis generation and symbolic polishing/extrapolation while delegating constant calibration, feasibility filtering, and objective balancing to exact MILP and constraint-generation solvers.
- **Variable-family parameterization for size-invariant transfer**: Dropping instance-dependent indices to learn affine weights per semantic variable family allows both cuts and objectives learned on training instances to transfer cleanly to test instances with different dimensions.
- **Tight theoretical and empirical grounding**: Theorem 1 gives a crisp impossibility counterexample delineating why fixed-variable ML embeddings cannot repair missing nonlinear objectives, directly motivating auxiliary-variable templates alongside a realistic 38-scenario benchmark that includes hyperscaler GPU allocation.
- **Transferable dual-loop pattern**: Combining numerical counterexample mining with LLM symbolic lifting (bottom-up) and parameterized LLM templates with exact solver completion (top-down) is broadly applicable to program repair, formal specification synthesis, and constraint-aware planning.

## Limitations & Future Work
- **Substantial runtime overhead**: At $N=128$, a full TACIT run has a median runtime of 2.1 hours (over 10× the 0.2-hour LLM-only baseline) due to repeated $\ell_0$-penalized cut MIPs and constraint-generation loops for template completion and objective calibration; scaling to industrial-scale MILPs with thousands of variables remains an open engineering challenge.
- **Occasional redundant or non-canonical terms**: While repaired formulations remain explicit and inspectable, examples such as MCF-Scenario2 (redundant inequality $0\cdot y_{ij}\le f_{ij}$) and GPU-Scenario4 (rescaled objective with a small tie-breaking term) show that post-hoc symbolic simplification or stronger objective sparsity regularization could yield cleaner models.
- **Scope limited to offline LP/MILP settings**: The framework assumes a single stationary LP/MILP ground truth and offline batch feedback; extending TACIT to nonlinear/nonconvex optimization, heterogeneous multi-user preferences, or online drifting environments is left for future work.

## Related Work & Insights
- **vs Data-driven model customization (AOP: Hewitt & Frejinger 2020; Bayani et al. 2024)**: AOP embeds regression or decision-tree predictors of user modifications inside the optimization model, producing uninterpretable auxiliary constraints that fail on structural errors (Theorem 1); TACIT recovers explicit, domain-meaningful modeling constructs and lifts recovery from 0% to 64.2%.
- **vs Inverse optimization & constraint learning (Chan et al. 2025; Ren et al. 2025)**: Classical inverse optimization estimates cost vectors or feasible regions within a fixed variable space and struggles to invent missing auxiliary variables; TACIT retains exact inverse-optimization calibration while using LLM templates to expand the modeling structure.
- **vs LLM autoformulation & diagnostic repair (OptiMUS; Chain-of-Experts; OptiRepair)**: Existing LLM-for-OR methods rely on complete natural-language problem specifications or explicit solver infeasibility diagnostics; TACIT complements them by recovering tacit requirements omitted from the specification solely from downstream behavioral overrides.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly couples bottom-up sparse MILP cuts and top-down LLM templates with exact solver calibration to tackle tacit formulation misspecification.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 38-scenario, 9-domain benchmark with three LLM backbones, full ablations, sample-size curves, suboptimal-feedback stress tests, and qualitative inspections.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem formalization, well-chosen motivating examples, and a clean theoretical impossibility result supported by detailed appendices.
- Value: ⭐⭐⭐⭐⭐ Addresses one of the most pervasive failure modes in deployed operations research systems with an explicit, inspectable, and practically effective repair pipeline.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Learn Feasibility Once, Optimize All Objectives: Derivative-Free Diffusion Models for Chance-Constrained Programming](learn_feasibility_once_optimize_all_objectives_derivative-free_diffusion_models_.md)
- [\[ICLR 2027\] Steering Diffusion Models to Rare Events with Sequential Monte Carlo](steering_diffusion_models_to_rare_events_with_sequential_monte_carlo.md)
- [\[ICLR 2027\] Online Automated Algorithm Design with Large Language Models](online_automated_algorithm_design_with_large_language_models.md)
- [\[ICLR 2027\] Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models](prior-amortized_in-context_bayesian_inference_for_generalized_linear_mixed-effec.md)
- [\[ICLR 2026\] Neural Networks Learn Generic Multi-Index Models Near Information-Theoretic Limit](../../ICLR2026/optimization/neural_networks_learn_generic_multi-index_models_near_information-theoretic_limi.md)

</div>

<!-- RELATED:END -->
