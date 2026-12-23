---
title: >-
  [Paper Note] Search Hardness-Aware LLM-Based Problem Formulation for Expensive Simulation-Driven Design
description: >-
  [ICLR 2027][Optimization & Theory][Problem Formulation] SHA-PF identifies rare, high-potential anchor states from initial simulation data and evolves repaired LLM-generated optimization formulations offline, sharply reducing high-fidelity evaluations on hydrological calibration and five antenna design tasks.
tags:
  - ICLR 2027
  - Optimization & Theory
  - Expensive Simulation-Driven Design
  - Automated Problem Formulation
  - Evolutionary Search
date: 2026-12-19
content_hash: fb2a1c8e61b8934a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/optimization/search_hardness-aware_llm-based_problem_formulation_for_expensive_simulation-dri/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/optimization/search_hardness-aware_llm-based_problem_formulation_for_expensive_simulation-dri/) for clean math rendering, diagrams, and cross-venue search.

# Search Hardness-Aware LLM-Based Problem Formulation for Expensive Simulation-Driven Design

**Conference**: ICLR 2027  
**arXiv**: [2607.21220](https://arxiv.org/abs/2607.21220)  
**Area**: Optimization & Theory  
**Keywords**: expensive simulation-driven design, automated problem formulation, search hardness, evolutionary refinement, large language models  
**Web**: [https://en.papernotes.org/ICLR2027/optimization/search_hardness-aware_llm-based_problem_formulation_for_expensive_simulation-dri/](https://en.papernotes.org/ICLR2027/optimization/search_hardness-aware_llm-based_problem_formulation_for_expensive_simulation-dri/)  

## TL;DR
This paper proposes SHA-PF, a search hardness-aware LLM-based problem formulation framework that identifies rare yet high-potential anchor states solely from initial simulation data and offline evolves repaired executable formulations, drastically cutting high-fidelity simulations on hydrological calibration and five expensive antenna design benchmarks.

## Background & Motivation
Expensive simulation-driven design underpins complex engineering tasks such as aerodynamic shape optimization, microelectronic synthesis, and filtering patch antenna design, where each high-fidelity simulation can take minutes to tens of minutes and evaluation budgets are tightly capped. Most prior research focuses on improving surrogate-assisted evolutionary algorithms (e.g., GPEME, K-RVEA) or Bayesian optimization methods (e.g., TuRBO, SCBO, qEHVI) under a fixed problem formulation, implicitly assuming that the given objective and constraint definitions already induce an effective search landscape. In practice, however, the mathematical formulation itself shapes the optimization landscape and governs how many costly simulations an optimizer needs to reach requirement-satisfying designs, yet crafting such formulations still relies heavily on expert trial and error.

Recent LLM-based automated problem formulation methods—both prompting/agentic pipelines such as Chain-of-Experts and OptiMUS and learning-based models such as ORLM, LLMOPT, SIRL, and APF—have improved the formal accuracy of translating natural-language requirements into executable optimization code. Nevertheless, these methods evaluate formulations primarily on syntactic validity, executability, and intent alignment (i.e., whether the optimal set matches the target region). The core tension in expensive simulation-driven design is that many distinct, valid formulations encode the exact same design intent while inducing vastly different landscape hardness along paths from initial designs to the target region; choosing a formally valid yet search-inefficient formulation can easily exhaust the entire simulation budget without finding a feasible design.

The authors observe that expensive optimization pipelines already begin with a space-filling initial sample set whose satisfaction states reveal partial early trajectories toward the target region: frequently observed states reflect easy regions that an optimizer can reach naturally without extra guidance, whereas rare non-dominated states that dominate many other samples mark hard-to-reach yet promising search directions. **Core idea: without spending any extra high-fidelity simulations, define a search hardness metric balancing state rarity and Pareto dominance support on the initial data to select an anchor state, then use LLM generation, semantic validity repair, and multi-level evolutionary refinement to discover executable formulations that prioritize that anchor state.**

## Method

### Overall Architecture
SHA-PF sits between natural-language design requirements $\mathcal{R}$ and a downstream expensive black-box optimizer, using only the space-filling initial dataset $\mathcal{D}_{\mathrm{init}}$ to discover a search-efficient executable Python formulation $\mathcal{F}^*(\mathbf{y}) = (f_{\mathcal{F}}(\mathbf{y}), \mathbf{g}_{\mathcal{F}}(\mathbf{y}))$ mapping a simulated response to one minimization objective and zero or more inequality constraints ($g_{\mathcal{F},m}(\mathbf{y}) \le 0$). An LLM state judge first converts initial responses into binary satisfaction states to select a single hard-yet-promising anchor state; SHA-PF then evolves a population of repaired candidate formulations offline, scoring each candidate by how consistently it ranks anchor responses ahead of non-anchor responses, before handing the best formulation to an optimizer such as SCBO.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Natural-language requirements<br/>+ initial simulation data"] --> A["Search Hardness Metric & Anchor Selection<br/>LLM judge labels → pick min h(z) anchor"]
    I --> B["LLM Generation & Validity Repair<br/>draft executable code → local semantic repair"]
    A --> C["Anchor-Prioritized Search Objective<br/>offline fraction of anchor > non-anchor pairs"]
    B --> C
    C --> D["Multi-Level Evolutionary Refinement<br/>4 variation operators + elitist selection"]
    D -->|repair & score offspring| B
    D -->|after G_max generations| O["Best executable formulation<br/>→ downstream optimizer"]
```

### Key Designs

**1. Search Hardness Metric & Anchor Selection: pinpointing hard-to-reach yet promising search directions from sparse initial data**

Given natural-language requirements $\mathcal{R} = \{r_1, \dots, r_K\}$ specifying multiple engineering criteria (such as stopband suppression, passband gain, and radiation nulls), SHA-PF first prompts an LLM judge to evaluate each initial response $\mathbf{y}_i$ and produce its binary satisfaction state $\mathbf{z}_i = \mathbf{s}(\mathbf{y}_i) \in \{0, 1\}^K$. Frequently observed states correspond to regions already well covered by sampling that an optimizer can easily revisit on its own, whereas rarely observed states that still make broad progress across criteria indicate informative directions that need explicit prioritization.

To capture both rarity and progress potential, SHA-PF defines the search hardness score of each observed state $\mathbf{z} \in \mathcal{Z}_{\mathrm{init}}$ as:

$$h(\mathbf{z}) = \frac{|\{i \mid \mathbf{z}_i = \mathbf{z}\}|}{|\{i \mid \mathbf{z} \succ \mathbf{z}_i\}| + \epsilon}$$

Here the numerator counts how often $\mathbf{z}$ occurs in $\mathcal{D}_{\mathrm{init}}$ (smaller means rarer), the denominator counts how many initial observations are Pareto-dominated by $\mathbf{z}$ (satisfying all criteria met by the dominated state plus at least one more, so larger means stronger progress potential), and $\epsilon$ prevents division by zero. Restricting to the non-dominated observed set $\mathcal{Z}_{\mathrm{nd}}$, SHA-PF selects $\mathbf{z}_{\mathrm{anc}} = \arg\min_{\mathbf{z} \in \mathcal{Z}_{\mathrm{nd}}} h(\mathbf{z})$ as the anchor state guiding formulation search.

**2. LLM Generation & Validity Repair: eliminating executable yet semantically misaligned formulations**

Prompting a generation LLM $\mathcal{M}_g$ directly from natural-language requirements yields executable Python functions $\tilde{\mathcal{F}} = \mathcal{M}_g(\mathcal{R})$, yet raw drafts frequently suffer from subtle semantic flaws—flipped constraint signs, omitted frequency bands, or objectives inconsistent with the design intent. If such misaligned candidates enter evolutionary search unchecked, they can achieve high offline ranking scores while steering the downstream optimizer away from the true target region.

SHA-PF therefore passes every newly generated or mutated candidate through a dedicated repair LLM $\mathcal{M}_r$ that checks $\tilde{\mathcal{F}}$ against $\mathcal{R}$ and performs minimal local edits whenever logical errors or requirement mismatches appear, preserving the original structure where possible. This step keeps the search confined to the executable and requirement-aligned candidate set $\widehat{\Phi}_{\mathcal{R}}$, and ablations confirm it is indispensable for reliable downstream convergence.

**3. Anchor-Prioritized Search Objective: scoring formulation search efficiency offline with zero extra simulations**

Evaluating candidate formulations by running the expensive simulator for each one is computationally prohibitive. Instead, SHA-PF proxies search efficiency via the feasibility-criteria ranking $\mathbf{y}_i \triangleright_{\mathcal{F}} \mathbf{y}_j$ induced by candidate formulation $\mathcal{F}$ over the already evaluated initial responses $\mathcal{D}_{\mathrm{init}}$.

Forming comparison pairs $\mathcal{P}_{\mathrm{anc}} = \{(i, j) \mid \mathbf{z}_i = \mathbf{z}_{\mathrm{anc}}, \mathbf{z}_j \neq \mathbf{z}_{\mathrm{anc}}\}$ between anchor and non-anchor observations, SHA-PF scores each repaired candidate by the fraction of pairs in which anchor responses outrank non-anchor responses:

$$\mathcal{F}^* = \arg\max_{\mathcal{F} \in \widehat{\Phi}_{\mathcal{R}}} \frac{1}{|\mathcal{P}_{\mathrm{anc}}|} \sum_{(i, j) \in \mathcal{P}_{\mathrm{anc}}} \mathbb{I}\left[\mathbf{y}_i \triangleright_{\mathcal{F}} \mathbf{y}_j\right]$$

Maximizing this objective favors formulations that place rare, high-potential anchor designs at the top of the optimizer's priority queue, encouraging surrogate models and acquisition functions to keep exploiting that trajectory once real optimization begins—all at zero additional simulation cost.

**4. Multi-Level Evolutionary Refinement: exploring the formulation space across four levels of abstraction**

Single-shot LLM generation rarely produces the sharpest landscape shaping, while a single generic mutation prompt tends to stall in local syntactic tweaks. SHA-PF maintains a population of $P=5$ repaired formulations over up to $G_{\max}=25$ generations, selecting top-fitness parents and sampling from four complementary LLM variation operator prompts: component recombination (merging objective and constraint pieces from two top parents), constraint restructuring (changing constraint counts, grouping, or regional organization), signal reparameterization (altering how objective values and constraint violations are measured and aggregated), and semantic exploration (introducing broader formulation-family shifts while preserving executability and alignment). Every offspring undergoes repair by $\mathcal{M}_r$ and offline scoring before elitist parent-offspring truncation retains the top $P$ candidates.

### A Worked Example
Consider the 23-dimensional three-layer filtering patch antenna task HSE (budget: 300 HFSS evaluations including 100 initial samples; 511 seconds per simulation on average), whose requirements specify five frequency regions covering lower stopband, lower null, passband, upper null, and upper stopband. SHA-PF first labels the 100 initial frequency-response curves into 5-bit satisfaction states and selects the rarest non-dominated state with strong dominance support as the anchor. After 25 offline generations with GPT-5-mini ($P=5$), SHA-PF discovers an executable formulation combining quantile-based passband floors (10th/25th percentiles), ripple and curvature regularization, soft stopband penalties, and explicit local-minimum notch-shape guidance paired with two compact constraints (`c1` aggregating stopband/passband/upper-null violations and `c2` enforcing lower-null depth and monotonicity). Handed to SCBO, this formulation finds a fully requirement-satisfying antenna in 63 search evaluations (3.9 hours), whereas both expert formulations and both direct LLM baselines fail to succeed within the entire 200-evaluation search budget (11.1–15.1 hours).

## Key Experimental Results

### Main Results
All benchmarks use $N=100$ initial samples, GPT-5-mini as the default LLM backbone, and SCBO as the default optimizer. On the 14-variable HBV rainfall-runoff calibration task (budget: 250 evaluations, four hydrological thresholds plus post-feasibility NSE/ROCE preference), SHA-PF reaches feasibility at evaluation **127**—earlier than all four baselines—and its best feasible solution Pareto-dominates all baseline solutions in the NSE-ROCE plane. On the five HFSS filtering patch antenna benchmarks (budget: 300 total evaluations, i.e., 200 search evaluations after initialization), Table 1 reports search evaluations / wall-clock hours to the first requirement-satisfying design (excluding initial samples; bold = best, underlined = second-best successful result):

| Method (Optimizer) | HAE (14D) | HSL (19D) | HSE (23D) | CSL (13D) | WHG (15D) | Solved |
|--------------------|-----------|-----------|-----------|-----------|-----------|--------|
| $\mathcal{F}_{\text{Expert-A}}$ (SCBO) | – / 13.8 | – / 8.6 | – / 15.1 | – / 31.8 | – / 17.4 | 0 / 5 |
| $\mathcal{F}_{\text{Expert-B}}$ (SCBO) | – / 7.8 | – / 14.2 | – / 11.1 | – / 31.2 | – / 19.1 | 0 / 5 |
| $\mathcal{F}_{\text{LLM-A}}$ (SCBO) | 71 / 3.1 | – / 11.1 | – / 13.5 | 36 / 6.0 | – / 16.9 | 2 / 5 |
| $\mathcal{F}_{\text{LLM-B}}$ (SCBO) | – / 11.7 | – / 13.6 | – / 12.4 | – / 28.4 | – / 15.9 | 0 / 5 |
| **SHA-PF (SCBO)** | **66 / 2.7** | **85 / 7.1** | **63 / 3.9** | <u>10 / 2.1</u> | **90 / 8.6** | **5 / 5** |
| SHA-PF (DSI) | 85 / 7.0 | – / 17.3 | – / 19.2 | **9 / 1.4** | 103 / 14.8 | 3 / 5 |
| SHA-PF (CEBO) | <u>76 / 6.4</u> | <u>175 / 16.9</u> | – / 22.6 | 15 / 5.2 | <u>94 / 10.6</u> | 4 / 5 |

### Ablation Study
Keeping the initial dataset, SCBO optimizer, and simulation budget identical, replacing search hardness-based anchor selection with random anchor selection (`w/o Anchor Selection`) or removing post-generation repair (`w/o Formulation Repair`) yields the following search costs (evaluations / hours):

| Config | HAE | HSL | HSE | CSL | WHG | Note |
|--------|-----|-----|-----|-----|-----|------|
| Full SHA-PF | **66 / 2.7** | **85 / 7.1** | **63 / 3.9** | **10 / 2.1** | **90 / 8.6** | full framework, 5/5 solved |
| w/o Anchor Selection | 102 / 5.8 | 92 / 7.8 | – / 11.3 | 12 / 3.2 | – / 17.4 | 3/5 solved; +9.9% to +114.8% time on solved tasks, fails on HSE & WHG |
| w/o Formulation Repair | – / 7.5 | – / 13.1 | – / 12.1 | – / 33.0 | – / 17.7 | 0/5 solved; executable yet misaligned code misleads the optimizer |

### Key Findings
- **Formulation repair is a hard prerequisite, while anchor selection drives efficiency**: removing repair causes total failure across all five antenna tasks, confirming that executable LLM drafts frequently harbor flipped constraint directions or missing requirement regions. Replacing hardness-guided anchor selection with random anchors still solves easier tasks at 9.9%–114.8% higher wall-clock cost, but fails completely on the harder HSE (23D) and WHG (15D) benchmarks.
- **Discovered formulations transfer across optimizers**: reusing the exact same SHA-PF formulation with two other expensive constrained optimizers—surrogate-assisted evolutionary algorithm DSI (3/5 solved, including an overall best 9 evaluations / 1.4 hours on CSL) and constrained Bayesian optimization CEBO (4/5 solved)—still beats every baseline formulation paired with SCBO, showing that the gains stem primarily from better landscape shaping rather than overfitting to one solver.
- **Lightweight LLM backbones offer better cost-efficiency**: on HSE, all five tested backbones (GPT-5, Claude-Sonnet-4.6, DeepSeek-V4-Pro, Gemini-3.5-Flash, GPT-5-Mini) reach the maximum offline formulation objective during evolution, yet the expensive frontier models (GPT-5 and Claude-Sonnet-4.6) yield formulations needing over 100 downstream simulations, whereas Gemini-3.5-Flash and GPT-5-Mini achieve both lower API cost and lower simulation cost.
- **Moderate population size and generation limits work best**: sensitivity analysis on HSE (Appendix A) shows that $P=5$ (63 evals / 3.9h) and $P=7$ (62 evals / 3.8h) perform reliably, while $P=3$ (insufficient diversity) and $P=10$ (diluted selection pressure) fail within budget; $G_{\max}=3$ stops too early and fails, whereas $G_{\max} \in \{10, 25, 40\}$ all succeed ($G_{\max}=10$ reaches 46 evals / 3.3h).

## Highlights & Insights
- **Turning initial samples into a zero-cost landscape probe**: conventional expensive optimization uses initial samples solely to train the first surrogate model, whereas SHA-PF extracts state rarity and Pareto dominance support from those same samples to estimate which partial paths toward feasibility are hardest to reach naturally. This gives offline formulation search an informative proxy without spending a single extra high-fidelity simulation.
- **Decoupling semantic alignment from efficiency optimization**: evolving code purely against a ranking score invites reward hacking via distorted constraints that violate the true design spec. Enforcing LLM-based local repair after every generation and variation step keeps evolutionary refinement safely inside the requirement-aligned subspace.
- **Broad transferability to simulation-heavy engineering workflows**: any expensive black-box design problem with decomposable natural-language acceptance criteria and an initial design-of-experiments set—such as aerodynamic airfoils, analog/RF circuits, or multi-property molecular screening—can adopt this binary-state → hardness-anchor → offline formulation evolution pipeline to automate scalarization and penalty design.

## Limitations & Future Work
- **Dependence on initial sample coverage**: as acknowledged by the authors, search hardness estimation relies entirely on $\mathcal{D}_{\mathrm{init}}$; if the design space is very high-dimensional or the feasible region is extremely narrow so that 100 initial samples miss hard-yet-promising basins, anchor selection can become unreliable. Iterative anchor discovery using a small number of additional online evaluations is a natural next step.
- **Binary satisfaction states discard violation magnitudes**: representing each criterion as $\{0, 1\}$ treats a response that misses a threshold by 0.1 dB identically to one off by 20 dB. Extending the judge and hardness metric to graded satisfaction or continuous violation margins could sharpen anchor selection when few criteria are fully met initially.
- **Single-run variance and LLM overhead accounting**: due to the multi-hour cost of HFSS simulations, antenna results report single runs without multi-seed means or confidence intervals; additionally, total wall-clock latency of LLM judging and repair across 25 generations is not itemized, which matters more when simulator evaluations are moderately fast rather than multi-minute.

## Related Work & Insights
- **vs APF / SIRL / ORLM / OptiMUS**: prior LLM problem formulation frameworks focus on translating natural language into syntactically valid, solver-verifiable, or intent-aligned mathematical models; SHA-PF goes one step further for expensive simulation-driven design by explicitly optimizing how well a valid formulation accelerates the downstream search trajectory.
- **vs SCBO / CEBO / DSI**: surrogate-assisted and constrained Bayesian optimization algorithms improve surrogate modeling and acquisition strategies for a fixed formulation; SHA-PF is orthogonal and complementary, reshaping the upstream objective and constraint landscape so the same optimizers reach requirement-satisfying designs in far fewer evaluations.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Moves automated problem formulation beyond correctness to search efficiency via a clean, zero-extra-simulation hardness metric over initial samples.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers a real-world hydrological benchmark and five costly HFSS antenna tasks with cross-optimizer, cross-backbone, ablation, and hyperparameter studies, tempered mainly by single-run antenna reporting.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, concise mathematical definitions, and transparent appendices with benchmark specs and full executable formulations.
- Value: ⭐⭐⭐⭐⭐ Directly bridges natural-language engineering specs and sample-efficient black-box optimization, saving hours of high-fidelity simulation per design task.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] BoLT: A Benchmark to Democratize Black-box Optimization Research for Expensive LLM Tasks](bolt_a_benchmark_to_democratize_black-box_optimization_research_for_expensive_ll.md)
- [\[ICLR 2027\] Mapping the Emergence of Regularization-Driven Dynamics in Grokking](mapping_the_emergence_of_regularization-driven_dynamics_in_grokking.md)
- [\[ICLR 2027\] Spectra: Exact Component Transport for Test-Time Prior Adaptation in Simulation-Based Inference](spectra_exact_component_transport_for_test-time_prior_adaptation_in_simulation-b.md)
- [\[ICLR 2027\] TestBED: An Open-Source Toolkit for Bayesian Experimental Design](testbed_an_open-source_toolkit_for_bayesian_experimental_design.md)
- [\[ICLR 2027\] Online Automated Algorithm Design with Large Language Models](online_automated_algorithm_design_with_large_language_models.md)

</div>

<!-- RELATED:END -->
