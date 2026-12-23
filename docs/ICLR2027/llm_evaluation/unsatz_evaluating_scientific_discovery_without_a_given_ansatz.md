---
title: >-
  [Paper Note] Unsatz: Evaluating Scientific Discovery Without a Given Ansatz
description: >-
  [ICLR 2027][LLM Evaluation][Scientific Discovery] Unsatz benchmarks LLM agents on constructing scientific model structures without a given ansatz across 80 generated worlds, showing that structural errors rather than data scarcity cause most failures.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Scientific Discovery
  - Model Structure Identification
  - Experimental Design
date: 2026-12-19
content_hash: 5072f460bac46667
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/unsatz_evaluating_scientific_discovery_without_a_given_ansatz/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/unsatz_evaluating_scientific_discovery_without_a_given_ansatz/) for clean math rendering, diagrams, and cross-venue search.

# Unsatz: Evaluating Scientific Discovery Without a Given Ansatz

**Conference**: ICLR 2027  
**arXiv**: [2611.03713](https://arxiv.org/abs/2611.03713)  
**OpenReview**: [https://openreview.net/forum?id=9dnx1Dixlv](https://openreview.net/forum?id=9dnx1Dixlv)  
**Area**: LLM Evaluation  
**Keywords**: scientific discovery benchmark, model structure identification, experimental design, LLM agent, latent-state dynamics  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/unsatz_evaluating_scientific_discovery_without_a_given_ansatz/](https://en.papernotes.org/ICLR2027/llm_evaluation/unsatz_evaluating_scientific_discovery_without_a_given_ansatz/)  

## TL;DR
This paper introduces `unsatz`, an interactive scientific discovery benchmark in which LLM agents purchase experiments under a budget, construct executable programs with potential latent states and noisy channels without a given ansatz, and are scored solely on out-of-range, intervention, and long-horizon hidden tests; across 80 generated worlds in 20 domains, the strongest of nine frontier models solves only 60%, with most failures traced to flawed model structures rather than insufficient data.

## Background & Motivation
Before a scientist estimates any parameter, the hardest decision is what the model should contain: which variables exist, which states are latent, how they interact, and how sensors map states to measurements. Physicists call this trial form an ansatz, and system identification separates structure selection from parameter estimation. Yet existing benchmarks for automated equation discovery mostly bypass this step. Symbolic regression benchmarks (such as SRBench and LLM-SRBench) and sparse identification of nonlinear dynamics (SINDy) fix the variable set or candidate function library in advance. Even interactive benchmarks that let agents choose experiments (such as BoxingGym, DiscoveryWorld, NewtonBench, PhysGym, Gravity-Bench, and DiscoverPhysics) draw from hand-picked textbook problems or mutations of canonical laws, where variables and functional forms are largely given and contamination risks remain high.

As LLM agents are increasingly deployed as research assistants that design experiments, analyze data, and propose hypotheses, the community needs a benchmark that genuinely isolates ansatz construction. Achieving this requires four simultaneous properties: the true generating equations must be known to the evaluator, absent from pretraining corpora, and expressible by the agent; failures must be attributable to the agent's proposed structure or purchased experiments rather than differences in parameter estimation; models must be scored by behavioral prediction rather than literal formula matching, since equivalent formulations exist; and experiments must be priced under a budget tight enough to make experimental choices matter while remaining sufficient for a strong investigator.

`unsatz` is built from the ground up to satisfy all four constraints through procedural generation and a unified fitting protocol. **Core idea: generate fresh simulated worlds across 20 scientific domains from private seeds in a compact executable modeling language, require LLM agents to purchase priced experiments within a budget and submit candidate programs in the same language to a fixed fitter, and score only the final submission's predictive generalization on out-of-range, intervention, and long-horizon hidden tests alongside cross-world mechanism transfer tasks.**

## Method

### Overall Architecture
`unsatz` frames each investigation as a single interactive episode: a domain generator draws a hidden world with true parameters from a private seed and calibrates its experiment budget and hidden test suites; the agent reads a public description containing the narrative setting, channel/input ranges, and action prices, then iteratively purchases experiments and submits candidate programs to a fixed fitter for training residuals and fitted coefficients before committing a final program; finally, the evaluator scores only the last submission on unseen hidden tests.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Private Seeds & Domain Generators"] --> B["Contamination-Free World Generation & Budget Calibration<br/>Filter named laws & unstable systems"]
    B --> C["LLM Agent Reads Public World Description"]
    C --> D["Budgeted Multi-Type Experiment Acquisition<br/>Observe / Intervene / Probe / Assay"]
    D --> E["Unified Modeling Language & Fixed Fitter<br/>Submit executable program & get training residuals"]
    E -->|Revise hypothesis or buy more runs| D
    E -->|Submit final program| F["Prediction-Only Hidden Test Scoring<br/>Out-of-range / Unseen interventions / Long-horizon"]
    F -.->|Transfer suite| G["Cross-World Mechanism Transfer<br/>Related world vs Control world"]
```

### Key Designs

**1. Contamination-Free World Generation & Budget Calibration: ensuring every world is novel and solvable within budget**

Hand-curated textbook laws are limited in number and vulnerable to memorization, whereas naive random equation generation yields diverging trajectories, flat signals, or unsolvable budgets. `unsatz` builds dedicated procedural generators for 20 domains spanning ODEs, DDEs, PDEs, discrete maps, static and causal models, and stochastic processes (SDEs, jump processes, graph agent rules, and spin lattices). In five core domains (mechanics, kinetics, discrete dynamics, causal systems, and scaling relations), the generator samples a random interaction graph and forms each equation as a sum of one to four products of response functions, with up to two latent states and sensors that may mix or saturate states; the remaining domains instantiate structured templates such as two-resource ecological microcosms or 5-, 12-, and 32-node directed networks. Nine domains also inject up to two unlabeled, unscored auxiliary channels (pure noise or transformed/delayed copies of real signals) to test whether agents can decide what not to model.

To prevent contamination and degenerate tasks, candidate worlds are discarded if they are numerically unstable, barely vary, or (in 12 domains and transfer tasks) match any of 300 named laws such as Lotka-Volterra up to variable renaming and coefficients. Budgets are calibrated directly against the true program: the benchmark fits the true program from its true coefficients to designs of 8 to 60 mixed experiments across three noise seeds, takes the cheapest design achieving hidden test error $E \le 0.08$ as the reference cost, multiplies it by a uniform factor in $[2.5, 4]$ to set the agent's budget, and accepts the world only if a full-budget calibration design also reaches $E \le 0.08$ across five additional noise seeds. This guarantees strict solvability while leaving room for exploration and wrong initial hypotheses.

**2. Budgeted Multi-Type Experiment Acquisition: forcing hypothesis-driven information trade-offs**

Offline datasets reduce discovery to curve fitting, whereas real science depends on choosing experiments that discriminate competing mechanisms. In dynamical worlds, `unsatz` provides up to seven priced experiment types: standard-initial-condition runs, custom initial conditions within an ordinary range, input-setting runs, impulses applied to a measured state at a chosen time and magnitude, clamps holding a measured state fixed over a chosen interval, probes covering wider initial ranges and up to three times the standard duration, and assays returning the exact value of one latent state at a single timestamp of the most recent run.

Each action answers a distinct scientific question: clamps sever feedback loops through the held variable to expose its direct causal effect, impulses reveal perturbation spread and decay, probes and input shifts uncover saturation or slow depletion hidden in ordinary ranges, and assays both track latent evolution and reveal the exact count of latent states (querying beyond the last latent state returns nothing; assay values guide reasoning without entering the fit). Static, causal, and stochastic worlds analogously price input queries, observational/interventional joint samples, and multi-path ensembles. While total experimental spend is capped by the budget, fitting and submission calls are free, concentrating resource pressure on experimental design.

**3. Unified Modeling Language & Fixed Fitter: attributing failures strictly to structure or data**

When agents write arbitrary code or use disparate optimizers, failures blur together structural mistakes and optimization glitches. `unsatz` expresses both ground-truth worlds and agent hypotheses in the same compact executable modeling language: a program declares its system class, states, `latent` variables, inputs, at most 16 fitted parameters (including latent initial values), evolution equations, and observation equations. Its fixed operator vocabulary covers arithmetic, signed powers, saturations, exponentials, logarithms, hyperbolic tangents, sines, threshold switches, and class-specific operators (delays, spatial derivatives, event rates, or interaction energies), while leaving state count, coupling graph, and sensor mapping completely open so the true ansatz is always expressible.

Agents cannot execute external code; their only quantitative feedback comes from the benchmark's shared fitter. On deterministic worlds, the fitter runs trust-region least squares (six starts of up to 60 residual evaluations, random unless the agent supplies one start) over the purchased dataset $\mathcal{D}$ to minimize the channel-scaled, clipped training error:

$$L(\theta)=\frac{1}{N}\sum_{e\in\mathcal{D}}\sum_{c,t}\operatorname{clip}_{[-10,10]}\!\left(\frac{\hat{y}_{c}(t;P,\theta,e)-y_{c}(t;e)}{s_{c}}\right)^{2}$$

where $s_c$ is the standard deviation plus 5% of the mean absolute value of channel $c$ in $\mathcal{D}$, equalizing channels of different magnitudes while $[-10,10]$ clipping prevents one diverging trajectory from dominating optimization; stochastic programs are fitted to outcome distributions. Because every agent and symbolic baseline uses this identical fitter, post-hoc analysis can fit the true structure directly onto a failing agent's purchased experiments, cleanly separating data insufficiency from structural failure.

**4. Prediction-Only Hidden Test Scoring: separating true mechanisms from curve fits**

Because distinct formulas can represent the same physical system, `unsatz` never grades symbolic string similarity. Only the final submitted program is simulated on up to three unseen test groups: $T_1$ tests initial conditions or inputs outside ordinary ranges, $T_2$ applies interventions including types and magnitudes unavailable for purchase, and $T_3$ runs horizons several times longer than standard runs (10x for ODE and map worlds). Each group averages normalized RMSE across real channels, and the world score takes the worst group:

$$E_{\tau}=\frac{1}{|T_{\tau}|\,|C|}\sum_{e\in T_{\tau}}\sum_{j\in C}\frac{\operatorname{RMSE}_{t}\bigl(\hat{y}_{j}(t;e),\,y^{\star}_{j}(t;e)\bigr)}{n_{\tau j}},\qquad E=\max_{\tau}E_{\tau}$$

A deterministic world is solved iff $E < 0.1$; diverging simulations, omitted real channels, or missing submissions automatically fail. Stochastic worlds are graded by continuous ranked probability score (CRPS) excess over the true distribution at checkpoints, plus Brier score excess for barrier-crossing probabilities in SDE worlds. Behavior-based grading proves essential: of the 230 passing final programs, 224 differ from the true program in their terms and 25 even use a different number of latent states while still predicting accurately.

**5. Cross-World Mechanism Transfer: testing reuse and selective rejection of discovered laws**

Scientific knowledge accumulates across domains—the same saturating response governs enzyme kinetics and predator feeding—yet must be dropped where it does not apply. `unsatz` therefore constructs four three-world ODE transfer problems: a shared expression subtree (the mechanism) is embedded into a first world and a related world acting on different variables and equations, paired with a control world identical to the related world except that the mechanism is replaced. After an agent investigates the first world, fresh instances investigate the related and control worlds under identical budgets and noise seeds from three starting points: starting fresh, seeded with the agent's own first-world program, or seeded with the first world's true program. Comparing related against control worlds isolates genuine mechanism transfer from generic prompting gains.

### A Worked Example
In an ecological microcosm world, the prompt discloses only two measured population signals (`y1`, `y2`), one nutrient feed input (`u`), possible uninformative channels, and a budget of 243 units, hiding that the true system contains two latent resources each feeding one population and depleted by the other. In a successful episode, GPT 6 Astra purchases standard and perturbed runs alongside `assay` queries that establish exactly two latent states (a third-state query returns empty), fits one- and two-resource candidate programs side by side as data accumulate, and submits a program passing all hidden tests at $E = 0.091 < 0.1$ (even though its program swaps which population depletes which resource). By contrast, on an ecology world with a delayed auxiliary channel, DeepSeek dedicates every latent state across all four of its submissions to reproducing the uninformative delayed channel; its final revision cuts training error by 76% by replacing a stabilizing $-0.054b^3$ term with a feed-dependent quadratic, causing its prediction to diverge on an out-of-range test starting near 7.3 and driving test error from 0.29 up to 126.

## Key Experimental Results

### Main Results
The authors evaluate nine frontier reasoning models (one episode per world at highest supported reasoning effort) across 80 worlds in 20 domains (first four calibrated worlds per domain), and compare against nine classical symbolic regression and neural baselines (SINDy variants, PDE-FIND, PySR, grammar search, MLP, Neural ODE, and Latent Neural ODE) on the 64 deterministic worlds.

| Model / Method | Solved (/80) | 95% CI | Dyn. (/36) | Spatial (/12) | Static & Causal (/16) | Stoch. (/16) | Det. Median $E$ | Invalid | Truncated |
|---|---|---|---|---|---|---|---|---|---|
| GPT 6 Astra | **48/80** | 49–70% | **18** | **12** | **9** | **9** | **0.045** | **2** | **0** |
| Claude Fable 5.1 | 38/80 | 37–58% | 10 | **12** | **9** | 7 | 0.106 | 3 | 1 |
| Muse Spark 1.3 | 24/80 | 21–41% | 4 | **12** | 7 | 1 | 0.202 | 5 | 7 |
| Grok 4.6 | 23/80 | 20–39% | 5 | 9 | 6 | 3 | 0.301 | 3 | 3 |
| Qwen 3.8 Max | 23/80 | 20–39% | 8 | 10 | 3 | 2 | 0.276 | 9 | 40 |
| GLM 5.3 | 22/80 | 19–38% | 7 | 8 | 6 | 1 | 0.265 | 9 | 20 |
| DeepSeek v4.1 Flash | 18/80 | 15–33% | 4 | 9 | 0 | 5 | 0.455 | 10 | 3 |
| Gemini 3.8 Flash | 17/80 | 14–31% | 3 | 7 | 6 | 1 | 0.348 | 7 | 0 |
| Kimi K3 | 17/80 | 14–31% | 4 | 9 | 3 | 1 | 0.425 | 7 | 12 |
| Classical + Neural Baselines Union (64 det. worlds) | 14/64 (3/64 on 1-seed calibration) | — | 3 | 1 | **10** | — | — | — | — |

### Ablation Study
Three diagnostic studies isolate why episodes fail: (1) fitting the true structure or a winning agent's structure to failing agents' purchased experiments to separate data vs. structure; (2) rerunning 18 latent-state ODE/map worlds with every latent state directly recorded on an extra channel; and (3) evaluating 36 cross-world transfer studies across starting hypotheses.

| Diagnostic / Ablation Setup | Key Result | Note |
|---|---|---|
| True structure fitted to 490 failed episodes' purchased experiments | 268/490 (55%) pass from random starts; 180 (37%) pass from true coeffs; only 42 (9%) undetermined | Over half of failures already had sufficient data; model structure is the bottleneck |
| Structure–experiment swap (worlds solved by GPT) | GPT structure + failing agent's data passes 193/210; failing structure + GPT data passes 11/197 | Confirms structure dominates performance without relying on the oracle program |
| Increased fitter budget (248 failing models on 40 det. worlds, 24 starts × 200 evals) | 0/248 turned into a pass | Fitter optimization budget is not the cause of failures |
| 18 latent-state worlds with all latent states recorded (4 agents × 18 worlds) | Solved 17/72 (24%) vs. 8/72 (11%) when hidden; same 4 agents solve 45/60 (75%) on no-latent dyn. worlds | Recording latent states closes only a small fraction of the gap; writing equations remains hard |
| Cross-world transfer (36 studies, pooled holding correct vs. no correct program) | Related world solved 15/42 vs. 5/64 ($p=0.002$); Control world 2/42 vs. 1/64 ($p=0.44$) | A correct mechanism transfers reliably where active without inflating control solves |

### Key Findings
- **Clear top-two separation while the remaining seven cluster tightly**: Paired exact McNemar tests confirm GPT 6 Astra beats Claude Fable 5.1 (12–2, $p=0.013$) and Claude beats Muse Spark 1.3 (16–2, $p=0.001$), whereas no pair among the remaining seven models (17–24 solved) differs significantly (smallest $p=0.09$). Budget spending does not separate models: DeepSeek and Kimi spend 90% of their budgets on average (close to GPT's 93%) yet solve roughly one-third as many worlds.
- **Classical and neural baselines compete only without dynamics**: Across the 16 static and causal worlds, the union of classical methods over all datasets and noise seeds solves 10 worlds (matching GPT and Claude at 9 each). On the 48 dynamical worlds, however, all baselines combined solve only 4 worlds versus 30 for GPT and 22 for Claude, with 96% of failing baseline submissions breaking on out-of-range tests $T_1$.
- **Recovering variables or causal graphs is not enough to write the equations**: On the 18 latent-state worlds with assays, agents declare the exact true number of latent states in 69 final programs yet solve only 8 of those 69—no better than programs with the wrong count (11 of 93). Similarly, in a 12-node network world, both GPT and DeepSeek recover all 16 directed edges, yet DeepSeek keeps linear couplings ($E=0.97$) while GPT introduces saturating $\tanh(x_j - x_i)$ couplings ($E=0.094$).
- **Uninformative channels and training-error-driven revisions systematically mislead agents**: Despite explicit warnings, 115 of 127 final models on worlds with auxiliary channels still predict at least one uninformative channel, wasting parameters and latent slots. Across 510 episodes with multiple submissions, 235 final models predict worse than an earlier submission; when both models are fitted to identical data, 35 of 48 degraded revisions had lower training error.

## Highlights & Insights
- **Strict failure attribution via a shared executable language and fixed fitter**: Expressing both hidden worlds and candidate hypotheses in the same modeling language with a single fitter enables counterfactual structure-data swaps, quantitatively proving that 55% of failed episodes already bought sufficient data—an analytical precision prior interactive benchmarks lacked.
- **Reframing the bottleneck from variable discovery to equation formulation and falsification**: Recording every hidden state raises four-agent solve rate on 18 latent-state worlds from 11% only to 24% (far below 75% on non-latent dynamical worlds). This shows that current LLM agents fail less because states are hidden and more because they optimize training residuals instead of designing falsifying tests where a candidate hypothesis could break.
- **Transferable anti-contamination and behavioral-equivalence evaluation paradigm**: Combining private-seed procedural generation, 300-law deduplication, oracle-anchored budget calibration, and behavior-only hidden scoring provides a blueprint that transfers directly to automated experimental design, control-law discovery, and executable world-model benchmarks.

## Limitations & Future Work
- **Bounded expressiveness of the modeling language**: Although `unsatz` covers 20 diverse domains and multiple dynamical/stochastic classes, all systems remain confined to a fixed operator vocabulary and at most 16 parameters, falling short of multi-scale real-world physics, unstructured experimental artifacts, and open-ended scientific toolchains.
- **No agent-side analysis code**: Agents cannot run Python scripts for spectral analysis, phase portraits, or internal held-out cross-validation, leaving the fitter's training error as their sole quantitative feedback. While this cleanly isolates reasoning and exposes training-error overfitting, future variants could allow local validation splits to mirror realistic scientific workflows.
- **High evaluation cost and context truncation**: API evaluation costs vary sharply across frontier models (e.g., $1,687 for Claude and $959 for GPT over 80 worlds), and context/output ceilings truncate 40/80 episodes for Qwen and 20/80 for GLM. Future directions include hierarchical episode memory, validation-aware tool interfaces, and RL training specifically incentivizing falsification-oriented experimental design.

## Related Work & Insights
- **vs SRBench / LLM-SRBench / SINDy**: These symbolic regression and sparse identification benchmarks search equations over fixed offline datasets with pre-selected variables; `unsatz` brings variable selection, latent-state introduction, auxiliary-channel rejection, and budgeted interactive experimentation into the loop, using out-of-range, intervention, and long-horizon tests to eliminate in-distribution overfitting.
- **vs BoxingGym / NewtonBench / PhysGym / DiscoverPhysics**: Prior interactive benchmarks rely on small hand-crafted or textbook-derived task suites (10 to 108 worlds) with largely fixed variables or limited hidden species in N-body settings; `unsatz` generates unlimited fresh worlds across 20 heterogeneous system classes from private seeds and pairs them with a fixed fitter for rigorous causal failure attribution and mechanism-transfer evaluation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First benchmark to systematically evaluate LLM agents on constructing scientific ansatzes from scratch with latent states, uninformative channels, and budgeted experimentation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 80 worlds across 20 domains, nine frontier models, nine classical/neural baselines, plus structure-data swaps, recorded-latent controls, and cross-world transfer studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, tightly engineered protocol, and illuminating case studies that pinpoint concrete scientific failure modes.
- Value: ⭐⭐⭐⭐⭐ Establishes a high-signal, contamination-resistant, and diagnostic benchmark that directly guides the development of falsification-driven scientific discovery agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] ResearchBench: Benchmarking LLMs in Scientific Discovery via Inspiration-Based Task Decomposition](../../ACL2026/llm_evaluation/researchbench_benchmarking_llms_in_scientific_discovery_via_inspiration-based_ta.md)
- [\[ICLR 2027\] Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification](measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver.md)
- [\[ICML 2025\] LLM-SRBench: A New Benchmark for Scientific Equation Discovery with LLMs](../../ICML2025/llm_evaluation/llm-srbench_a_new_benchmark_for_scientific_equation_discovery_with_large_languag.md)
- [\[ICLR 2027\] EurekaBench: Measuring Agentic Ability to Discover New Scientific Insights](eurekabench_measuring_agentic_ability_to_discover_new_scientific_insights.md)
- [\[AAAI 2027\] On Evaluating and Improving LLM-generated Scientific Concept Explanations](../../AAAI2027/llm_evaluation/on_evaluating_and_improving_llm-generated_scientific_concept_explanations.md)

</div>

<!-- RELATED:END -->
