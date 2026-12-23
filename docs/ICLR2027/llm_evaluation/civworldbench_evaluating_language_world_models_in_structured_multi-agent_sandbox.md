---
title: >-
  [Paper Note] CivWorldBench: Evaluating Language World Models in Structured Multi-Agent Sandbox Worlds
description: >-
  [ICLR 2027][LLM Evaluation][Language World Model] CivWorldBench builds a Freeciv-based multi-agent sandbox benchmark of 475 worlds and 1,900 decision points to evaluate association forecasting, hidden-state belief inference, and paired intervention prediction, revealing strong trend extrapolation but weak causal simulation and effect calibration in frontier LLMs.
tags:
  - ICLR 2027
  - LLM Evaluation
  - Language World Model
  - Multi-Agent Sandbox
  - Intervention Prediction
date: 2026-12-19
content_hash: c5f5b7b5c1b0a6ae
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_evaluation/civworldbench_evaluating_language_world_models_in_structured_multi-agent_sandbox/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_evaluation/civworldbench_evaluating_language_world_models_in_structured_multi-agent_sandbox/) for clean math rendering, diagrams, and cross-venue search.

# CivWorldBench: Evaluating Language World Models in Structured Multi-Agent Sandbox Worlds

**Conference**: ICLR 2027  
**arXiv**: [2610.16450](https://arxiv.org/abs/2610.16450)  
**OpenReview**: [https://openreview.net/forum?id=ZMiccB7An1](https://openreview.net/forum?id=ZMiccB7An1)  
**Code**: [https://github.com/Leon-Francis/CivWorldBench](https://github.com/Leon-Francis/CivWorldBench)  
**Area**: LLM Evaluation  
**Keywords**: Language World Model, Multi-Agent Sandbox, Intervention Prediction, Hidden-State Inference, Evaluation Benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/llm_evaluation/civworldbench_evaluating_language_world_models_in_structured_multi-agent_sandbox/](https://en.papernotes.org/ICLR2027/llm_evaluation/civworldbench_evaluating_language_world_models_in_structured_multi-agent_sandbox/)  

## TL;DR
CivWorldBench builds a multi-agent language world-model benchmark on the open-source Freeciv strategy engine (475 worlds, 1,900 decision points, 18,499 prompts) that jointly evaluates association forecasting, hidden-state belief inference, and paired intervention prediction, showing that frontier models extrapolate observable trends well yet remain poorly calibrated causal simulators.

## Background & Motivation
Large language models are increasingly deployed for multi-agent social simulation, geopolitical and economic forecasting, and strategic negotiation. These settings require a genuine world model that not only forecasts observable dynamics, but also infers hidden states from history and anticipates how external interventions reshape system evolution. Existing benchmarks each capture only one slice of this problem: real-world forecasting benchmarks such as ForecastBench resolve against genuine outcomes but lack hidden-state ground truth and counterfactual rollouts, making belief errors inseparable from dynamics errors; causal-reasoning benchmarks such as Corr2Cause and CausaLab focus on abstract statistical descriptions or synthetic laboratories; and game-agent benchmarks such as CivRealm and BALROG score acting policies end to end, entangling world knowledge with planning and execution.

Decoupling these three capabilities has remained difficult because environments that combine rich multi-agent dynamics, complete internal state logging, and paired checkpoint interventions are rare, while engine stochasticity, inactive hidden parameters, and observation limits easily confound evaluation signals. Using the open-source turn-based strategy engine Freeciv, the authors patch the engine source so hidden traits and diplomatic rules genuinely drive behavior, and fork saved checkpoints into control, real-edit, placebo, and recheck branches under controlled textual observations.

Building on this infrastructure, the benchmark separates global observation, egocentric fog-of-war, and out-of-distribution rule shifts, while contextualizing model scores against floor, tool-assisted expert, and conceptual ceiling references. **Core idea: use a source-patched, checkpoint-forking Freeciv multi-agent sandbox to unify language world-model evaluation across association forecasting (L1), hidden-state belief inference (L2), and paired intervention prediction (L3), complemented by verifiable intermediate-state process checks and fixed-actor decision-utility experiments.**

## Method

### Overall Architecture
CivWorldBench formalizes each simulated world as a reward-free partially observable Markov decision process whose state comprises reportable observables, dynamic hidden states (such as diplomatic attitudes), and static hidden parameters (personality traits and world rules). At each decision point, the evaluated language model receives a three-frame observation history, five-turn event narratives, and current civilization policy postures, and produces quantile forecasts, event probabilities, hidden-state rankings/classifications, or post-intervention shifts; every output is verified against recorded mainline futures, hidden engine parameters, or paired branch rollouts, aggregated into a reference-normalized composite index, and further tested via structured process verification and downstream agent-play studies.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["3-Frame Text History + Narratives + Policies"] --> B["Controlled Multi-Agent Sandbox & Engine Patches<br/>475 Worlds · 4-Branch Checkpoint Rollouts"]
    B --> C["Three-Level Tasks & Three Evaluation Settings<br/>L1 Assoc · L2 Belief · L3 Intervene / ID·Ego·OOD"]
    C --> D["Reference Lines & Composite Index SWFI<br/>Floor · Expert · Ceiling Normalization"]
    D --> E["Process Verification & Decision Utility<br/>Free/Table/Code Checks · Fixed-Actor Play"]
```

### Key Designs

**1. Controlled Multi-Agent Sandbox & Engine Patches: activating behavioral hidden states and paired rollout controls**

Freeciv's default built-in AI suffers from two validity flaws: several personality traits exert little or no behavioral effect, and wars are rarely reversed once declared. The authors apply five source patches to activate aggression, expansion, trade, and building preferences, initialize first contact at peace, and allow ceasefires so hidden parameters causally shape observable trajectories. The corpus spans 475 worlds (225 basic worlds with fixed rulesets across small, medium, and large maps, plus 250 generalization worlds jointly varying rulesets, AI difficulty, map size, civilization count, parameter ranges, and team play), totaling 1,900 decision points and 561,301 per-turn state records.

To isolate causal intervention effects from reload noise, each eligible saved checkpoint spawns four branches: an unedited control rerun, a repeated recheck, a real edit, and a matched placebo edit with negligible or mechanism-irrelevant impact. Real-arm outcomes are compared against the control rerun rather than the original mainline to control for reload-induced random-number consumption shifts, while placebo arms detect whether models blindly overreact to the mere presence of an edit description.

**2. Three-Level Tasks & Three Evaluation Settings: decoupling trend extrapolation, belief inference, and causal intervention**

To separate belief errors from dynamics errors on the same three-frame textual history (spaced by 40 turns, or 20 turns early in the game), CivWorldBench defines five tasks across three levels. L1 Association includes `Quantity` (five quantiles across 11 indicators in six equal-weight families at two horizons, scored by CRPS skill over a trend reference) and `Event` (10 binary event templates with supplied base rates plus a score-leader distribution, scored by Brier gain). L2 Belief includes `Trait` (pairwise ranking of civilizations on four traits) and `Rules` (three-bin classification of disaster frequency, city growth speed, and research speed under evidence requirements), scored directly against recorded engine parameters. L3 Intervention (`Intervene`) spans 11 edit operators modifying treasury, research points, cities, government access, map visibility, traits, attitudes, or disaster frequency, evaluating predicted shifts via effect Capture, sign Direction, and real-vs-placebo Specificity.

Across all tasks, three settings cleanly separate partial observability from dynamics shifts: `Omni-ID` provides global observations on the basic worlds; `Ego` renders the same worlds through one civilization's fog-of-war view scoped to contacted peers; and `Omni-OOD` applies global observations to the generalization worlds with shifted rulesets, difficulties, and team structures.

**3. Reference Lines & Composite Index SWFI: attributing capability gaps and unifying metrics across levels**

Because intrinsic stochasticity and signal strength vary widely across tasks, raw scores alone cannot distinguish noisy targets from weak models. In L3 intervention prediction, letting $\hat{d}_c$ and $d_c$ denote the normalized predicted and realized median shifts between edit $m$ and control on eligible moved cells $\mathcal{C}$, `Capture` and valid-response `Specificity` are defined as:

$$C = 1 - \frac{\sum_{c \in \mathcal{C}} |\hat{d}_c - d_c|}{\sum_{c \in \mathcal{C}} |d_c|}, \qquad \mathrm{Spec}_{\mathrm{valid}} = \operatorname{clip}_{[-1,1]}\!\left(1 - \frac{\bar{s}_{\mathrm{pl}}}{\bar{s}_{\mathrm{real}}}\right)$$

where predicting no effect scores $C=0$, exact prediction scores $C=1$, and $\bar{s}_{\mathrm{pl}}, \bar{s}_{\mathrm{real}}$ are mean absolute predicted shifts under placebo and real edits. Each metric is contextualized by three reference lines: `Floor` (metric origin, with Capture clipped at $-1$), `Expert` (GPT-5.6 Sol under the same observations assisted by tools and a manual distilled from 447 disjoint worlds), and a conceptual `Ceiling` knowing full engine state and rules but not future random draws. Converting each score into reference-normalized completion $r_{msk} = (x_{msk} - f_{sk}) / (c_{sk} - f_{sk})$, the Sandbox-World Forecasting Index averages equally within levels and across all three settings and levels:

$$\operatorname{SWFI}(m) = \frac{100}{9}\sum_{s \in \mathcal{S}_{\mathrm{eval}}}\sum_{\ell=1}^{3}\frac{1}{|\mathcal{K}_\ell|}\sum_{k \in \mathcal{K}_\ell} r_{msk}$$

All weights and reference scales are fixed independently of external leaderboards to prevent post-hoc tuning.

**4. Process Verification & Decision Utility: auditing intermediate reasoning and testing downstream usefulness**

Final-answer accuracy alone can mask flawed intermediate dynamics. Because full engine trajectories are stored, the authors compare three reasoning protocols on matched anchors: `Free` (unrestricted reasoning), `Table` (predicting prescribed intermediate-turn states before giving the final answer), and `Code` (generating a stochastic simulator executed across 50 random seeds to produce intermediate and final distributions). Scoring intermediate states against engine ground truth measures the share of answers that beat the final-answer reference while failing the intermediate-state reference (A+P-).

To test whether world-model capabilities translate into better decisions, the authors run fixed-actor agent-play experiments. A fixed `Qwen3.8-Flash-Next` actor plays turns 60–210 across 76 worlds with or without world-model advice, while a local study across 36 validation worlds compares original, self-reviewed, and adviser-revised plans (using Flash-Next, Kimi K3, GPT-5.6 Sol, and Claude Opus 5) over four 20-turn executions each, isolating world-model utility from execution skill.

## Key Experimental Results

### Main Results
Eleven frontier models are evaluated (full grid for open-weight models and 190 stratified frozen anchors for closed models). The table below reports the three-setting SWFI, the general-capability reference (AA Intelligence Index v4.3), and Omni-ID diagnostics (reference-normalized completion in parentheses):

| Model | AA | SWFI | L1 Quantity | L1 Event | L2 Trait | L2 Rules | L3 Capture | L3 Direction | L3 Specificity |
|-------|----|------|-------------|----------|----------|----------|------------|--------------|----------------|
| Floor | — | 0.00 | +0.00 | +0.000 | 0.00 | 0.00 | -1.00 | 0.00 | +0.00 |
| gpt-oss-120b | 12 | -3.89 | +0.03 (4%) | -0.031 (-29%) | 0.01 (2%) | 0.04 (5%) | -0.65 (25%) | 0.15 (16%) | +0.05 (5%) |
| Gemma 4 31B | 15 | 16.52 | +0.21 (31%) | +0.012 (11%) | 0.08 (12%) | 0.11 (12%) | -0.61 (28%) | 0.30 (33%) | +0.19 (19%) |
| Nemotron 3 Ultra | 23 | -0.98 | +0.08 (12%) | +0.003 (3%) | 0.08 (11%) | 0.12 (13%) | -0.63 (27%) | -0.16 (-17%) | -0.33 (-33%) |
| Inkling | 26 | 15.73 | +0.22 (32%) | +0.012 (11%) | 0.13 (20%) | 0.11 (12%) | -0.31 (49%) | 0.09 (10%) | -0.11 (-11%) |
| Qwen3.8-27B | 34 | 12.47 | +0.25 (36%) | +0.007 (7%) | 0.10 (16%) | -0.11 (-12%) | -0.34 (48%) | 0.24 (26%) | -0.03 (-3%) |
| GPT-5.6 Sol | 39 | 27.68 | +0.27 (39%) | +0.022 (20%) | **0.23 (34%)** | 0.16 (17%) | -0.60 (29%) | 0.28 (30%) | -0.02 (-2%) |
| DeepSeek-V4.1-Flash | 40 | 20.48 | +0.19 (27%) | +0.017 (16%) | 0.14 (22%) | **0.17 (18%)** | -0.58 (31%) | 0.30 (32%) | +0.07 (7%) |
| Qwen3.8-Flash-Next | 40 | 16.93 | +0.26 (38%) | +0.011 (10%) | 0.10 (15%) | 0.08 (9%) | -0.57 (31%) | 0.22 (24%) | +0.05 (5%) |
| Kimi K3 | 44 | 21.94 | +0.34 (50%) | **+0.025 (23%)** | -0.00 (-0%) | 0.05 (6%) | -0.35 (47%) | 0.23 (25%) | +0.08 (8%) |
| GLM-5.3 | 45 | 19.19 | **+0.37 (53%)** | +0.023 (21%) | -0.01 (-2%) | 0.07 (8%) | -0.25 (54%) | 0.16 (17%) | -0.05 (-5%) |
| Claude Opus 5 | 45 | **29.47** | +0.33 (48%) | +0.021 (19%) | 0.17 (26%) | 0.13 (14%) | **-0.08 (66%)** | **0.33 (35%)** | **+0.12 (12%)** |
| Expert | — | 51.18 | +0.37 (55%) | +0.021 (20%) | 0.26 (39%) | 0.52 (56%) | +0.13 (81%) | 0.58 (63%) | +0.86 (86%) |
| Ceiling | — | 100.00 | +0.68 | +0.108 | 0.66 | 0.93 | +0.39 | 0.92 | 1.00 |

For external validity, SWFI achieves Pearson correlations of $r = 0.786\text{--}0.954$ with real-world forecasting leaderboards across 4–6 matched models (ForecastBench Preliminary $0.930$, Metaculus FutureEval $0.954$, Prophet Fixed Context $0.786$; pooled permutation test $r=0.73, p=0.009$), exceeding its correlation with the general-capability AA index ($r=0.756$).

In the 36-world local decision-utility study, Omni-ID level completion and score gain over self-review ($\Delta$ score) are summarized below:

| Adviser Model | L1 Completion | L2 Completion | L3 Completion | Local $\Delta$ Score vs. Self-Review |
|---------------|---------------|---------------|---------------|--------------------------------------|
| Qwen3.8-Flash-Next | 24.1% | 12.3% | 19.7% | +0.19 |
| Kimi K3 | **36.6%** | 2.8% | 26.7% | -0.66 |
| GPT-5.6 Sol | 29.7% | **26.0%** | 19.0% | **+1.40** |
| Claude Opus 5 | 33.5% | 19.7% | **37.7%** | +1.28 |

### Ablation Study
The tables below summarize paired information ablations of `Qwen3.8-Flash-Next` in Omni-ID (60 worlds; 40 worlds for the rules primer) and final-answer scores across `Free`, `Table`, and `Code` reasoning protocols (equal average of Omni-ID and Omni-OOD):

| Condition (Flash-Next, Omni-ID) | Task | Base | Modified | Change | 95% Interval |
|---------------------------------|------|------|----------|--------|--------------|
| One frame only | Quantity | +0.269 | +0.137 | -0.132 | [-0.163, -0.103] |
| Thinking off | Quantity | +0.270 | +0.217 | -0.053 | [-0.078, -0.029] |
| Rules primer | Quantity | +0.266 | +0.247 | -0.019 | [-0.050, +0.011] |
| Study notes (3 external games) | Quantity | +0.268 | +0.354 | +0.086 | [+0.061, +0.111] |
| Privileged future narrative | Quantity | +0.285 | +0.346 | +0.061 | [+0.031, +0.091] |
| Base rate supplied | Event | -0.034 | +0.012 | +0.046 | [+0.041, +0.052] |

| Model | Protocol | Quantity (ID/OOD avg) | Event (ID/OOD avg) | Capture (ID/OOD avg) |
|-------|----------|-----------------------|--------------------|----------------------|
| Qwen3.8-27B | Free / Table / Code | +0.206 / +0.171 / +0.127 | +0.012 / +0.009 / -0.087 | -0.408 / -0.456 / -0.642 |
| Gemma 4 31B | Free / Table / Code | +0.153 / +0.120 / +0.015 | +0.009 / +0.007 / -0.129 | -0.423 / -0.443 / -0.605 |
| Qwen3.8-Flash-Next | Free / Table / Code | +0.204 / +0.150 / +0.061 | +0.015 / +0.008 / -0.089 | -0.428 / -0.427 / -0.563 |
| Kimi K3 | Free / Table / Code | +0.283 / +0.298 / +0.213 | +0.012 / +0.021 / -0.029 | -0.355 / -0.354 / -0.535 |
| GPT-5.6 Sol (30 anchors) | Free / Table / Code | +0.335 / +0.345 / +0.256 | +0.013 / +0.013 / -0.039 | -0.533 / -0.303 / -0.240 |

### Key Findings
- **Association forecasting rankings diverge from belief inference and intervention capability**: GLM-5.3 and Kimi K3 lead L1 quantity and event forecasting, yet fall to or below chance on L2 trait inference (-0.01 / -0.00). Conversely, GPT-5.6 Sol and Claude Opus 5 lead L2 and L3 and deliver much higher downstream plan gains (+1.40 / +1.28 vs. -0.66 for Kimi K3), showing that trend-extrapolation rankings alone miss decision-relevant world-model skill.
- **Effect magnitudes are severely miscalibrated and models overreact to placebos**: Most models predict intervention directions above chance, yet all 11 models score negative Omni-ID Capture (9 below -0.30, worse than predicting zero effect), whereas Expert reaches +0.13. Even among correct-direction predictions, 17%–35% in Omni-ID (and up to 44% in Omni-OOD) exceed twice the realized effect, and placebo edits trigger shifts nearly as large as real edits, pointing to systematic overreaction rather than target noise.
- **Process verification catches errors hidden by final-answer scores and structured reasoning helps the strongest model**: Under Table and Code protocols, 4.7%–9.5% of matched predictions beat the final-answer reference while failing the intermediate-state reference, and L3 intermediate-state skill correlates positively with Capture completion. For GPT-5.6 Sol, Table and Code raise L3 Capture from -0.533 to -0.303 and -0.240, whereas weaker models degrade under Code due to inaccurate simulator dynamics.
- **History and distilled experience help, while generic rule primers do not**: Stripping history to one frame drops Flash-Next's Quantity score by -0.132, whereas study notes distilled from three disjoint games add +0.086 (and raise L3 real/placebo Capture by roughly +0.24/+0.25); adding a generic rules primer yields no benefit (-0.019).

## Highlights & Insights
- **Four-branch checkpoint design with matched placebos**: Forking each checkpoint into control rerun, recheck, real edit, and placebo cleanly separates engine reload stochasticity from prompt-triggered overreaction, making negative intervention Capture unambiguously attributable to the models.
- **Floor / Expert / Ceiling reference framing**: Anchoring raw metrics against a same-observation tool-assisted Expert (51.18%) and conceptual Ceiling (100%) alongside the best standalone model (29.47%) proves that large headroom resides in model capability rather than irreducible environment noise.
- **Verifiable process supervision for multi-agent world models**: Scoring tabular intermediate states and 50-seed executable stochastic simulators directly against engine logs provides a concrete blueprint for training future world models with process supervision or verifiable RL.
- **Fixed-actor isolation of decision utility**: Holding the acting agent fixed while swapping world-model advisers disentangles world-model quality from execution skill, demonstrating why L2 belief and L3 intervention capabilities matter for practical planning.

## Limitations & Future Work
- **Single engine and scripted built-in AI**: As noted in Appendix B, even though the generalization split varies rulesets, difficulty, maps, and team play, all dynamics stem from Freeciv and its built-in AI rather than diverse simulators or human societies.
- **Reference assumptions and sample sizes**: Trait (where even a privileged observer reaches only 0.59) and Direction ceilings rely on identifiable subsets, and the Capture ceiling assumes Gaussian branch divergence; closed models are evaluated on 10% anchors (190 total; 30 for Sol's process study), external matched panels contain only 4–6 models, and some full-game agent-play confidence intervals cross zero.
- **Future directions**: The recorded intermediate trajectories and paired intervention rollouts can directly supervise process-level world-model training and state-conditional effect calibration, and the same hidden-state plus placebo-controlled evaluation protocol can extend to economic, diplomatic, or embodied multi-agent simulators.

## Related Work & Insights
- **vs ForecastBench / Metaculus / Prophet Arena**: Real-world forecasting benchmarks evaluate genuine outcomes but lack hidden-state ground truth and counterfactual rollouts; CivWorldBench fills the L2/L3 diagnostic gap while showing strong matched-panel correlation with real-world leaderboards.
- **vs ForecastBench-Sim**: Both use Freeciv for simulated forecasting and explore savegame interventions, but CivWorldBench patches the engine to activate hidden traits and ceasefires and systematically integrates L1/L2/L3 tasks, placebo controls, Ego/OOD splits, process verification, and decision-utility testing.
- **vs CivRealm / BALROG**: Game-agent benchmarks score end-to-end policies that entangle world modeling with planning and execution; CivWorldBench evaluates passive world-model predictions first and then isolates adviser utility with a fixed actor.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First unified multi-agent strategy sandbox benchmark combining association forecasting, hidden-state inference, placebo-controlled interventions, process verification, and fixed-actor decision utility.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 11 models across three settings, external forecasting correlations, paired information ablations, three reasoning protocols, and two agent-play studies with rigorous bootstrap intervals.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear formalization, disciplined attribution logic, dense figures, and transparent discussion of reference assumptions and limitations.
- Value: ⭐⭐⭐⭐⭐ Sharpens the diagnosis that frontier LLMs are capable trend extrapolators yet weak causal simulators, directly motivating process supervision and effect calibration.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] ExplorationBench: Measuring AI Systems' Exploration in Verifiable Alien Worlds](explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds.md)
- [\[ACL 2026\] Evaluating Temporal Consistency in Multi-Turn Language Models](../../ACL2026/llm_evaluation/evaluating_temporal_consistency_in_multi-turn_language_models.md)
- [\[ACL 2025\] EducationQ: Evaluating LLMs' Teaching Capabilities Through Multi-Agent Dialogue Framework](../../ACL2025/llm_evaluation/educationq_evaluating_llms_teaching_capabilities_through_multi-agent_dialogue_fr.md)
- [\[ICLR 2027\] Spurious Prompts: Can Irrelevant Prompts Steer Large Language Models?](spurious_prompts_can_irrelevant_prompts_steer_large_language_models.md)
- [\[ACL 2025\] SeedBench: A Multi-task Benchmark for Evaluating Large Language Models in Seed Science](../../ACL2025/llm_evaluation/seedbench_a_multi-task_benchmark_for_evaluating_large_language_models_in_seed_sc.md)

</div>

<!-- RELATED:END -->
