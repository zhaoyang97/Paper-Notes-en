---
title: >-
  [Paper Note] From Uncertainty to Action: Learning to Steer LLM Agents
description: >-
  [ICLR 2027][LLM Agent][Agent Steering] Builds an 82k-continuation stepwise outcome table and learns a harm-budgeted Value of Steering monitor that improves all 12 benchmark/agent/mode settings by 7.8 points on average.
tags:
  - ICLR 2027
  - LLM Agent
  - Uncertainty Quantification
  - Agent Steering
  - Counterfactual Evaluation
date: 2026-12-19
content_hash: db0c087af2cd1d95
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/from_uncertainty_to_action_learning_to_steer_llm_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/from_uncertainty_to_action_learning_to_steer_llm_agents/) for clean math rendering, diagrams, and cross-venue search.

# From Uncertainty to Action: Learning to Steer LLM Agents

**Conference**: ICLR 2027  
**arXiv**: [2610.09115](https://arxiv.org/abs/2610.09115)  
**OpenReview**: [https://openreview.net/forum?id=Dfse4Co8tA](https://openreview.net/forum?id=Dfse4Co8tA)  
**Area**: LLM Agent  
**Keywords**: LLM Agent, Uncertainty Quantification, Trajectory Steering, Counterfactual Evaluation, Harm-Budgeted Triggering  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/from_uncertainty_to_action_learning_to_steer_llm_agents/](https://en.papernotes.org/ICLR2027/llm_agent/from_uncertainty_to_action_learning_to_steer_llm_agents/)  

## TL;DR
This paper constructs a stepwise outcome table (SOT) of roughly 82,000 counterfactual continuations to show that existing uncertainty signals detect failing trajectories but cannot reliably pinpoint where to intervene, and introduces VoS (Value of Steering), a learned value-function monitor with a harm-budgeted trigger that outperforms unmodified execution in all 12 settings (+7.8 points on average) and beats the strongest prior uncertainty-triggered method in 11 (+2.9 points on average).

## Background & Motivation
Uncertainty quantification (UQ) for large language models (LLMs) has largely focused on answer correctness, hallucination detection, and calibration. As LLMs are deployed as multi-step agents that plan, call tools, and interact with environments, early mistakes propagate across subsequent turns, making selective mid-trajectory correction—termed steering—attractive. Prior work supplies several correction mechanisms, including goal-grounded reflection (ReflAct), tool-interactive critique (CRITIC), stronger-model deferral (ReDAct), and experience-based guidance, and commonly uses uncertainty thresholds (e.g., AUQ, ReDAct, DIAL) to decide when to intervene rather than paying the compute and disruption cost of steering at every step.

A fundamental tension underlies this threshold-based paradigm: effective steering requires three coupled decisions—whether to steer a trajectory, where (at which step) to steer, and with which mechanism—yet predicting failure risk does not reveal whether a specific intervention will improve the final outcome. Steering an already successful trajectory can only preserve or lower its score, the most uncertain step or the first erroneous step is not necessarily where correction helps most, and different mechanisms may benefit from intervening at very different points. Existing counterfactual studies evaluate interventions only at states chosen by a given trigger, leaving the comparative value of steering across steps of the same trajectory unobserved.

The authors tackle this by exhaustively measuring steering outcomes before designing a monitor: every non-terminal step of every reference trajectory is steered with each of four mechanisms and executed to completion, replacing proxy labels with observed score changes. **Core idea: build a stepwise outcome table (SOT) of measured counterfactual gains and harms, train a Value of Steering (VoS) regressor over 14 uncertainty estimators to choose where to steer, and pair it with a harm-budgeted trigger that caps the false-trigger rate on successful trajectories to decide whether to steer.**

## Method

### Overall Architecture
The framework links offline counterfactual measurement with a lightweight trajectory-level monitor that supports both offline rollback and online intervention. First, given reference trajectories and 14 token-level uncertainty scores per step, the pipeline replays each trajectory up to every non-terminal step, injects a message from each of four steering mechanisms, and runs to completion to populate the Stepwise Outcome Table (SOT). Second, VoS fits a per-mechanism steering value function (defaulting to memory-based guidance) that predicts the expected task-score change at each step from trajectory-relative or prefix-relative uncertainty features. Third, a harm-budgeted trigger calibrates a decision threshold from successful training trajectories so that offline deployment rolls back to the highest-valued step above threshold, while online deployment steers at the first qualifying step.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Reference trajectories & 14<br/>token-level uncertainty signals"] --> B["Stepwise Outcome Table (SOT)<br/>Every non-terminal step x 4 mechanisms"]
    B --> C["Value of Steering (VoS)<br/>Multi-signal regression of expected gain"]
    C --> D["Harm-Budgeted Trigger<br/>Threshold calibrated at false-trigger cap α"]
    D -->|Offline: max value ≥ θ| E["Roll back to best step & inject message"]
    D -->|Online: first value ≥ θ| F["Inject steering message in real time"]
    D -->|Below threshold| G["Leave trajectory unmodified"]
```

### Key Designs

**1. Stepwise Outcome Table (SOT): Directly measuring full-step recovery and harm across mechanisms**

Trigger-conditioned counterfactual checks cannot compare alternative intervention points within the same trajectory and often understate the cost of disturbing successful runs. The authors standardize four steering mechanisms under one single-message interface—reflection (ReflAct-style goal-state reflection), critic feedback (CRITIC-style verification in a restored environment copy), stronger-model assistance (ReDAct-style single-step takeover by DeepSeek-V4-Flash), and memory-based guidance (an advisor using failure-pattern notes synthesized offline from failed training trajectories). For every non-terminal step $t < N$ of every reference trajectory—failed or successful—the prefix is replayed, the mechanism's message is inserted (or skipped if it abstains), and the agent runs to completion to record the score change:

$$\Delta_m(\tau, t) = S(\tau^{m,t}) - S(\tau)$$

Across AppWorld, ALFWorld, and WebShop with Gemma-4-31B and Qwen3.6-35B, SOT collects roughly 82,000 counterfactual continuations over 1,864 trajectories. Because successful trajectories already achieve the maximum score, their outcomes are non-positive and directly quantify steering harm, while re-execution avoids off-policy estimation bias. Probing SOT uncovers three empirical mismatches: summary statistics of the 14 signals detect failing trajectories up to 0.71–0.73 AUROC, yet signal rankings for failure detection and within-trajectory step localization are negatively correlated (Spearman $\rho = -0.12$ on Gemma and $-0.41$ on Qwen); no single estimator ranks steps in line with their measured gain (highest median within-trajectory rank correlation is $+0.15$ for $P(\mathrm{True})$); and the four mechanisms barely agree on which step to steer (within-trajectory correlation 0.02–0.19).

**2. Value of Steering (VoS): Learning expected steering advantage from all 14 uncertainty signals**

Because failure detection and step localization demand different signal behavior—and no single estimator family dominates across benchmarks and agents—thresholding one signal is inherently brittle. VoS frames step selection as estimating the expected advantage of steering at step $t$ with mechanism $m$ given the observed uncertainty history:

$$V_m(\tau, t) = \mathbb{E}[\Delta_m(\tau, t) \mid u_1, \dots, u_T]$$

with $T = N$ offline and $T = t$ online. At every step, the monitor extracts 14 lightweight estimators adapted from LM-Polygraph across four families—probability (max sequence/token probability, perplexity), entropy and information-geometric measures (mean/max token entropy, self-certainty, Fisher-Rao distance, Rényi negentropy), pointwise mutual information (mean/max PMI and conditional PMI), and self-evaluation ($P(\mathrm{True})$ and its normalized form)—excluding multi-sample estimators to keep overhead low. Offline features pair step-level relative descriptors (raw value, within-trajectory rank, standardized score, next-step change) with whole-trajectory summary statistics so the regressor simultaneously distinguishes trajectories and ranks steps; online features replace them with running prefix statistics, percentiles, and previous-step deltas. Because mechanisms disagree on step orderings, a separate regressor is fitted per mechanism, and VoS defaults to memory-based guidance as the most robust mechanism on both agents.

**3. Harm-Budgeted Trigger: Capping disruption to successful trajectories via Neyman-Pearson calibration**

SOT reveals that steering successful trajectories at a random step lowers scores under every mechanism (by up to 0.14 on Gemma and 0.32 on Qwen), while trajectory-level failure detection remains imperfect. VoS therefore separates where to steer from whether to steer and bounds harm in two ways. First, the value function is trained on both successful and failed trajectories so negative outcomes directly penalize risky states. Second, a Neyman-Pearson false-trigger budget $\alpha$ caps the fraction of successful trajectories disturbed: using task-grouped four-fold cross-validation on the training split, the monitor collects each successful training trajectory's maximum out-of-fold estimate $\max_t \hat{V}_m(\tau, t)$ over candidate steps and sets threshold $\theta_\alpha$ to its $(1 - \alpha)$ quantile. Offline, VoS rolls back to $\arg\max_{t < N} \hat{V}_m(\tau, t)$ if that maximum reaches $\theta_\alpha$; online, it triggers at the first step $t \ge 3$ reaching $\theta_\alpha$ (at most once per trajectory in the main protocol). The budget $\alpha \in \{5\%, 10\%, 20\%, 30\%\}$ is selected on training out-of-fold task scores, adapting conservatism to each benchmark and agent.

### Loss & Training
VoS uses gradient-boosted regression trees (`HistGradientBoostingRegressor` in scikit-learn: at most 3 leaves per tree, learning rate 0.05, 200 iterations, minimum 20 samples per leaf, $\ell_2$ regularization 1.0) offline and ridge regression ($\lambda = 300$ after mean imputation and standardization) online. Hyperparameters are tuned once on AppWorld training splits and reused without retuning on ALFWorld and WebShop. Each regressor fits the measured score change $\Delta_m(\tau, t)$ (using the continuous fraction of passed unit tests on AppWorld) with per-step sample weight $1 / N_\tau$ so long and short trajectories contribute equally to the loss.

## Key Experimental Results

### Main Results
Evaluated across AppWorld (task goal completion, 258 tasks), ALFWorld (success rate, 274 tasks), and WebShop (instruction-match score, 400 goals) with Gemma-4-31B and Qwen3.6-35B in both offline and online modes (mean $\pm$ std over 10 splits, in %). Baselines include unmodified execution (Unmod.), always steering (Always), and five prior uncertainty-triggered methods (AUQ, DIAL, Barbi et al., DS-MCM, ReDAct):

| Mode | Benchmark & Agent | Unmod. | Always | AUQ | DIAL | Barbi et al. | DS-MCM | ReDAct | VoS (Ours) |
|------|-------------------|--------|--------|-----|------|--------------|--------|--------|------------|
| Offline | AppWorld · Gemma | 69.0 | 71.6±1.5 | 68.1±1.0 | 68.9±0.3 | 69.7±1.2 | 70.4±0.9 | 69.3±0.7 | **73.4±1.9** |
| Offline | AppWorld · Qwen | 65.5 | 55.6±1.6 | 65.1±0.9 | 65.4±0.4 | 65.3±0.7 | 64.8±0.6 | 66.0±0.6 | **66.5±0.8** |
| Offline | ALFWorld · Gemma | 74.5 | 76.6±2.8 | 74.7±1.2 | 80.1±1.8 | 80.0±1.8 | 78.4±1.7 | 76.1±1.0 | **85.2±1.6** |
| Offline | ALFWorld · Qwen | 52.5 | 69.0±2.8 | 62.4±2.5 | 62.0±3.5 | 61.0±2.4 | 57.0±1.6 | 64.9±2.7 | **78.4±3.2** |
| Offline | WebShop · Gemma | 66.7 | 68.7±0.9 | 67.1±0.3 | 68.3±0.5 | 69.4±0.2 | 67.6±0.3 | 68.3±0.7 | **72.3±1.1** |
| Offline | WebShop · Qwen | 62.5 | 63.9±0.7 | 61.2±0.2 | 63.3±0.6 | 63.6±0.4 | 65.0±0.0 | 63.2±0.0 | **67.1±0.9** |
| Online | AppWorld · Gemma | 69.0 | 71.6±1.5 | 69.2±1.0 | 70.0±1.7 | 69.7±0.8 | 71.2±0.9 | 69.4±1.1 | **73.6±1.8** |
| Online | AppWorld · Qwen | 65.5 | 55.6±1.6 | 65.1±1.5 | 65.3±0.7 | 65.3±0.8 | 64.7±1.3 | 64.3±0.7 | **66.6±0.4** |
| Online | ALFWorld · Gemma | 74.5 | 76.6±2.8 | 74.9±1.2 | 82.0±2.7 | 81.3±1.2 | 77.4±2.5 | 76.1±1.2 | **82.6±2.2** |
| Online | ALFWorld · Qwen | 52.5 | 69.0±2.8 | 68.2±2.7 | 67.7±5.3 | 70.1±1.7 | 62.3±2.1 | 69.4±2.3 | **71.1±2.6** |
| Online | WebShop · Gemma | 66.7 | 68.7±0.9 | 67.7±0.3 | 69.0±0.4 | 70.1±1.0 | 67.5±0.2 | 68.6±0.5 | **72.6±0.4** |
| Online | WebShop · Qwen | 62.5 | 63.9±0.7 | 61.4±0.3 | **66.0±0.8** | 64.7±1.8 | 64.0±0.6 | 64.2±0.0 | 65.6±0.8 |

VoS improves over unmodified execution in all 12 settings (+7.8 points on average) and outperforms the strongest prior method in 11 of 12 (+2.9 points on average). When AUQ and ReDAct are also switched to memory-based guidance so methods differ only in triggering (Table 5), VoS still leads in 11/12 settings; netting out bare-rewind resampling gains (Table 8) leaves VoS first in 10/12 settings.

### Ablation Study
Supervision-target ablations on AppWorld with Gemma (Table 2), alongside mechanism choice and dynamic routing gains over unmodified execution on Gemma across all three benchmarks (Table 6):

| Ablation / Config | Offline | Online | Note |
|-------------------|---------|--------|------|
| Target: Trajectory failure label | 69.3% | 72.5% | Cannot distinguish recoverable steps; minimal offline gain |
| Target: DIAL binary helpfulness label | 70.8% | 72.1% | Loses effect magnitude and harm severity |
| Target: Step correctness (PRM, labelled) | 71.6% | 72.6% | First error step is not the best steering step; steering at erroneous steps gains less than at correct ones |
| Target: Monte-Carlo continuation value (PRM, MC rollout) | 71.4% | 72.1% | Measures unsteered continuation value rather than steering advantage |
| Target: Measured steering outcome $\Delta_m$ (VoS) | **73.4%** | **73.6%** | Best in both offline and online modes |
| Mechanism: Memory-based guidance (VoS, AppWorld/ALFWorld/WebShop gain) | +4.5 / +10.7 / +5.5 | +4.6 / +8.1 / +5.8 | Most robust across all three benchmarks |
| Mechanism: Reflection / Critic / Stronger model (AppWorld gain) | +0.8 / +2.2 / +1.9 | +1.0 / +0.2 / +1.5 | Every single alternative lags memory-based guidance |
| Mechanism: Per-step dynamic routing (Routed) | +3.5 / +9.2 / +4.7 | +4.9 / +7.4 / +5.5 | Worse than fixed memory guidance offline; slight edge only on online AppWorld |

### Key Findings
- **Measured steering outcomes beat proxy supervision**: Hindsight-judged first errors (as targeted by PRMs or failure attribution) cluster in the final third of recoverable trajectories, whereas the most beneficial steering steps lie in the middle; steering at steps judged incorrect actually yields lower gains than steering at steps judged correct.
- **A tight harm budget is essential**: Relaxing $\alpha$ to 100% degrades VoS in 9 of 12 settings, and always steering is a gamble (+2.6 on AppWorld Gemma but -9.9 on AppWorld Qwen). Selecting $\alpha \in [5\%, 30\%]$ on training splits avoids negative transfer in every setting.
- **No single uncertainty family suffices**: Self-evaluation ($P(\mathrm{True})$) is the strongest single family in 9 of 12 settings but lags in the remaining 3, while widely used token probabilities trail the best monitor by 2.7 points on average. Combining all 14 signals stays within 1.2 points of the best family everywhere. Black-box verbalized confidence (used by AUQ) outputs 1.0 on 86% of Gemma's steps and captures only about a third of VoS's AppWorld gain.
- **Cost efficiency and multi-event robustness**: On AppWorld, VoS surpasses the best score of any prior method at less than one-third of the extra step cost, and with prefix caching $P(\mathrm{True})$ adds only 33–37 tokens per step. In real runs allowing up to five steering events per trajectory, a single event already delivers at least 70% of the best gain, and VoS remains #1 at every event count.

## Highlights & Insights
- **Empirically separating failure detection from intervention localization**: Exhaustive SOT measurements cleanly decouple "whether, where, and which mechanism," refuting the common assumptions that higher failure-detection AUROC or accurate error-step attribution directly translates into better agent steering.
- **Neyman-Pearson harm budgeting for asymmetric intervention risk**: Treating successful trajectories as a non-positive-gain population and calibrating thresholds via out-of-fold $(1 - \alpha)$ quantiles provides a clean, reusable control primitive for any costly test-time intervention such as code repair, active retrieval, or human escalation.
- **Limits of uncertainty-based mechanism routing**: Even with mechanism-specific value regressors, routing across four mechanisms fails to beat fixed memory-based guidance, showing that current token-distribution uncertainty signals identify trajectory risk better than they identify which type of correction is needed.

## Limitations & Future Work
- **High SOT construction cost**: As acknowledged by the authors, building SOT requires re-running the agent from every non-terminal step with every mechanism, and VoS currently relies on counterfactual supervision collected per benchmark, agent, and mechanism.
- **White-box token-distribution requirement**: All effective estimator families require access to token probability distributions, restricting the study to moderate-sized open-weight models (Gemma-4-31B and Qwen3.6-35B) while black-box verbalized confidence proves far weaker.
- **Concrete next steps**: Developing UQ estimators explicitly targeted at steering value rather than output correctness could reduce counterfactual supervision needs; cross-task transfer of value functions and active or off-policy sampling could also cut SOT collection cost.

## Related Work & Insights
- **vs AUQ / ReDAct / DS-MCM**: These methods threshold a single uncertainty signal (verbalized confidence, perplexity, or reasoning entropy) to trigger a fixed intervention without modeling step-level gain or harm to successful trajectories; VoS jointly learns from 14 signals against measured outcomes and enforces a calibrated harm budget, outperforming them even under the same steering mechanism.
- **vs DIAL**: DIAL also learns a counterfactual gate, but evaluates interventions only at trigger-selected states with a binary helpfulness label and minimal features (step index and token entropy); VoS leverages full-step SOT for within-trajectory comparison and continuous regression over effect magnitudes.
- **vs Process Reward Models (PRMs) & Failure Attribution**: PRMs (e.g., Math-Shepherd) and failure-attribution methods locate erroneous steps, whereas this paper demonstrates that the optimal steering step typically precedes the judged first error, making error localization a mismatched objective for intervention timing.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharp problem decomposition and exhaustive counterfactual analysis that bridge UQ and agentic control, paired with a clean, restrained monitor design.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Roughly 82,000 counterfactual continuations across 3 benchmarks, 2 agents, offline/online modes, net-of-rewind controls, and comprehensive ablations and cost analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp progression from empirical probes to method design, with dense, informative figures and candid discussion of negative results like routing.
- Value: ⭐⭐⭐⭐⭐ High practical value for test-time agent monitoring and intervention, highlighting two critical pitfalls: harming successful trajectories and conflating error localization with steering value.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ACL 2026\] Uncertainty Quantification in LLM Agents: Foundations, Emerging Challenges, and Opportunities](../../ACL2026/llm_agent/uncertainty_quantification_in_llm_agents_foundations_emerging_challenges_and_opp.md)
- [\[ICLR 2027\] RPMem: Learning Long-Term Recurrent Parametric Memory Across Sessions for LLM Agents](rpmem_learning_long-term_recurrent_parametric_memory_across_sessions_for_llm_age.md)
- [\[ACL 2026\] PersonaAgent: Bridging Memory and Action for Personalized LLM Agents](../../ACL2026/llm_agent/personaagent_bridging_memory_and_action_for_personalized_llm_agents.md)
- [\[ICLR 2027\] Learning to Simulate Individuals from Macro Social Signals](learning_to_simulate_individuals_from_macro_social_signals.md)
- [\[ICLR 2027\] Learning from Research: Toward Lifelong Agent Harness Evolution](learning_from_research_toward_lifelong_agent_harness_evolution.md)

</div>

<!-- RELATED:END -->
