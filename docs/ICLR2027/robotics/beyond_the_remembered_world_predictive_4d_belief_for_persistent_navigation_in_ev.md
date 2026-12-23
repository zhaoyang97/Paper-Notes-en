---
title: >-
  [Paper Note] Beyond the Remembered World: Predictive 4D Belief for Persistent Navigation in Evolving Worlds
description: >-
  [ICLR 2027][Robotics & Embodied AI][Predictive 4D Belief] EvolvingNav pairs a persistence-relocation 4D belief with an event-driven arrival-time filter for persistent navigation in evolving worlds, raising EvoWorld-Bench Search SR to 86.18%.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Embodied Navigation
  - 4D Spatio-Temporal Memory
  - Predictive Belief
date: 2026-12-19
content_hash: 4048de4d36c19b71
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/beyond_the_remembered_world_predictive_4d_belief_for_persistent_navigation_in_ev/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/beyond_the_remembered_world_predictive_4d_belief_for_persistent_navigation_in_ev/) for clean math rendering, diagrams, and cross-venue search.

# Beyond the Remembered World: Predictive 4D Belief for Persistent Navigation in Evolving Worlds

**Conference**: ICLR 2027  
**arXiv**: [2609.39166](https://arxiv.org/abs/2609.39166)  
**OpenReview**: [https://openreview.net/forum?id=6P6jv40NjZ](https://openreview.net/forum?id=6P6jv40NjZ)  
**Code**: [https://github.com/ZJU4EmbodiedAI/EvolvingNav](https://github.com/ZJU4EmbodiedAI/EvolvingNav)  
**Area**: Robotics  
**Keywords**: embodied navigation, 4D spatio-temporal memory, predictive belief, evolving worlds, Bayesian filtering  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/beyond_the_remembered_world_predictive_4d_belief_for_persistent_navigation_in_ev/](https://en.papernotes.org/ICLR2027/robotics/beyond_the_remembered_world_predictive_4d_belief_for_persistent_navigation_in_ev/)  

## TL;DR
This paper introduces EvolvingNav, an embodied navigation agent for evolving environments, together with EvoWorld-Bench, combining a persistence-relocation 4D belief with an event-driven arrival-time predict-observe-replan filter to raise EvoWorld-Bench First-Inspection SR from 45.33% to 61.32% and Search SR to 86.18%, while shortening paths and inspections on real wheel-legged and quadruped robots.

## Background & Motivation
Long-lived embodied agents operating in familiar spaces rely on persistent spatial memories—such as open-vocabulary 3D scene graphs and dynamic memories like ConceptGraphs and DynaMem—to reuse observations from prior visits. In everyday homes and offices, however, unobserved human activity continuously alters object locations: a medication box last seen on a bedside table may be returned to a cabinet before the next query, or moved again while the robot is en route. Under such partial observability, blindly trusting the last-seen location sends the agent to stale sites, whereas discarding memory and exploring from scratch incurs prohibitive travel cost.

The core tension is that historical observations are sparse, irregularly sampled snapshots of past states, whereas navigation decisions must be evaluated at the future moment when the agent actually arrives at each candidate site. Prior predictive navigation frameworks (such as PredictiveGraphs, SGM+NEP, and FlowMaps) forecast object transitions or rank candidate receptacles, yet they rarely unify three execution-time realities within a single closed loop: candidate destinations have distinct travel times and therefore distinct arrival-time occupancy probabilities; an empty view caused by occlusion carries very different weight from a clear inspection, making hard candidate deletion brittle; and when the world keeps evolving during navigation, a previously inspected site may later become plausible again, while the target may also reside outside the known candidate set.

Formalizing this setting as Evolving-World Navigation, the authors upgrade persistent memory from static lookup to probabilistic, time-indexed state estimation that revises itself from live visual evidence. **Core idea: construct a structured persistence-relocation belief over known and unknown locations from timestamped 4D histories, and close the navigation loop with an event-driven predict-observe-replan filter that forecasts arrival-time occupancy, applies visibility-calibrated soft negative updates, and dynamically reopens candidates as time elapses.**

## Method

### Overall Architecture
EvolvingNav takes a target specification, a causal history of timestamped RGB-D observations $\mathcal{H}_{\leq t_q}$, and a set of candidate locations $\mathcal{C}_o$, and executes high-level navigation, inspection, and exploration actions until the target is visually verified from a valid viewpoint. The system couples a versioned causal 4D memory, the P4D-Nav belief predictor, an event-driven filter, and a frozen zero-shot VLM controller: at query time it builds an initial belief over known sites and an `unknown` state, then at each decision epoch forecasts arrival-time occupancy for every candidate, executes a short action chunk, propagates the current-time belief forward, incorporates newly covered RGB-D evidence, and replans.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Input: Target + Timestamped RGB-D<br/>+ Candidate Set"] --> M1["Causal 4D Memory & Continuous-Time Encoding<br/>Versioned Deltas + CTTransformer"]
    M1 --> M2["Persistence-Relocation Structured Belief<br/>Persistence + Pointer + unknown"]
    M2 --> M3["Event-Driven Arrival-Time Forecasting & Replanning<br/>ETA Rollout + Utility Selection"]
    M3 -->|Execute Short Action Chunk for New RGB-D| M4["Visibility-Calibrated Evidence Update & Reopening<br/>Incremental Surface Coverage + Soft Bayes"]
    M4 -->|Target Unverified: Propagate & Replan| M3
    M4 -->|Verified Detection| OUT["Output: Stop & Confirm Target"]
```

### Key Designs

**1. Causal 4D Memory & Continuous-Time Encoding: Extracting leak-free temporal cues from irregular histories**

Conventional dynamic maps overwrite prior object poses once a change is observed, erasing the multi-day trajectories needed to infer household routines, while discrete step indices cannot distinguish a five-minute gap from a two-day gap. EvolvingNav separates persistent entity identity from mutable state: RGB-D detections extracted with Grounding DINO and SAM 2 are appended as versioned deltas with validity intervals and provenance handles, and every query materializes only causal records at or before the current decision time.

For a queried target, the system retrieves the most recent $K=64$ causal events—recording entity, candidate state, positive (`seen`) or negative (`notseen`) evidence, confidence, and visibility—and combines their semantic embeddings with log elapsed-time encodings $\phi_\Delta(t_q - t_k)$ and calendar encodings $\phi_{\mathrm{cal}}(t_k)$ (hour of day and day of week). A three-layer continuous-time Transformer (`CTTransformer`) attends across these event tokens and a query token, capturing irregular observation intervals, periodic routines, and historical negative sightings without privileged labels.

**2. Persistence-Relocation Structured Belief (P4D-Nav): Factorizing stay, move, and unknown hypotheses**

Flattening all candidate locations into a single softmax classifier encourages overfitting to scene-specific destination frequencies and leaves no probability mass for unmapped locations. P4D-Nav factorizes the query-time prior into two heads: a persistence branch predicts the probability $\rho_q$ that the target remains at its last positively observed state $s_{\mathrm{last}}$, while a shared pointer head scores every alternative state in $\widetilde{\mathcal{C}}_o \setminus \{s_{\mathrm{last}}\}$—explicitly including `unknown`—to produce a conditional relocation distribution $\pi_q(i)$:

$$b_q^-(i) = \begin{cases} \rho_q, & i = s_{\mathrm{last}}, \\ (1 - \rho_q)\,\pi_q(i), & i \neq s_{\mathrm{last}}. \end{cases}$$

Trained end to end using only current-state negative log-likelihood (without separate change labels or oracle mobility tags), this factorization decouples whether an object moved from where it relocated, improving cross-scene transfer while preserving probability mass for out-of-map exploration.

**3. Event-Driven Arrival-Time Forecasting & Replanning: Separating current-time filtering from ETA rollouts**

In continuously evolving worlds (protocol N4), distant candidates take longer to reach and their occupancy probabilities may shift before arrival; overwriting the filter state with future forecasts, however, would corrupt temporal consistency. EvolvingNav introduces a row-normalized transition kernel $K_\theta^{(j)}(\Delta t)$ sharing the history and candidate encoders, maintaining two distinct belief streams. After each short action chunk, the current-time filter propagates over actual elapsed time via $b_{j+1}^- = b_j^+ K_\theta^{(j)}(t_{j+1}-t_j)$. To choose the next action, the planner rolls the current posterior forward to each candidate's estimated arrival time (ETA) $\widehat{\tau}_{j,i}$, yielding counterfactual arrival beliefs $b_{j,i}^{\mathrm{arr}} = b_j^+ K_\theta^{(j)}(\widehat{\tau}_{j,i})$, and maximizes expected discovery per unit cost:

$$i_j^* = \arg\max_{i \in \mathcal{C}_o} \frac{p_{j,i}^{\mathrm{arr}}\,\widehat{q}_{j,i}^{\,\mathrm{new}}}{d_{j,i} + \lambda_t \widehat{\tau}_{j,i} + \lambda_{\mathrm{inspect}}}$$

where $p_{j,i}^{\mathrm{arr}} = b_{j,i}^{\mathrm{arr}}(i)$ is arrival-time occupancy, $\widehat{q}_{j,i}^{\,\mathrm{new}}$ is expected detection probability from newly covered surfaces, and the denominator combines geodesic distance $d_{j,i}$, travel-plus-inspection ETA, and inspection overhead. When the `EXPLORE` utility derived from $b_j(\mathrm{unknown})$ beats all known candidates, the frozen VLM controller dispatches semantic frontier exploration and open-vocabulary scanning to expand $\mathcal{C}_o$ and redistribute unknown mass.

**4. Visibility-Calibrated Evidence Update & Reopening: Preventing false elimination, double counting, and stale exclusions**

Multiplying negative likelihoods across correlated video frames rapidly collapses valid hypotheses, whereas hard deletion after a single miss turns any occlusion or detector miss into an unrecoverable failure. EvolvingNav tracks an evidence ledger with a round index per candidate and triggers a measurement update only when newly observed surface coverage exceeds $\Delta C_j^{(m)}(i) > \delta_C = 0.05$. A frozen validation-fitted logistic calibrator predicts the detection probability $\widehat{r}_{j,i}$ exclusively on the newly admitted surface rays using online coverage, range, viewing angle, projected size, image quality, category, and validation recall—without accessing ground-truth masks or simulator visibility flags. On a non-detection, the likelihood is $\ell_j(i) = 1 - \widehat{r}_{j,i}$ (and $1$ for `unknown`), updating the posterior softly:

$$b_j^+(i) = \frac{b_j^-(i)\,\ell_j(i)}{\sum_{u \in \widetilde{\mathcal{C}}_o} b_j^-(u)\,\ell_j(u)}$$

No candidate is permanently excluded: additional viewpoints offering $\Delta C > 0.05$ refine the current round, while elapsed-time propagation that raises a previously inspected site's belief above $\tau_b = 0.10$ or predicted return probability $P_{\mathrm{return}}(i) > \tau_{\mathrm{return}} = 0.05$ opens a new evidence round $m(i)+1$ and resets its coverage gate so the agent can legitimately revisit locations where the target may have returned.

### A Worked Example
In an indoor inspection trace from Appendix C.5.2, the causal memory assigns an initial prior of $(0.62, 0.25, 0.13)$ across three candidates (last-seen coffee table, kitchen island, and remaining space), prompting the controller to inspect the coffee table first. Upon arrival, no target is detected and the frozen calibrator estimates $\widehat{r}_{j,i} = 0.931$ from online view features, giving a negative likelihood of $0.069$. Soft Bayesian updating immediately shifts the posterior from $(0.62, 0.25, 0.13)$ to $(0.10, 0.59, 0.31)$, redirecting the robot to the kitchen island while keeping $0.10$ residual mass on the coffee table to account for perception error and future reopening.

### Loss & Training
The predictor uses a 3-layer Transformer (hidden width 128, 4 attention heads, $K=64$, dropout 0.1), shared cross-scene candidate encoders, and a 2-layer 128-wide GELU MLP transition scorer $f_\theta$. It is trained jointly with current-state negative log-likelihood and row-conditional transition cross-entropy:

$$\mathcal{L} = \mathcal{L}_{\mathrm{state}} + \lambda_K \mathcal{L}_{\mathrm{trans}}, \qquad \lambda_K = 1$$

Optimization uses AdamW (learning rate $3\times 10^{-4}$, weight decay $10^{-2}$, batch size 64, up to 100 epochs, early stopping on validation NLL) on days 0–79 of the 90-day histories (days 80–84 validation, days 85–89 test). Perception (Grounding DINO + SAM 2), the logistic visibility calibrator, and the zero-shot VLM controller (GPT-5.6-Luna in main runs) remain frozen without navigation-policy fine-tuning.

## Key Experimental Results

### Main Results
The authors also introduce **EvoWorld-Bench**, grounded in human activity statistics (CASAS, ARAS, OPPORTUNITY, HD-EPIC, ParaHome, plus simulated HOMER+ order priors), spanning 54 HSSD scenes and 803,680 task instances across protocols N1–N5 and EQA with paired Static, Routine, and Random worlds. Table 1 compares EvolvingNav across FindingDory, GOAT-Bench, and EvoWorld-Bench:

| Method | FindingDory HL-SR (%) | FindingDory HL-SPL (%) | GOAT-Bench SR (%) | GOAT-Bench SPL (%) | EvoWorld First-Insp. SR (%) | EvoWorld Search SR (%) | EvoWorld SPL (%) |
|--------|-----------------------|------------------------|-------------------|--------------------|-----------------------------|------------------------|------------------|
| VLFM | 13.42 | 10.86 | 15.79 | 5.45 | 20.65 | 28.36 | 24.67 |
| FindingDory Agent (PR) | 52.44 | 40.92 | - | - | - | - | - |
| HOV-SG | 21.47 | 15.20 | 28.37 | 2.23 | 36.46 | 52.32 | 40.61 |
| DynaMem | 30.30 | 22.78 | 14.54 | 1.71 | 45.33 | 71.94 | 56.83 |
| SGM+NEP | 34.20 | 19.48 | 10.67 | 1.64 | 27.26 | 41.82 | 37.00 |
| PredictiveGraphs | 24.24 | 13.50 | 10.27 | 1.80 | 36.18 | 43.67 | 40.36 |
| **EvolvingNav (Ours)** | **53.22** ±3.87 | 38.83 ±2.43 | **35.43** ±2.16 | **12.98** ±0.92 | **61.32** ±3.24 | **86.18** ±2.07 | **70.15** ±1.74 |

Under execution-time target motion (N4, Table 2) and 64 matched physical trials on the DEEP Robotics LYNX M20 (Table 3), EvolvingNav delivers consistent gains in success, recovery, and efficiency:

| Setting / Protocol | Method | Dynamic / Search SR (%) | Online Recovery / Recovery SR (%) | Path Cost (Excess / Total Dist.) | Revisit SR (%) / Time (s) |
|--------------------|--------|-------------------------|-----------------------------------|----------------------------------|---------------------------|
| EvoWorld N4 (Online Motion) | PredictiveGraphs | 46.8 | 36.7 | 13.2 m (Excess) | 18.9% (Revisit) |
| EvoWorld N4 (Online Motion) | **EvolvingNav (Ours)** | **65.2** (+18.4) | **58.7** (+22.0) | **8.4 m** (-4.8 m) | **32.6%** (+13.7) |
| Real Robot LYNX M20 (64 trials) | Last Seen + Search | 26.6 | 12.8 | 56.2 m | 284 s (2.19 insp.) |
| Real Robot LYNX M20 (64 trials) | Retrieval + Reasoning | 37.5 | 17.1 | 50.3 m | 281 s (2.03 insp.) |
| Real Robot LYNX M20 (64 trials) | **EvolvingNav (Ours)** | **48.4** | **24.3** | **43.8 m** | **248 s** (1.84 insp.) |

### Ablation Study
Combining core component ablations (Fig. 6), negative-evidence update rules (Table 4), and paired-world controls (Table 15):

| Study | Config | Metric 1 | Metric 2 | Note |
|-------|--------|----------|----------|------|
| Core Components (Fig. 6) | Full EvolvingNav | First-Insp. SR 62.17% | Search SR 85.33% | full model (SPL 70.87%, 3.95 inspections) |
| Core Components (Fig. 6) | w/o Predictive Belief | First-Insp. SR 12.51% | - | removing predictive prior collapses initial hit rate |
| Core Components (Fig. 6) | Direct Candidate Prediction | First-Insp. SR -13.84 | Search SR -15.75 | dropping persistence-relocation hurts both metrics |
| Core Components (Fig. 6) | Top-1-Only Search | - | Search SR -22.41 | discarding fallback distribution impairs recovery |
| Core Components (Fig. 6) | No Evidence Update | - | Search SR -42.02 | largest drop; inspections rise to 6.48 |
| Negative Evidence (Table 4) | Hard Removal | Top-1 42.69% | NLL 11.514 / ECE 0.204 | degrades all 4 metrics (Rank 10.09) |
| Negative Evidence (Table 4) | Bayesian Update | Top-1 64.71% | NLL 1.497 / ECE 0.151 | soft updating sharply beats hard deletion (Rank 5.25) |
| Negative Evidence (Table 4) | **Bayesian + Calibration** | **Top-1 66.93%** | NLL 1.530 / **ECE 0.130** | best Rank (4.96), Top-1, and ECE |
| Paired Worlds (Table 15) | Last Seen (Static / Routine / Random) | 84.38% / 38.49% / 23.19% | - | strong when static, fails sharply under routines |
| Paired Worlds (Table 15) | **EvolvingNav (Static / Routine / Random)** | 82.19% / **60.85%** / 30.12% | Routine +22.36 | gains concentrate on learnable routines (+6.93 random) |

### Key Findings
- **Online evidence updating and fallback retention drive search success**: Removing online evidence updates causes the largest Search SR drop (-42.02 points) and raises inspections to 6.48, while Top-1-only search drops Search SR by 22.41 points. Predictive belief picks a strong first destination, whereas keeping the full distribution and revising it online converts misses into recoveries.
- **Hard removal is catastrophic under partial observability**: In Table 4, zeroing out missed locations worsens NLL from 2.838 to 11.514 and drops Top-1 accuracy to 42.69%, whereas calibrated soft Bayesian updates reach 66.93% Top-1 and 0.130 ECE.
- **Gains stem from learnable temporal regularity rather than static shortcuts**: In paired worlds (Table 15), EvolvingNav slightly trails Last Seen in static worlds (82.19% vs. 84.38%) and Direct Transformer under random motion (30.12% vs. 31.39%), but beats Last Seen by +22.36 points in routine worlds. Across five frozen VLMs (GPT-4o, GPT-5.5, GPT-5.6-Luna, Qwen2.5-VL-3B/32B), Search SR improves by +14.91 to +25.93 points (+20.90 average).
- **Long histories and negative sightings both matter**: Increasing history capacity from $K=8$ to $K=64$ boosts Search SR by 20.86 points (Table 13), and removing `notseen` negative history reduces First-Inspection SR by 14.37 points.

## Highlights & Insights
- **Clean separation of current-time filtering and arrival-time forecasting**: Rather than overwriting the filter state with future predictions, EvolvingNav propagates $b_j^+ \to b_{j+1}^-$ over executed time while rolling out counterfactual $b_{j,i}^{\mathrm{arr}}$ per candidate ETA, keeping time alignment coherent during continuous evolution.
- **Incremental surface-coverage gating to prevent double counting**: Projecting 4D memory surface samples with a $\Delta C > 0.05$ gate and round-indexed evidence ledgers prevents correlated video frames from repeatedly penalizing a hypothesis while allowing legitimate revisits once a new round opens—a trick directly transferable to active visual search and mobile manipulation.
- **Paired Static / Routine / Random worlds with strict leakage audits**: Holding scenes, queries, and marginal placement statistics fixed while varying only hidden transition dynamics cleanly isolates temporal reasoning from location-frequency shortcuts.
- **Zero-shot decoupling across VLM controllers and robot morphologies**: Exposing the belief filter through fixed tool interfaces allows the exact same module to boost five distinct frozen VLMs and transfer across wheel-legged (LYNX M20) and quadruped (X30, Lite3) platforms.

## Limitations & Future Work
- **Single-object dynamics and fixed query goals**: As noted in the conclusion, the current model treats target evolution independently and does not yet model interacting objects (e.g., moving a container together with its contents) or continuously shifting user goals during execution.
- **Minor overhead in purely static or memoryless random settings**: Paired-world controls show slight dips relative to Last Seen in static worlds (82.19% vs. 84.38%) and Direct Transformer under random motion, indicating mild over-smoothing when no learnable temporal pattern exists.
- **Synthetic long-horizon rollouts and limited manipulation scope**: Although constrained by real human activity datasets, the 90-day EvoWorld-Bench histories remain rule-generated; real-robot cross-platform transfer uses 32-trial subsets on X30 and Lite3, and long-horizon delivery relies on human placement because LYNX M20 lacks a manipulator.
- **Future directions**: Modeling multi-object transition graphs for coupled relocations, adding online regime estimation to adapt persistence priors to static versus dynamic environments, and integrating belief-driven search with mobile manipulators for interactive inspection of closed containers.

## Related Work & Insights
- **vs DynaMem / HOV-SG**: These systems build open-vocabulary 3D scene graphs or dynamic memories that update upon observation, but do not forecast unobserved evolution or propagate beliefs to candidate arrival times; EvolvingNav adds predictive filtering and soft Bayesian replanning, outperforming DynaMem by +14.24 Search SR on EvoWorld-Bench.
- **vs PredictiveGraphs / SGM+NEP / FlowMaps**: Prior predictive navigation works also infer future object states, but primarily rank destinations at query time without arrival-time filtering, anti-double-counting visibility calibration, or dynamic candidate reopening; under N4 execution-time motion, EvolvingNav beats PredictiveGraphs by +22.0 points in Online Recovery SR.
- **vs FindingDory / GOAT-Bench**: Those benchmarks test long-horizon episodic memory and multi-goal reuse in mostly static or semi-static scenes; EvoWorld-Bench complements them with paired evolving dynamics and N1–N5 protocols, while EvolvingNav also achieves top HL-SR on FindingDory and top SR/SPL on GOAT-Bench.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cohesively unifies persistence-relocation belief factorization, ETA counterfactual rollouts, incremental-coverage soft Bayesian updates, and dynamic reopening in one embodied loop.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across an 803k-instance benchmark, external benchmarks, five frozen VLMs, paired temporal controls, and three physical robot platforms with transparent leakage audits.
- Writing Quality: ⭐⭐⭐⭐☆ Crisp problem formulation, consistent notation, and rigorous appendix documentation, though the main text is dense and relies on the appendix for several algorithmic details.
- Value: ⭐⭐⭐⭐⭐ Establishes a realistic problem formulation and high-standard benchmark for persistent embodied navigation in evolving worlds, with direct relevance to long-term service robotics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] ForagerSim: Evaluating Embodied Map-Based Reasoning in Large-Scale Dynamic Worlds](foragersim_evaluating_embodied_map-based_reasoning_in_large-scale_dynamic_worlds.md)
- [\[ICLR 2027\] Beyond Validation Loss: Coverage and Reliability Dynamics in Robot Policy Pretraining](beyond_validation_loss_coverage_and_reliability_dynamics_in_robot_policy_pretrai.md)
- [\[AAAI 2027\] Beyond Joint Generation: Learning Visual--Action Consistency in World Action Models for Cross-Embodiment Navigation](../../AAAI2027/robotics/beyond_joint_generation_learning_visual--action_consistency_in_world_action_mode.md)
- [\[NeurIPS 2025\] C-NAV: Towards Self-Evolving Continual Object Navigation in Open World](../../NeurIPS2025/robotics/c-nav_towards_self-evolving_continual_object_navigation_in_open_world.md)
- [\[ICLR 2027\] World Action Modeling with Progressive Visual Planning](world_action_modeling_with_progressive_visual_planning.md)

</div>

<!-- RELATED:END -->
