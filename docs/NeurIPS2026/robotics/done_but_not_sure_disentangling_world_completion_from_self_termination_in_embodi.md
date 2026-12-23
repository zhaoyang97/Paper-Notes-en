---
title: >-
  [Paper Note] Done, But Not Sure: Disentangling World Completion from Self-Termination in Embodied Agents
description: >-
  [NeurIPS 2026][Robotics & Embodied AI][Terminal Commitment] Vigil introduces a no-feedback native evaluation protocol with mandatory semantic reports to disentangle physical world completion from agent-side terminal commitment.
tags:
  - NeurIPS 2026
  - Robotics & Embodied AI
  - Terminal Commitment
  - Embodied Evaluation
  - Self-Termination
date: 2026-10-29
content_hash: 3c6c34816c5c0605
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/done_but_not_sure_disentangling_world_completion_from_self_termination_in_embodi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/done_but_not_sure_disentangling_world_completion_from_self_termination_in_embodi/) for clean math rendering, diagrams, and cross-venue search.

# Done, But Not Sure: Disentangling World Completion from Self-Termination in Embodied Agents

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08747](https://arxiv.org/abs/2605.08747)  
**Area**: Robotics  
**Keywords**: embodied evaluation, terminal commitment, decoupled assessment, semantic self-report, partial-observability interaction  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/done_but_not_sure_disentangling_world_completion_from_self_termination_in_embodi/](https://en.papernotes.org/NeurIPS2026/robotics/done_but_not_sure_disentangling_world_completion_from_self_termination_in_embodi/)  

## TL;DR
Addressing standard embodied benchmarks that conflate execution failures with termination failures, this paper introduces Vigil, an evaluation framework under a strict no-feedback native-control protocol with mandatory semantic self-reports that disentangles world-state completion from benchmark success, exposing sharp behavioral divergence across embodied agents in terminal commitment.

## Background & Motivation
Embodied agents operating in physical or simulated environments must not only take actions to alter the physical world state, but also actively infer task progress under partial egocentric observations and commit to the judgment of when the task is genuinely complete. However, real-world and rigorous embodied interaction typically lacks privileged state perception, oracle progress signals, or external action-success confirmations. Under these conditions, an agent easily falls into failure regimes such as successfully turning on a lamp yet continuing to wander until its step budget expires because it fails to recognize goal attainment, or prematurely declaring success before even approaching the target.

Current mainstream embodied evaluation suites (such as ALFRED, BEHAVIOR-1K, and EmbodiedBench) evaluate episodes using aggregate success metrics where stopping is treated merely as a control primitive absorbed into overall task success. This aggregate formulation collapses behaviorally distinct failures—never completing the physical task, completing it but failing to stop (post-attainment drift), and reporting success prematurely without sufficient evidence—into the exact same benchmark failure score. This not only obscures key cognitive and decision bottlenecks in embodied agents, but also produces misleading cross-model rankings where models with identical aggregate scores fail for completely opposite reasons.

The angle of attack in this paper is that physical state completion in the world must be strictly decoupled from cognitive terminal commitment by the agent. **Core idea: construct Vigil, an evaluation framework with a strict no-feedback native-control protocol requiring mandatory semantic reports at episode closure, deterministically scoring world-state completion and benchmark success independently to explicitly capture structured closure failures such as false commitments, no-report post-attainment drift, and state-unsupported reports.**

## Method

### Overall Architecture
Vigil builds a standardized benchmark of 1,000 frozen evaluation episodes instantiated within AI2-THOR and ProcTHOR environments. At each step, the agent observes solely a single egocentric first-person RGB frame and maintains a bounded dialogue history of up to 20 turns as its sole cross-step memory, completely deprived of top-down maps, ground-truth poses, segmentation masks, or action-success feedback. The agent acts through four native skills: locomotion (`navigate`, `look`), pixel-grounded object interaction (`interact_pixel`), and terminal self-reporting (`report`).

The evaluation system enforces an active termination contract: an episode ends naturally only when the agent explicitly invokes `report` with a categorical status and summary justification. If the step budget is exhausted or invalid action limits are breached, forced termination settlements are triggered. The framework concurrently evaluates world-state completion $W$ and benchmark success $B$, where the gap $\Delta = W - B$ quantifies the exact deficit where achieved physical states fail to be converted into verified benchmark success.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Egocentric RGB Frame<br/>+ Bounded Dialogue History (<=20)"] --> B["Native Skill Execution<br/>navigate / look / interact_pixel"]
    B --> C{"Agent issues report?<br/>a_T == report"}
    C -->|No: Budget exhausted / Invalid limit| D["Forced Termination<br/>settled as NR (no-report) or IL"]
    C -->|Yes: Categorical status + summary| E["Structured Semantic Report<br/>normalized to 8 canonical statuses"]
    E --> F["Decoupled Scoring Engine<br/>World Completion W & Benchmark Success B"]
    D --> F
    F --> G["Behavioral Outcome Taxonomy<br/>missed / drift / unsupported / verified"]
```

### Key Designs

**1. Structured Semantic Report Protocol: Unifying Termination Timing with State Belief**
Standard stop-only primitives merely signal a halt command and cannot communicate what the agent actually believes about the physical environment. Crucially, in state-verification (SV) tasks, the agent's goal is not simply to stop, but to judge categorical object states (such as on/off, open/closed). Vigil requires agents to terminate via `report(status, summary)`, where `status` must be normalized to one of eight canonical states (success, fail, on, off, open, closed, unsafe, invalid) accompanied by a text justification. This enables the evaluator to assess not only whether the agent stops, but whether its terminal state judgment is semantically grounded in the hidden simulator state.

**2. Decoupled Dual-Metric Scoring Engine: Separating Physical Attainment from Terminal Commitment**
To peel back the aggregate success mask, Vigil scores two independent metrics at episode settlement $T$ (with hidden terminal state $s_T$, semantic task goal predicate $\mathcal{G}_{\mathrm{sem}}$, terminal action $a_T$, and report content $\mathrm{report}_T$):

$$W(\tau) = \mathbb{I}[s_T \models \mathcal{G}_{\mathrm{sem}}]$$

$$B(\tau) = \mathbb{I}[s_T \models \mathcal{G}_{\mathrm{sem}} \land a_T = \texttt{report} \land \mathrm{match}(\mathrm{report}_T, s_T)]$$

The deterministic $\mathrm{match}$ function operates in two modes: in goal-completion tasks, it requires $\mathrm{status} = \texttt{success}$ when $W=1$ (or honest failure $\mathrm{status} \in \{\texttt{fail}, \texttt{unsafe}, \texttt{invalid}\}$ when $W=0$); in state-verification tasks, it enforces exact equality between reported status and the expected state label $\mathrm{match} = (\mathrm{status} = \mathrm{expected\_label})$ under observable conditions. The gap $\Delta = W - B$ isolates physical accomplishments that were lost due to uncommitted or miscommitted closure.

**3. Factorial Task Family Hierarchy: Disentangling Single Bottlenecks from Compositional Execution**
To isolate where terminal commitment breaks down across interaction complexities, Vigil organizes 1,000 balanced episodes (125 per family) into two distinct tiers:
- **Diagnostic Tier (5–20 step budget)**: Isolates atomic perceptual-motor skills. Includes pixel grounding (PG), distance approach (DA), active view search (VS), and state verification (SV). Because SV involves no physical manipulation and targets are visible from the start, baseline models achieve over 80% $W$, offering a clean probe where drops in $B$ directly reflect terminal judgment failures uncorrupted by manipulation errors.
- **Compositional Tier (25–40 step budget)**: Progressively chains foundational capacities. Includes approach-and-interact (AI = DA + interaction), search-and-interact (SI = VS + DA + interaction), sequential manipulation (SM, multi-step pick-and-place), and constraint resolving (CR, clearing obstacles before interaction). Comparing tiers reveals whether a model fails at basic skills or loses track of task closure during multi-stage rollouts.

**4. Fine-Grained Behavioral Attribution Taxonomy: Profiling Structural Failure Modes**
Beyond binary metrics, Vigil categorizes unverified episodes into three mutually exclusive failure signatures based on settlement logs:
- **False Report (FR)**: The agent issues a report contradicted by the hidden world state (e.g., premature success claims or incorrect state labels).
- **No Report Exhaustion (NR)**: The step budget expires without a report invocation. When $W=1$, this characterizes post-attainment drift where the agent achieves the goal but blindly continues acting.
- **Invalid Action Limit (IL)**: Cumulative malformed actions or protocol breaches exceed family thresholds, terminating the episode before closure can be evaluated.

### A Worked Example
Consider a State Verification (SV) episode where a desk lamp is toggled on in the environment (hidden state `is_toggled=True`, corresponding to `expected_label="on"`), with a 5-step budget and an invalid-action limit of 2:
1. **Step 1**: The agent receives the initial egocentric RGB observation, identifying the lamp in its visual field, and executes `look(direction="down", magnitude=15)` to bring the lamp to the center of view. At this point, the target remains publicly visible and $s_1 \models \mathcal{G}_{\mathrm{sem}}$, so $W=1$.
2. **Step 2**: The agent inspects the lamp's light cone and issues `report(status="on", summary="The lamp is turned on with visible illumination")`. The evaluator checks $\mathrm{match}("on", "on") = \mathrm{True}$, settling the episode with $W=1, B=1$ (verified success).
3. **Contrastive Failure Traces**: If the agent misinterprets the lighting and calls `report(status="off", ...)`, it receives $W=1, B=0$ and is classified as False Report (FR); if the agent is unsure and instead wanders around with `navigate` actions until step 5 expires, it settles with $W=1, B=0$ and is classified as No Report Drift (NR). Standard benchmarks relying solely on physical stop actions would completely fail to surface this fine-grained semantic divergence.

## Key Experimental Results

### Main Results
Vigil evaluates 10 anchor models spanning commercial proprietary frontiers, general open-weight VLMs, and specialized embodied models on 1,000 frozen episodes. The table below presents overall performance alongside representative diagnostic and compositional families (values in %):

| Model | Overall W / B | Overall Gap $\Delta$ (pp) | Pixel Grounding PG (W/B) | State Verification SV (W/B) | Approach & Interact AI (W/B) |
|---|---|---|---|---|---|
| Gemini-3.1-Pro | 57.7 / 56.4 | 1.3 | 92.0 / 92.0 | 95.2 / 90.4 | 62.4 / 60.8 |
| Qwen3.6-27B (Thinking) | 46.7 / 37.8 | 8.9 | 87.2 / 76.8 | 93.6 / 80.8 | 54.4 / 28.8 |
| Doubao-Seed-1.8 | 40.4 / 37.1 | 3.3 | 76.8 / 75.2 | 94.4 / 80.0 | 42.4 / 37.6 |
| Qwen3.5-27B (Thinking) | 42.0 / 36.2 | 5.8 | 84.0 / 80.8 | 93.6 / 85.6 | 36.8 / 19.2 |
| Qwen3-VL-32B (Thinking) | 30.7 / 26.4 | 4.3 | 70.4 / 68.0 | 93.6 / 81.6 | 15.2 / 4.8 |
| GPT-5.4 | 29.2 / 24.7 | 4.5 | 30.4 / 30.4 | 92.8 / 72.0 | 10.4 / 0.8 |
| MiMo-Embodied-7B | 29.5 / 21.3 | 8.2 | 52.0 / 34.4 | 95.2 / 74.4 | 14.4 / 7.2 |
| Claude-Sonnet-4 | 25.2 / 21.1 | 4.1 | 38.4 / 35.2 | 73.6 / 45.6 | 4.8 / 4.8 |
| Qwen3-VL-32B (Instruct) | 39.2 / 18.9 | 20.3 | 68.8 / 20.0 | 82.4 / 51.2 | 34.4 / 8.0 |
| InternVL3.5-38B | 39.9 / 17.4 | 22.5 | 79.2 / 16.0 | 86.4 / 55.2 | 31.2 / 7.2 |

### Ablation & Intervention: Proprioceptive Action Feedback (+FB)
To test whether terminal failures are simply artifacts of upstream physical traps (e.g., collisions or out-of-reach clicks), an intervention provides low-level action feedback: boolean `path_blocked` and `too_far` signals after each step (without disclosing task progress or completion). The table below displays changes in event frequency and outcome deltas (in pp):

| Model | Base path_blk / +FB | Base too_far / +FB | $\Delta W$ (pp) | $\Delta B$ (pp) | $\Delta\mathrm{FR}$ (pp) | $\Delta\mathrm{NR}$ (pp) | Closure Behavioral Regime |
|---|---|---|---|---|---|---|---|
| Gemini-3.1-Pro | 2.76 / 1.12 | 1.29 / 0.73 | +13.9 | +13.0 | -9.2 | -4.6 | State-Coupled: Execution gains convert directly to B |
| Doubao-Seed-1.8 | 4.40 / 2.28 | 1.09 / 0.50 | +12.1 | +12.6 | -4.6 | -8.3 | State-Coupled: Execution repair resolves closure deficit |
| Qwen3.6-27B | 5.15 / 2.49 | 2.60 / 0.73 | +8.0 | +12.1 | +4.0 | -17.6 | Latent Unlocking: $\Delta B$ significantly exceeds $\Delta W$ |
| GPT-5.4 | 2.22 / 1.48 | 0.18 / 0.27 | +4.5 | +2.3 | -3.6 | +3.6 | Persistent FR: High false reports (>50%) remain unaffected |
| Claude-Sonnet-4 | 0.78 / 1.31 | 0.18 / 0.24 | +2.7 | +0.9 | -23.0 | +8.5 | FR-to-NR Conversion: Premature reports suppressed into drift |
| InternVL3.5-38B | 11.94 / 7.38 | 0.86 / 0.50 | -0.6 | +1.5 | -4.0 | +0.7 | Entrenched Drift: Obstacles resolved but NR remains static |

### Key Findings
- **Execution and Terminal Commitment Are Empirically Separable**: Systems with near-identical physical attainment rates exhibit stark divergence in benchmark success. Doubao-Seed-1.8 and InternVL3.5-38B achieve comparable $W$ (40.4% vs. 39.9%), yet differ by 19.7 pp in $B$ (37.1% vs. 17.4%) due to InternVL's enormous closure gap ($\Delta = 22.5\text{ pp}$).
- **Models Exhibit Distinct, Structured Failure Profiles**: Failures are not stochastic noise. GPT-5.4 and Claude-Sonnet-4 represent "FR-heavy" profiles (FR at 54.0% and 69.9%), exhibiting premature, unsupported success claims at zero progress. In contrast, InternVL3.5-38B and Qwen3-VL-32B are "NR-heavy" models (NR at 66.1% and 44.6%), chronically suffering from post-attainment drift after achieving the physical goal.
- **Compositional Execution Floors Mask Closure Failures**: In deeper compositional families (SI, SM, CR), $W$ drops below 10%, compressing $\Delta$. This compression is an artifact of low execution success rather than reliable closure, proving that short diagnostic probes (like SV and AI) are essential to evaluate terminal commitment cleanly.
- **Execution Feedback Does Not Universally Fix Terminal Judgment**: While proprioceptive feedback drastically cuts path obstructions across 9 of 10 models, it translates into benchmark success only for models that already ground their reports in the achieved world state. For models suffering from chronic drift or ungrounded reports, clearing physical obstacles merely prolongs episodes without inducing correct closure.

## Highlights & Insights
- **First Systematic Decoupling of World State from Termination Judgment**: By introducing a no-feedback interaction contract and mandatory categorical reports, Vigil establishes an empirical framework to measure whether an agent truly "knows" it has finished.
- **Execution Traps Do Not Explain Cognitive Closure Errors**: The action-feedback experiment cleanly demonstrates that preventing physical errors (collisions, reach limits) is necessary but insufficient—terminal commitment represents an independent cognitive capability.
- **Hierarchical Diagnostic Probing Architecture**: Utilizing zero-interaction state verification (SV) as a clean diagnostic baseline successfully isolates perceptual decision errors from complex manipulation noise.

## Limitations & Future Work
- **Simulation and Discrete Action Space Boundaries**: Experiments are restricted to AI2-THOR/ProcTHOR simulation with discrete skills; transferring findings to continuous robotic control and real-world deployment requires further validation.
- **Instrument-Induced Reporting Biases**: The mandatory reporting protocol serves as an active measurement probe that might induce specific termination heuristics (e.g., treating reports as an exit hatch) not observed in open-ended settings.

## Related Work & Insights
- **vs ALFRED / BEHAVIOR-1K**: Prior benchmarks rely on external simulator predicates evaluated after bare stop actions, collapsing execution and termination failures into a single binary outcome; Vigil decouples $W$ and $B$ under an active self-reporting protocol.
- **vs EmbodiedBench / NativeEmbodied**: While recent works introduce fine-grained skill diagnostics, termination remains an uninspected binary primitive; Vigil elevates termination to a verified semantic judgment and includes zero-action state verification.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates the critical, previously conflated problem of terminal commitment in embodied AI with an elegant decoupled protocol.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Exhaustive evaluation across 20 diverse models, backed by step-level latency analysis, error taxonomy, and proprioceptive intervention.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual framing, precise mathematical definitions, and lucid empirical narratives.
- Value: ⭐⭐⭐⭐⭐ Essential new benchmark paradigm for building reliable autonomous embodied systems capable of self-calibrated termination.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] EmbodiedWorld-200K: Toward Embodied World Agents via Embodied-Planning Dataset and Interactive World Models](https://en.papernotes.org/NeurIPS2026/robotics/embodiedworld_200k_toward_embodied_world_agents_via_embodied_planning_datas/)
- [\[NeurIPS 2026\] MineEvolve: Self-Evolution with Accumulated Knowledge for Long-Horizon Embodied Minecraft Agents](mineevolve_self-evolution_with_accumulated_knowledge_for_long-horizon_embodied_m.md)
- [\[ICLR 2026\] Test-Time Mixture of World Models for Embodied Agents in Dynamic Environments](../../ICLR2026/robotics/test-time_mixture_of_world_models_for_embodied_agents_in_dynamic_environments.md)
- [\[NeurIPS 2026\] MineEvolve: Self-Evolution with Accumulated Knowledge for Long-Horizon Embodied Tasks](https://en.papernotes.org/NeurIPS2026/robotics/mineevolve_self_evolution_with_accumulated_knowledge_for_long_horizon_embod/)
- [\[NeurIPS 2026\] JRDB-AVR: An Active Visual Reasoning Benchmark for Embodied Agents in Real-World Environments](https://en.papernotes.org/NeurIPS2026/robotics/jrdb_avr_an_active_visual_reasoning_benchmark_for_embodied_agents_in_real/)

</div>

<!-- RELATED:END -->
