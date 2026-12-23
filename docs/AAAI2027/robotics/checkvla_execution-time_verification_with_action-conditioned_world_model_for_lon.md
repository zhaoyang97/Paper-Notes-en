---
title: >-
  [Paper Note] CheckVLA: Execution-Time Verification with Action-Conditioned World Model for Long-Horizon Mobile Manipulation
description: >-
  [AAAI 2027][Robotics & Embodied AI][Execution-Time Verification] CheckVLA compares predicted and observed action consequences and rewrites the deployable suffix, improving simulated task success from 27.6% to 36.1% over call-matched periodic replanning.
tags:
  - AAAI 2027
  - Robotics & Embodied AI
  - Mobile Manipulation
  - Execution-Time Verification
  - Action-Conditioned World Models
content_hash: 7fcad41ce3ef9b69
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/robotics/checkvla_execution-time_verification_with_action-conditioned_world_model_for_lon/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/robotics/checkvla_execution-time_verification_with_action-conditioned_world_model_for_lon/) for clean math rendering, diagrams, and cross-venue search.

# CheckVLA: Execution-Time Verification with Action-Conditioned World Model for Long-Horizon Mobile Manipulation

**Conference**: AAAI 2027 (acceptance reported by the authors in arXiv v2; not verified against an official list)  
**arXiv**: [2607.26789](https://arxiv.org/abs/2607.26789)  
**Area**: Robotics  
**Keywords**: mobile manipulation, vision-language-action models, action-conditioned world models, execution-time verification, suffix rewriting  
**Web**: [https://en.papernotes.org/AAAI2027/robotics/checkvla_execution-time_verification_with_action-conditioned_world_model_for_lon/](https://en.papernotes.org/AAAI2027/robotics/checkvla_execution-time_verification_with_action-conditioned_world_model_for_lon/)  

## TL;DR

CheckVLA checks whether incoming observations match the predicted consequences of dispatched actions and rewrites only the suffix that can still be replaced, raising average success in RoboCasa365 simulation from 27.6% with periodic replanning to 36.1% at a similar policy-call budget.

## Background & Motivation

Mobile manipulation is more than a single grasp from a fixed viewpoint: the arm picks up an object, the base carries it to another station, and later actions depend on earlier subtasks having succeeded. Vision-language-action (VLA) models often produce a whole chunk of commands in one call, amortizing inference and preserving continuity between actions. But the high-level policy receives no fresh visual input within the chunk. If an object slips in transit, the remaining commands can still execute smoothly even though they no longer fit the state.

Policy uncertainty at dispatch reflects only the information available at that time, so it cannot see a slip that has yet to happen. An observation-only monitor can update, but may struggle to tell a failure from the expected visual effects of turning or occlusion. Even when a deviation is detected, an alarm cannot correct it immediately: old commands remain active during policy inference, so the replacement must align with the actual handover time.

**Core Idea**: Treat a dispatched chunk as a testable prediction about near-term observations, calibrate the first alarm at the episode level, and use threshold exceedance and inference latency to determine how much of the old plan to retain and which part can still be replaced.

## Method

### Overall Architecture

At chunk boundaries, a flow-matching policy based on π0.5 reads the language instruction, multi-view observations, proprioception, and the episodic keyframe bank to generate base, arm, and gripper commands. During execution, action-conditioned rolling prediction receives new observations independently of the policy, calibrated risk triggering decides whether the discrepancy warrants intervention, and latency-aware suffix rewriting reuses the same policy. The episodic keyframe bank makes prior progress available both at ordinary boundaries and during repair.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["New observations and<br/>dispatched actions"] --> B["Action-conditioned<br/>rolling prediction"]
    B -->|Prediction discrepancy| C["Calibrated risk<br/>triggering"]
    C -->|First threshold crossing| D["Latency-aware<br/>suffix rewriting"]
    D -->|Deploy replaceable part| E["Updated execution commands"]
    C -->|Continue original chunk if below or at threshold| E
    A -->|Real observation features| M["Episodic keyframe bank"]
    M -->|Compact summary| C
    M -->|Full bank| D
    E -->|Subsequent observations and actions| A
```

The diagram shows the inference-time loop. The bank runs alongside the rest of the system throughout the episode, rather than updating only after rewriting. Training supervision is described below.

### Key Designs

**1. Action-conditioned rolling prediction: Build a command-specific reference for each observation**

A separately pretrained and frozen V-JEPA 2-AC encoder supplies monitoring features. A 7-layer block-causal world model uses the current feature, the still-valid dispatched actions, and a nominal proprioceptive rollout derived from those actions to autoregressively predict up to 8 steps of features. Each incoming observation anchors a fresh rollout. The model neither decodes pixels nor extrapolates all 50 steps from the start of the chunk. Short predictions reduce the chance of mistaking model drift for an execution failure.

For comparison, the monitor finds the latest valid anchor whose prediction covers the current time and whose conditioning actions are still in force. It usually uses the previous observation's one-step prediction; a dropped observation or computation overrun can require an earlier prediction. The monitor waits for the next chunk to be dispatched before predicting across the boundary and invalidates predictions that depend on replaced actions. A routine camera motion is thus judged against the change the command was expected to cause, not against an old image assumed to remain static.

**2. Calibrated risk triggering: Bound the chance of any false alarm in an episode**

The world-model residual is the cosine distance between pooled, normalized features, standardized using the mean and standard deviation for the prediction span on held-out successful trajectories. A 4-layer causal risk head reads the last 32 steps of standardized residuals, relative prediction span, relative position in the chunk, and time since the last switch, together with a summary from the episodic keyframe bank. It can distinguish an isolated spike from brief occlusion from a persistent, growing discrepancy without seeing future observations.

Nominally successful shadow-mode trajectories, on which the system does not intervene, supply the time-indexed risk mean $\mu_{r,t}$ and floored scale $\tilde\sigma_{r,t}$. Beyond the fitted horizon, the system reuses the last fitted statistics. With the monitoring pipeline fixed, it takes the maximum standardized risk over each of a separate set of 400 calibration trajectories per training seed, then takes the $\lceil(n+1)(1-\alpha)\rceil$-th smallest value as $\hat q_\alpha$. If the rank exceeds the sample count, the quantile is positive infinity. The threshold and guarantee are:

$$
\delta_t=\mu_{r,t}+\hat q_\alpha\tilde\sigma_{r,t},\qquad
\Pr\!\left(\exists t:\ r_t>\delta_t\mid\text{nominal success}\right)\le\alpha.
$$

This is a trajectory-marginal bound for new nominal-success trajectories exchangeable with calibration under the same fixed pipeline, not a per-step false-alarm rate or a scene-specific conditional guarantee. The first threshold crossing starts repair. The guarantee says neither how early the alarm comes nor what happens to subsequent alarms after repair.

**3. Latency-aware suffix rewriting: Replace only actions that can still be deployed**

After an alarm, the same VLA generates a candidate asynchronously while the old actions continue to execute. The candidate position $h$ is relative to the trigger. At each flow-integration step, positions $h<d_{\mathrm{lat}}$ are clamped to the executing old actions, which preserves continuity better than generating independently and discarding the prefix afterward. The nominal delay is 3 control steps. Early calls wait for the scheduled tick; if inference overruns, deployment starts from the actual elapsed step $d_{\mathrm{eff}}$. An overrun does not retroactively extend clamping during integration; elapsed candidate positions are discarded, and no in-chunk repair is possible without a deployable suffix. Hard clamping is an empirical projection, not exact conditional sampling.

For a small deviation, rewriting the entire suffix can spoil actions that are still useful. For a large one, forcing the new sequence to follow the old chunk can repeat the error. The paper converts standardized exceedance $e$ at the trigger into a reference weight for each position and channel:

$$
W_{h,m}=\bigl[w_{\min}+(1-w_{\min})\exp(-\beta e)\bigr]\exp\bigl(-\lambda_m(h-d_{\mathrm{lat}})\bigr).
$$

Here $e$ is the positive part of standardized risk minus the calibrated quantile. The formula applies only after the nominal hard prefix and where an old-chunk reference exists; the weight is zero elsewhere. The weight mixes the policy flow velocity with a reference velocity pointing toward the old command. Larger deviations allow stronger corrections, and later positions are less tied to the reference. Regular boundaries set $e=0$ and use a slower positional decay to prioritize continuity. The retention schedule is selected on validation data, not guaranteed by conformal calibration. Triggers are suppressed during rewriting and for a short cooldown after deployment; the next observation re-anchors the monitor after the switch.

**4. Episodic keyframe bank: Retain evidence of completed subgoals during repair**

If an object was already placed at another station, the repair-time camera view may no longer show it. The bank writes only real observations: it finds pauses via delay-confirmed local minima in joint displacement, then rejects candidates that are too similar or too close in time to the last stored frame. It stores timestamped, pooled policy features rather than monitoring latents. The 8-frame bank persists across regular boundaries and repairs and clears only at episode end.

On each call, the policy uses gated cross-attention to read the full bank and select its next actions. The risk head sees only the time since the last entry, the bank size, and a pooled summary of the latest frame to help interpret residuals. Both paths are trained with banks reconstructed offline by the same write rule; masking memory at test time is not treated as an ablation.

### A Worked Example

Appendix A illustrates a 50-step chunk that carries an object. The object slips at step 15 and the risk first crosses the threshold at step 20. Old actions still run at steps 20–22 while the policy computes; the new actions take over no earlier than step 23, or later if inference overruns.

The alarm does not replay step 15. Instead, it uses the new observation to revise only what remains executable. The keyframe bank still contains evidence of completed stages, while the monitor must discard predictions based on actions that have been replaced. These illustrative step numbers are not a measured typical detection delay.

### Loss & Training

The action policy is trained on Human300 demonstrations. The base and arm–gripper experts have separate projections, feed-forward networks, and denoising heads, and participate in joint self-attention over a shared vision-language model prefix. Flow matching supervises the interpolation velocity from noise to demonstrated actions; the action loss does not backpropagate through the vision-language backbone. At inference, the two experts integrate synchronously over 10 steps to produce 50-step action chunks executed at 10 Hz.

The world model first uses teacher forcing with a Huber loss against frozen encoder targets, then trains with its own predictions as context to match online rollouts. The risk head is trained separately on training-side successes, natural failures, and simulated perturbations with annotated onsets. Binary cross-entropy supervises pooled risk in an onset-relative window; premature risk is penalized, gradients after task failure are masked, and benign deviations that self-correct serve as negatives. Validation selects the settings, while separate nominal trajectories supply risk statistics and conformal calibration.

## Key Experimental Results

### Main Results

The clean RoboCasa365 test comprises 50 tasks and 1,500 paired episodes (3 seeds, with 10 episodes per task per seed). A-S, C-S, and C-U denote Atomic-Seen, Composite-Seen, and Composite-Unseen tasks; the average uses 18/16/16 task counts. Policy pretraining uses only Human300, while verifier training uses auxiliary training-side trajectories without target scenes or C-U tasks. The internal controls from Table 3 are more suitable for attribution than published scores across papers.

| Config | A-S (%) | C-S (%) | C-U (%) | Average (%) | Policy calls/episode |
|---|---:|---:|---:|---:|---:|
| Decoupled backbone, open loop | 46.8 | 11.9 | 3.1 | 21.6 | 7.8 |
| Add regular-transition guidance | 48.7 | 13.6 | 3.8 | 23.1 | 7.8 |
| 39-step periodic replanning | 53.9 | 19.8 | 5.8 | 27.6 | 10.1 |
| Verified triggering, fixed suffix guidance | 58.8 | 24.7 | 7.5 | 31.5 | 10.0 |
| Risk-adaptive guidance, no memory | 61.5 | 28.3 | 9.0 | 34.1 | 10.0 |
| Full CheckVLA | 63.7 | 30.9 | 10.2 | 36.1 | 10.2 |

At 10.2 versus 10.1 VLA calls per episode on average, full CheckVLA exceeds 39-step periodic replanning by 8.5 percentage points in average success. The periodic baseline also runs the verifier in shadow mode; the paper reports $p=7\times10^{-19}$ with an exact McNemar test. Published Human300 results are descriptive: Qwen-RobotManip averages 35.9% but scores 14.9% on C-U, above CheckVLA's 10.2% (Table 2).

### Ablation Study

Detector comparisons replay identical shadow trajectories and share the rewriter and latency. Each detector is independently calibrated to a target 5% episode-level family-wise error rate (FWER), except the validation-tuned constant threshold. Here FWER is the fraction of nominally successful episodes with any false alarm, not a per-step rate. Timely recall requires the first alarm to occur no earlier than perturbation onset and allow the new actions to deploy before the empirical recovery window closes. The tested repair rules determine that window, so its end does not imply absolute physical irreversibility.

| Detector config (Table 4) | Episode FWER (%) | Timely recall (%) | Perturbed success (%) |
|---|---:|---:|---:|
| Commit-time policy-feature probe | 5.1 | 68.6 | 43.7 |
| Observation-only predictor | 5.3 | 48.6 | 35.2 |
| Retrained with shuffled actions | 5.1 | 37.9 | 31.0 |
| No rolling re-anchor | 5.4 | 62.8 | 38.7 |
| Instantaneous residual score | 5.0 | 66.1 | 41.2 |
| Constant threshold (nonconformal) | 7.1 | 71.5 | 45.0 |
| Full action-conditioned verifier | 4.8 | 77.9 | 47.6 |

Repair rules branch from identical first-trigger snapshots. Rescue measures the fraction of failed reference continuations that become successes after one repair; harm measures the fraction of successful reference continuations that become failures. Perturbed success comes from closed-loop execution with repeat interventions enabled, not from subtracting the two one-shot proportions.

| Rewrite config (selected from Table 6, nominal delay 3 steps) | Rescue (%) | Harm (%) | Switch jump | Perturbed success (%) |
|---|---:|---:|---:|---:|
| Unconstrained generation, then discard prefix | 10.1 | 8.9 | 0.284 | 39.8 |
| Hard prefix, no suffix guidance | 13.2 | 6.8 | 0.171 | 42.4 |
| RTC prefix inpainting | 13.7 | 4.1 | 0.091 | 45.6 |
| Fixed retention weight | 12.8 | 3.7 | 0.104 | 46.0 |
| Shuffled exceedance pairing | 14.4 | 3.6 | 0.103 | 44.3 |
| Adaptive retention weight | 16.9 | 2.8 | 0.072 | 47.6 |

### Key Findings

- The full verifier improves timely recall by 29.3 and 40.0 percentage points over the observation-only and action-shuffled predictors, respectively. In Appendix I, across 2,572 candidate pairs, 79.5% favor the correct prediction–observation assignment over the crossed assignment. This supports action conditioning at inference time but does not separate the effects of action tokens and action-derived proprioception.
- In the retrained and recalibrated memory ablation, the dual-path bank reduces completed-subgoal regressions per episode from 1.34 to 0.18 (Table S11). A regression is a previously completed subgoal that becomes unsatisfied after repair and stays unsatisfied at episode end. Reading the full bank through the policy accounts for most of the progress retention.
- On fixed-trigger snapshots, adaptive guidance combines higher rescue with lower harm at nominal latency. But increasing the delay from 3 to 10 steps cuts its perturbed success from 47.6% to 31.4% (Table S6). Detecting a deviation does not mean there is enough time left to repair it.

## Highlights & Insights

- Asking whether the observed change is what this particular command should have caused is more specific than asking whether the scene looks unusual. An independent signal is valuable precisely when the policy is confident at dispatch but the observed outcome does not match the command.
- The paper audits detection timing and rewriting separately: detectors see the same trajectories, then rewriters branch from the same alarm snapshot. This distinguishes choosing a useful time to intervene from making good use of an intervention without inferring both from final success alone.
- Calibrating the first trigger to an episode error budget and using exceedance to set repair strength are fundamentally different decisions. The former has a statistical bound with stated assumptions; the latter is an empirical rule testable against fixed weights and shuffled pairing.

## Limitations & Future Work

- Evidence is limited to RoboCasa365 simulation and a finite set of perturbations. Changes to cameras, control periods, or task distributions do not inherit the original guarantee. A next step is to collect non-intervening trajectories under a new benign task distribution, re-estimate episode false alarms and deployment latency, and then evaluate on hardware.
- On an A100, the monitor's per-step p95 is 16.4 ms, below the 100 ms control period. Policy-call p50/p95 with concurrent monitoring is 286/338 ms; the tail already exceeds the nominal 3-step budget (Table S20). Actual delay jitter should be measured against the recovery window rather than treating nominal delay as a hard real-time guarantee.
- In a blinded audit of 140 residual failures, missed or late alarms account for 31.4%, unrecoverable states for 23.6%, and occlusion or contact ambiguity for 18.6%. Better observations and prediction would address only part of the problem: even a timely alarm cannot make the same policy produce a feasible repair.

## Related Work & Insights

- **vs Foresight**: Both use action-conditioned latent prediction for failure detection. CheckVLA connects that signal to rewriting a deployable suffix inside the chunk rather than treating detection itself as recovery.
- **vs Real-Time Chunking (RTC)**: RTC emphasizes prefix continuity during asynchronous transitions. CheckVLA adds deviation-triggered timing and risk-graded suffix guidance. The paper compares inpainting rules under a fixed trigger and reports RTC's native end-to-end schedule separately; the two comparisons answer different questions.

## Rating

- Novelty: 4/5. The main contribution is a system design that combines action-conditioned verification, first-alarm calibration, and suffix deployment in one execution loop.
- Experimental Thoroughness: 4/5. Call matching, negative detector controls, and paired repair tests are useful, but there is no hardware validation.
- Writing Quality: 4/5. The paper distinguishes the first-trigger guarantee from empirical repair outcomes and spells out overrun behavior and metric definitions.
- Value: 4/5. The execution layer regains feedback without turning the entire VLA into a per-step replanner.
