---
title: >-
  [Paper Note] SPARE: Learning Safety-Aware Shared Control of Quadrotors
description: >-
  [AAAI 2027][Autonomous Driving][Shared Control] SPARE preserves operator commands as a reference for collision avoidance assistance, reaching 88.0% success across 600 paired simulation trials.
tags:
  - AAAI 2027
  - Autonomous Driving
  - Shared Control
  - Simulated Collision Avoidance
  - Residual Learning
content_hash: d984bf661c26d837
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/robotics/spare_learning_safety-aware_shared_control_of_quadrotors/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/robotics/spare_learning_safety-aware_shared_control_of_quadrotors/) for clean math rendering, diagrams, and cross-venue search.

# SPARE: Learning Safety-Aware Shared Control of Quadrotors

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.11025](https://arxiv.org/abs/2612.11025)  
**Area**: Robotics  
**Keywords**: quadrotors, shared control, simulated collision avoidance, residual learning  
**Web**: [https://en.papernotes.org/AAAI2027/robotics/spare_learning_safety-aware_shared_control_of_quadrotors/](https://en.papernotes.org/AAAI2027/robotics/spare_learning_safety-aware_shared_control_of_quadrotors/)  

## TL;DR

SPARE retains the operator's velocity command as the reference for a risk-aware residual assistance policy in simulated quadrotor teleoperation; the full system reached 88.0% success across 600 paired trials.

## Background & Motivation

In a civilian teleoperation simulation, the operator specifies the desired motion but must also monitor nearby obstacles. Direct execution follows the command faithfully but offers no help with local collision risk.
A safeguard alone has a different drawback: preventing the vehicle from moving closer to an obstacle at one instant does not resolve a conflict that persists across several commands. In the benchmark, repeated stops can turn a collision into a timeout.

Some shared control methods infer a task goal first and then assist the operator in reaching it. Here the reference is an ongoing stream of velocity commands, which may change at any point and need not imply an identifiable destination.
**Core idea**: Keep the current operator command as the reference and assess the risks of the original and corrected commands separately during training, without taking over the task goal.

## Method

### Overall Architecture

The inputs are the current velocity command, local observations, and the vehicle's motion state. Residual assistance produces a corrected simulated velocity command; a post-policy guard can provide a final safety layer at inference time.
During training, paired risk assessment and risk-gated training shape that assistance. Neither the risk assessment nor the value branch is needed to produce the policy output at inference time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Current command and local observations"] --> A["Residual assistance"]
    A -->|Training only| B["Paired risk assessment"]
    I -->|Training only: original command and observations| B
    B --> C["Risk-gated training"]
    C -.->|Policy update| A
    A -->|Inference| D["Post-policy guard"]
    D --> E["Simulated execution command"]
```

### Key Designs

**1. Residual assistance: keeping the operator command as the reference**

SPARE learns a local correction to the operator's current velocity command. Its inference output is an assisted velocity command, not a waypoint or global route.
This representation makes a near-zero correction correspond to little or no intervention and lets deviation from the original command be measured separately. The direct prediction baseline also sees the operator command, but predicts the full velocity without building that reference into the action representation.

Random sampling during training supports exploration, but a sampled deviation need not reflect the policy's preferred level of intervention. The paper measures systematic deviation using the mode of the action distribution and uses the mode as the policy recommendation at inference time. This separates transient exploration from the correction the policy learns to favor.

**2. Paired risk assessment: separating the change due to assistance from the danger that remains**

The original and corrected commands are compared at the same instant under the same observations, so both are assessed against the same obstacles and vehicle state. Direction-dependent risk indicates whether a candidate command could worsen the local conflict. State-dependent risk reflects proximity exposure and existing motion, neither of which vanishes as soon as the command changes.

This distinction prevents two errors: attributing danger already present in the state to one particular command, and treating a command as safe merely because it is less risky than the original. The former calls for a like-for-like comparison; the latter calls for an assessment of the danger left after correction.

**3. Risk-gated training: separating execution outcomes from intervention magnitude**

The interaction reward evaluates what happened in simulation: it considers whether the requested motion was realized, discourages corrections that increase risk, and accounts for danger that remains after the correction.
A separate actor-only constraint considers how far the mode deviates from the original command. It penalizes deviation more strongly for lower-risk operator commands and allows more intervention when the original command is riskier.

The two signals have distinct roles. The interaction reward can register the safety benefit of a sampled correction but does not directly set how far the policy normally deviates. The modal constraint can limit systematic intervention but cannot replace feedback about simulated outcomes. Its strength depends on the original command's risk, not on the risk attributed to the policy's own output.

**4. Post-policy guard: separating emergency intervention from continuous assistance**

The post-policy guard is not used in training and does not provide sustained directional corrections. It serves only as a final layer for near-obstacle emergencies at inference time. Testing with and without it helps distinguish the contribution of the learned policy from that of the additional protection.

The guard alone did not come close to the full system's completion rate, while the policy without the guard still collided. Together those findings explain the division of responsibilities better than the full system's success rate alone. The paper does not establish a collision-free guarantee.

### Loss & Training

The authors use proximal policy optimization (PPO) in Isaac Sim. Synthetic operator commands do not change in response to obstacle positions, exposing conflicts a human might avoid in advance. The curriculum moves from simpler environments to denser ones with more sustained conflicts.
This setup supports repeatable comparisons, but synthetic inputs cover only one distribution of operator behaviors and cannot replace a human-in-the-loop simulation study. This note covers only civilian simulation, the division of control between human and machine, and aggregate findings; it omits control implementation and parameters.

## Key Experimental Results

### Main Results

The Gazebo benchmark uses 600 paired trial conditions across 60 unseen maps and 10 held-out command streams per map. The endpoint is used for scoring and is not given to the methods. Each condition is run twice, with one result retained under a success-first rule (§4.1 and Appendix F.1).

Success rate (SR) is the fraction of trials completed without collision or timeout. Collision-risk rate (CRR) is the fraction of execution time with the nearest obstacle less than 1 m away, not the fraction of trials with a collision. Trajectory coverage rate (TCR) is the fraction of command-induced reference points closer than a given tolerance to the executed trajectory; failed and timed-out trials are included, and matching does not require the same timestamp.

| Method (Table 1) | SR (%) ↑ | CRR ↓ | TCR@1 m ↑ | TCR@5 m ↑ |
|---|---:|---:|---:|---:|
| SPARE (full) | 88.0 | 0.216 | 0.23 | 0.67 |
| SPARE (without guard) | 68.3 | 0.257 | 0.28 | 0.65 |
| NavRL† (adapted) | 65.7 | 0.448 | 0.15 | 0.42 |
| CBF (guarded) | 58.8 | 0.560 | 0.14 | 0.41 |
| IPC | 41.8 | 0.493 | 0.05 | 0.29 |
| Guarded execution | 18.5 | 0.751 | 0.10 | 0.42 |
| Direct execution | 17.7 | 0.752 | 0.10 | 0.42 |

Across 600 paired Gazebo trials, SPARE's success rate rose from 68.3% without the post-policy guard to 88.0% with it. The guarded CBF baseline had no collisions but timed out 247 times; full SPARE had 22 collisions and 50 timeouts. Completion, collisions, and stalling therefore warrant separate readings.

### Ablation Study

Table 2 reports mean ± standard deviation across 5 training seeds on a shared 200-trial subset. Its full-model mean should not be subtracted directly from the 88.0% in Table 1, which uses a different evaluation protocol.

| Config (Table 2) | SR (%) ↑ | CRR ↓ | TCR@5 m ↑ |
|---|---:|---:|---:|
| Full model | 82.5 ± 7.8 | 0.250 ± 0.048 | 0.683 ± 0.019 |
| Fixed-weight regularizer | 72.8 ± 6.9 | 0.230 ± 0.014 | 0.614 ± 0.008 |
| No regularizer | 64.1 ± 21.3 | 0.258 ± 0.021 | 0.618 ± 0.138 |
| No curriculum | 71.6 ± 6.2 | 0.266 ± 0.026 | 0.481 ± 0.071 |
| No command-following term | 45.9 ± 26.7 | 0.337 ± 0.042 | 0.419 ± 0.012 |
| No risk terms | 58.5 ± 13.5 | 0.325 ± 0.071 | 0.530 ± 0.113 |

### Key Findings

- Fixed-weight regularization yields slightly lower proximity exposure than the full model, but also lower completion and 5 m coverage. An improvement on one metric does not establish better assistance overall.
- Removing the command-following term yields the lowest mean success rate. In this ablation, honoring the requested motion matters for completing the simulated task, not just for perceived control.
- The exploratory human-in-the-loop simulation had 10 participants. The composite score adds perceived control and safety to an effort score reversed by subtracting it from 8. The means for SPARE, guarded CBF, and IPC were 16.30, 14.40, and 10.80 (Table 3). These are subjective ratings, not evidence about collision rates.

## Highlights & Insights

- Comparing original and corrected commands under the same observation reveals whether the intervention increases or decreases estimated risk. Assessing the remaining risk separately prevents relative improvement from masking absolute danger.
- TCR can rank methods differently at different tolerances: full SPARE leads at 5 m, whereas the unguarded version leads at 1 m. Spatial coverage also does not establish temporal alignment.

## Limitations & Future Work

- Holding out maps and command streams does not change the synthetic command generator. The small human-in-the-loop study cannot establish broader operator preferences.
- Selecting the better of two runs does not estimate single-run reliability. Static-obstacle simulation and exploratory ratings do not replace independent validation in dynamic environments or under real sensing conditions.
- Future simulations could predefine single-run scoring and report collisions, timeouts, proximity exposure, and temporal alignment separately to distinguish failure modes.

## Related Work & Insights

- **vs Schaff and Walter's residual shared autonomy**: Both express assistance as a residual. SPARE conditions its intervention constraint on the original command's risk and does not assume the operator has a goal observable by the policy.
- **vs NavRL†**: This is a direct-action baseline adapted for shared control, not a reproduction of the original navigation system. The comparison shows a system-level difference in this simulation, but does not isolate the effect of residual representation because the training signals also differ.

## Rating

- Novelty: 4/5. Paired risk separates fidelity to safer commands from correction of riskier ones.
- Experimental Thoroughness: 4/5. Paired trials and multi-seed ablations complement each other, but the human simulation study is small.
- Writing Quality: 4/5. The paper distinguishes training signals from inference responsibilities and defines its major metrics.
- Value: 4/5. The evaluation informs simulated collision avoidance studies that preserve operator authority.
