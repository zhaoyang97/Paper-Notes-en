---
title: >-
  [Paper Note] Beyond Visual Saliency: Physical Consistency-Guided Token Compression for Robust Vision-Language-Action Models
description: >-
  [AAAI 2027][Robotics & Embodied AI][Visual token pruning] PCP uses executed-action feedback to retain interaction-relevant patches and reduces LIBERO inference latency while preserving clean success at 30% retention.
tags:
  - AAAI 2027
  - Robotics & Embodied AI
  - Visual token pruning
  - Closed-loop manipulation
  - Physical consistency
content_hash: 92bbfc3c21b7c61e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/robotics/beyond_visual_saliency_physical_consistency-guided_token_compression_for_robust_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/robotics/beyond_visual_saliency_physical_consistency-guided_token_compression_for_robust_/) for clean math rendering, diagrams, and cross-venue search.

# Beyond Visual Saliency: Physical Consistency-Guided Token Compression for Robust Vision-Language-Action Models

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.06518](https://arxiv.org/abs/2612.06518)  
**Area**: Robotics  
**Keywords**: Vision-language-action models, visual token pruning, closed-loop manipulation, physical consistency, observation robustness  
**Web**: [https://en.papernotes.org/AAAI2027/robotics/beyond_visual_saliency_physical_consistency-guided_token_compression_for_robust_/](https://en.papernotes.org/AAAI2027/robotics/beyond_visual_saliency_physical_consistency-guided_token_compression_for_robust_/)  

## TL;DR

PCP selects visual tokens using the image projection of the last executed action, spatiotemporal change, and instruction semantics; on LIBERO it achieves 97.2% clean success at 30% visual-token retention while reducing inference latency from 121.42 ms to 80.41 ms.

## Background & Motivation

A vision-language-action (VLA) model repeatedly reads camera observations and an instruction, predicts a control action, and makes its next decision from the observation after execution. Dense visual tokens increase the computation at each step. Pruning methods adapted from vision-language models, such as FastV, mainly score tokens using perceptual signals such as attention. These scores indicate what the model is attending to, but not which local details it cannot afford to lose for the next physical interaction.

When placing a bowl on a plate, both the conspicuous body of the bowl and the less prominent plate rim can matter, but for different parts of the motion. Image shift or occlusion can move the semantic response. If the policy predicts from a pruned observation, any resulting error can carry over through execution to the next observation. The last executed action does not specify what to do next, but it does provide a local direction before pruning that can be checked against recent visual change. **Core Idea: Define physical consistency as local agreement among semantics, image evolution, and the previous action direction, then use it to rank tokens and reallocate a fixed quota when the directions disagree.**

## Method

### Overall Architecture

At inference time, Physical Consistency Pruning (PCP) sits between visual encoding and the original VLA backbone. It builds Action-Conditioned Priors, ranks patches on the image grid with Multi-Order Covariance Interaction, and uses the Fixed-Budget Action Safeguard to select the retained set. The unchanged policy predicts the current action after pruning; only an executed action serves as directional feedback for the next step. Physical consistency is a perceptual proxy here, not a model of contact dynamics or a predictor of action outcomes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Visual tokens, instruction,<br/>and last executed action"] --> B["Action-Conditioned Priors"]
    B --> C["Multi-Order Covariance Interaction"]
    B --> D["Fixed-Budget Action Safeguard"]
    C --> D
    D --> E["Retained tokens<br/>to original VLA policy"]
    E --> F["Current action prediction"]
```

### Key Designs

**1. Action-Conditioned Priors: Put three cues on the same image grid**

The semantic prior measures patch relevance to the instruction. PCP takes the inner product of normalized visual and instruction features, applies a sigmoid, and min–max normalizes over the patch grid. The spatiotemporal prior measures the norm of the feature difference between consecutive observations at each grid location. It smooths each difference map with a $3\times3$ Gaussian, then averages over the recent window and normalizes. This does not track objects or estimate optical flow: smoothing and averaging suppress isolated changes so that persistent activity can be checked against other cues. Constant maps normalize to a neutral $1/2$, and the first step uses a neutral spatiotemporal prior because there is no previous observation.

The action prior measures agreement between the direction from the spatiotemporal anchor to each patch and the image projection of the last executed translational command. The anchor is the center of the dominant response region, with a weighted-center fallback. Projection uses a calibrated local image Jacobian, updated from the camera geometry and reference state for a moving camera. PCP clips the regularized inner product of the two directions to $[-1,1]$ and maps it linearly to $[0,1]$. The result describes directional preference, not speed or a predicted point of contact. If feedback is missing or the projected motion is too small, PCP sets the action prior to $1/2$ and disables the safeguard.

**2. Multi-Order Covariance Interaction: Reward co-variation and its persistence separately**

Rather than simply adding the three maps, PCP stacks the priors over time at each fixed grid location. First-order correlation measures whether the priors vary together; a second-order covariance measures how stable that relationship is across windows. The first step centers the three columns, computes their sample covariance, and normalizes by their variances. It then averages the semantic–spatiotemporal, semantic–action, and spatiotemporal–action correlations to obtain $\rho_i$. Centering prevents a consistently bright patch from earning an agreement bonus just for its high response. Variance normalization reduces the influence of a cue whose numerical values fluctuate more widely.

For the second-order term, PCP flattens each window's raw $3\times3$ covariance matrix into a nine-dimensional vector. It keeps up to $T$ vectors in a first-in, first-out history and computes their covariance once at least three valid vectors are available. The paper symmetrizes that matrix and floors its eigenvalues; the trace measures total dispersion in the recent covariance structure. One minus the normalized dispersion yields the stability score $r_i$. With $\bar{s}_i$ the current mean of the three priors, the ranking score is:

$$
I_i = \bar{s}_i\bigl(1+\max(\rho_i,0)\bigr)(1+r_i).
$$

A stable but inactive patch does not rank highly on low dispersion alone. When the history contains fewer than $T$ observations, PCP uses only the current mean; the second-order term also requires its separate minimum of valid vectors. The history refers to a fixed image-grid location, not the same point in three-dimensional space, so the method assumes approximate alignment over a short window. The paper reports $O(NT)$ scoring complexity, linear in the patch count $N$ for a fixed window.

**3. Fixed-Budget Action Safeguard: Replace tokens without increasing the budget**

PCP measures the angle between the projected action direction and the displacement from the spatiotemporal anchor to the semantic anchor. If a direction is undefined or the angle falls below the threshold, PCP takes the top $K$ patches by the fused score. If both directions are valid and the angle reaches the threshold, it reserves $m$ patches by action prior, then fills the remaining slots by fused score from their complement. Here $K=\lfloor N\alpha\rfloor$, $m=\lceil\eta K\rceil$, $\alpha$ is the retention ratio, and $\eta$ is the action-priority fraction. Excluding already selected patches when filling the budget keeps both branches at exactly $K$ tokens.

The paper sets $\eta=0.3$ and uses an angular threshold of $45^\circ$ for OpenVLA-OFT and $30^\circ$ for DreamVLA. Each backbone shares its threshold across tasks, perturbations, and retention ratios. For multiple views, projection and selection run independently at the same retention ratio; the budget is not redistributed across views. This note follows Eq. (7), where equality triggers the safeguard when both directions are valid; Fig. 2 assigns equality to the other branch.

### A Worked Example

Consider a step midway through bowl placement. If a view has 100 patches and retains 30%, the budget is 30. Recent visual change gives an anchor, and the last action projects to a direction from that anchor. If the instruction response drifts elsewhere and reaches the mismatch threshold, PCP reserves the 9 patches with the highest action prior and selects 21 others by the fused score. If the directions agree and the angle is below the threshold, it selects all 30 by the fused score. These counts illustrate the allocation, not an individual trial from the paper.

## Key Experimental Results

### Main Results

LIBERO uses OpenVLA-OFT. Shift, rotation, color jitter, occlusion, and erasing are applied to both views only at test time; a perturbation is sampled once per episode and held fixed. Perturbed success in the table averages the five conditions. End-to-end latency includes scoring and token selection on one NVIDIA A100. The clean–robust score (CRS) is the harmonic mean of clean success and average perturbed success; Eq. (8) defines it as a supplementary summary, not a substitute for the two underlying rates.

| LIBERO configuration (paper Table 1) | Retention | Clean success (%) | Perturbed success (%) | Latency (ms) | CRS |
|---|---:|---:|---:|---:|---:|
| Unpruned OpenVLA-OFT | 100% | 97.1 | 80.6 | 121.42 | 88.1 |
| PCP | 70% | 98.3 | 84.0 | 97.14 | 90.6 |
| VLA-Cache | 50% | 96.9 | 80.4 | 97.14 | 87.9 |
| PCP | 50% | 97.8 | 83.9 | 89.94 | 90.3 |
| FastV | 30% | 83.8 | 71.6 | 80.81 | 77.2 |
| VLA-ADP | 30% | 95.4 | 78.3 | 89.94 | 86.0 |
| PCP | 30% | 97.2 | 81.2 | 80.41 | 88.5 |

At 50% retention, PCP reaches 83.9% average success across the five LIBERO perturbations, 3.5 percentage points above VLA-Cache at the same budget. At 30% retention it achieves a 1.51× end-to-end speedup. Fig. 8 reports PCP overhead of 1.93–1.96 ms; this does not imply that visual encoding falls in proportion to the retained token count.

### Ablation Study

| LIBERO, 50% retention (paper Table 2) | Clean success (%) | Perturbed success (%) | Latency (ms) |
|---|---:|---:|---:|
| Full PCP | 97.8 | 83.9 | 89.94 |
| No first-order covariance | 96.3 | 82.3 | 89.77 |
| No second-order covariance | 97.0 | 81.6 | 89.82 |
| Neither covariance term | 95.6 | 79.5 | 89.37 |
| No Fixed-Budget Action Safeguard | 96.9 | 83.0 | 89.61 |
| No action feedback | 95.8 | 77.3 | 89.47 |
| Shuffled action | 94.2 | 75.3 | 89.94 |
| Delayed action $a_{t-4}$ | 97.3 | 77.4 | 89.94 |
| Random projection | 94.8 | 75.5 | 89.94 |

### Key Findings

- Removing the second-order term lowers perturbed success by 2.3 percentage points, versus 1.6 points for the first-order term. Shuffling actions leaves latency unchanged but lowers perturbed success to 75.3%. At a fixed budget, whether the feedback matches the observation matters more than simply including an action signal.
- Paper Table 3 compares against Top-$K$ ranked by the mean of the semantic and spatiotemporal priors. At 30% retention, full PCP replaces 34.3% of reference tokens under perturbation and raises success by 10.8 percentage points. The replacement rate is the share of the $K$ reference tokens missing from the new set; on its own it does not show that the changes help.
- CALVIN ABC-D uses DreamVLA. At 50% retention, the authors report a difference of at most 0.02 in average completed sequence length from the unpruned policy for each of the five perturbations, with shift still difficult. Per-length data appear in the unavailable supplement; this note only reports the main-text summary and Fig. 3.
- On a dual-arm platform with π0.5, average success rises from 32.0% to 36.0% over three basic tasks with 25 trials per task. Paper Table 4(a) reports PCP latencies of 81.5, 83.7, and 83.3 ms versus 120.6, 123.1, and 125.2 ms without pruning. Bread-Long uses 20 trials per perturbation: average success rises from 45.0% to 54.0%, with rotation tied at 45.0%. This does not establish robustness across other hardware or settings.

## Highlights & Insights

- Separating strong response, co-variation, and the stability of co-variation explains why a brief spike and persistent support from several cues should not earn the same ranking.
- Reserving some tokens for the action direction only when necessary suits closed-loop control better than imposing a hard action constraint at every step. When motion is absent, direction is undefined, or cues already agree, there is no need to override the other evidence.
- Reporting task success, retained-set changes, and end-to-end latency together distinguishes useful control improvements from reductions in token count alone.

## Limitations & Future Work

- Fixed-grid history assumes approximate short-term alignment. Calibration error or rapid viewpoint changes can mix unrelated regions into the same statistic. Explicit alignment is a useful comparison, provided its overhead counts toward end-to-end latency.
- Projecting translation alone does not capture interactions dominated by rotation, gripper state, or contact force. The previous action can also have already drifted from the task goal. Independent per-view retention cannot move budget toward a higher-quality view.
- The cache includes only the main paper. Supplementary implementation details and per-length CALVIN results remain unverified. The small number of hardware tasks and trials makes the point estimates no substitute for confidence intervals or independent replication. The text reports 25 trials per basic task, but the 14.0% VLA-ADP tea-bag success rate in Table 4(a) cannot be obtained directly from 25 binary outcomes. The reporting conventions could not be verified, so no trial count is inferred from that figure.

## Related Work & Insights

- **vs FastV**: FastV prunes visual input using attention in a VLM; PCP adds executed-action feedback and a temporal window for closed-loop control, at the cost of requiring calibration and feedback.
- **vs VLA-ADP**: Both use actions for pruning. PCP projects the last executed action onto the patch grid, checks historical agreement among priors, and reserves an explicit quota when directions disagree.
- **vs RobustVLA**: RobustVLA improves policy robustness through post-training. PCP changes which observations contribute to the next prediction without modifying policy weights; the two act at different stages.

## Rating

- Novelty: 4/5. Combining directional feedback, cross-window covariance stability, and a fixed quota addresses a specific manipulation problem.
- Experimental Thoroughness: 4/5. Three backbones, simulation and hardware, and controlled-budget feedback ablations are useful, though hardware coverage is limited.
- Writing Quality: 4/5. Equations and comparisons make the pipeline clear, but the threshold equality case differs between the diagram and text.
- Value: 4/5. The evaluation shows how to assess compression, latency, and closed-loop success together at inference time.
