---
title: >-
  [Paper Note] RePO-VLA: Recovery-Driven Policy Optimization for Vision-Language-Action Models
description: >-
  [NeurIPS 2026][robotics][vision-language-action] RePO-VLA introduces recovery-aware history-reset slicing and progress-aware semantic value learning to achieve autonomous failure recovery in bimanual manipulation without external failure detectors.
tags:
  - NeurIPS 2026
  - robotics
  - vision-language-action
  - policy optimization
  - failure recovery
  - value function
date: 2026-10-30
content_hash: 7d2e8b4f1c9a3e50
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/repo-vla_recovery-driven_policy_optimization_for_vision-language-action_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/repo-vla_recovery-driven_policy_optimization_for_vision-language-action_models/) for clean math rendering, diagrams, and cross-venue search.

# RePO-VLA: Recovery-Driven Policy Optimization for Vision-Language-Action Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09410](https://arxiv.org/abs/2605.09410)  
**OpenReview**: [https://openreview.net/forum?id=Nux3SaJlm7](https://openreview.net/forum?id=Nux3SaJlm7)  
**Paper**: [https://arxiv.org/abs/2605.09410](https://arxiv.org/abs/2605.09410)  
**Area**: Robotics & Embodied AI  
**Keywords**: Vision-Language-Action Models, Failure Recovery, Policy Optimization, Value Function, Bimanual Manipulation  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/repo-vla_recovery-driven_policy_optimization_for_vision-language-action_models/](https://en.papernotes.org/NeurIPS2026/robotics/repo-vla_recovery-driven_policy_optimization_for_vision-language-action_models/)  

## TL;DR
RePO-VLA introduces a recovery-driven policy optimization framework that eliminates causal confusion via history-reset trajectory slicing, assigns dense progress labels via a self-referential semantic value function, and conditions policy inference on a constant high value ($v=1.0$) to enable autonomous recovery onto the success manifold without external failure detectors.

## Background & Motivation
Vision-Language-Action (VLA) models have demonstrated promising capabilities for general robot control, yet they remain remarkably brittle during long-horizon, contact-rich manipulation tasks. In complex physical interactions such as bimanual coordination, delicate grasping, or pouring, minor perturbations in grasp pose, dynamic contact force anomalies, or millisecond-level desynchronization between arms can cause task execution to rapidly derail. Crucially, such physical disturbances rarely render the task impossible; instead, they project the environment into recoverable adverse states that require targeted corrective actions before nominal execution can resume. However, contemporary VLA training pipelines rely almost exclusively on supervised fine-tuning (SFT) over pristine expert demonstrations, leaving policies devoid of supervisory signals when encountering execution drift and causing them to stall or loop upon minor disturbances.

The fundamental tension underlying this fragility stems from how mixed-quality interaction data is currently handled. While failed rollouts are routinely discarded as useless, their early execution prefixes frequently contain valuable motion priors such as stable reach, spatial alignment, and contact preparation. Conversely, naively training on full recovery demonstrations that contain both a failed prefix and a corrective suffix induces severe causal confusion: sequence-level autoregressive models easily misinterpret the preceding error history as a required trigger for corrective behaviors, failing to react immediately when an adverse state occurs unexpectedly. Furthermore, conventional sparse binary rewards cannot differentiate between productive approaches, transient stagnation, active recovery maneuvers, and irreversible terminal breakdowns.

To bridge this supervisory gap, this paper redefines the roles of success, recovery, and failure trajectories in policy optimization. **Core idea: develop a two-phase RAI+VCR framework that eliminates causal confusion via Trajectory Slicing with History Reset (TSHR) during initial recovery adaptation, assigns dense progress labels across mixed trajectories via a self-referential Progress-Aware Semantic Value Function (PAS-VF), and conditions deployment-time policy rollout on a fixed high value ($v=1.0$) to autonomously pull perturbed executions back to the learned success manifold.**

## Method

### Overall Architecture
RePO-VLA unifies nominal task execution and autonomous failure correction within a single policy architecture, eliminating the need for external recovery planners or heuristic retry mechanisms at test time. The system follows a two-phase training curriculum: Phase I, Recovery-Aware Initialization (RAI), extracts corrective segments from recovery demonstrations and resets their observation history buffers, conditioning recovery skills strictly on the adverse state rather than preceding failure steps; Phase II, Value-Conditioned Refinement (VCR), restores raw rolling observation histories and learns a self-referential Progress-Aware Semantic Value Function (PAS-VF) that aligns spatiotemporal trajectory embeddings with task instructions to assign dense progress labels to mixed-quality rollouts. During deployment, the policy is conditioned on a constant high-value token ($v=1.0$), which acts as a manifold attractor to steer the robot back to nominal progress whenever drift occurs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Inputs<br/>RGB Observation + Instruction + Action History"] --> B["Phase I: Recovery-Aware Initialization RAI<br/>Trajectory Slicing & History Reset TSHR to Prevent Causal Confusion"]
    B --> C["Phase II: Semantic Value Learning PAS-VF<br/>V-JEPA Spatiotemporal Embeddings Aligned with Language Instructions"]
    C --> D["Dense Hindsight Progress Labeling<br/>Success/Recovery v=1.0 / Error Prefix v=0.0 / Failure Decay"]
    D --> E["Value-Conditioned Refinement VCR<br/>Flow-Matching Policy Jointly Tuned with Value Token e_val"]
    E --> F["Deployment Autonomous Recovery<br/>Fixed Target v=1.0 Attractor Steering Back to Success Manifold"]
```

### Key Designs

**1. Trajectory Slicing with History Reset (TSHR): Eliminating Spurious Temporal Triggers in Corrective Actions**
In raw teleoperated or intercepted recovery trajectories, the demonstration inherently begins with an erroneous approach leading to an adverse state, followed by corrective human intervention. When training sequence-conditioned transformer policies on such data with unmodified observation history, self-attention mechanisms frequently bind the corrective actions to specific failure prefixes, mistaking the preceding error as an indispensable precondition for recovery. To solve this issue, RAI introduces Trajectory Slicing with History Reset (TSHR). Given a recovery sequence starting at timestep $t_{rec}$, TSHR discards the pre-failure segment and extracts the pure corrective trajectory $\tau^{\prime}=\{(o_t, a_t)\}_{t=t_{rec}}^T$. At the first frame of the recovery segment, the observation history buffer is explicitly cleared ($H_{t_{rec}}^{reset} = \emptyset$) and refilled incrementally over subsequent timesteps. By stripping away temporal cues of prior failure, the policy learns to map directly from adverse observations (such as an empty gripper, shifted object, or misaligned dual-arm pose) to corrective actions, establishing true state-conditioned recovery.

**2. Progress-Aware Semantic Value Function (PAS-VF): Self-Referential Dense Progress Estimation**
To train value-conditioned policies over mixed-quality datasets, assigning simple binary labels to failed episodes either discards useful approach behaviors or reinforces terminal breakdowns. PAS-VF overcomes this by embedding video trajectories and language instructions into a shared latent manifold $\mathcal{Z}$. The architecture freezes a pretrained V-JEPA spatiotemporal video encoder $E_v$ and language encoder $E_t$, training only lightweight MLP adapters $f_\theta$ and $g_\phi$. On successful demonstrations, adapters are trained with a temporal monotonicity objective:
$$\mathcal{L}_{align}=\mathbb{E}_{\tau\in\mathcal{T}_{succ}}\left[\frac{1}{T_{\tau}}\sum_{t=1}^{T_{\tau}}\left(\text{CosSim}(z_{t}^{v},z^{l})-\frac{t}{T_{\tau}}\right)^{2}\right]$$
For unlabeled or failed trajectories $\tau_{fail}$, progress is measured self-referentially by computing the maximum cosine similarity against a reference cluster $\mathcal{C}_{ref}$ of successful trajectory embeddings:
$$V(\tau_{fail})=\max_{z\in\mathcal{C}_{ref}}\text{CosSim}(z_{\tau_{fail}}^{v},z)$$
This self-referential value estimation avoids manual milestone engineering, accommodates visual redundancy across diverse bimanual configurations, and provides continuous, instruction-grounded progress scores.

**3. Reliability Decay Labeling: Retaining Pre-Failure Kinematic Priors while Suppressing Drift**
To construct a continuous value landscape across heterogeneous data streams, VCR assigns frame-level values $v_t \in [0, 1]$ based on behavioral utility. Successful demonstrations and effective recovery segments receive $v_t = 1.0$. Error-inducing recovery prefixes receive $v_t = 0.0$, teaching the model to distinguish failure-inducing drift from recovery actions even when both share rolling observation histories. For pure failed rollouts, early approaching motions (such as reaching toward target objects) provide valid physical priors, while near-terminal phases lead to irreversible task collapse. RePO-VLA models this via a power-law reliability decay:
$$v_{t}=V(\tau_{fail})\cdot\left(1-\frac{t}{T}\right)^{\alpha},\quad\forall t\in\tau_{fail}$$
with an optimal exponent $\alpha=3.0$. This formulation preserves high-confidence kinematic priors when $t \ll T$, while rapidly attenuating values to zero as the episode nears catastrophic failure, effectively filtering out unstable dynamics.

### Loss & Training
RePO-VLA builds upon the continuous flow-matching foundation policy $\pi_{0.5}$, executed in two distinct stages:

1. **Phase I (RAI) Objective**: Supervised fine-tuning combines expert demonstrations $\mathcal{D}_{expert}$ and reset recovery data $\mathcal{D}_{rec}^{reset}$ balanced by hyperparameter $\lambda$:
$$\mathcal{L}_{SFT}=-\mathbb{E}_{\tau\sim\mathcal{D}_{expert}}\sum_{t}\log\pi(a_{t}|o_{t},H_{t})-\lambda\,\mathbb{E}_{\tau^{\prime}\sim\mathcal{D}_{rec}^{reset}}\sum_{t}\log\pi(a_{t}|o_{t},H_{t}^{reset})$$

2. **Phase II (VCR) Objective**: In VCR, raw observation histories are preserved to match real-world rolling deployment conditions. A scalar value token $\mathbf{e}_{val} = \text{MLP}_{val}(v_t)$ is concatenated with visual, linguistic, and history tokens. The policy optimizes the log-likelihood over the combined dataset $\mathcal{D}_{total} = \mathcal{D}_{succ} \cup \mathcal{D}_{rec}^{raw} \cup \mathcal{D}_{fail}$:
$$\mathcal{L}_{VCR}=-\mathbb{E}_{\tau\sim\mathcal{D}_{total}}\left[\sum_{t=1}^{T_{\tau}}\log\pi_{\theta}(a_{t}|o_{t},H_{t},l,\mathbf{e}_{val}(v_{t}))\right]$$

During deployment, neither PAS-VF nor failure detectors are executed online. The policy operates with a constant prompt $v=1.0$, which biases action generation toward the learned high-value recovery branch whenever the rolling history encounters an unexpected disturbance.

## Key Experimental Results

### Main Results
To systematically benchmark robotic recovery, the authors introduce FRBench, comprising simulation suites (FRBench-Sim across 46 RoboTwin bimanual manipulation tasks) and real-world evaluations (FRBench-Real on dual Dobot X-Trainer arms). Injections systematically perturb critical manipulation phases via premature gripper closing (E1), grasp slipping (E2), grasp position offset (E3), and grasp orientation mismatch (E4).

The following table reports average success rates (%) across 10 representative bimanual tasks in RoboTwin under Clean and Random settings, comparing standard execution against dynamic grasp failure injection:

| Model | Evaluation Split | Standard Nominal Success (%) | Injected Failure Success (%) | Gain over $\pi_{0.5}$ |
|---|---|---|---|---|
| RDT (ICLR 2025) | Clean / Rand. | 22.5 / 8.8 | — / — | — |
| GO-1 (arXiv 2025) | Clean / Rand. | 28.1 / 26.0 | — / — | — |
| $\pi_0$ (RSS 2025) | Clean / Rand. | 33.9 / 12.9 | — / — | — |
| $\pi_{0.5}$ (CoRL 2025) | Clean / Rand. | 27.4 / 33.6 | 15.0 / 15.4 | Baseline |
| RePO-VLA (Phase I) | Clean / Rand. | 44.6 / 44.0 | — / — | +17.2 / +10.4 (Nominal) |
| **RePO-VLA (Full)** | Clean / Rand. | **37.0 / 43.0** (w/ Perturb) | **37.0 / 43.0** | **+22.0 / +27.6** (Recovery) |

On the real-world dual-arm platform across four demanding manipulation tasks (Pour Water, Cook Vegetable, Tidy Desk, Fold Towel), performance under standard conditions and adversarial human perturbations is summarized below:

| Condition | Model | Pour Water | Cook Veg. | Tidy Desk | Fold Towel | Average Success (%) | Gain over $\pi_{0.5}$ |
|---|---|---|---|---|---|---|---|
| Standard (No Perturbation) | $\pi_0$ (RSS 2025) | 40 | 10 | 20 | 40 | 27.5 | +2.5 |
| Standard (No Perturbation) | $\pi_{0.5}$ (CoRL 2025) | 30 | 10 | 20 | 40 | 25.0 | Baseline |
| Standard (No Perturbation) | RePO-VLA Phase I | 60 | 30 | 40 | 40 | 42.5 | +17.5 |
| Standard (No Perturbation) | RePO-VLA Full (1x) | 50 | 40 | 40 | 30 | 40.0 | +15.0 |
| Adversarial (With Perturbation) | $\pi_0$ (RSS 2025) | 20 | 0 | 10 | 20 | 12.5 | -7.5 |
| Adversarial (With Perturbation) | $\pi_{0.5}$ (CoRL 2025) | 20 | 10 | 30 | 20 | 20.0 | Baseline |
| Adversarial (With Perturbation) | RePO-VLA Phase I | 60 | 30 | 40 | 20 | 37.5 | +17.5 |
| Adversarial (With Perturbation) | **RePO-VLA Full (1x)** | 30 | 30 | 30 | 30 | **30.0** | **+10.0** |

In the recovery-data scaling study on real-world Pour Water and Fold Towel tasks, increasing teleoperated recovery density from 1x to 4x significantly amplified performance: average adversarial recovery jumped from 30.0% to 75.0% (80% on Pour Water, 70% on Fold Towel), yielding a +55.0% gain over $\pi_{0.5}$ and surpassing Phase I imitation.

### Ablation Study
Ablations on the real-world robotic setup isolate the impact of history reset, value guidance conditioning, and the decay exponent $\alpha$:

| Configuration / Variant | Adversarial Recovery Performance | Key Mechanism & Empirical Observation |
|---|---|---|
| **RePO-VLA Full ($\alpha=3.0, v=1.0$)** | **Best Performance (Optimal Recovery)** | Combines TSHR de-biasing, PAS-VF progress modeling, and power-law decay |
| w/o History Reset (Raw Recovery w/ History) | Substantial Drop (>25% degradation) | Preserved error history induces causal confusion, hindering prompt recovery |
| Heuristic Retry Baseline | Inferior to Value Guidance | Mechanical retries lack continuous manifold guidance and repeat failure loops |
| Decay Parameter $\alpha = 1.0$ (Linear Decay) | Degraded Recovery | Under-penalizes late failure steps, leading the policy to imitate fatal drift |
| Decay Parameter $\alpha = 10.0$ (Aggressive Decay) | Degraded Recovery | Prematurely zeroes out values, discarding useful pre-contact approach priors |
| Deployment without Value Guidance | Significant Degradation | Disabling $v=1.0$ removes the attractor bias toward high-value recovery branches |

### Key Findings
- **History reset is essential to prevent causal confusion**: SFT on raw recovery demonstrations causes transformer policies to memorize failure prefixes as mandatory execution triggers; TSHR forces corrective actions to depend purely on adverse physical states.
- **Failed rollouts contain salvageable kinematic value**: Setting reliability decay to $\alpha=3.0$ optimally preserves valid approaching motions while aggressively penalizing terminal instability, proving that failures can serve as dense training signals.
- **Recovery exhibits clear data density scaling**: While 1x recovery data yields a noisy value landscape, scaling recovery demonstrations to 4x increases adversarial success to 75.0%, highlighting that dense coverage of perturbation neighborhoods is key to generalized recovery.

## Highlights & Insights
- **Turning failed executions into structured assets**: RePO-VLA moves beyond the traditional success-only imitation paradigm by decomposing failed rollouts into useful kinematic prefixes and penalized terminal drift via self-referential value learning.
- **Detector-free autonomous recovery**: Instead of chaining fragile visual failure detectors or external retry heuristics, fixing $v=1.0$ at test time naturally pulls the policy toward the success manifold via learned flow conditioning.
- **Standardized perturbation evaluation via FRBench**: The formalization of four low-level perturbation categories (E1–E4) provides a rigorous, reproducible benchmark for measuring closed-loop embodied robustness.

## Limitations & Future Work
- **Reliance on perturbation taxonomy coverage**: Corrective capabilities depend on the diversity of errors encountered during data collection; zero-shot recovery from unmodeled physical failures (e.g., fluid spills or extreme deformations) remains challenging.
- **Costly teleoperated recovery data collection**: While simulated injections are scalable, high-fidelity real-world recovery requires labor-intensive teleoperation to capture delicate contact dynamics and friction changes.
- **Simulation physics boundaries**: FRBench-Sim currently focuses on rigid-body and articulated objects, lacking simulation support for complex fluids or highly deformable materials.

## Related Work & Insights
- **vs SFT-based VLA Models ($\pi_0$, $\pi_{0.5}$, OpenVLA)**: Standard VLAs perform open-loop imitation and fail catastrophically under execution drift; RePO-VLA embeds recovery actions directly into the policy distribution for autonomous error correction.
- **vs High-Level LLM/VLM Replanners (ReplanVLM, REPLAN, RACER)**: High-level replanners operate on slow discrete semantic sub-goals and cannot handle fine-grained low-level contact disturbances; RePO-VLA performs reactive, millisecond-level trajectory adjustments.
- **vs Reinforcement Learning Fine-Tuning (RLPD, ConRFT, $\pi_{RL}$)**: RL approaches rely on sparse reward feedback and suffer from sample inefficiency in high-dimensional dual-arm spaces; RePO-VLA leverages dense semantic value guidance to achieve efficient, stable policy refinement.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ An elegant framework combining history-reset trajectory slicing and self-referential semantic value learning to resolve causal confusion and failure utilization in VLAs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across 46 simulated bimanual tasks and 4 challenging real-world dual-arm settings, supported by comprehensive ablations and data scaling trends.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear mathematical formulation, insightful problem definition, and well-structured empirical analysis.
- Value: ⭐⭐⭐⭐⭐ Directly addresses the core bottleneck of policy brittleness in long-horizon robotic manipulation, offering a practical blueprint for reliable embodied deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] OGPO: Offline Goal-conditioned Policy Optimization for Recoverable Vision-Language-Action Models](https://en.papernotes.org/NeurIPS2026/robotics/ogpo_offline_goal_conditioned_policy_optimization_for_recoverable_vision_l/)
- [\[CVPR 2026\] SRPO: Self-Referential Policy Optimization for Vision-Language-Action Models](../../CVPR2026/robotics/srpo_self-referential_policy_optimization_for_vision-language-action_models.md)
- [\[ICLR 2026\] WMPO: World Model-based Policy Optimization for Vision-Language-Action Models](../../ICLR2026/robotics/wmpo_world_model-based_policy_optimization_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] CofactVLA: Deconfounding Vision-Language-Action Models via Counterfactual Intervention](https://en.papernotes.org/NeurIPS2026/robotics/cofactvla_deconfounding_vision-language-action_models_via_counterfactual_interve/)
- [\[NeurIPS 2026\] Continually Evolving Skill Knowledge in Vision Language Action Model](continually_evolving_skill_knowledge_in_vision_language_action_model.md)

</div>

<!-- RELATED:END -->
