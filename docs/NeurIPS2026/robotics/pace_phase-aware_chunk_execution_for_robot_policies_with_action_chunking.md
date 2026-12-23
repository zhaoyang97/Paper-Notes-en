---
title: >-
  [Paper Note] PACE: Phase-Aware Chunk Execution for Robot Policies with Action Chunking
description: >-
  [NeurIPS 2026][Robotics & Embodied AI][Action Chunking] A training-free test-time execution rule that adaptively selects execution horizons from kinematic speed valleys in predicted chunks, significantly outperforming fixed horizons across 50 RoboTwin2.0 tasks and real ALOHA/Franka robots.
tags:
  - NeurIPS 2026
  - Robotics & Embodied AI
  - Action Chunking
  - Execution Horizon
  - Imitation Learning
date: 2026-10-31
content_hash: 4c90e3d2427a1795
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/pace_phase-aware_chunk_execution_for_robot_policies_with_action_chunking/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/pace_phase-aware_chunk_execution_for_robot_policies_with_action_chunking/) for clean math rendering, diagrams, and cross-venue search.

# PACE: Phase-Aware Chunk Execution for Robot Policies with Action Chunking

**Conference**: NeurIPS 2026  
**arXiv**: [2606.00537](https://arxiv.org/abs/2606.00537)  
**OpenReview**: [https://openreview.net/forum?id=mjYg599A94](https://openreview.net/forum?id=mjYg599A94)  
**Area**: Robotics & Embodied AI  
**Keywords**: Action Chunking, Execution Horizon, Kinematic Speed Profile, Phase-Aware Replanning, Embodied AI  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/pace_phase-aware_chunk_execution_for_robot_policies_with_action_chunking/](https://en.papernotes.org/NeurIPS2026/robotics/pace_phase-aware_chunk_execution_for_robot_policies_with_action_chunking/)  

## TL;DR
PACE introduces a training-free test-time execution method that identifies manipulation phase transitions from low-speed valleys in the predicted action chunk's kinematic profile, dynamically selecting execution horizons to consistently surpass fixed-horizon baselines on RoboTwin2.0 and real ALOHA/Franka robots.

## Background & Motivation
Recent advances in vision-language-action (VLA) models and diffusion-based robot policies have primarily stemmed from training-side scaling: larger model architectures, extensive multi-task demonstration datasets, and generalized multimodal pretraining have steadily improved trajectory prediction fidelity. To ensure smooth local joint transitions and continuous temporal control during physical rollout, current policies widely adopt action chunking, where each model query predicts a sequence of future actions rather than a single next step. However, while an action chunk establishes the prediction horizon $L$, it leaves open a critical inference-time decision: how many actions from the predicted chunk should the robot execute before acquiring a fresh observation and querying the policy again, designated as the execution horizon $h_i$.

In practical deployment, the execution horizon is almost universally fixed to a static constant $H$ across all tasks and rollouts. Such a fixed-horizon execution rule commits to the same replanning interval regardless of whether the predicted chunk describes a smooth free-space transit or traverses contact-critical sub-stages like grasping, physical contact, or handover. Choosing a small constant $H$ queries the policy frequently, which introduces timely sensory feedback but frequently interrupts coherent local open-loop motion. Conversely, choosing a large constant $H$ preserves continuous trajectory execution but severely delays error correction during delicate contact phases. Sweeping $H$ reveals that the success rate landscape is strongly non-monotonic and highly task-dependent, meaning no single fixed horizon serves as a reliable deployment standard.

The foundational insight of this work is that physical manipulation trajectories inherently exhibit a multi-phase kinematic structure: continuous motions are composed of locally coherent segments separated by deceleration phases corresponding to contact preparation, alignment, or object release. Crucially, imitation-trained policies preserve these decelerations as low-speed valleys within the predicted action chunks. **Core idea: without retraining or modifying policy internals, PACE analyzes the smoothed kinematic speed profile of the predicted action chunk at test time, using pronounced low-speed valleys as natural replanning boundaries to execute coherent segments while refreshing observations right before transition phases.**

## Method

### Overall Architecture
During inference, the robot policy alternates between open-loop action chunk execution and closed-loop sensory replanning. At the $i$-th query, the policy receives the current environmental observation $o_{\tau_i}$ and natural language instruction $\ell$, outputting an action chunk of prediction horizon $L$: $\mathbf{A}_i = \pi_\theta(o_{\tau_i}, \ell) \in \mathbb{R}^{L \times d_a}$. PACE formulates a deterministic, training-free selection mapping $h_i = g(\mathbf{A}_i) \in \{1, \dots, H_{\max}\}$ that inspects the predicted action chunk itself to select the executed prefix length $h_i$.

The robot executes the selected prefix actions $(a_{i,1}, \dots, a_{i,h_i})$, discards the remaining suffix actions, and re-queries the policy from a newly acquired observation at timestep $\tau_{i+1} = \tau_i + h_i$. PACE operates as a plug-and-play execution wrapper that requires no internal attention activations, confidence scores, or auxiliary network heads.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Observation and Instruction<br/>Policy Predicts Future Action Chunk"] --> B["Kinematic Speed Profile Extraction and Smoothing<br/>Compute Joint Velocities and Filter High-Frequency Jitter"]
    B --> C["Prominence-Scored Low-Speed Valley Filtering<br/>Enforce Minimum Temporal Spacing and Relative Deceleration"]
    C --> D["Multi-Arm Boundary Pooling and Adaptive Truncation<br/>Take Earliest Valid Phase Boundary Across Executed Arms"]
    D -->|Discard Unexecuted Suffix and Acquire Observation| E["Execute Selected Prefix Actions and Trigger Replanning"]
```

### Key Designs

**1. Kinematic Speed Profile Extraction and Smoothing: Transforming Action Sequences into Phase Representations**

A fixed execution rule remains blind to the underlying physical motion semantics of the robot arms. During physical manipulation, an arm naturally slows down its joint velocities when preparing for contact, aligning parts, or releasing held objects. To capture this structure, PACE maps the predicted action chunk $\mathbf{A}_i$ for each executed arm group $b \in \mathcal{B}$ into a one-dimensional speed sequence $\mathbf{v}_i^b = \psi_b(\mathbf{A}_i) = (v_{i,1}^b, \dots, v_{i,L-1}^b)$ via consecutive action differencing. Because imitation-trained policies inevitably exhibit high-frequency velocity jitter, detecting raw local minima would generate spurious low-speed triggers, leading to over-frequent replanning and jerky motions.

To mitigate this, PACE applies a smoothing operator $\mathcal{S}$ to produce a smoothed kinematic speed profile $\tilde{\mathbf{v}}_i^b = \mathcal{S}(\mathbf{v}_i^b)$. While both Cartesian and joint-space speed profiles yield comparable gains after smoothing, joint-space profiles avoid computing forward kinematics (FK) at every policy query and match the native action space of the policy, making joint-space velocity the default choice.

**2. Prominence-Scored Low-Speed Valley Filtering: Distinguishing Semantic Transitions from Creep Noise**

Detecting local minima alone fails to separate true functional phase boundaries from minor oscillations during sustained low-speed motions. To extract semantically valid replanning points, PACE first identifies candidate valleys $\mathcal{V}_i^b \subseteq \{1, \dots, H_{\max}\}$ from the smoothed speed profile $\tilde{\mathbf{v}}_i^b$ subject to a minimum temporal separation constraint $d_{\min}$ (default $d_{\min}=10$), preventing clustered or redundant replanning triggers.

Next, PACE computes a prominence score $\Phi_i^b(r)$ for each candidate valley $r \in \mathcal{V}_i^b$, quantifying the relative deceleration drop of the valley compared to its surrounding velocity peaks. A candidate valley is accepted as a true phase boundary only if its prominence score meets or exceeds a task-calibrated threshold $\delta_{\mathcal{T}}$:
$$\mathcal{R}_i^b = \left\{ r \in \mathcal{V}_i^b : \Phi_i^b(r) \ge \delta_{\mathcal{T}} \right\}$$
This prominence filtering ensures that replanning is triggered strictly when an arm transitions from high-speed motion into an actual deceleration phase, avoiding false alarms during prolonged low-speed alignment.

**3. Multi-Arm Boundary Pooling and Adaptive Truncation: Cross-Arm Temporal Synchronization and Closed-Loop Refreshing**

In bimanual or multi-arm manipulation (such as handover, re-grasping, or coordinated insertion), individual arms undergo phase transitions at different timesteps. If one arm enters a contact-critical phase while the other is still moving in free space, delaying replanning causes the contacting arm to execute stale open-loop commands, risking forceful collisions. PACE handles multi-arm coordination by pooling accepted candidate boundaries across all active arm groups:
$$\mathcal{R}_i = \bigcup_{b \in \mathcal{B}} \left\{ r \in \mathcal{V}_i^b : \Phi_i^b(r) \ge \delta_{\mathcal{T}} \right\}$$

PACE selects the earliest accepted boundary across arms to ensure timely sensory refreshing before any arm crosses a transition phase. When no candidate boundaries exist (such as during uninterrupted long-range transfers), PACE safely falls back to executing a longer prefix up to $H_{\max}$:
$$h_i = \begin{cases} \min \mathcal{R}_i, & \mathcal{R}_i \neq \emptyset \\ H_{\max}, & \mathcal{R}_i = \emptyset \end{cases}$$
The robot executes the selected prefix $(a_{i,1}, \dots, a_{i,h_i})$ and discards the unexecuted suffix. At the next query step, the policy generates an entirely refreshed action chunk from current visual feedback, preventing compounding drift from propagating across phase boundaries.

### Loss & Training
PACE is an entirely training-free test-time algorithm that introduces zero learnable network weights and requires no fine-tuning of the base manipulation policy $\pi_\theta$ (instantiated with $\pi_{0.5}$ checkpoints). The underlying policy is trained via standard imitation learning on sequence-level action targets.

The only task-specific parameter is the prominence acceptance threshold $\delta_{\mathcal{T}}$, which is calibrated offline using only expert demonstration trajectories. By computing the prominence distribution over demonstration speed valleys, PACE sets $\delta_{\mathcal{T}}$ to a fixed percentile $\rho$ (default $\rho = 5\%$). This calibration strictly avoids using evaluation rollouts, success labels, or fixed-horizon grid sweeps.

Furthermore, training with a long prediction horizon $L = H_{\text{train}} = 50$ provides crucial temporal sequence-level regularization: predicting longer action chunks constrains the policy to model extended coherent motion structures, ensuring that the executed prefix retains superior physical fidelity even when suffixes are subsequently discarded.

## Key Experimental Results

### Main Results
Simulation evaluations are conducted on the RoboTwin2.0 benchmark across 50 bimanual manipulation tasks under the `demo_clean` setting. Each task-method pair is evaluated across 3 random seeds with 3 independent 100-episode batches per seed ($3 \times 3 \times 100 = 900$ episodes per task). The 50-task equal-weight mean success rate alongside six representative tasks are summarized below:

| Task / Setting | Fixed H=5 (%) | Fixed H=25 (%) | Fixed H=50 (%) | PACE (Ours) (%) | Gain vs Best Fixed Baseline |
|---|---|---|---|---|---|
| Pick Dual Bottles | 1.8 | 46.2 | 27.6 | **48.2** | +2.0 |
| Grab Roller | 89.9 | 96.2 | 96.2 | **98.6** | +2.4 |
| Place A2B Right | 7.9 | 42.4 | 38.6 | **54.6** | +12.2 |
| Dump Bin Bigbin | 58.7 | 85.1 | 84.3 | **93.0** | +7.9 |
| Put Bottles Dustbin | 0.3 | 79.3 | 70.8 | **88.9** | +9.6 |
| Stack Bowls Two | 96.1 | 86.8 | 66.8 | **95.6** | +8.8 (vs H=25) / 95.6 vs 96.1 |
| **RoboTwin 2.0 (50-Task Mean)** | 48.8 | 57.8 | 53.4 | **64.2** | **+6.4** |

In physical real-robot deployments, PACE was evaluated on bimanual ALOHA using standardized RoboChallenge tasks and on single-arm Franka using an in-lab placement task family:

| Benchmark & Robot | Task Name | Evaluation Metric | Baseline (H=25) | PACE (Ours) | Absolute Gain |
|---|---|---|---|---|---|
| RoboChallenge (ALOHA) | stack_bowls | Partial Score (0-100) | 73.0 | **93.5** | +20.5 |
| RoboChallenge (ALOHA) | stack_bowls | Full Success Rate (%) | 70.0 | **90.0** | +20.0% |
| RoboChallenge (ALOHA) | put_pen_into_pencil_case | Partial Score (0-100) | 37.2 | **51.7** | +14.5 |
| RoboChallenge (ALOHA) | put_pen_into_pencil_case | Full Success Rate (%) | 10.0 | **33.3** | +23.3% |
| In-lab (Franka Single-Arm) | place_object_on_plate | Success Rate / Score (%) | 72.0 | **88.0** | +16.0% |
| **Real-Robot Overall Mean** | **3 Settings Combined** | **Score / Success Rate** | **60.7 / 50.7%** | **77.7 / 70.4%** | **+17.0 / +19.7%** |

### Ablation Study

**1. Phase Profile Representation and Smoothing Ablation (50 RoboTwin2.0 Tasks, 900 Episodes/Config)**

| Configuration | Motion Representation | Smoothing Filter | Success Rate (%) | Gain vs Baseline (H=25) | Avg. Executed Horizon (Steps) |
|---|---|---|---|---|---|
| Baseline (Fixed H=25) | — | — | 57.8 | — | 25.0 |
| Variant A | Cartesian Space | Raw (Unsmoothed) | 62.2 | +4.4 | 11.3 |
| Variant B | Cartesian Space | Smoothed Filter | **64.5** | +6.7 | 19.5 |
| Variant C | Joint Space | Raw (Unsmoothed) | 60.4 | +2.6 | 16.7 |
| **PACE Default** | **Joint Space** | **Smoothed Filter** | 64.2 | +6.4 | 24.3 |

**2. Training Prediction Horizon $H_{\text{train}}$ vs Evaluation Horizon $H_{\text{eval}}$ (6 Representative Tasks)**

| Evaluation Horizon $H_{\text{eval}}$ | Train $H_{\text{train}}=10$ | Train $H_{\text{train}}=20$ | Train $H_{\text{train}}=30$ | Train $H_{\text{train}}=40$ | Train $H_{\text{train}}=50$ | Gain@50 vs Shortest Feasible Train |
|---|---|---|---|---|---|---|
| $H_{\text{eval}} = 10$ | 57.2 | 68.7 | 69.9 | 74.6 | **77.9** | **+20.7%** |
| $H_{\text{eval}} = 20$ | — | 68.7 | 72.6 | 73.8 | **75.3** | **+6.6%** |
| $H_{\text{eval}} = 30$ | — | — | 70.2 | 71.4 | **73.8** | **+3.6%** |
| $H_{\text{eval}} = 40$ | — | — | — | 70.1 | **73.4** | **+3.3%** |
| $H_{\text{eval}} = 50$ | — | — | — | — | **71.4** | +0.0% |

### Key Findings
- **Smoothing is crucial to suppress spurious local valleys**: Raw speed profiles contain high-frequency noise that causes overly frequent replanning (dropping average horizon to 11.3 steps), breaking motion continuity. Smoothing elevates the mean horizon back to ~24 steps while boosting success rates by 2.0~4.0 percentage points.
- **Adaptive replanning timing outperforms matched average query frequency**: In controlled diagnostic tests where a fixed horizon is rounded to match PACE's average execution length, PACE still wins across all six tasks (e.g., +10.6% on Place A2B Right: 54.6% vs 44.0%), proving that the gains stem from aligning replanning with kinematic transitions rather than merely querying the policy more often.
- **Longer training horizons regularize prefix trajectory quality**: Holding the executed prefix length constant during evaluation, training with $H_{\text{train}}=50$ provides substantial improvements (+20.7% at $H_{\text{eval}}=10$), demonstrating that sequence-level supervision teaches the policy structured temporal dynamics.

## Highlights & Insights
- **Grounding test-time replanning in kinematic phase invariants**: PACE exploits the physical principle that contact transitions are accompanied by deceleration, turning black-box action chunk outputs into self-contained phase boundary detectors.
- **Purely training-free and plug-and-play across embodiments**: Operates entirely as a lightweight post-processing step on predicted chunks, adding negligible inference latency and generalizing seamlessly across single-arm and bimanual setups.
- **Transferable design pattern for sequential decision-making**: The concept of monitoring velocity derivatives to dynamically truncate open-loop chunk execution can be extended to navigation trajectories, legged locomotion gait transitions, and autonomous vehicle replanning.

## Limitations & Future Work
- **Bounded by the base policy's distribution**: PACE optimizes when to refresh observations, but cannot synthesize behaviors absent from the policy. In the failed pencil-case insertion rollout, the robot failed because the policy never learned to open the case wide enough before inserting the pen; timely replanning alone could not recover the rollout.
- **Sensitivity limited to deceleration-expressed transitions**: Tasks with non-deceleration phase transitions (e.g., continuous high-speed wiping or constant-velocity circular stirring) provide weaker kinematic valley cues.
- **Future Directions**: Integrating end-effector force/torque feedback for multimodal phase detection, and benchmarking PACE on broader VLA architectures (OpenVLA, SmolVLA) and autoregressive world-action models.

## Related Work & Insights
- **vs Diffusion Policy / ACT**: ACT relies on temporal ensembling of overlapping chunks, while Diffusion Policy executes a fixed prefix; PACE reveals the non-monotonic nature of fixed horizons across tasks and introduces content-aware adaptive truncation.
- **vs AutoHorizon**: AutoHorizon dynamically selects execution horizons by tapping into the internal action self-attention weights of flow-based VLAs, limiting its portability; PACE is completely model-agnostic as it operates strictly on output action trajectories.

## Rating
- Novelty: ⭐⭐⭐⭐☆ [Simple yet physically principled idea of deriving execution horizons directly from action speed profiles]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across 50 simulation tasks and physical ALOHA/Franka setups with diagnostic sweeps]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous problem formulation, transparent ablation designs, and clear failure mode analysis]
- Value: ⭐⭐⭐⭐⭐ [Practical and plug-and-play, offering an immediate deployment upgrade for all action-chunked robot policies]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Time Optimal Execution of Action Chunk Policies Beyond Demonstration Speed](../../ICLR2026/robotics/time_optimal_execution_of_action_chunk_policies_beyond_demonstration_speed.md)
- [\[ICLR 2026\] Real-Time Robot Execution with Masked Action Chunking](../../ICLR2026/robotics/real-time_robot_execution_with_masked_action_chunking.md)
- [\[ECCV 2026\] HiPolicy: Hierarchical Multi-Frequency Action Chunking for Policy Learning](https://en.papernotes.org/ECCV2026/robotics/hipolicy_hierarchical_multi-frequency_action_chunking_for_policy_learning/)
- [\[ECCV 2026\] VLA Knows Its Limits: Adaptive Execution Horizons for Robot Policies](https://en.papernotes.org/ECCV2026/robotics/vla_knows_its_limits_adaptive_execution_horizons_for_robot_policies/)
- [\[NeurIPS 2026\] BEACON: Cross-Domain Co-Training of Generative Robot Policies via Best-Effort Adaptation](https://en.papernotes.org/NeurIPS2026/robotics/beacon_cross-domain_co-training_of_generative_robot_policies_via_best-effort_ada/)

</div>

<!-- RELATED:END -->
