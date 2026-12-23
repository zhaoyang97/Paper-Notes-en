---
title: >-
  [Paper Note] BeJEPA: A Goal-Conditioned Humanoid Behavior World Model via Unsupervised RL
description: >-
  [ICLR 2027][Robotics & Embodied AI][Humanoid Control] BeJEPA decouples one-step physical dynamics from long-horizon successor features in a shared JEPA latent space via unsupervised RL, reducing 20s global tracking error on AMASS by 61.7% over world-pose BFM-Zero and 58.7% over SONIC with Unitree G1 hardware deployment.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Humanoid Control
  - World Model
  - Unsupervised RL
  - JEPA
date: 2026-12-19
content_hash: 9b5d2218f03a91f9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl/) for clean math rendering, diagrams, and cross-venue search.

# BeJEPA: A Goal-Conditioned Humanoid Behavior World Model via Unsupervised RL

**Conference**: ICLR 2027  
**arXiv**: [2610.23127](https://arxiv.org/abs/2610.23127)  
**OpenReview**: [https://openreview.net/forum?id=0Krw9xEhhn](https://openreview.net/forum?id=0Krw9xEhhn)  
**Paper**: [https://ylyem9x.github.io/BeJEPA-project/](https://ylyem9x.github.io/BeJEPA-project/)  
**Area**: Robotics  
**Keywords**: humanoid whole-body control, behavior world model, unsupervised RL, JEPA, successor features  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl/](https://en.papernotes.org/ICLR2027/robotics/bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl/)  

## TL;DR
BeJEPA introduces a goal-conditioned behavior world model for humanoid control that decouples one-step physical dynamics prediction from long-horizon successor feature prediction in a shared JEPA latent space trained with unsupervised RL, reducing 20-second global body-position error on AMASS by 61.7% over world-pose BFM-Zero and 58.7% over SONIC while enabling disturbance recovery and ground stand-up on a physical Unitree G1.

## Background & Motivation
Humanoid whole-body control (WBC) in world-coordinate tasks requires coordinating body posture with target base position and heading simultaneously. Mainstream motion-imitation controllers such as DeepMimic, ASAP, SONIC, and Humanoid-GPT track reference trajectories in the root frame with high local accuracy, yet once displaced by external disturbances or accumulated drift, they tend to reproduce the posture in place rather than stepping back to the intended world location. Unsupervised reinforcement learning (RL) methods such as Meta Motivo and BFM-Zero infer reusable zero-shot behaviors without trajectory references, but BFM-Zero relies on body-relative features that omit world position and heading; even when retrained with world-pose inputs, learning global alignment online from noisy long-horizon targets remains unstable.

The core tension is that correcting world displacement demands evaluating actions by long-term goal attainment—taking a step temporarily worsens posture matching before reaching the target pose at the right location. During online unsupervised RL, however, early policies cannot yet reach distant goals, so training a single long-horizon temporal-difference (TD) predictor yields noisy and uninformative representation gradients. Conversely, conventional latent dynamics world models such as Dreamer, DINO-WM, and LeWorldModel rely on multi-step imagined rollouts for planning, where one-step prediction errors accumulate rapidly over long-range locomotion horizons.

This paper separates predicting what an action physically changes right now from summarizing where a goal-conditioned policy subsequently goes, while letting both timescales jointly shape a single joint-embedding predictive architecture (JEPA). **Core idea: build a humanoid behavior world model (BeJEPA) composed of a goal-independent one-step Dynamic Predictor and a goal-conditioned long-horizon Successor Predictor in a shared latent space, where Dynamic grounds the representation early via observed physical transitions, Successor organizes it around long-term behavior, and their single-step composition trains the policy without long imagined rollouts while enabling online latent MPC action refinement.**

## Method

### Overall Architecture
BeJEPA controls a 29-actuator Unitree G1 humanoid in a shared 256-dimensional hyperspherical latent space that jointly encodes whole-body kinematics and world-anchored root pose $\rho_t=(x_t,y_t,\sin\psi_t,\cos\psi_t)$. During training, a retargeted human motion dataset $\mathcal{D}_{\text{ref}}$ supplies target states and a conditional motion prior, while online robot interaction fills replay buffer $\mathcal{B}$. Both the one-step Dynamic Predictor and the goal-conditioned Successor Predictor update the shared encoder $E_\phi$, a History Encoder $E_\eta^{\text{obs}}$ distills privileged state embeddings into deployable observations, and the actor $\pi_\theta$ is updated by backpropagating through a single composition of Dynamic and Successor. At inference time, all weights stay frozen: the actor runs directly for closed-loop goal reaching, or pairs with the Dynamic ensemble for short-horizon gradient-based latent MPC to refine time-indexed tracking.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["State s_t, Action a_t & Goal s_g<br/>(Body Kinematics + World Pose ρ_t)"] --> ENC["Shared Latent Space & Successor Goal Value<br/>Spherical E_φ Encoding + Linear Goal Reward"]
    ENC --> SPLIT["Dynamic–Successor Predictor Decomposition<br/>D_ν(z_t, a_t) -> z_{t+1} | S_ξ(z_t, z_g) -> Future Summary"]
    SPLIT --> TRAIN["Staged Joint Representation & Observation Distillation<br/>Decaying λ_D on E_φ + History Encoder E_η^obs"]
    TRAIN --> ACT["Actor π_θ(z̃_t, h_t, z_g)<br/>Backprop via S_ξ(D_ν(z_t, a), z_g) + CPR/AUX Guidance"]
    ACT -->|Goal Reaching: Direct Closed-Loop| OUT["29-DoF Joint Target Commands a_t"]
    ACT -->|Motion Tracking: Online Refinement| MPC["Online Latent MPC Refinement via Dynamic<br/>Optimize Action Residuals δ_k on Latent & Geometric Cost"]
    MPC --> OUT
```

### Key Designs

**1. Shared Latent Space & Successor Goal Value: unifying world placement and posture into a differentiable long-term metric**

To handle both fixed goal reaching and time-indexed motion tracking with one controller, the goal objective must score body configuration and world placement together. BeJEPA maps full states and goal states through a shared encoder $E_\phi$ onto a sphere of radius $\sqrt{d}$, defining the instantaneous goal reward as their inner product $r_g(s)=\langle E_\phi(s), z_g \rangle = d - \frac{1}{2}\|E_\phi(s)-z_g\|_2^2$. Maximizing this linear feature reward is equivalent to minimizing squared Euclidean distance to the target in latent space.

Because instantaneous similarity cannot incentivize stepping away from a target posture to fix a world-position offset, BeJEPA uses normalized successor features to summarize the expected discounted future state embeddings visited by policy $\pi_g$ in a single vector:

$$
S^{\pi_g}(s) = (1-\gamma)\,\mathbb{E}_{\pi_g}\!\left[\sum_{k=0}^{\infty}\gamma^k z_{t+k}\,\middle|\,s_t=s\right], \qquad V_g(s) = \langle S^{\pi_g}(s), z_g \rangle
$$

Linearity of the reward implies that the long-term normalized return is simply the inner product between the successor feature and the goal embedding. This decouples behavioral prediction from goal readout, allowing an action that temporarily increases posture error to score higher whenever its subsequent trajectory moves the humanoid toward the target location and heading.

**2. Dynamic–Successor Predictor Decomposition: replacing long imagined rollouts with one physical step plus one behavioral summary**

Prior unsupervised RL approaches such as merged TD-JEPA or Forward-Backward models learn long-term continuation as a single function of $(z,a,z_g)$, forcing every action to learn its effect through noisy long-horizon TD targets. BeJEPA splits this mapping into a goal-independent Dynamic Predictor $D_\nu(z_t, a_t) \approx z_{t+1}$ for immediate physical consequences and a goal-conditioned Successor Predictor $S_\xi(z_t, z_g) \approx S^{\pi_g}(s_t)$ for state-based policy continuation.

This factorization improves sample reuse from both sides: Dynamic pools observed one-step transitions across all goals, while Successor shares a single continuation estimate across all predecessor state-action pairs landing in the same latent state and trains its vector Bellman target $y_t^S = \operatorname{sg}[(1-\gamma_t)z_t + \gamma_t S_{\bar{\xi}}(z_{t+1}, z_b)]$ directly on observed next states without querying the actor. Composing the two predictors via the Bellman identity yields the action value:

$$
\widehat{Q}_g(z_t, a_t) = \big\langle (1-\gamma)z_t + \gamma S_\xi\!\big(D_\nu(z_t, a_t), z_g\big),\, z_g \big\rangle
$$

Actor gradients flow backward through the frozen Successor and Dynamic networks to the current action: Successor indicates which next-state latent direction improves long-term goal alignment, and Dynamic translates that latent direction into joint-level action adjustments—eliminating recursive multi-step rollouts during policy improvement.

**3. Staged Joint Representation & Observation Distillation: grounding physics first, organizing behavior next, and bridging to hardware**

Updating the shared encoder $E_\phi$ through Successor alone exposes early representation learning to noisy targets from an unskilled policy, whereas updating it through Dynamic alone yields locally predictable features that lack long-range goal geometry. BeJEPA trains $E_\phi$ jointly with both losses while cosine-decaying the Dynamic loss weight $\lambda_D$ from 0.1 (first 30M transitions) to 0.001 (at 100M transitions) and decaying the encoder learning rate from $10^{-5}$ to $10^{-7}$. Gradient diagnostics confirm three distinct phases: Dynamic dominates early ($G_D/G_S=2.63$) to anchor physical coordinates, both gradients align increasingly in the middle stage (cosine similarity rising to 0.226) to build behavioral structure, and Successor dominates late refinement.

To avoid feature collapse and preserve fine manipulation detail, the representation loss adds spherical orthogonality regularization $\mathcal{L}_{\text{orth}}$ and a lightweight wrist readout $H_\zeta^w$ reconstructing root-relative wrist pose and velocity. Because $E_\phi$ consumes privileged simulator kinematics, a separate History Encoder $E_\eta^{\text{obs}}(o_t)$ is distilled via MSE to match $\operatorname{sg}[E_\phi(s_t)]$, allowing the deployed actor and online MPC to run strictly from proprioception, LiDAR/FAST-LIO root-pose estimates, and observation history.

**4. Online Latent MPC Refinement via Dynamic: removing temporal lag and adapting execution priorities at inference**

Optimizing discounted future similarity naturally introduces spatial offset and temporal lag when tracking time-indexed reference trajectories. At inference time, BeJEPA reuses the frozen Dynamic ensemble as a local latent simulator starting from the deployable observation embedding $\hat{z}_0 = \tilde{z}_t$, optimizing bounded action residuals $\delta_k$ ($\|\delta_k\|_\infty \le \epsilon$) around the actor's nominal commands $\bar{a}_k$ over a short horizon $H$:

$$
\mathcal{J}_t(\delta) = \sum_{k=0}^{H-1}\gamma^k\!\left[c_k(\hat{z}_{k+1}) + \lambda_a\|a_k - \bar{a}_k\|_2^2 + \lambda_\Delta\|a_k - a_{k-1}\|_2^2\right]
$$

The stage cost $c_k$ combines latent distance with explicit geometric errors decoded by a detached-latent root-pose readout $H_\zeta^\rho$ and the wrist readout $H_\zeta^w$, while residual and smoothness penalties maintain continuity with the actor. For Root $xy$ priority, causal exponential filtering of observation-prediction latent discrepancies ($b_t$, decayed by $\beta^k$ along the rollout) suppresses persistent world-coordinate drift. Changing cost weights, horizons, and refined joint subsets (full body vs. arms and wrists) lets the same frozen model switch between Balanced, Root $xy$, and Wrist rotation priorities without retraining.

### Loss & Training
- **World Model Objective**: $\mathcal{L}_{\text{world}} = \lambda_D \mathcal{L}_D + \mathcal{L}_S + \mathcal{L}_{\text{repr}}$, combining one-step latent MSE $\mathcal{L}_D$, vector TD loss $\mathcal{L}_S$ with an EMA target network $S_{\bar{\xi}}$ ($\tau=0.005$), spherical orthogonality regularization (weight $10^{-4}$), and wrist pose/velocity reconstruction (weight 0.05).
- **Actor Objective & Prior Regularization**: Dynamic and Successor each use 2 ensemble members, yielding 4 composed value estimates aggregated via pessimistic aggregation $\operatorname{Pess}_\kappa$ ($\kappa=0.25$). The full actor loss adds a conditional motion-prior critic $C$ (CPR, trained with a discriminator over 2,000 retargeted LAFAN and SONIC/Bones clips totaling ~4.78 hours) and a physical-execution penalty critic $A$ (AUX, covering torque, smoothness, joint limits, contact, and foot slippage), each weighted at 0.005 and scaled by the detached magnitude of the goal value.
- **Collection & Goal Relabeling**: Pretraining runs across 4,096 parallel Isaac Sim environments (replay buffer $5.12\times 10^6$, batch size 4,096, $\gamma=0.98$). Half of the environments track 250-step moving references and half pursue fixed world goals up to 3 m translation and $\pi$ heading change (with 30% ground initializations for stand-up recovery). Successor TD uses the stored collection goal $z_b$, whereas actor and critic updates relabel goals with probability 0.8 to form $p_g = 0.20 p_{\text{behavior}} + 0.32 p_{\text{replay}} + 0.48 p_{\text{reference}}$. Deployable actor + History Encoder total 33.08M parameters (121.54M for the core world model).

## Key Experimental Results

### Main Results
Evaluated on 29-DoF Unitree G1 in MuJoCo at 50 Hz over 20-second AMASS and LAFAN segments (retaining large-deviation trajectories rather than filtering them out as failures):

| Method | AMASS $\text{MPJPE}_G\downarrow$ (mm) | AMASS $\text{MPJPE}_L\downarrow$ (mm) | AMASS Root err.$\downarrow$ | AMASS Wrist err.$\downarrow$ | LAFAN $\text{MPJPE}_G\downarrow$ (mm) | LAFAN $\text{MPJPE}_L\downarrow$ (mm) | LAFAN Root err.$\downarrow$ | LAFAN Wrist err.$\downarrow$ |
|------|------|------|------|------|------|------|------|------|
| BFM-Zero (world) | 573.4 | 97.1 | 0.801 | 32.4 | 797.1 | 89.3 | 1.020 | 25.8 |
| SONIC | 531.5 | **49.7** | 0.571 | **15.3** | 887.5 | 77.8 | 0.971 | 23.6 |
| Humanoid-GPT | 832.4 | 115.7 | 1.107 | 27.5 | 1433.1 | 127.9 | 1.720 | 29.7 |
| BeJEPA | 278.0 | 82.3 | 0.377 | 25.9 | 584.5 | 81.9 | 0.716 | 24.3 |
| BeJEPA-MPC (Balanced) | **219.5** | 63.9 | **0.255** | 16.3 | **543.8** | **75.3** | **0.639** | **20.1** |

Note: Root err. is $e_{xy}+0.01 e_{\text{yaw}}$ (m, degrees) and Wrist err. is $e_{\text{pos},L}+0.5 e_{\text{rot},L}$ (cm, degrees). BeJEPA-MPC (Balanced) cuts global $\text{MPJPE}_G$ on AMASS by **61.7%** relative to BFM-Zero (world) and **58.7%** relative to SONIC (and by **31.8%** and **38.7%** on LAFAN), while reducing mean signed tracking lag from 94.8 ms to **21.2 ms** on AMASS and from 97.2 ms to **51.0 ms** on LAFAN.

### Ablation Study
Fixed world-goal reaching ablation isolating the Dynamic–Successor split and encoder-gradient contributions:

| Config | Root $xy$ Min. (m)$\downarrow$ | Root $xy$ Mean (m)$\downarrow$ | Root yaw Min. ($^\circ$)$\downarrow$ | Root yaw Mean ($^\circ$)$\downarrow$ | Note |
|------|------|------|------|------|------|
| BFM-Zero (world) | 0.450 | 0.984 | 8.28 | 46.26 | Unsupervised RL baseline retrained with world-pose inputs |
| Merged predictor | 0.666 | 1.348 | 6.41 | 35.81 | Comparable-capacity single predictor; worst position error |
| Split, no Dynamic encoder gradient | 0.645 | 1.231 | 4.76 | 34.10 | Structural split without physical gradient to $E_\phi$ |
| Split, no Successor encoder gradient | 0.221 | 0.885 | 3.19 | 25.41 | Physical grounding only; trails full joint training |
| Dynamic-only MPC | 0.675 | 1.004 | 11.30 | 82.23 | Actor-free latent MPC; drifts badly on distant goals |
| BeJEPA (Full) | **0.159** | **0.642** | **2.47** | **24.02** | Joint encoder training achieves lowest errors across all metrics |

### Key Findings
- **Both timescales are essential for representation learning**: Stopping Dynamic's encoder gradient inflates minimum root position error from 0.159 m to 0.645 m, showing that direct physical supervision anchors world coordinates early; stopping Successor's encoder gradient still leaves mean position error elevated (0.885 m vs. 0.642 m), confirming that long-horizon behavioral gradients refine global control geometry.
- **Dynamic is strictly a local physical model**: Open-loop hardware rollout tests (Appendix E.2) show that Dynamic's root-pose readouts stay locally accurate for roughly the first 8 steps (160 ms) before drifting substantially, explaining why Dynamic-only MPC suffers $82.23^\circ$ mean yaw error on distant goals and validating the delegation of long-horizon evaluation to Successor.
- **Latent space cleanly encodes both world geometry and posture manifolds**: Within-body PCA aligns world $x$ and $y$ with the first two principal components and partially separates heading on the third; common-pose t-SNE clusters crawling, kneeling, upright gaits, and expressive motions into coherent neighborhoods; linear probes show stronger readability of body velocity and root height than world-input BFM-Zero.
- **Simultaneous acquisition and physical G1 deployment**: Across displaced standing, arms-out, and shallow-squat goals, BeJEPA achieves **100%** simultaneous acquisition within 5 s ($\le 0.2$ m position, $\le 15^\circ$ yaw, $\le 10^\circ$ joint RMS held for 0.5 s) and decouples travel direction from arrival heading on circular targets. On a real Unitree G1 using onboard LiDAR and FAST-LIO, the policy recovers from a kick in two steps, stands up from the ground, and returns accurately to floor reference marks across sequential posture and heading switches.

## Highlights & Insights
- **Sidestepping long-horizon rollout drift with a single-step composition**: Instead of trading off rollout error accumulation against reward-specific value truncation, BeJEPA pairs a goal-independent one-step dynamics model with a goal-conditioned infinite-horizon successor summary, compressing long-range policy credit assignment into two forward passes while keeping zero-shot goal generalization.
- **Dual-purpose physical predictor across training and deployment**: The exact same Dynamic network stabilizes early unsupervised representation learning and bridges latent value gradients to actions during training, then serves unchanged as a local MPC model at test time to eliminate tracking lag and expose on-the-fly priority tuning (Balanced, Root $xy$, Wrist rotation).
- **Transferable recipe**: Jointly shaping a JEPA encoder with an annealed goal-independent dynamics loss and a goal-conditioned successor loss transfers naturally to other continuous-control domains requiring both short-term contact physics and long-term spatial goals, such as dexterous manipulation or mobile loco-manipulation.

## Limitations & Future Work
- **Speed-gated MPC activation and online compute overhead**: Balanced and Root $xy$ MPC refinement is only activated on reference segments with mean planar speed $\le 0.8$ m/s (falling back to the base actor on faster motions) and requires 6–8 gradient steps per control tick, leaving room for faster real-time distillation or adaptive planning budgets on hardware.
- **Local posture fidelity and holding-phase micro-motion**: On AMASS, even BeJEPA-MPC (63.9 mm $\text{MPJPE}_L$) trails imitation-specialized SONIC (49.7 mm) on local posture accuracy, reflecting an inherent trade-off between correcting global displacement and matching local kinematics; moreover, fixed-goal holding retains mild residual motion (especially for arms-out) rather than exact motionless convergence.
- **Reliance on external odometry and lack of exteroceptive scene perception**: Hardware deployment relies on LiDAR + FAST-LIO for world-pose estimation and does not yet encode terrain elevation or obstacles, making perception-conditioned world models for uneven terrain and object-interactive loco-manipulation a clear next step.

## Related Work & Insights
- **vs BFM-Zero / Meta Motivo**: Both use unsupervised RL with successor/FB representations for zero-shot humanoid control, but BFM-Zero's body-relative formulation excludes world placement and struggles even when retrained with world-pose inputs; BeJEPA's Dynamic–Successor split cuts AMASS global tracking error by 61.7%.
- **vs SONIC / Humanoid-GPT**: Large-scale motion-imitation foundation models achieve sharper local root-frame tracking (e.g., SONIC's 49.7 mm $\text{MPJPE}_L$ on AMASS) but rely on continuous reference sequences and struggle with isolated or abruptly changed world goals without a separate planner; BeJEPA natively handles world-anchored goals and disturbance return at some cost to local pose precision.
- **vs TD-JEPA / LeWorldModel / Dreamer**: TD-JEPA learns action-conditioned latent successor features offline with a merged predictor, whereas BeJEPA decouples one-step physics from state continuation for online non-stationary humanoid RL; compared to rollout-heavy LeWorldModel or reward-coupled Dreamer/TD-MPC2, BeJEPA avoids long-horizon rollout drift while remaining reward-free for zero-shot transfer.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly decouples one-step JEPA physics from long-horizon successor summaries to unify representation learning, rollout-free policy improvement, and inference-time MPC.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough 20-second dual-benchmark tracking, gradient and architectural ablations, training-dynamics diagnostics, latent-space probes, and real Unitree G1 deployment.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear motivation, rigorous derivations, transparent appendix hyperparameters, and tight alignment between claims and empirical evidence.
- Value: ⭐⭐⭐⭐☆ Bridges a key gap between local humanoid motion imitation and world-anchored goal control, offering a strong blueprint for embodied behavioral foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] P-BFM: Perceptive Behavioral Foundation Models for Humanoid Control via Unsupervised Reinforcement Learning](p-bfm_perceptive_behavioral_foundation_models_for_humanoid_control_via_unsupervi.md)
- [\[ICLR 2027\] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con.md)
- [\[ICLR 2027\] Commanding Humanoid by Free-form Language: A Large Language-Action Model with Unified Motion Vocabulary](commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni.md)
- [\[ICLR 2027\] Brain-Conditioned Action Policies for Neural Motor Decoding](brain-conditioned_action_policies_for_neural_motor_decoding.md)
- [\[ICLR 2026\] BFM-Zero: A Promptable Behavioral Foundation Model for Humanoid Control Using Unsupervised Reinforcement Learning](../../ICLR2026/robotics/bfm-zero_a_promptable_behavioral_foundation_model_for_humanoid_control_using_uns.md)

</div>

<!-- RELATED:END -->
