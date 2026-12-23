---
title: >-
  [Paper Note] P-BFM: Perceptive Behavioral Foundation Models for Humanoid Control via Unsupervised Reinforcement Learning
description: >-
  [ICLR 2027][Robotics & Embodied AI][Humanoid Control] P-BFM decouples terrain-agnostic behavioral intent from depth-conditioned execution via Forward-Backward unsupervised RL and Explicit Root Instructions, achieving zero-shot terrain-adaptive humanoid control on Unitree G1.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Humanoid Control
  - Behavioral Foundation Models
  - Unsupervised Reinforcement Learning
date: 2026-12-19
content_hash: b5ff26a95082d592
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/p-bfm_perceptive_behavioral_foundation_models_for_humanoid_control_via_unsupervi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/p-bfm_perceptive_behavioral_foundation_models_for_humanoid_control_via_unsupervi/) for clean math rendering, diagrams, and cross-venue search.

# P-BFM: Perceptive Behavioral Foundation Models for Humanoid Control via Unsupervised Reinforcement Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.15833](https://arxiv.org/abs/2610.15833)  
**OpenReview**: [https://openreview.net/forum?id=mWownvQcph](https://openreview.net/forum?id=mWownvQcph)  
**Paper**: [Project Page](https://roboparty.github.io/P-BFM/)  
**Area**: Robotics  
**Keywords**: Humanoid Control, Behavioral Foundation Models, Unsupervised Reinforcement Learning, Terrain Adaptation, Forward-Backward Representations  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/p-bfm_perceptive_behavioral_foundation_models_for_humanoid_control_via_unsupervi/](https://en.papernotes.org/ICLR2027/robotics/p-bfm_perceptive_behavioral_foundation_models_for_humanoid_control_via_unsupervi/)  

## TL;DR
P-BFM decouples humanoid control into a terrain-agnostic behavioral intent space and a depth-conditioned perceptive policy using Forward-Backward (FB) unsupervised reinforcement learning and Explicit Root Instructions (ERI), enabling a single frozen policy to perform zero-shot motion tracking, goal reaching, reward inference, teleoperation, and perturbation recovery across complex terrains and on a real Unitree G1 without terrain-matched demonstrations.

## Background & Motivation
Behavioral foundation models (BFMs) equip humanoid robots with reusable whole-body skill repertoires controlled by a single unified policy. Tracking-based BFMs such as BeyondMimic and NVIDIA SONIC scale expressive control through large human motion-capture datasets, whereas unsupervised reinforcement learning (RL) approaches built on Forward-Backward (FB) representations—such as Meta Motivo, BFM-Zero, and UFO—organize diverse skills into a reward-inferable latent space. However, these unsupervised BFMs lack environmental perception and remain restricted to flat ground.

Extending general-purpose humanoid control to real-world terrains such as stairs, slopes, discrete platforms, and obstacles exposes a fundamental tension: the same behavioral intent (e.g., walking forward or getting up) demands fundamentally different step heights, strides, footholds, and body-terrain contacts depending on local geometry. Covering this combinatorial space of behaviors and terrains with paired demonstrations is impractical. Prior work like PMT attempts to mitigate this data bottleneck via offline terrain-aware reference optimization and teacher-student distillation, yet decoupling reference synthesis from policy learning produces suboptimal trajectories and struggles with contact-rich skills such as fall recovery. Conversely, applying unsupervised RL directly on rough terrains suffers from weak global root supervision, causing heading drift or stepping in place in front of obstacles.

To resolve both bottlenecks, the authors separate *what* behavior to perform from *how* to execute it under local geometry while restoring direct supervision for global progress. **Core idea: learn a terrain-agnostic intent space through a perception-free backward FB representation, and pair it with a depth-conditioned perceptive actor guided by Explicit Root Instructions (ERI) so one fixed intent induces terrain-adaptive execution without terrain-specific demonstrations.**

## Method

### Overall Architecture
P-BFM jointly pretrains a terrain-agnostic behavioral intent space (defined by the backward representation $B_\phi$) and a terrain-aware perceptive actor ($\pi_\theta$) through online interaction with procedurally generated terrains. The actor takes three input streams: proprioception with a four-step history ($o_t^p$), temporally aggregated depth features ($h_t^v$) together with a deployable root-velocity estimate ($\hat{\mathbf{v}}_t^{\mathrm{yaw}}$), and the task specification consisting of an intent latent ($z_t$) plus global root instructions ($c_{h,t}, c_{v,t}$). It outputs 29-DoF joint target positions ($a_t \in \mathbb{R}^{29}$) executed by a 50 Hz PD controller. While critics and the forward network $F_\psi$ leverage privileged terrain and velocity signals during training, deployment uses only onboard sensors and a single frozen policy across all downstream tasks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN1["Task Input<br/>Motion Ref / Goal Pose / Reward"] --> D4["Unified Zero-Shot Intent Inference<br/>Frozen B_phi encodes & normalizes z_t"]
    IN2["Onboard Sensors<br/>Proprioception o_t^p + 8 Depth Frames"] --> D2["Depth Perception & Velocity Estimation<br/>CNN+GRU extracts h_t^v & estimates v_hat"]
    IN3["Global Reference<br/>Target Heading & Planar Velocity"] --> D3["Explicit Root Instructions (ERI)<br/>Encodes c_h,t, c_v,t & validity masks"]
    D4 --> D1["Terrain-Agnostic Intent Space<br/>B_phi uses body state; F_psi uses terrain"]
    D1 --> ACT["Perceptive Actor pi_theta<br/>Fuses o_t^p, h_t^v, sg(v_hat), z_t, ERI"]
    D2 --> ACT
    D3 --> ACT
    ACT --> OUT["29-DoF Joint Target Action a_t<br/>Terrain-Adaptive Humanoid Control"]
```

### Key Designs

**1. Terrain-Agnostic Intent Space: decoupling what to do from terrain geometry via FB representations**

Conventional perceptive controllers couple motion references to specific terrain geometries, creating a combinatorial data requirement. P-BFM builds on Forward-Backward (FB) representations, which approximate the discounted successor-state measure via a low-rank factorization $M^{\pi_z}(ds'\mid s,a)\approx F(s,a,z)^\top B(s')\rho(ds')$, and enforces a strict information asymmetry between the two networks. The backward network $B_\phi(x)$ observes only a 527-dimensional body-state vector (64-dim proprioception plus 463-dim privileged body state) with no depth frames, terrain maps, or global instructions, and normalizes its 256-dim output to fixed Euclidean norm $\sqrt{d}=16$. By contrast, the forward network $F_\psi(\xi, a, z)$ receives the full 1209-dim privileged state $\xi$, including terrain features, history, and instructions.

Because the FB value is computed as $Q_{\mathrm{FB}}(\xi, a, z) = F_\psi(\xi, a, z)^\top z$, any flat-ground reward function or target pose maps through $B_\phi$ to the exact same latent $z$ regardless of the surrounding terrain. Instead of imitating terrain-matched demonstrations, the perceptive actor explores across 7 procedural terrain families and learns to realize the same latent $z$ through terrain-appropriate step heights, strides, footholds, and contacts.

**2. Depth Perception and Velocity Estimation Integration: deployable temporal visual encoding with stop-gradient velocity feedback**

To anticipate terrain geometry using only an onboard depth camera, P-BFM maintains a 37-frame depth buffer at 50 Hz and samples $K=8$ frames every 5 steps (spanning 0.7 s), with a per-episode 0–1 frame delay and camera extrinsic randomization to bridge sim-to-real latency and mounting noise. Each $36\times 64$ depth frame is cropped to $18\times 32$, smoothed with a $3\times 3$ Gaussian kernel ($\sigma=1$), clipped to $[0, 2.5]$ m, quantized, and normalized. A shared 3-layer CNN encodes each frame into a 256-dim vector, and a single-layer unidirectional GRU aggregates the 8-frame sequence into the visual feature $h_t^v \in \mathbb{R}^{256}$.

Since ground-truth linear velocity is unavailable at deployment, an auxiliary estimator $\hat{\mathbf{v}}_t^{\mathrm{yaw}} = E_\eta(o_t^p, h_t^v)$ predicts the 3D root linear velocity in a yaw-aligned frame solely from proprioception history and visual features—excluding latents, global instructions, and privileged states. When passed into the actor, $\hat{\mathbf{v}}_t^{\mathrm{yaw}}$ is wrapped in a stop-gradient operator $\operatorname{sg}(\cdot)$ so RL policy gradients cannot corrupt velocity regression, while policy gradients still shape the shared CNN+GRU encoder directly through $h_t^v$.

**3. Explicit Root Instructions (ERI): eliminating heading drift and stepping in place in unsupervised RL**

Even though body-state features include root quantities, unsupervised RL provides weak supervision for precise global transport, causing policies to preserve local stepping patterns while drifting in heading or stalling before obstacles. P-BFM introduces Explicit Root Instructions (ERI), augmenting the actor with target heading $\psi_t^\star$ and world-frame planar velocity $\mathbf{v}_{t,xy}^\star$ gated by validity masks $m_{h,t}, m_{v,t}\in\{0,1\}$:

$$c_{h,t} = m_{h,t}\begin{bmatrix}1-\cos(\Delta\psi_t)\\ \sin(\Delta\psi_t)\end{bmatrix}, \qquad c_{v,t} = \begin{bmatrix}m_{v,t} R(-\psi_t)\mathbf{v}_{t,xy}^\star\\ m_{v,t}\end{bmatrix}$$

where $\Delta\psi_t = \psi_t^\star - \psi_t$ and $R(-\psi_t)$ rotates the velocity command into the robot's current heading frame. Zero velocity is treated as an explicit stopping command, whereas random or goal-conditioned latents do not automatically receive velocity targets. Two dedicated critics, $Q_H$ and $Q_V$, supervise ERI compliance using next-step cosine heading alignment $r_{H,t}=-m_{h,t}[1-\cos(\psi_{t+1}^\star-\psi_{t+1})]$ and a Huber penalty on the horizontal velocity error vector norm $r_{V,t}=-m_{v,t}\ell_{\mathrm{Huber}}(\|\mathbf{v}_{t+1,xy}^{\mathrm{sim}}-\mathbf{v}_{t,xy}^\star\|_2/\sigma_v)$ with $\sigma_v=0.5$ m/s. Crucially, $Q_V$ constrains only planar velocity, leaving vertical motion unconstrained so the policy can freely adjust pelvis height and swing-foot clearance over stairs and slopes.

**4. Unified Zero-Shot Intent Inference: mapping diverse task specifications into one frozen policy**

At test time, all parameters remain frozen and three distinct task interfaces are encoded into the same $\sqrt{d}$-norm latent sphere via $B_\phi$ (with $\mathcal{P}$ denoting normalization to norm $\sqrt{d}$):

$$z = \begin{cases} \mathcal{P}\!\left(\frac{1}{L_t}\sum_{k=0}^{L_t-1} B_\phi(x_{t+k}^{\mathrm{ref}})\right), & \text{tracking / teleoperation (} L_t=\min(8, T-t) \text{)} \\ \mathcal{P}(B_\phi(x^\star)), & \text{goal reaching (target pose } x^\star \text{)} \\ \mathcal{P}\!\left(\frac{1}{N}\sum_{i=1}^{N} r(x_i) B_\phi(x_i)\right), & \text{reward inference (replay states } x_i\sim\mu \text{)} \end{cases}$$

Tracking and online retargeted teleoperation additionally supply valid ERI heading and planar-velocity instructions from the reference trajectory, while goal reaching and reward inference drive terrain-aware transitions or sustained behaviors (such as stair climbing under velocity and pelvis-height rewards) directly from $z$ without online planning, post-training, or trajectory optimization.

### Loss & Training
P-BFM is trained on the Unitree G1 in MJLab (200 Hz physics, 50 Hz policy) for 192M environment steps across 8 NVIDIA H200 GPUs (effective batch size 8,192, ~10 hours). Only 40 flat-ground LaFAN sequences serve as behavior prompts and positives for a conditional discriminator $D_\omega(x,z)$, while the policy interacts online with a $50\times 35\text{ m}$ grid spanning 7 terrain families and 10 difficulty levels.

$F_\psi$ and $B_\phi$ optimize the FB successor-measure Bellman loss plus backward orthonormality regularization (weight 100). A conditional motion-prior critic $Q_D$ (trained with discriminator BCE + gradient penalty 10) promotes natural style, and a physical auxiliary critic $Q_A$ aggregates six costs—action rate, soft joint limits, body impact, loaded-foot tangential slip, ankle roll, and foot stumbling—dynamically normalized by a running standard deviation. The actor and velocity estimator jointly minimize:

$$\mathcal{L}_{\mathrm{total}} = -\langle Q_{\mathrm{FB}}^- \rangle - \alpha \Big[ 0.01\langle Q_D^- \rangle + 0.02\langle Q_A^- \rangle + 0.002\langle Q_H^- \rangle_{m_H} + 0.002\langle Q_V^- \rangle_{m_V} \Big] + \mathcal{L}_{\mathrm{est}}$$

where $Q_X^-$ denotes the conservative minimum over each two-member critic ensemble, $\alpha = \operatorname{sg}(\langle |Q_{\mathrm{FB}}^-| \rangle)$ dynamically rescales the auxiliary terms to match FB value magnitudes, and $\mathcal{L}_{\mathrm{est}}$ is the MSE loss against simulator yaw-frame root velocity.

## Key Experimental Results

### Main Results
P-BFM is benchmarked across 7 terrain families and 10 difficulty levels against UFO (a blind FB-based unsupervised RL controller) and PMT (a perceptive tracking controller using offline terrain-aware reference optimization). For seen motions, UFO and P-BFM are evaluated on 40 LaFAN sequences (902 continuous / 862 recovery segments), while PMT is evaluated on its sole publicly released trajectory (297 segments). For unseen motions, all three methods are evaluated under matched conditions on 994 SOMA recordings (281 10-second recovery segments). Recovery rate (RR) measures the fraction of trials that recover and hold heading error $<30^\circ$ and horizontal velocity error $\le 0.5\text{ m/s}$ within 5 s after a 0.2 s horizontal pelvis push (50–200 N), maintaining tolerance for at least 1 s through the end of the 10 s rollout.

| Method | Seen $E_{\mathrm{jpos}}$ (rad)↓ | Seen $E_{\mathrm{vel}}^{\mathrm{root}}$ (m/s)↓ | Seen $E_{\mathrm{head}}^{\mathrm{root}}$ (°)↓ | Seen FS (cm)↓ | Seen RR (%)↑ | Unseen $E_{\mathrm{jpos}}$ (rad)↓ | Unseen $E_{\mathrm{vel}}^{\mathrm{root}}$ (m/s)↓ | Unseen $E_{\mathrm{head}}^{\mathrm{root}}$ (°)↓ | Unseen FS (cm)↓ | Unseen RR (%)↑ |
|--------|------|------|------|------|------|------|------|------|------|------|
| UFO | 0.15±0.06 | 0.65±0.46 | 49.6±29.3 | 0.092±0.050 | 3.4 | 0.16±0.06 | 0.37±0.27 | 28.9±23.9 | 0.066±0.047 | 16.6 |
| PMT* | 0.21±0.04 | **0.20±0.08** | 8.8±7.7 | 0.078±0.029 | 2.4 | 0.46±0.09 | 0.86±0.27 | 84.4±22.5 | 0.205±0.103 | 0.5 |
| **P-BFM** | **0.11±0.04** | 0.25±0.12 | **6.9±5.4** | **0.043±0.026** | **41.2** | **0.13±0.06** | **0.21±0.12** | **6.7±4.7** | **0.026±0.016** | **61.4** |

*Note: On seen motions, PMT is evaluated on its single released reference trajectory, whereas UFO and P-BFM cover 40 LaFAN sequences.

### Ablation Study
Removing heading instructions (`w/o head`) and planar-velocity instructions (`w/o vel`) is evaluated on 862 complete LaFAN segments (seen) and SOMA (unseen). Appendix A.11 further evaluates perception removal (`w/o Perception`) on a category-balanced 6-class SOMA recovery subset (180 recordings, 255 segments).

| Config | Seen $E_{\mathrm{vel}}^{\mathrm{root}}$ (m/s)↓ | Seen $E_{\mathrm{head}}^{\mathrm{root}}$ (°)↓ | Seen FS (cm)↓ | Seen RR (%)↑ | Unseen $E_{\mathrm{vel}}^{\mathrm{root}}$ (m/s)↓ | Unseen $E_{\mathrm{head}}^{\mathrm{root}}$ (°)↓ | Unseen RR (%)↑ | Balanced SOMA RR@5s (%)↑ |
|--------|------|------|------|------|------|------|------|------|
| w/o head | 0.28±0.14 | 19.3±14.2 | 0.045±0.026 | 20.7 | 0.22±0.12 | 14.6±14.3 | 39.5 | 45.44 |
| w/o vel | 0.41±0.26 | 7.7±6.9 | **0.032±0.018** | 22.4 | 0.32±0.19 | **6.3±4.9** | 42.9 | 52.31 |
| w/o Perception | — | — | — | — | — | — | — | 66.04 |
| **P-BFM (full)** | **0.25±0.12** | **6.9±5.4** | 0.043±0.026 | **41.2** | **0.21±0.12** | 6.7±4.7 | **61.4** | **69.56** |

### Key Findings
- **Large generalization and recovery margin on unseen motions**: On 994 unseen SOMA motions, PMT degrades sharply (0.46 rad joint error, 84.4° heading error, 0.5% RR, and 98.98% pre-push violation on the balanced subset), whereas P-BFM achieves 0.13 rad joint error, 6.7° heading error, 0.026 cm foot sliding, and 61.4% RR (69.50% RR@5s on the balanced subset vs. 28.38% for UFO).
- **Complementary roles of heading and velocity ERI**: Dropping heading instructions inflates heading error to 19.3° (seen) and 14.6° (unseen) and nearly halves RR (41.2% → 20.7%, 61.4% → 39.5%). Dropping velocity instructions causes the robot to step in place before obstacles, increasing velocity error to 0.41 / 0.32 m/s and dropping RR to 22.4% / 42.9% (the slightly lower foot sliding stems from reduced forward travel).
- **Emergent terrain-adaptive gaits from a single flat-ground intent**: A single latent inferred from a flat-ground walking reward autonomously produces stair ascent/descent, slope traversal, discrete foothold placement, and rough-terrain stepping without any terrain-specific demonstrations.
- **Zero-shot Unitree G1 deployment**: Using only an onboard RealSense D435i depth camera (50 Hz CPU encoding), the frozen policy demonstrates real-world teleoperation with stair adaptation and fall recovery, expressive tracking (cartwheels and dances around elevated platforms), any-to-any goal reaching (sitting, lying, standing, arm-raising across stairs/slopes/gaps), reward-inferred stair climbing, and perception-guided recovery when kicked near blocks or stairs.

## Highlights & Insights
- **Asymmetric information bottleneck for intent-execution factorization**: Keeping $B_\phi$ blind to terrain while feeding terrain features to $F_\psi$ and depth to the actor is a clean structural inductive bias that makes flat-ground task specifications reusable across arbitrary 3D geometry without combinatorial demonstration datasets.
- **Planar-only ERI preserves vertical terrain adaptability**: Pairing unsupervised FB control with lightweight (0.002-weighted) heading and horizontal-velocity critics fixes global transport failures while leaving vertical CoM and foot clearance completely free to adapt to steps and slopes.
- **Stop-gradient velocity estimation over a shared visual backbone**: Sharing the CNN+GRU depth encoder between the actor and velocity estimator while detaching $\hat{\mathbf{v}}_t^{\mathrm{yaw}}$ from policy gradients is a practical, transferable recipe for sim-to-real perceptive locomotion where state estimation must remain unbiased.

## Limitations & Future Work
- **Coverage of motion priors and complex multi-contact terrains**: As the authors note, behavioral generalization remains bounded by the 40 flat-ground LaFAN sequences and 7 training terrain families; richer motion datasets and more extreme multi-contact environments (e.g., high climbing or tight clearances) remain open.
- **Asymmetric seen-motion comparison and limited perception ablation**: PMT's seen-motion evaluation is restricted to its single released trajectory, preventing a strictly matched seen-motion comparison. Moreover, the `w/o Perception` ablation is reported only for balanced SOMA recovery (66.04% vs. 69.56%), without continuous tracking metrics or a per-terrain breakdown quantifying where depth sensing contributes most.
- **Scope of the recovery metric**: As Appendix A.9 clarifies, RR measures recovery of heading and horizontal-velocity tracking rather than returning to the original path or recovering an upright pose, so it does not directly measure general fall-recovery success.
- **Future directions**: Scaling motion priors beyond 40 sequences, incorporating tactile or torque feedback for occluded/depth-degraded scenes, and connecting high-level vision-language planners to the unified terrain-agnostic intent space.

## Related Work & Insights
- **vs UFO / BFM-Zero / Meta Motivo**: These works also learn reward-inferable humanoid skill spaces via FB unsupervised RL, but operate without environmental perception; P-BFM extends the FB paradigm to 3D terrains and physical deployment by integrating temporal depth encoding, velocity estimation, and ERI.
- **vs PMT**: PMT relies on offline terrain-aware reference optimization followed by teacher-student tracking, which decouples motion synthesis from control and generalizes poorly to unseen SOMA motions (0.5% RR); P-BFM learns terrain adaptation end-to-end via autonomous interaction, yielding far stronger unseen generalization and contact-rich recovery.
- **vs Hiking in the Wild / Deep Whole-body Parkour**: While those methods achieve agile perceptive parkour through specialized or terrain-matched demonstrations, P-BFM adopts similar temporal depth preprocessing while targeting a general-purpose foundation controller that unifies tracking, goal reaching, reward inference, and teleoperation in one frozen policy.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decoupling terrain-agnostic intent from depth-conditioned execution in FB unsupervised RL and patching global transport via planar-only ERI is both principled and original.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Extensive simulation evaluation (994 unseen SOMA motions, hundreds of thousands of rollouts) and five real-world Unitree G1 capabilities, though a per-terrain perception ablation table would strengthen the analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative from motivation to method, paired with unusually thorough and candid appendices detailing architectures, metrics, aggregation caveats, and real-world camera settings.
- Value: ⭐⭐⭐⭐⭐ Offers a compelling blueprint for moving humanoid behavioral foundation models from flat-ground skill libraries to perceptive real-world control without terrain-matched demonstrations.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] BeJEPA: A Goal-Conditioned Humanoid Behavior World Model via Unsupervised RL](bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl.md)
- [\[ICLR 2026\] BFM-Zero: A Promptable Behavioral Foundation Model for Humanoid Control Using Unsupervised Reinforcement Learning](../../ICLR2026/robotics/bfm-zero_a_promptable_behavioral_foundation_model_for_humanoid_control_using_uns.md)
- [\[ICLR 2027\] The Low-Rank Structure of VLA Reinforcement Learning](the_low-rank_structure_of_vla_reinforcement_learning.md)
- [\[ICLR 2027\] Commanding Humanoid by Free-form Language: A Large Language-Action Model with Unified Motion Vocabulary](commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni.md)
- [\[ICLR 2027\] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con.md)

</div>

<!-- RELATED:END -->
