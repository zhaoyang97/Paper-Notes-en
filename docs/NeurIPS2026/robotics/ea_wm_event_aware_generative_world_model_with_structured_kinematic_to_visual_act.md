---
title: >-
  [Paper Note] EA-WM: Event-Aware Generative World Model with Structured Kinematic-to-Visual Action Fields
description: >-
  [NeurIPS 2026][Others][Embodied World Model] EA-WM lifts robot actions into camera-aligned Structured Kinematic-to-Visual Action Fields (KVAFs) and introduces event-difference latent-supervised bidirectional fusion, establishing state-of-the-art physical fidelity and trajectory consistency on WorldArena.
tags:
  - NeurIPS 2026
  - Others
  - Embodied World Model
  - Video Generation
  - Action Conditioning
date: 2026-10-29
content_hash: e5afc3ab98ff7385
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/ea_wm_event_aware_generative_world_model_with_structured_kinematic_to_visual_act/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/ea_wm_event_aware_generative_world_model_with_structured_kinematic_to_visual_act/) for clean math rendering, diagrams, and cross-venue search.

# EA-WM: Event-Aware Generative World Model with Structured Kinematic-to-Visual Action Fields

**Conference**: NeurIPS 2026  
**arXiv**: [2605.06192](https://arxiv.org/abs/2605.06192)  
**Code**: [https://github.com/Shownx-c/EA-WM](https://github.com/Shownx-c/EA-WM)  
**Area**: Robotics  
**Keywords**: Embodied World Models, Video Diffusion Generation, Action-Conditioned Generation, Kinematic Geometry Projection, Event-Aware Bidirectional Fusion  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/ea_wm_event_aware_generative_world_model_with_structured_kinematic_to_visual_act/](https://en.papernotes.org/NeurIPS2026/robotics/ea_wm_event_aware_generative_world_model_with_structured_kinematic_to_visual_act/)  

## TL;DR
EA-WM projects low-dimensional robot kinematic states into target-view Structured Kinematic-to-Visual Action Fields (KVAFs) and leverages Event-Difference Latent Supervision (EDLS) to dynamically gate bidirectional cross-attention, resolving domain misalignment and accurately preserving physical interaction dynamics in generated robot rollouts.

## Background & Motivation
Pretrained video foundation models, such as CogVideoX and Wan2.2, have shown unprecedented capabilities in synthesizing temporally coherent, visually compelling dynamic scenes. By acquiring general spatiotemporal and physical priors from web-scale video distributions, these architectures have emerged as promising substrates for robotic world models and predictive simulators. Recent efforts in embodied AI have naturally turned toward World-Action Models (WAMs), jointly formulating future video generation and action prediction within a unified generative framework. However, the prevailing paradigm treats future video generation predominantly as an auxiliary representation or dense latent regularization for optimizing action policy learning, while largely overlooking the vital inverse challenge: how to effectively exploit structured robotic control signals to guide geometrically accurate and physically faithful video synthesis.

This one-sided focus exposes a critical failure mode: synthesized video rollouts frequently suffer from geometric distortion, structural arm collapse, drifting execution trajectories, and implausible contact dynamics during manipulation. At the root of this degradation lies a severe domain misalignment between low-dimensional control commands and high-dimensional pixel video synthesis. Standard practices typically inject raw joint positions, end-effector coordinates, or abstract action tokens into the diffusion backbone via simple concatenation or cross-attention. Such low-dimensional representations are tightly bound to specific robot embodiments and entirely lack target-view spatial context, forcing the video generator to implicitly infer complex cross-domain kinematics and camera projections. Furthermore, existing models lack responsive interaction channels between action cues and visual scenes, causing the generator to overlook fine-grained physical contact and object state transitions.

To bridge this geometric divide, this work aligns the action representation directly within the target camera's pixel domain. Rather than asking the video model to mentally reconstruct 3D kinematics from abstract vectors, action signals can be rendered directly into the visual space. **Core idea: project robot kinematics and control states into camera-aligned Structured Kinematic-to-Visual Action Fields (KVAFs), and modulate cross-stream attention via Event-Difference Latent Supervision (EDLS) to jointly enforce 3D geometric fidelity and interaction-aware dynamic consistency.**

## Method

### Overall Architecture
EA-WM is built upon the open Wan2.2-TI2V video diffusion-transformer backbone. Given an initial RGB conditioning frame, a task language prompt, and a sequence of commanded robot actions, the goal is to generate future rollout videos that faithfully reflect commanded arm trajectories and realistic object physical interactions. The overall framework operates across four coordinated stages: first, forward kinematics and camera projection lift the low-dimensional control sequence into a camera-aligned sequence of Structured Kinematic-to-Visual Action Fields (KVAFs); second, both RGB frames and KVAFs are mapped into a shared latent space via the pretrained video VAE; third, an event-aware dual-stream architecture processes video and action latents in parallel; and finally, sparse event-aware bidirectional fusion (EAF) blocks exchange features between streams under the guidance of Event-Difference Latent Supervision (EDLS).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Observation + Instruction + Actions<br/>(q_t, g_t, ξ_t, K_t, E_t)"] --> B["Stage 1: KVAF Construction<br/>Forward kinematics & target camera projection"]
    B --> C["Stage 2: Shared VAE Latent Encoding<br/>Parallel video stream H^v & action stream H^k"]
    C --> D["Stage 3: Event-Difference Latent Supervision (EDLS)<br/>Frame difference VAE target guides attention gate"]
    D --> E["Stage 4: Sparse Event-Aware Bidirectional Fusion (EAF)<br/>Gated residual cross-attention between dual streams"]
    E --> F["Output: Physically Consistent & Action-Aligned Video Rollout"]
```

### Key Designs

**1. Structured Kinematic-to-Visual Action Fields (KVAFs): Bridging the Kinematic-Visual Domain Gap**

To eliminate the representational misalignment between low-dimensional numerical commands and high-dimensional video diffusion, KVAFs convert robot state logs into target-view visual canvases. At time step $t$, arm joint configurations $\mathbf{q}_t$, gripper opening values $g_t$, end-effector poses $\boldsymbol{\xi}_t$, and camera calibration parameters $(\mathbf{K}_t, \mathbf{E}_t)$ are accessed. Forward kinematics recursively computes the world-frame poses of all robot links:

$$\mathbf{T}^{W}_{k}(t) = \mathbf{T}^{W}_{k-1}(t) \, \mathbf{T}^{\mathrm{orig}}_{k} \, \mathbf{T}^{\mathrm{mot}}_{k}(q_{t,k})$$

where $\mathbf{T}^{\mathrm{orig}}_{k}$ is the fixed kinematic offset from the robot URDF and $\mathbf{T}^{\mathrm{mot}}_{k}(q_{t,k})$ represents the joint motion transform. This yields 3D keypoint coordinates $\mathcal{P}_{t} = \{\mathbf{p}^{W}_{k}(t)\}$ for both arm skeletons and gripper fingers. Next, world points are projected into the camera frame and mapped to pixel coordinates $(u, v)$ via perspective division:

$$\mathbf{p}^{C} = \mathbf{E}_{t}\begin{bmatrix}\mathbf{p}^{W} \\ 1\end{bmatrix}, \qquad \hat{\mathbf{u}} = \mathbf{K}_{t}\mathbf{p}^{C}_{1:3}, \qquad (u,v) = \left(\frac{\hat{u}_{x}}{\hat{u}_{z}}, \frac{\hat{u}_{y}}{\hat{u}_{z}}\right)$$

On a blank black canvas, five complementary geometric primitives are rasterized: (1) **depth-aware skeletons**, where camera depth $z$ is normalized across the episode and colored via a dedicated palette, explicitly encoding 3D depth and occlusion; (2) **joint landmarks**, pinpointing articulated joint pivots; (3) **gripper geometry**, rendering opening-closing displacements from normalized gripper states; (4) **end-effector heatmaps**, placing truncated 2D Gaussians at projected tool tips to focus manipulation intent; and (5) **pose axes**, projecting 3D local coordinate axes into colored RGB line segments to dictate gripper approach orientation. This representation elevates numerical control signals into the target image plane, enabling the video model to consume spatial guidance natively.

**2. Dual-Stream Transformer and Sparse Bidirectional Fusion: Decoupling Motion Understanding from Scene Synthesis**

Naively concatenating KVAFs with RGB frames at the input layer causes the generator to degrade into an edge-coloring shortcut, compromising its ability to synthesize realistic scene illumination and fine texture details. EA-WM establishes a dual-stream architecture: the primary video branch preserves the original Wan2.2 DiT denoising path for visual scene evolution, while a dedicated KVAF branch with matching block depth independently models action field dynamics and kinematic progressions.

To balance interaction expressiveness against computational overhead, bidirectional fusion blocks are inserted only at a sparse subset of layers $\mathcal{S}$. At each fusion layer $\ell \in \mathcal{S}$, video tokens $\mathbf{H}^{v}_{\ell-1}$ and KVAF tokens $\mathbf{H}^{k}_{\ell}$ attend to one another via bidirectional cross-attention:

$$\mathbf{R}^{v}_{\ell} = \mathrm{CA}_{v\leftarrow k}\left(\mathbf{H}^{v}_{\ell-1}, \mathbf{H}^{k}_{\ell}\right), \qquad \mathbf{R}^{k}_{\ell} = \mathrm{CA}_{k\leftarrow v}\left(\mathbf{H}^{k}_{\ell}, \mathbf{H}^{v}_{\ell-1}\right)$$

Through this mutual exchange, the generative stream absorbs camera-aligned 3D motion constraints from the action branch, while the action branch queries scene layout and object locations from the video stream to ensure contextual consistency.

**3. Event-Difference Latent Supervision (EDLS): Gating Attention on Physical Contact and State Transitions**

While KVAFs explicitly prescribe robot motion, they do not intrinsically capture object responses or physical interactions such as grasping, pushing, or releasing. Standard diffusion objectives treat all pixels uniformly, often smoothing over transient contact events. EA-WM introduces Event-Difference Latent Supervision (EDLS) to dynamically modulate cross-stream attention. Temporal frame differences are calculated from ground-truth video sequences:

$$\Delta I_{1} = \mathbf{0}, \qquad \Delta I_{\tau} = |I_{\tau} - I_{\tau-1}| \quad (\tau = 2, \dots, T)$$

and encoded into the shared VAE latent space to construct the event supervision target $\mathbf{E} = \mathrm{VAE}(\{\Delta I_{\tau}\}_{\tau=1}^{T})$. Within each fusion module, a shared MLP $\Phi_\ell$ extracts an event representation $\mathbf{M}_\ell$, from which an event gate $\mathbf{G}_\ell$ and an event latent prediction $\hat{\mathbf{E}}_\ell$ are simultaneously derived:

$$\mathbf{M}_{\ell} = \Phi_{\ell}\left(\mathbf{H}^{v}_{\ell-1}, \mathbf{H}^{k}_{\ell}\right), \qquad \mathbf{G}_{\ell} = \Gamma_{\ell}(\mathbf{M}_{\ell}), \qquad \hat{\mathbf{E}}_{\ell} = \Psi_{\ell}(\mathbf{M}_{\ell})$$

The residual fusion update is modulated by the resulting gate:

$$\tilde{\mathbf{H}}^{v}_{\ell-1} = \mathbf{H}^{v}_{\ell-1} + \mathbf{G}_{\ell} \odot \mathbf{R}^{v}_{\ell}, \qquad \mathbf{H}^{k}_{\ell} = \mathbf{H}^{k}_{\ell} + \mathbf{G}_{\ell} \odot \mathbf{R}^{k}_{\ell}$$

Because $\mathbf{M}_\ell$ is directly supervised by the VAE-encoded motion difference $\mathbf{E}$, the gate $\mathbf{G}_\ell$ automatically increases attention weights in regions experiencing rapid motion and state transitions (e.g., the moment of gripper-object contact), while damping cross-stream disruption across static background regions.

### Loss & Training
The entire model is trained within a conditional Flow Matching framework. The overall optimization objective combines video flow-matching loss, KVAF flow-matching loss, and multi-layer EDLS event prediction loss:

$$\mathcal{L} = \omega(t)\left(\left\|\hat{\mathbf{Y}}^{v} - \mathbf{Y}^{v}\right\|_{2}^{2} + \left\|\hat{\mathbf{Y}}^{k} - \mathbf{Y}^{k}\right\|_{2}^{2}\right) + \lambda_{\mathrm{evt}} \frac{1}{|\mathcal{S}|} \sum_{\ell \in \mathcal{S}} \left\|\mathrm{Unpatchify}(\hat{\mathbf{E}}_{\ell}) - \mathbf{E}\right\|_{2}^{2}$$

where $\omega(t)$ is the timestep-dependent flow-matching weighting factor, $\mathbf{Y}^v$ and $\mathbf{Y}^k$ are the ground-truth velocity fields for video and action latents, and $\lambda_{\mathrm{evt}}$ governs event supervision strength. The initial frame serves as the image conditioning context and is excluded from the loss calculation.

Training proceeds in two stages: Stage 1 freezes the event-aware fusion blocks and updates the DiT LoRA adapters (rank 32) and KVAF prediction head to stabilize both individual representations. Stage 2 unfreezes all fusion blocks and gate heads, performing end-to-end multi-stream training across 32 NVIDIA H100 GPUs with a learning rate of $8 \times 10^{-5}$ and a batch size of 32.

## Key Experimental Results

### Main Results
Quantitative evaluations are conducted on the standardized WorldArena embodied world model benchmark using the RoboTwin simulation environment. Models are evaluated across three primary dimensions: Physics Adherence, 3D Accuracy, and Controllability, comprising six key metrics and the composite P3CScore (normalized to $[0, 1]$, P3CScore $=$ mean $\times 100$).

| Model | Interaction Quality | Trajectory Accuracy | Depth Accuracy | Perspectivity | Instruction Following | Semantic Alignment | P3CScore |
|---|---|---|---|---|---|---|---|
| CogVideoX | 0.594 | 0.353 | 0.910 | 0.783 | 0.727 | 0.898 | 71.08 |
| WoW | 0.556 | 0.206 | 0.728 | 0.767 | 0.569 | 0.884 | 61.83 |
| Wan 2.2 (Baseline) | 0.518 | 0.163 | 0.777 | 0.766 | 0.538 | 0.888 | 60.83 |
| TesserAct | 0.580 | 0.140 | 0.716 | 0.792 | 0.615 | 0.878 | 62.02 |
| GigaWorld-0 | 0.537 | 0.155 | 0.632 | 0.760 | 0.616 | 0.859 | 59.32 |
| Vidar | 0.535 | 0.193 | 0.787 | 0.759 | 0.591 | 0.883 | 62.47 |
| Cosmos-Predict 2.5 (text) | 0.387 | 0.082 | 0.705 | 0.796 | 0.266 | 0.773 | 50.15 |
| Genie Envisioner | 0.205 | 0.068 | 0.866 | 0.528 | 0.203 | 0.854 | 45.40 |
| **EA-WM (Ours)** | **0.682** | **0.430** | **0.959** | **0.838** | **0.792** | **0.895** | **76.60** |

When compared specifically against action- and trajectory-conditioned baselines, KVAF-conditioned generation achieves a leading P3CScore of 78.13, markedly outperforming CtrlWorld (74.03), IRASim (69.75), and Cosmos-Predict 2.5 (action) (66.12).

### Ablation Study
Ablation studies on WorldArena substantiate the complementary roles of KVAF geometric fields and EDLS-driven event-aware fusion.

| Config | Interaction Quality | Trajectory Accuracy | Depth Accuracy | Perspectivity | Instruction Following | Semantic Alignment | P3CScore |
|---|---|---|---|---|---|---|---|
| Wan 2.2 Base | 0.518 | 0.163 | 0.777 | 0.766 | 0.538 | 0.888 | 60.83 |
| w/o KVAFs (Numerical action vector) | 0.670 | 0.298 | 0.884 | 0.791 | 0.726 | 0.889 | 70.97 |
| w/o EAF (Standard bidirectional CA, no EDLS gate) | 0.656 | 0.407 | 0.947 | 0.800 | 0.782 | **0.896** | 74.80 |
| **EA-WM (Full Model)** | **0.682** | **0.430** | **0.959** | **0.838** | **0.792** | 0.895 | **76.60** |

### Key Findings
- **KVAFs are critical for 3D trajectory precision**: Replacing KVAFs with raw numerical action tokens causes a steep 5.63-point plunge in P3CScore, with Trajectory Accuracy collapsing from 0.430 to 0.298 and Depth Accuracy dropping from 0.959 to 0.884. This demonstrates that pre-projecting kinematic chains onto the camera plane relieves the generator from implicitly learning inverse graphics.
- **EDLS drives contact interaction fidelity**: Removing the event-aware gating mechanism decreases Interaction Quality from 0.682 to 0.656 and Perspectivity from 0.838 to 0.800. Qualitative ablation visualizations confirm that while removing EAF allows the model to follow gross reaching trajectories, it produces severe artifacts such as block interpenetration and geometric distortion during delicate grasping phases.
- **Visual alignment and action recoverability**: Heuristic PnP pose recovery from synthesized KVAFs confirms that the predicted action fields align tightly with the generated visual robot arms (Figure 5), proving that the diffusion network internalizes the physical semantics of the action field rather than treating it as an ungrounded visual texture.

## Highlights & Insights
- **Lifting robot control into the native image space**: Instead of forcing video diffusion transformers to digest low-dimensional abstract vectors through fragile cross-attention layers, rendering kinematic states as depth-colored skeletons and heatmaps harmonizes the control signal with the generative backbone's native representation.
- **Zero-cost supervision via frame-difference latents**: Rather than demanding expensive sensorized contact labels or physical simulation state ground truth, EDLS extracts VAE latents from temporal pixel differences $|\Delta I|$, establishing an elegant self-supervised inductive bias for physical event awareness.
- **Modular dual-stream adaptation**: By maintaining a parallel KVAF branch and communicating only via sparse, gated cross-attention layers, EA-WM avoids catastrophic forgetting of the foundational video generation prior and can be readily extended to any modern diffusion-transformer architecture.

## Limitations & Future Work
- **Strict calibration and URDF dependencies**: KVAF synthesis requires access to precise robot kinematic specifications, calibrated camera intrinsics, and synchronized joint-state telemetry. Real-world deployment could be susceptible to unmodeled camera vibration, extrinsic calibration drift, or kinematic modeling mismatches.
- **Robot-centric action representation**: Current KVAFs only rasterize the robot's physical structure, leaving target object bounding boxes and environmental geometries implicit. Extending KVAFs to incorporate object-centric visual interaction fields (e.g., surface affordance maps or contact normal fields) represents a promising next step.
- **Invertibility to continuous control**: Recovering precise numerical control vectors from generated KVAFs remains heuristic with a moderate detection rate (~0.45). Developing an end-to-end differentiable inverse module could enable seamless closed-loop rollout-to-policy evaluation.

## Related Work & Insights
- **vs DreamZero / Unified World Models (WAMs)**: While WAM frameworks predominantly explore how future video generation can assist policy imitation and value estimation, EA-WM tackles the inverse challenge by demonstrating how precise kinematic action fields can enforce physical and geometric realism in video simulation.
- **vs AVID / IRASim / CtrlWorld**: Unlike prior action-conditioned simulators that rely on abstract action tokens, EA-WM introduces geometrically grounded KVAFs and EDLS-gated bidirectional attention, establishing notable gains in trajectory tracking and physical contact quality on the WorldArena benchmark.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulating robot action control as camera-aligned Structured Kinematic-to-Visual Action Fields coupled with EDLS temporal difference supervision is an insightful, elegant approach.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation on WorldArena across 3 core dimensions, 6 detailed metrics, 16 full perception metrics, and thorough ablation studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, rigorous mathematical formulations of kinematic transformations and loss functions, accompanied by illustrative diagrams.
- Value: ⭐⭐⭐⭐⭐ Sets a new standard for action-conditioned video generation in embodied AI, offering valuable insights for world simulation, synthetic data generation, and offline policy evaluation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] DVG-WM: Disentangled Video Generation Enables Efficient Embodied World Model for Robotic Manipulation](https://en.papernotes.org/ECCV2026/robotics/dvg-wm_disentangled_video_generation_enables_efficient_embodied_world_model_for_/)
- [\[ICLR 2026\] Ctrl-World: A Controllable Generative World Model for Robot Manipulation](../../ICLR2026/robotics/ctrl-world_a_controllable_generative_world_model_for_robot_manipulation.md)
- [\[NeurIPS 2026\] Masked Visual Actions for Unified World Modeling](masked_visual_actions_for_unified_world_modeling.md)
- [\[NeurIPS 2026\] When and What to Prune? Stage-Aware Visual Token Pruning for Efficient VLA](https://en.papernotes.org/NeurIPS2026/robotics/when_and_what_to_prune_stage_aware_visual_token_pruning_for_efficient_v/)
- [\[NeurIPS 2026\] SyncWorld: Visual Calibration Enables World Models as Zero-Shot Simulators](https://en.papernotes.org/NeurIPS2026/robotics/syncworld_visual_calibration_enables_world_models_as_zero-shot_simulators/)

</div>

<!-- RELATED:END -->
