---
title: >-
  [Paper Note] FlowHOI: Flow-based Semantics-Grounded Generation of Hand-Object Interactions for Dexterous Robot Manipulation
description: >-
  [NeurIPS 2026][Robotics & Embodied AI] Addressing the lack of explicit contact dynamics in vision-language-action (VLA) models, FlowHOI proposes a two-stage conditional flow-matching framework that decouples geometry-centric grasping from semantics-centric manipulation, achieving up to 40x inference speedup and a 1.7x higher physics simulation success rate.
tags:
  - "NeurIPS 2026"
  - "Robotics & Embodied AI"
  - "AI paper notes"
  - "paper summaries"
  - "Flow Matching"
  - "Hand-Object Interaction"
  - "3D Gaussian Splatting"
  - "Dexterous Manipulation"
date: 2026-10-30
content_hash: 18f28e4c95f47fbf
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/flowhoi_flow_based_semantics_grounded_generation_of_hand_object_interactions_for/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/flowhoi_flow_based_semantics_grounded_generation_of_hand_object_interactions_for/) for clean math rendering, diagrams, and cross-venue search.

# FlowHOI: Flow-based Semantics-Grounded Generation of Hand-Object Interactions for Dexterous Robot Manipulation

**Conference**: NeurIPS 2026  
**arXiv**: [2602.13444](https://arxiv.org/abs/2602.13444)  
**Code**: [https://huajian-zeng.github.io/projects/flowhoi](https://huajian-zeng.github.io/projects/flowhoi)  
**Area**: Robotics  
**Keywords**: Flow Matching, Hand-Object Interaction (HOI), Dexterous Manipulation, 3D Gaussian Splatting, Embodied AI  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/flowhoi_flow_based_semantics_grounded_generation_of_hand_object_interactions_for/](https://en.papernotes.org/NeurIPS2026/robotics/flowhoi_flow_based_semantics_grounded_generation_of_hand_object_interactions_for/)  

## TL;DR
FlowHOI introduces the first two-stage conditional flow-matching framework that decouples geometry-centric grasping from semantics-centric manipulation, combining an egocentric video reconstruction prior with 3D Gaussian scene features to generate physically plausible, semantically aligned HOI trajectories with a 40x speedup over diffusion baselines.

## Background & Motivation
In everyday domestic and industrial environments, dexterous robotic manipulation is inherently an interaction-centric physical process: overall task success hinges on how the robot establishes and maintains physical contact with target objects under clutter, contact constraints, and task semantics. While recent vision-language-action (VLA) foundation models generate visually plausible end-effector trajectories, they frequently suffer from contact drift and task failure in long-horizon, contact-rich manipulation tasks such as opening lids, pouring liquids, or squeezing flexible containers. The underlying cause is that current VLA models optimize coarse end-effector motion paths without explicitly representing hand-object interaction (HOI) geometry, contact surface dynamics, or 3D scene physical affordances.

Synthesizing generalizable, embodiment-agnostic hand-object interactions faces three fundamental tensions. First is the **conflict between geometric consistency and semantic grounding**: long-horizon manipulations must strictly comply with 3D scene geometry (preventing interpenetration and maintaining stable grasp contacts) while concurrently responding to natural language commands. Naively entangling both objectives within a single monolithic generative model compromises both, causing contact slip or action deviations. Second is **crippling inference latency**: conventional diffusion-based HOI generators require tens to hundreds of sequential denoising steps, consuming 3 to 7 seconds per trajectory and rendering real-time downstream robotic replanning impossible. Third is the **acute scarcity of high-fidelity 3D interaction data**: real-world hand interactions suffer from severe self-occlusion and complex physical contact forces, leaving existing motion capture datasets too small for broad cross-object generalization.

Inspired by human motor control—where humans establish a stable grasp before initiating functional manipulation—FlowHOI decomposes interaction generation into two distinct, specialized phases. It leverages continuous-time conditional flow matching to drastically accelerate sampling, while acquiring a robust grasping prior through automated high-fidelity reconstruction from large-scale egocentric videos. **Core idea: decouple HOI synthesis into geometry-centric grasping and semantics-centric manipulation via two-stage conditional flow matching with x-prediction, conditioned on hybrid 3D Gaussian scene tokens and pretrained on automated egocentric video reconstructions to deliver physically plausible, ultra-fast dexterous interaction generation.**

## Method

### Overall Architecture
FlowHOI takes as input a single-frame egocentric RGB image (from which initial hand pose $\mathbf{x}_{\text{init}}$ and object mesh geometry $\mathcal{M}$ are derived), a natural language command $T$, and a 3D Gaussian Splatting (3DGS) scene reconstruction $\mathcal{G}$. The system outputs a temporally coherent HOI trajectory $\mathbf{x}$ comprising bimanual MANO parameters, continuous 6D object poses, and per-joint signed contact distance vectors. The pipeline executes across two decoupled stages: Stage 1 generates approach-and-grasp hand motions using an egocentric video-pretrained grasping prior conditioned on local object geometry and grasp-focused text sub-instructions; Stage 2 generates the subsequent object manipulation trajectory, conditioned on hybrid 3D scene tokens, full language instructions, and the terminal grasp state imposed as a hard boundary constraint.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    In["Multimodal Input<br/>Single RGB + Command T + 3DGS Scene"] --> Prep["Unified State Tokenization<br/>MANO Hands + BPS Object + Scene Tokens"]
    
    subgraph S1["Stage 1: Grasping Generation"]
        direction TB
        G1["Video-Prior Grasp Flow Matching<br/>BPS Geometry + Sub-instruction Tg"]
        G2["Contact Alignment & Non-Penetration<br/>Continuous x-Prediction OT Path"]
        G1 --> G2
    end
    
    subgraph S2["Stage 2: Manipulation Generation"]
        direction TB
        M1["Hybrid 3D Scene Token Fusion<br/>Concerto Geometry + SceneSplat Semantics"]
        M2["Prefix Soft Inpainting & Hard Clamping<br/>Inter-Stage Smoothness Enforcement"]
        M3["Cross-Modal Motion-Text Alignment<br/>Bidirectional InfoNCE Contrastive Loss"]
        M1 --> M2 --> M3
    end
    
    Prep --> S1
    S1 -->|Terminal Grasp State Hard Constraint| S2
    S2 --> Out["Complete Temporal HOI Trajectory<br/>Retargetable to Allegro Hand Execution"]
```

### Key Designs

**1. Automated Large-Scale HOI Reconstruction Pipeline: unlocking high-fidelity contact supervision from in-the-wild video**

To overcome the scale limitations of existing hand-object datasets, FlowHOI designs an automated three-step reconstruction pipeline that lifts raw egocentric RGB video streams from EgoDex into metric, physically aligned 3D HOI training sequences. First, wrist motion trajectories are smoothed with a Gaussian kernel ($\sigma=2.0$) to detect the grasp-to-manipulation transition frame by identifying local velocity minima and abrupt heading changes ($\ge 30^\circ$). Second, across pre-transition frames where the target object remains static, SAM3 segments the object mask, DepthAnything3 provides metric depth back-projected into 3D camera space, and SAM3D reconstructs a metrically scaled 3D object mesh transformed into world coordinates. Third, MANO hand meshes are fitted via optimization-based inverse kinematics (IK), followed by gradient descent on the object translation offset $\Delta \boldsymbol{p}^o$ and MANO pose adjustment $\Delta \boldsymbol{\theta}$:
$$
\min_{\Delta \boldsymbol{p}^o, \Delta \boldsymbol{\theta}} \mathcal{L}_{\text{dist}} + \lambda_{\text{pen}} \mathcal{L}_{\text{pen}} + \lambda_{\text{reg}} \mathcal{L}_{\text{reg}}
$$
where $\mathcal{L}_{\text{dist}}$ penalizes Euclidean distances from fingerpad vertices to the object surface, $\mathcal{L}_{\text{pen}}$ penalizes negative signed distances to eliminate surface interpenetration, and $\mathcal{L}_{\text{reg}}$ preserves IK initialization fidelity. Propagating these optimized offsets across all pre-transition frames yields an aligned, physically plausible grasping dataset for pretraining.

**2. Geometry-Semantics Decoupled Optimal Transport Flow Matching: eliminating phase interference and speeding up inference**

Rather than relying on iterative diffusion sampling, FlowHOI adopts optimal transport conditional flow matching (OT-CFM) to model high-dimensional trajectories along straight probability paths. Crucially, the model replaces standard velocity field regression ($v$-prediction) with a direct clean data target prediction ($x$-prediction):
$$
\mathcal{L}_{\text{flow}}^g = \mathbb{E}_{\tau, \mathbf{x}_0, \mathbf{x}_1^g} \left[ \left\| f_{\theta}^g(\mathbf{x}_{\tau}^g, \tau, \mathbf{c}^g) - \mathbf{x}_1^g \right\|_2^2 \right]
$$
During grasping, the object is static, and the conditioner $\mathbf{c}^g$ includes only the MLLM-isolated grasp sub-instruction $T_g$, BPS-encoded object geometry $\mathcal{M}$, and initial hand state $\mathbf{x}_{\text{init}}$, entirely discarding distracting manipulation semantics. By directly predicting clean trajectory data on the low-dimensional physical manifold, the model prevents the high-frequency velocity integration errors that plague ODE solvers, eradicating temporal jitter across hand articulations.

**3. Hybrid 3D Scene Encoding with Dual Local-Global Context Injection: providing geometric awareness and collision avoidance**

In the manipulation phase, generating collision-free object and hand motions requires comprehensive 3D environmental awareness. FlowHOI samples Gaussian centroids from the background 3DGS scene via Farthest Point Sampling (FPS) and extracts dual-modality features: local geometric embeddings via Concerto and language-aligned semantic embeddings via SceneSplat. These features are dynamically fused through a learnable channel-wise sigmoid gate and combined with Fourier positional encodings:
$$
\mathbf{F} = \tilde{\mathbf{E}} + \sigma(\boldsymbol{\alpha}) \odot \tilde{\mathbf{U}}, \quad \mathbf{P} = \Psi([\mathbf{F}, \gamma(\mathbf{X})])
$$
To prevent cross-attention computation from scaling quadratically with dense scene points, a Perceiver bottleneck with learnable latent queries compresses the tokens into compact local features $\mathbf{S}_{\text{local}} \in \mathbb{R}^{L \times d_s}$. Concurrently, a coarse 3D occupancy voxel grid is processed by a Vision Transformer (ViT) into a single global scene token $\mathbf{S}_{\text{global}}$ modulated via AdaLN layers, establishing a dual-layer representation combining fine local contact affordances with coarse global obstacle avoidance.

**4. Inter-Stage Prefix Soft Inpainting and Bidirectional Motion-Text Alignment: enforcing physical continuity and semantic fidelity**

To guarantee smooth kinetic transitions between grasping and manipulation, the generated grasping trajectory $\mathbf{x}_{[0,t_g]}^g$ serves as an explicit conditioning prefix. During continuous ODE integration, FlowHOI softly inpaints the prefix into the noisy trajectory during early flow steps:
$$
\bar{\mathbf{x}}_{\tau}^m = \mathbf{M} \odot \mathbf{x}_{\tau}^m + (1 - \mathbf{M}) \odot \mathbf{x}_{[0,t_g]}^g \quad (\tau < 0.9)
$$
with a hard clamping constraint $\bar{\mathbf{x}}_{\tau}^m[t_g] \leftarrow \mathbf{x}_{t_g}^g$ applied at every ODE step. Inpainting is released for $\tau \ge 0.9$ to allow the network to globally harmonize transition boundaries. Furthermore, training incorporates a symmetric InfoNCE contrastive alignment loss $\mathcal{L}_{\text{align}} = \frac{1}{2}(\mathcal{L}_{\text{t2m}} + \mathcal{L}_{\text{m2t}})$ between motion encoder embeddings and frozen T5 language embeddings in a shared 512-dimensional latent space, grounding long-horizon manipulation directly in natural language semantics.

### Loss & Training
The framework trains grasping and manipulation networks independently. The grasping DiT model ($d=256$, 8 layers) trains for 500K steps, while the manipulation model ($d=512$, 8 layers) trains for 200K steps on an RTX 6000 Ada GPU with a total batch size of 64. The total objective balances flow matching and contrastive alignment:
$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{flow}} + \lambda_{\text{align}} \mathcal{L}_{\text{align}}
$$
with $\lambda_{\text{align}} = 0.1$. Optimization uses AdamW with an initial learning rate of $10^{-4}$, logit-normal time sampling, and classifier-free guidance (dropout probability 0.1, inference scale 2.5). At test time, a 50-step Euler integration solver synthesizes complete 200-frame trajectories in just 0.16 seconds.

## Key Experimental Results

### Main Results
FlowHOI is evaluated against leading diffusion-based HOI baselines (DiffH2O and LatentHOI) on GRAB (mocap interactions without scene) and HOT3D (in-the-wild egocentric recordings with 3D scenes). Metrics evaluate geometric contact quality (Interpenetration Volume IV, Interpenetration Depth ID, Contact Ratio CR), motion semantics (Action Recognition accuracy AR, Diversity SD/OD), and real physical feasibility inside Isaac Gym physics simulation (Success Rate SR, Holding Time HT):

| Dataset | Method | Interpen. Vol. IV (cm³ ↓) | Interpen. Depth ID (cm ↓) | Contact Ratio CR (% ↑) | Action Recog. AR (↑) | Physics Sim. SR (% ↑) | Holding Time HT (s ↑) | Inference Time (s ↓) |
|---|---|---|---|---|---|---|---|---|
| **GRAB** | Real Mocap | 6.49 | 0.43 | 6.62 | 1.00 | 77.06 | 2.40 | - |
| GRAB | DiffH2O (SIGGRAPH A'24) | 13.11 | 1.32 | 8.14 | 0.87 | 33.03 | 0.35 | 6.34 |
| GRAB | LatentHOI (CVPR'25) | 13.76 | 0.99 | 9.18 | 0.78 | 28.44 | 0.29 | 3.57 |
| GRAB | **Ours (FlowHOI)** | **10.93** | **1.28** | **6.85** | **0.95** | **55.96** | **1.50** | **0.16** |
| **HOT3D** | Real Mocap | 2.88 | 0.63 | 1.69 | 1.00 | 6.67 | 0.08 | - |
| HOT3D | DiffH2O (SIGGRAPH A'24) | 3.25 | 0.66 | 2.07 | 0.71 | 4.00 | 0.03 | 6.54 |
| HOT3D | LatentHOI (CVPR'25) | 1.54 | 0.44 | 1.59 | 0.65 | 0.00 | 0.00 | 3.21 |
| HOT3D | **Ours (FlowHOI)** | **3.36** | **0.72** | **2.14** | **0.78** | **5.33** | **0.03** | **0.16** |

### Ablation Study
Ablations investigate prediction targets, text conditioning, and 3D scene representations:

**Table 1: Prediction Target Ablation on GRAB (Smoothness & Jerk Dynamics)**

| Prediction Target | Positional Jerk (m/s³ ↓) | Angular Jerk (rad/s³ ↓) | Local Pos. Accel. (m/s² ↓) | Local Rot. Accel. (rad/s² ↓) | Note |
|---|---|---|---|---|---|
| $v$-prediction (standard flow velocity) | 4.9721 | 137.9271 | 0.1232 | 3.2414 | Error accumulation during ODE integration causes severe finger jitter |
| **$x$-prediction (Ours)** | **0.0438** | **0.4071** | **0.0055** | **0.0339** | **Jerk reduced by two orders of magnitude; smooth, natural finger articulation** |

**Table 2: Text Encoder and Scene Conditioning Ablation**

| Configuration | Action Recog. AR (↑) | Final Displace. Error FDE (m ↓) | Note |
|---|---|---|---|
| w/o scene context | 0.73 | 0.33 | Lacks spatial obstacles awareness, resulting in collision drifts |
| PointNet++ Point Cloud | 0.59 | 0.44 | Lacks semantic grounding and struggles with dense Gaussian points |
| Geometric Only (Concerto) | 0.75 | 0.26 | Captures spatial topology but lacks object-functional semantic context |
| Semantic Only (SceneSplat) | 0.73 | 0.30 | Identifies target concepts but degrades in surface metric accuracy |
| **Hybrid Fused Scene (Ours)** | **0.78** | **0.24** | **Gated fusion + Perceiver compression achieves optimal spatial-semantic control** |
| CLIP Text Encoder | 0.89 | - | Coarser action-level semantic grounding |
| **T5 + Contrastive Alignment** | **0.94** | - | **Significantly tightens alignment between command and motion trajectory** |

### Key Findings
- **Breakthrough in Dynamical Feasibility**: Retargeted to a 16-DoF Allegro Hand via PyRoki IK and tracked by DexTrack in Isaac Gym, FlowHOI reaches 55.96% task success on GRAB—a 1.7x gain over DiffH2O (33.03%)—with average holding time increased fourfold (1.50s vs 0.35s).
- **$x$-Prediction Eliminates Kinetic Tremor**: Predicting clean trajectory data forces the flow to stay on the low-dimensional interaction manifold, dropping angular jerk from 137.9 to 0.4 rad/s³ and eliminating unnatural finger twitches.
- **40x Inference Speedup**: Flow matching along optimal transport paths synthesizes a 200-frame sequence in 0.16 seconds with 50 Euler steps, compared to 6.34 seconds for DiffH2O, unlocking real-time reactive robotic planning.
- **Real-Robot Physical Deployment**: Tested across two Franka Panda arms equipped with Allegro Hand v5 units, FlowHOI successfully executes four contact-rich real-world tasks (drinking, two-container pouring, tilting, and squeezing), demonstrating embodiment-agnostic transferability.

## Highlights & Insights
- **Decoupled Two-Phase Flow Synthesis**: Rather than entangling grasp stability with long-horizon manipulation, separating geometry-centric grasping from semantics-centric manipulation prevents mutual interference and stabilizes contact dynamics.
- **Manifold-Regularized Flow Matching**: Demonstrating that high-dimensional HOI spaces possess very thin physical manifolds, the adoption of $x$-prediction resolves the high-frequency divergence inherent to velocity-based ODE sampling in robotic manipulation.
- **Automated In-the-Wild Video Data Engine**: Synthesizing SAM3, DepthAnything3, and SAM3D with contact-energy IK optimization creates a scalable data flywheel that converts unlabeled egocentric videos into high-precision 3D HOI supervision.

## Limitations & Future Work
- **Reliance on Initial Perception**: The pipeline requires clean initial hand poses and object 6D mesh estimations; under heavy initial occlusion or extreme reflections, defective mesh reconstructions degrade downstream trajectories.
- **Kinematic Formulation Lacks Explicit Force Modeling**: The generated representation is geometric and kinematic. Frictional contacts, material compliance, and fluid dynamics are unmodeled and must be absorbed by downstream impedance tracking controllers.
- **Extension to Mobile Bimanual Whole-Body Systems**: Expanding the framework to mobile manipulators and integrating interaction flow matching with general physics-informed world models remain compelling frontiers.

## Related Work & Insights
- **vs DiffH2O (SIGGRAPH Asia 2024)**: DiffH2O relies on a monolithic diffusion model taking 6.34s per sequence and frequently slips during contact; FlowHOI achieves a 40x speedup and significantly lower interpenetration through two-stage flow matching.
- **vs LatentHOI (CVPR 2025)**: While LatentHOI reports high heuristic contact scores, its trajectories drop objects in Isaac Gym (SR 28.44% on GRAB, 0% on HOT3D); FlowHOI focuses on dynamic executability and nearly doubles simulation success.
- **Transferable Insight**: Manifold-preserving $x$-prediction flow matching is directly applicable to other contact-critical robotics domains (e.g., legged locomotion and humanoid whole-body loco-manipulation) requiring strict temporal smoothness.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering adoption of conditional flow matching and geometry-semantics decoupling for HOI generation, paired with an automated egocentric reconstruction pipeline.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across geometric metrics, kinematic jerk, action semantics, Isaac Gym dynamics, and real-world dual-arm dexterous execution.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear conceptual exposition, meticulous mathematical formulations, and compelling empirical validation.
- Value: ⭐⭐⭐⭐⭐ Bridges the embodiment gap between human egocentric interaction and multi-fingered robot hands, establishing a scalable foundation for generalizable manipulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] World Models for Learning Dexterous Hand-Object Interactions from Human Videos](https://en.papernotes.org/ECCV2026/robotics/world_models_for_learning_dexterous_hand-object_interactions_from_human_videos/)
- [\[NeurIPS 2026\] Revisiting Embodied Chain-of-Thought for Generalizable Robot Manipulation](revisiting_embodied_chain-of-thought_for_generalizable_robot_manipulation.md)
- [\[NeurIPS 2026\] OmniDex: Scaling Dexterous Hand Grasping to Diverse Cluttered Scenes](https://en.papernotes.org/NeurIPS2026/robotics/omnidex_scaling_dexterous_hand_grasping_to_diverse_cluttered_scenes/)
- [\[CVPR 2025\] ManiVideo: Generating Hand-Object Manipulation Video with Dexterous and Generalizable Grasping](../../CVPR2025/robotics/manivideo_generating_hand-object_manipulation_video_with_dexterous_and_generaliz.md)
- [\[NeurIPS 2026\] NoTVLA: Semantics-Preserving Robot Adaptation via Narrative Action Interfaces](notvla_semantics-preserving_robot_adaptation_via_narrative_action_interfaces.md)

</div>

<!-- RELATED:END -->
