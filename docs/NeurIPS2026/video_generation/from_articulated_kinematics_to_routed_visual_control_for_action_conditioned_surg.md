---
title: "From Articulated Kinematics to Routed Visual Control for Action-Conditioned Surgical Video Generation"
date: 2026-10-30
content_hash: cba5fe82b262938c
description: "NeurIPS 2026 paper note on KVLR: Lifting articulated surgical kinematics to an image-aligned action field with hierarchical physical routing for faithful, realistic, and efficient video generation."
tags:
  - Video Generation
  - Surgical Robotics
  - Action-Conditioned Generation
  - Diffusion Models
  - Mixture of Experts
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/from_articulated_kinematics_to_routed_visual_control_for_action_conditioned_surg/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/from_articulated_kinematics_to_routed_visual_control_for_action_conditioned_surg/) for clean math rendering, diagrams, and cross-venue search.

# From Articulated Kinematics to Routed Visual Control for Action-Conditioned Surgical Video Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.08712](https://arxiv.org/abs/2605.08712)  
**Project**: [https://arlo0o.github.io/KVLR-project/](https://arlo0o.github.io/KVLR-project/)  
**Area**: Video Generation  
**Keywords**: Surgical Video Generation, Articulated Kinematics, Image-Aligned Action Field, Hierarchical Routing, Action-Adaptive Efficient Generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/from_articulated_kinematics_to_routed_visual_control_for_action_conditioned_surg/](https://en.papernotes.org/NeurIPS2026/video_generation/from_articulated_kinematics_to_routed_visual_control_for_action_conditioned_surg/)  

## TL;DR
To resolve the representational mismatch between low-dimensional robot kinematics and high-dimensional surgical scene evolution, KVLR lifts articulated controls into a 9-channel pixel-aligned Kinematic-to-Visual Action Field (KVA-Field) and adaptively routes computation across physical modalities and motion scales, delivering state-of-the-art action faithfulness and visual fidelity alongside a $4\times$ latency reduction via significance-driven sparse distillation.

## Background & Motivation
In robot-assisted minimally invasive surgery, action-conditioned video generation is emerging as a cornerstone capability for procedural simulation, surgical skill training, policy pre-training, and interactive "what-if" counterfactual scenario exploration. Given an initial laparoscopic reference frame, surgical text instructions, and a commanded robotic manipulator trajectory, the generative framework must synthesize video sequences with strict physical causality, realistic soft-tissue deformation, and millimeter-level instrument positioning. However, existing video diffusion models heavily rely on unstructured natural language prompts or coarse trajectory points that lack geometric grounding and fail to capture articulated multi-link rotations; conversely, approaches conditioning on dense visual guidance (such as ground-truth depth, optical flow, or panoptic segmentation masks) incur prohibitive annotation costs and cannot be obtained during real-time robotic deployment.

The fundamental tension stems from the severe dimensional mismatch between the input control interface and the output pixel space: robotic surgical systems provide sparse, low-dimensional kinematic vectors (describing tool-tip Cartesian coordinates, wrist orientation angles, and gripper closure states), whereas the generative backbone must govern the non-linear spatio-temporal evolution of complex surgical scenes. When previous methods directly inject raw kinematic vectors into diffusion backbones via cross-attention or standard ControlNet branches, the network is forced to simultaneously learn both 3D-to-2D spatial re-projection and dense appearance rendering within a monolithic channel. This creates severe optimization bottlenecks, resulting in tool tearing, structural distortion, trajectory lag, and uniform computational waste across static background anatomy and dynamic instrument tips.

This paper tackles the challenge by decoupling geometric spatial alignment from conditional physical modeling: projecting articulated states into an image-aligned action field and dynamically routing conditional computation according to localized physical requirements. **Core idea: lift sparse articulated kinematics into a 9-channel pixel-aligned Kinematic-to-Visual Action Field (KVA-Field), employ a two-tier hierarchical routing mechanism across physical modalities and motion scales under kinematic-prior regularization, and leverage routing-induced sparsity for action-adaptive efficient generation.**

## Method

### Overall Architecture
KVLR builds on a Diffusion Transformer (DiT) architecture, adopting a progressive two-stage conditioning framework. Given a reference frame $I^{\mathrm{ref}}$, text prompt $y$, and an articulated kinematic sequence $\mathbf{a}_{1:T}$, the framework executes across four sequential stages: first, raw kinematic states are deterministically unprojected into a 9-channel image-aligned Kinematic-to-Visual Action Field (KVA-Field) via camera parameters; second, shared action features are dynamically routed through a two-tier MoE mechanism governing physical modalities (Tier-1) and localized motion scales (Tier-2); third, the routed control signals are regularized via Kinematic-Prior Adaptive Load Balancing (KP-ALB), Spatiotemporal Routing Consistency (SRC), and a capacity predictor before being injected into the DiT backbone via zero-initialized residual layers; finally, token-level significance scores derived from the action field enable action-aware distillation and sparse feature reuse for accelerated inference.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Inputs: Reference Image / Text Prompt / Articulated Actions a1:T"] --> B["KVA-Field Construction<br/>9-Channel Pixel-Aligned Semantics/Depth/Rotation/Velocity/Acceleration"]
    B --> C["Hierarchical Routing<br/>Tier-1 Modality Selection + Tier-2 Motion-Scale Matching"]
    C --> D["Kinematic-Prior Regularization<br/>KP-ALB Physical Energy Balance + SRC Spatiotemporal Consistency"]
    D --> E["Zero-Initialized Residual Injection<br/>Inject Conditional Features into DiT Video Backbone"]
    E --> F["Action-Adaptive Efficient Generation<br/>Action-Aware Distillation + Significance-Driven Sparse Caching"]
    F --> G["Output: Action-Aligned High-Fidelity Surgical Video"]
```

### Key Designs

**1. KVA-Field Construction: Decoupling Spatial Alignment from Physical Synthesis**

To eliminate the spatial representation bottleneck when mapping 1D robotic joint variables to dense image frames, KVLR lifts articulated kinematic actions into a 9-channel pixel-aligned Kinematic-to-Visual Action Field $K_t \in \mathbb{R}^{H \times W \times 9}$. The surgical instrument is modeled as an articulated chain comprising a shaft, wrist, and two opposing gripper jaws, with frame-wise kinematic state $a_t = [p_t, r_t, q_t^{\mathrm{sw}}, q_t^{\mathrm{lg}}, q_t^{\mathrm{rg}}] \in \mathbb{R}^9$. Using calibrated camera projection, this geometric configuration is rasterized into five decoupled physical modalities at each pixel coordinate $(h, w)$:
$$K_t(h, w) = [s_t(h, w), d_t(h, w), \rho_t(h, w), v_t(h, w), \alpha_t(h, w)]$$
where $s_t \in \mathbb{R}^3$ denotes part-aware semantic masks for shaft, wrist, and grippers; $d_t \in \mathbb{R}$ is the rendered camera depth; $\rho_t \in \mathbb{R}$ represents the local projected tool orientation; $v_t \in \mathbb{R}^3$ is projected 2D velocity; and $\alpha_t \in \mathbb{R}$ is acceleration magnitude. Incorporating dynamic velocity and acceleration explicitly informs the generative backbone not only of where the tool is positioned, but how fast and along which trajectory it transitions.

**2. Hierarchical Routing: Disentangling Physical Modalities and Motion Scales**

Applying uniform, monolithic conditional convolutions over all 9 channels causes gradient interference across static geometry and rapid dynamic motion. KVLR addresses this with a two-tier hierarchical Mixture-of-Experts (MoE) conditioning network:
- **Tier-1 Cross-Modality Routing**: The outer layer contains 5 modality-specific expert branches $\mathcal{E}_{\mathrm{mod}} = \{E_i\}_{i=1}^5$, where each expert is structurally constrained to process solely its designated channel subset. An outer router $G_{\mathrm{outer}}$ ingests pooled action features concatenated with diffusion timestep embeddings $\tau(t)$ to generate a Softmax distribution, executing sparse Top-$k$ ($k=2$) modality selection per spatial region.
- **Tier-2 Intra-Modal Motion-Scale Routing**: Inside each activated modality branch, three specialized sub-experts cater to diverse surgical motion regimes, governed by a per-token Top-1 inner router $G_{\mathrm{inner}}$:
  1. *Fine Manipulation Sub-Expert*: Built with $1\times 1$ and dilated $3\times 3$ convolutions to capture localized, high-frequency deformations like needle grasping, suturing knots, and puncture transitions;
  2. *Transport Motion Sub-Expert*: Features large-kernel $7\times 7$ depthwise convolutions and global pooling to model broad sweeping maneuvers across the surgical field;
  3. *Skip Sub-Expert*: An identity shortcut delivering zero-compute forwarding for static tissue backgrounds and unmanipulated regions.

**3. Kinematic-Prior Regularization: Physically Grounded Load Balancing and Temporal Coherence**

Standard MoE models rely on uniform load balancing losses that penalize naturally skewed expert utilization, conflicting with surgical reality where static frames demand semantic/depth processing while fast needle insertion demands velocity/acceleration processing. KVLR introduces physically grounded regularization based on action field energy:
Local physical magnitudes $e_t(u)$ are extracted across modalities for each token $u$ and normalized into a frame-level physical signal $\pi_i(K_t)$. Setting the realized sparse routing load to $\ell_i = f_i P_i$ (token assignment fraction multiplied by mean probability), the Kinematic-Prior Adaptive Load Balancing (KP-ALB) objective is defined as:
$$\mathcal{L}_{\mathrm{KP\text{-}ALB}} = \sum_{i \in \mathcal{M}} \left(\ell_i - \pi_i(K_t)\right)^2$$
To prevent inter-frame expert oscillation that causes tool flickering, the Spatiotemporal Routing Consistency (SRC) loss restricts routing distribution smoothness specifically within the instrument foreground:
$$\mathcal{L}_{\mathrm{SRC}} = \frac{1}{T-1} \sum_{t=1}^{T-1} \sum_{h, w} M_{\mathrm{tool}}^{(t)}(h, w) \, \left\|R_t(h, w) - R_{t-1}(h, w)\right\|_2^2$$
where $M_{\mathrm{tool}}^{(t)}$ is the tool semantic mask and $R_t$ represents the continuous routing probabilities. Additionally, a lightweight $1\times 1$ convolutional Capacity Predictor optimized via BCE loss $\mathcal{L}_{\mathrm{CP}}$ enables $\mathcal{O}(1)$ dynamic expert thresholding during inference.

**4. Action-Adaptive Efficient Generation: Distillation Coupled with Significance-Driven Execution**

Hierarchical routing naturally exposes computation-light spatial regions. KVLR exploits this sparsity through an efficient variant, KVLR-fast:
- *Action-Aware Distillation*: Distills the 50-step teacher into a 4-step student generator. In addition to velocity prediction matching $\mathcal{L}_{\mathrm{pred}}$, the student is supervised via routing KL divergence $\mathcal{L}_{\mathrm{route}}$ and intermediate control representation loss $\mathcal{L}_{\mathrm{ctrl}}$, ensuring action-following capabilities do not collapse under reduced denoising steps.
- *Significance-Driven Execution and Temporal Caching*: Each latent token receives a significance score:
  $$s(u) = w_m e_{\mathrm{motion}}(u) + w_t m_{\mathrm{tool}}(u) + w_r c_{\mathrm{route}}(u) + w_f q_{\mathrm{fine}}(u) - w_s p_{\mathrm{skip}}(u)$$
  Tokens are partitioned into three execution tiers: Top 20% high-significance tokens undergo full control evaluation; the next 30% medium-significance tokens perform light updates reusing routing decisions; and the remaining 50% low-significance tokens completely reuse cached control residuals from preceding frames. Coupled with adaptive frame refresh intervals, this scheme slashes execution latency with negligible precision loss.

### Loss & Training
The overall training loss combines flow-matching generative supervision with kinematic-prior constraints:
$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{Flow}} + \lambda_1 \mathcal{L}_{\mathrm{KP\text{-}ALB}} + \lambda_2 \mathcal{L}_{\mathrm{SRC}} + \lambda_3 \mathcal{L}_{\mathrm{CP}} + \lambda_{\mathrm{sub}} \mathcal{L}_{\mathrm{sub}}$$
with weighting hyperparameters $\lambda_1 = 0.01$, $\lambda_2 = 0.005$, $\lambda_3 = 0.01$, and $\lambda_{\mathrm{sub}} = 0.005$. Training follows a two-stage progressive protocol: stage 1 adapts the DiT backbone to surgical domains via text-only conditioning, while stage 2 enables joint text-and-action training with a 3-phase routing capacity schedule (dense soft fusion $\rightarrow$ linear annealing $\rightarrow$ sparse Top-2 selection). For KVLR-fast, compute-budget regularization $\mathcal{L}_{\mathrm{budget}}$ and temporal feature consistency $\mathcal{L}_{\mathrm{temp}}$ are applied across 24 NVIDIA H20 GPUs.

## Key Experimental Results

### Main Results
Evaluation was conducted on the newly curated KASA benchmark (1,047 scenes, 105,175 frames across Knotting, NeedleGrasping, and NeedlePuncture). Action faithfulness was quantified using an independently trained Grounded SAM to extract tool masks and calculate Chamfer Distance (CD ↓), Temporal IoU (TI ↑), and Area Flicker (AF ↓); visual realism was evaluated with PSNR, SSIM, FID, and FVD.

| Method | Conditioning Type | Knotting CD ↓ / FID ↓ | NeedleGrasping CD ↓ / FID ↓ | NeedlePuncture CD ↓ / FID ↓ | Avg Latency (576×1024) |
|---|---|---|---|---|---|
| Wan-2.2 | Text-only | 169.35 / 45.30 | 135.80 / 48.20 | 98.15 / 40.10 | 11.85 s |
| OpenSora-2.0 | Text-only | 173.42 / 47.50 | 140.56 / 50.40 | 102.67 / 42.30 | - |
| Cosmos-H-Surgical* | Raw Kinematics (ControlNet) | 120.21 / 24.46 | 95.51 / 25.87 | 68.24 / 19.72 | 4.32 s |
| SurgSora† | Dense Visual (Depth/Flow) | 119.50 / 24.15 | 94.80 / 25.40 | 67.50 / 19.35 | 18.25 s |
| OpenSora-2.0† | Dense Visual (Depth/Flow) | 113.80 / 16.80 | 91.10 / 18.95 | 61.40 / 12.90 | 25.60 s |
| **KVLR (Ours)** | KVA-Field + Hierarchical Routing | **110.57** / **14.78** | **89.22** / **16.60** | **60.90** / **11.75** | 23.39 s |
| **KVLR-fast (Ours)** | Distillation + Significance Cache | **114.32** / **18.25** | **91.85** / **20.15** | **63.45** / **14.60** | **1.88 s** |

*(\* denotes raw 1D action vector conditioning; † denotes dense visual conditioning requiring unavailable test-time inputs)*

### Ablation Study
Parameter-matched architectural ablations (~12.06B parameters) and kinematic loss ablations reveal the isolated contribution of each component:

| Config | Params | CD ↓ | TI ↑ | FID ↓ | PSNR ↑ | Latency (s) ↓ | Note |
|---|---|---|---|---|---|---|---|
| Text-only Baseline | 11.00B | 138.88 | 0.57 | 93.31 | 12.80 | 4.59 | Lacks explicit geometric grounding |
| + Raw Action Vector (Direct Injection) | 12.06B | 111.11 | 0.69 | 79.56 | 15.08 | 4.61 | Spatial misalignment bounds control gain |
| + KVA-Field Lifting (Direct Injection) | 12.06B | 96.45 | 0.78 | 45.20 | 17.65 | 4.68 | Pixel alignment drives massive accuracy jump |
| + Tier-1 Cross-Modality Routing | 12.05B | 91.30 | 0.84 | 26.85 | 19.34 | 4.66 | Decouples physical modality features |
| + Tier-1 + Tier-2 Hierarchical Routing | 12.06B | **86.89** | **0.89** | **14.37** | **20.82** | 4.64 | Multi-scale specialization achieves best metrics |
| Full Model w/o KP-ALB (Uniform Balance) | 12.06B | 94.30 | 0.85 | 21.65 | - | - | Uniform constraint destroys physical distribution |
| Full Model w/o SRC (No Temporal Reg) | 12.06B | 90.12 | 0.81 | 17.50 | - | - | Expert switching sparks tool flickering (AF 8.75) |
| Full Model w/o CP (No Capacity Predictor) | 12.06B | 89.45 | 0.87 | 16.20 | - | - | Unpredictable routing impairs continuous trajectories |

### Key Findings
- **Pixel-aligned action lifting resolves the core control bottleneck**: Under identical parameter budgets, substituting raw 1D vectors with KVA-Field drops CD from 111.11 to 96.45 and FID from 79.56 to 45.20, confirming that explicit geometric unprojection is critical for articulated consistency.
- **Physical priors outshine empirical load balancing**: Replacing KP-ALB with conventional uniform balancing degraded CD by 7.41 and FID by 7.28. Removing SRC more than doubled Area Flicker (4.48 $\rightarrow$ 8.75), demonstrating that surgical video generation requires physically anchored routing constraints rather than equal expert allocation.
- **Action-aware distillation breaks the speed-accuracy trade-off**: Standard 4-step distillation (DMD2) severely degraded action faithfulness (CD increased from 86.89 to 98.45). In contrast, KVLR-fast preserved strong control fidelity (CD 89.87) while delivering a $92\%$ reduction in overall inference latency.

## Highlights & Insights
- **Lifting low-dimensional kinematics into an image-aligned action field**: Formulating forward kinematics as five decoupled physical channels (semantics, depth, rotation, velocity, acceleration) provides generative models with grounded spatial guidance, freeing DiT capacity from solving inverse camera geometry.
- **Hierarchical two-tier routing tailored to surgical dynamics**: Disentangling modality selection from motion-scale specialization perfectly matches the heavy-tailed dynamics of surgery, dedicating computation to high-velocity instrument tips while assigning zero-cost identity routing to static tissue.
- **Significance-driven execution bridging world models and real-time robotics**: Extracting spatial-temporal token significance directly from kinematic energy and routing confidence provides a principled framework for sparse diffusion execution, making embodied surgical simulation interactively viable.

## Limitations & Future Work
- **Biomechanic contact dynamics and tissue tearing**: While articulated tool trajectories are faithfully preserved, non-linear soft-tissue deformations, bleeding fluids, and suturing tissue tearing rely primarily on generative DiT priors rather than explicit finite element physics.
- **Generalization across diverse surgical tools and laparoscopic smoke**: Benchmark validation was concentrated on needle-driver procedures in prostatectomy (SAR-RARP). Under intense electrocautery smoke or multi-arm occlusion, tracking noise from DPT could propagate into KVA-Field generation errors.
- **Future Directions**: Integrating force-torque sensor readings and tactile feedback channels into the KVA-Field to construct a multi-sensory closed-loop surgical world model.

## Related Work & Insights
- **vs SurgSora (MICCAI 2025)**: SurgSora relies on dense optical flow, depth maps, and segmentation masks unavailable during deployment; KVLR operates directly on sparse kinematic vectors while outperforming SurgSora across both CD and FID.
- **vs Cosmos-H-Surgical (2026)**: Cosmos-H-Surgical feeds raw trajectory vectors directly into diffusion layers, suffering geometric drift during delicate knotting tasks; KVLR achieves an 8.0% lower CD on knotting via structured pixel lifting.
- **vs General Video Generators (Wan-2.2 / OpenSora)**: Natural language conditioning cannot govern sub-millimeter tool actions and suffers from anatomical hallucinations; KVLR demonstrates how structured physical routing can adapt general DiTs to high-precision domain-specific robotics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering paradigm lifting articulated kinematics to pixel-aligned action fields with hierarchical physical routing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across KASA benchmarks, zero-shot GraSP transfer, centerline trajectory tracking, and thorough parameter-matched ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formalization, coherent narrative flow, and lucid exposition of engineering trade-offs.
- Value: ⭐⭐⭐⭐⭐ Major leap forward for surgical robot simulation, policy validation, and counterfactual embodied intelligence.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] SPIRAL: Self-Evolving Action-Conditioned Video Generation via Reflective Planning](https://en.papernotes.org/NeurIPS2026/video_generation/spiral_self-evolving_action-conditioned_video_generation_via_reflective_planning/)
- [\[CVPR 2025\] Articulated Kinematics Distillation from Video Diffusion Models](../../CVPR2025/video_generation/articulated_kinematics_distillation_from_video_diffusion_models.md)
- [\[ECCV 2026\] WildWorld: A Large-Scale Dataset for Action-Conditioned World Modeling with Explicit State Annotations](https://en.papernotes.org/ECCV2026/video_generation/wildworld_a_large-scale_dataset_for_action-conditioned_world_modeling_with_expli/)
- [\[CVPR 2026\] StoryTailor: A Zero-Shot Pipeline for Action-Rich Multi-Subject Visual Narratives](../../CVPR2026/video_generation/storytailora_zero-shot_pipeline_for_action-rich_multi-subject_visual_narratives.md)
- [\[ECCV 2026\] EraseSAE: Surgical Concept Erasure in Text-to-Video Diffusion Models via Sparse Autoencoders](https://en.papernotes.org/ECCV2026/video_generation/erasesae_surgical_concept_erasure_in_text-to-video_diffusion_models_via_sparse_a/)

</div>

<!-- RELATED:END -->
