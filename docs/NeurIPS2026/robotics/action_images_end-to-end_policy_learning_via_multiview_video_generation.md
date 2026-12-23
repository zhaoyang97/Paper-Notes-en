---
title: >-
  [Paper Note] Action Images: End-to-End Policy Learning via Multiview Video Generation
description: >-
  [NeurIPS 2026][Video Generation][World Action Models] Translates 7-DoF robot control into pixel-grounded multi-view action images, enabling a pretrained video backbone to act as a zero-shot policy without separate action heads.
tags:
  - Robotics
  - Video Generation
  - World Action Models
  - Robot Policy Learning
  - Multiview Video Generation
date: 2026-10-29
content_hash: 87f9d5b653c44305
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/action_images_end-to-end_policy_learning_via_multiview_video_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/action_images_end-to-end_policy_learning_via_multiview_video_generation/) for clean math rendering, diagrams, and cross-venue search.

# Action Images: End-to-End Policy Learning via Multiview Video Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2604.06168](https://arxiv.org/abs/2604.06168)  
**Paper**: [https://arxiv.org/abs/2604.06168](https://arxiv.org/abs/2604.06168)  
**Code**: [https://ActionImages.github.io](https://ActionImages.github.io)  
**Area**: Robotics  
**Keywords**: World Action Models, Multiview Video Generation, Pixel-Grounded Action, Zero-Shot Policy, Embodied Manipulation  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/action_images_end-to-end_policy_learning_via_multiview_video_generation/](https://en.papernotes.org/NeurIPS2026/robotics/action_images_end-to-end_policy_learning_via_multiview_video_generation/)  

## TL;DR
Translating 7-DoF robot actions into multi-view pixel-grounded Gaussian action images enables a unified Wan 2.2 video generative backbone to serve directly as a zero-shot manipulation policy without separate action heads.

## Background & Motivation
World action models (WAMs) have emerged as a promising foundation for robotic intelligence, leveraging large-scale pretrained video generative models to simulate complex physical dynamics and predict future environmental observations. However, a model's superior capability in video synthesis does not naturally translate into strong policy generalization. While a model can synthesize physically plausible future visual rollouts, it often fails when tasked with determining the precise low-dimensional control commands required to interact with unseen objects in novel environments. This divergence between video prediction generalization and control policy generalization represents a primary bottleneck in embodied world modeling.

The root cause lies in the structural discrepancy between control representations and visual observation modalities. Existing approaches typically adhere to one of two paradigms: they either append an external policy network or action decoder on top of video latent representations to extract low-dimensional control signals, or adapt video diffusion architectures to synthesize non-pixel-grounded continuous action vectors. In both setups, the predictive visual priors internalized by the video foundation model remain isolated from action execution. The responsibility of generalizing across diverse scenes is thus transferred to a specialized control interface, where cross-embodiment and viewpoint transfer frequently break down.

This paper tackles policy generalization at the representation level by casting action generation directly into the visual domain. **Core idea: project 7-DoF robot actions into multi-view pixel-grounded Gaussian heatmaps ("Action Images") and jointly model observation and action sequences within a unified video latent space, allowing the pretrained video backbone itself to execute zero-shot manipulation without any dedicated policy head.**

## Method

### Overall Architecture
Action Images formulates end-to-end policy learning as conditional multi-view video generation. Given language task instructions, initial multi-view RGB observations, and optional camera parameter trajectories, the model autoregressively or diffusion-generates future multi-view visual scenes alongside temporally synchronized action image sequences. The synthesized action heatmaps are subsequently decoded back into executable 7-DoF robot control vectors via an analytic multi-view geometric procedure.

The end-to-end framework comprises three primary components: translating 7-DoF actions into semantic 3D points and rendering them as multi-view RGB Gaussian action images; packing video and action latents into a unified temporal sequence to train the Wan 2.2 backbone under multi-task masking flow matching; and executing ray casting across views to deterministically decode continuous 7-DoF action trajectories at test time.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Text Instructions + Initial Multi-view Observations"] --> B["7-DoF Action Spatial Projection & Action Image Rendering"]
    B --> C["Multi-view Observation & Action Latent Packing with Masked Flow Matching"]
    C --> D["Wan 2.2 Video Backbone Joint Denoising Generation"]
    D --> E["Cross-view Ray Casting & Geometric Action Decoding"]
    E --> F["Output: Directly Executable 7-DoF Robot Control Actions"]
```

### Key Designs

**1. 7-DoF Action Spatial Projection & Multi-view Gaussian Heatmap Rendering: Bridging Control and Visual Modalities**
Standard robotic manipulators rely on a 7-dimensional control vector $\mathbf{a}_t = [\mathbf{p}_t, \boldsymbol{\theta}_t, g_t] \in \mathbb{R}^7$, comprising end-effector Cartesian position $\mathbf{p}_t$, orientation $\boldsymbol{\theta}_t$, and gripper state $g_t$. To render control natively intelligible to standard 2D/3D video transformers, the 7-DoF action is parameterized as three semantic 3D spatial points: an end-effector position point $\mathbf{q}_t^{\text{pos}} = \mathbf{p}_t$, an up point $\mathbf{q}_t^{\text{up}}$, and a normal point $\mathbf{q}_t^{\text{normal}}$ positioned at a fixed distance $\ell$ along the canonical gripper frame:
$$\mathbf{q}_t^{\text{up}} = \mathbf{p}_t + \ell \mathbf{R}(\boldsymbol{\theta}_t) \mathbf{e}_x, \qquad \mathbf{q}_t^{\text{normal}} = \mathbf{p}_t + \ell \mathbf{R}(\boldsymbol{\theta}_t) (-\mathbf{e}_z)$$
where $\mathbf{R}(\boldsymbol{\theta}_t) \in SO(3)$ is the rotation matrix. Using camera projection matrices $\pi_t^{(v)}$, these 3D landmarks are projected onto the image planes of viewpoint $v$ and rasterized into a three-channel Gaussian action image $\mathbf{A}_t^{(v)} \in \mathbb{R}^{H \times W \times 3}$. The R channel maps the position landmark, the G channel maps the normal direction, and the B channel renders the up landmark with a Gaussian standard deviation $\sigma = 0.05$. Crucially, for background pixels where the Gaussian response drops below $0.25$, the continuous binary gripper openness $g_t$ is injected via scaled intensity $0.25 \cdot g_t$. This aligns action representation in spatial resolution, frame rate, and channel geometry with standard RGB videos.

**2. Latent Sequence Packing & Multi-task Masked Flow Matching: Unifying Joint Generation, Planning, and Video Labeling**
To train a single video foundation model across heterogeneous observation-action distributions, RGB clips $\mathbf{V}_{1:T}^{(v)}$ and aligned action image sequences $\mathbf{A}_{1:T}^{(v)}$ are mapped into latent space via a shared 3D-VAE and concatenated temporally into a unified token stream $\mathbf{X}_v = [\mathbf{V}_{1:T}^{(v)}, \mathbf{A}_{1:T}^{(v)}] \in \mathbb{R}^{(2T) \times h \times w \times c}$. During pretraining and fine-tuning, flexible latent token masks $\mathbf{M}$ are sampled across four distinct generative objectives:
- **Action & Video Joint Generation**: Masking both future video and action tokens given only the initial observation frame, compelling the network to jointly plan future visual states and robot motions.
- **Action-Conditioned Video Prediction**: Exposing ground-truth action tokens while masking future observation tokens to serve as a conventional action-steered world simulator.
- **Video-to-Action Inverse Dynamics Labeling**: Masking action tokens given observed video clips, transforming the generative backbone into an automated trajectory annotator.
- **Video-Only Dynamics Pretraining**: Training on large-scale web and manipulation videos devoid of camera calibration or action annotations.
By switching which subset of tokens is masked, the unified generative backbone naturally masters both visual prediction and action inference without architectural divergence.

**3. Cross-view Ray Casting & Geometric Action Decoding: Deterministic Recovery of Continuous 7-DoF Controls**
Synthesizing pixel-grounded heatmaps must be followed by precise decoding into continuous physical controls without regression drift. Because monocular heatmaps inherently suffer from depth ambiguity along the line of sight, the system executes an analytic multi-view ray intersection:
First, the 2D anchor centroid $\hat{\mathbf{u}}_t^{(1)}$ is extracted from the primary view heatmap $\mathbf{H}_t^{(1)}$ via weighted spatial averaging. A 3D camera ray is then cast from the primary optical center through $\hat{\mathbf{u}}_t^{(1)}$, densely sampling $K$ candidate 3D points $\{\mathbf{x}_{t,k}\}_{k=1}^K$ between near and far depth bounds. Each candidate point is projected onto the secondary camera view $v=2$, and the optimal 3D coordinate is determined by maximizing the response on the secondary heatmap $\mathbf{H}_t^{(2)}$:
$$\hat{\mathbf{x}}_t = \arg\max_{\mathbf{x}_{t,k}} \mathbf{H}_t^{(2)}\left(\pi_t^{(2)}(\mathbf{x}_{t,k})\right)$$
Applying this across the three semantic heatmaps yields $\hat{\mathbf{q}}_t^{\text{pos}}, \hat{\mathbf{q}}_t^{\text{up}}, \hat{\mathbf{q}}_t^{\text{normal}}$, from which the orthonormal rotation frame $\hat{\boldsymbol{\theta}}_t$ is reconstructed via vector cross-products. Gripper state $\hat{g}_t$ is simultaneously retrieved by averaging low-response background pixels in the B channel. This multi-view reconstruction minimizes information loss down to the spatial discretization granularity of the ray sampling.

### Loss & Training
The network fine-tunes Wan2.1-I2V-14B-480P / 5B models utilizing a flow matching objective over masked latent tokens. Setting target velocity to $\mathbf{v} = \boldsymbol{\epsilon} - \mathbf{X}$, the model minimizes the weighted mean squared error:
$$\mathcal{L} = \mathbb{E}_{\mathbf{X}, \boldsymbol{\epsilon}, t} \left[ \left\| \mathbf{M} \odot \left( \mathbf{v} - \mathbf{v}_\theta(\mathbf{X}_t, \mathcal{T}, \mathbf{cam}) \right) \right\|_2^2 \right]$$
where $\mathcal{T}$ represents language prompt embeddings, and $\mathbf{cam}$ encodes camera extrinsic and intrinsic Plücker embeddings injected into 3D attention layers. The training mixture aggregates RLBench (50%), DROID (30%), and BridgeV2 (20%). Optimized using DeepSpeed ZeRO on 32 A100 GPUs with bfloat16 mixed precision, the model trains for 100,000 steps with a learning rate of $5 \times 10^{-7}$.

## Key Experimental Results

### Main Results
Evaluation assesses zero-shot open-loop policy transfer on RLBench simulation environments (unseen tasks) and a physical 7-DoF xArm manipulator (unseen objects, environment, and embodiment) under one-trial evaluation without replanning.

| Model | RLBench pick cup | RLBench reach target | RLBench close drawer | RLBench close laptop | Real Place Cup | Real Pick Toy | Real Pick Tissue | Real Close Drawer | Real Close Box |
|---|---|---|---|---|---|---|---|---|---|
| MV-Policy | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| $\pi_{0.5}$ | 0% | 5% | 35% | 20% | 5% | 0% | 0% | 0% | 0% |
| MolmoAct | 20% | 5% | 10% | 0% | 10% | 5% | 5% | 5% | 0% |
| TesserAct | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| Cosmos-Policy | 0% | 5% | 20% | 0% | 0% | 0% | 0% | 0% | 0% |
| **Ours** | **30%** | **60%** | **50%** | **15%** | **40%** | **20%** | **15%** | **45%** | **10%** |

### Ablation Study
Table 3 compares action decoding choices on in-domain RLBench manipulation tasks, while Table 4 evaluates video generation quality and trajectory tracking errors under joint video-action generation.

| Configuration | RLBench In-Domain Avg (%) | Video PSNR ↑ | Video SSIM (%) ↑ | Video FVD ↓ | 2D Trajectory Err ↓ | 3D Trajectory Err ($\times 10^3$) ↓ |
|---|---|---|---|---|---|---|
| Cosmos-Policy | 20.0 | 18.29 | 53.41 | 192.58 | 2.11 | 19.4 |
| TesserAct | 20.6 | 20.83 | 59.20 | 154.38 | 1.84 | 19.0 |
| TesserAct-RGB | - | 20.31 | 60.19 | 147.83 | 1.55 | 14.2 |
| **Ours (Geometric Decoding)** | **20.6** | **23.48** | **78.62** | **143.74** | **1.61** | **12.2** |
| **Ours (w/ Action Head Tuning)** | **36.7** | - | - | - | - | - |

In action-conditioned video generation, Action Images achieves 31.35 dB PSNR and 115.02 FVD, significantly outperforming Tora (19.76 dB PSNR, 187.41 FVD). In video-to-action labeling, it records a trajectory error of 5.785 and an average Jaccard of 46.71%, vastly superior to general-purpose point tracker CoTracker3 (12.91 error, 31.20% Jaccard).

### Key Findings
- Pixel-grounded action formatting substantially mitigates distribution shift: in zero-shot real-world trials involving novel objects and uncalibrated environments, baseline policies failed almost completely ($0\%\sim10\%$), whereas Action Images attained $15\%\sim45\%$ success rates.
- Multi-view ray projection effectively resolves monocular depth ambiguity, lowering 3D trajectory error from $19.0\times 10^{-3}$ down to $12.2\times 10^{-3}$.
- Action and video representations demonstrate mutual synergy: rendering actions as image sequences injects strong spatial motion guidance, boosting video generation PSNR to 23.48 dB (a $>2.6\text{ dB}$ improvement over prior WAMs).

## Highlights & Insights
- **Reformulating Robot Control as Video Synthesis**: Eliminating the modal barrier between video prediction and control policies unlocks the dense spatial-temporal priors of foundational video generators directly for robot actuation.
- **Native Zero-Shot Policy Without Dedicated Action Heads**: Demonstrates that generative video transformers can control real-world manipulators in completely unseen environments purely by predicting visual motion heatmaps.
- **Training-Free Multi-View Geometric Decoding**: By combining ray casting with cross-view peak correlation, the framework analytically reconstructs full 7-DoF poses without parameter drift or specialized decoder networks.

## Limitations & Future Work
- **Open-Loop Execution Constraints**: Current evaluations rely on single-shot open-loop execution over 41 frames; real-world deployment requires real-time closed-loop diffusion distillation for online obstacle replanning.
- **Dependence on Multi-view Geometry**: Geometric decoding assumes known camera calibration parameters; dynamic hand-held cameras or extreme view occlusions necessitate tight integration with online pose estimators.
- **Horizon Scalability**: Operating on fixed temporal windows limits handling long-horizon compound manipulation tasks without high-level hierarchical task decomposition.

## Related Work & Insights
- **vs Cosmos-Policy / TesserAct**: While prior world action models append external policy heads or output continuous vectors that underutilize spatial attention, Action Images rasterizes control into RGB space for native video-action modeling.
- **vs $\pi_{0.5}$ / OpenVLA**: Autoregressive discrete token VLAs require immense robot-specific trajectory datasets; Action Images transfers web-scale physical dynamics from video backbones to excel under heavy distribution shifts.
- **vs CoTracker3 / TAPIR**: General point tracking models lack rigid kinematic constraints; our semantic point formulation enables deterministic lifting from 2D pixel tracking to metric 7-DoF robot poses.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First framework to represent complete 7-DoF actions as multi-view pixel heatmaps, eliminating the architectural divide between video generation and policy learning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive verification spanning real-robot zero-shot rollouts, simulation benchmarks, joint video-action generation, and video-to-action labeling.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulation with clear, intuitive geometrical explanations and transparent ablation studies.
- Value: ⭐⭐⭐⭐⭐ Establishes a compelling new paradigm for generalist robot foundation models built atop standard video diffusion backbones.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] URDF-Anything+: End-to-End Generation for Simulation-Ready Articulated Assets](urdf-anything_end-to-end_generation_for_simulation-ready_articulated_assets.md)
- [\[ICLR 2026\] RAVEN: End-to-end Equivariant Robot Learning with RGB Cameras](../../ICLR2026/robotics/raven_end-to-end_equivariant_robot_learning_with_rgb_cameras.md)
- [\[ICLR 2026\] LeRobot: An Open-Source Library for End-to-End Robot Learning](../../ICLR2026/robotics/lerobot_an_open-source_library_for_end-to-end_robot_learning.md)
- [\[CVPR 2026\] End-to-End Language-Action Model for Humanoid Whole Body Control](../../CVPR2026/robotics/end-to-end_language-action_model_for_humanoid_whole_body_control.md)
- [\[ECCV 2026\] PixelPilot: Scalable Vision-Language-Action Models for End-to-End Autonomous Driving](https://en.papernotes.org/ECCV2026/robotics/pixelpilot_scalable_vision-language-action_models_for_end-to-end_autonomous_driv/)

</div>

<!-- RELATED:END -->
