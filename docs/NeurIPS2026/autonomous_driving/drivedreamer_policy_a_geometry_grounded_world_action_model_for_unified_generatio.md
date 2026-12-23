---
title: >-
  [Paper Note] DriveDreamer-Policy: A Geometry-Grounded World–Action Model for Unified Generation and Planning
description: >-
  [NeurIPS 2026][Autonomous Driving][World-Action Model] Integrates explicit depth generation with video imagination and diffusion planning via a causal attention bottleneck, reaching 89.2 PDMS on Navsim v1 and 88.7 EPDMS on Navsim v2.
tags:
  - NeurIPS 2026
  - Autonomous Driving
  - World Models
  - Trajectory Planning
  - Diffusion Models
date: 2026-10-29
content_hash: 2db56c9235a73bcc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/autonomous_driving/drivedreamer_policy_a_geometry_grounded_world_action_model_for_unified_generatio/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/autonomous_driving/drivedreamer_policy_a_geometry_grounded_world_action_model_for_unified_generatio/) for clean math rendering, diagrams, and cross-venue search.

# DriveDreamer-Policy: A Geometry-Grounded World–Action Model for Unified Generation and Planning

**Conference**: NeurIPS 2026  
**arXiv**: [2604.01765](https://arxiv.org/abs/2604.01765)  
**Code**: [https://drivedreamer-policy.github.io/](https://drivedreamer-policy.github.io/)  
**Area**: Autonomous Driving  
**Keywords**: Autonomous Driving, World-Action Model, Depth Generation, Video Diffusion, End-to-End Planning  
**Web**: [https://en.papernotes.org/NeurIPS2026/autonomous_driving/drivedreamer_policy_a_geometry_grounded_world_action_model_for_unified_generatio/](https://en.papernotes.org/NeurIPS2026/autonomous_driving/drivedreamer_policy_a_geometry_grounded_world_action_model_for_unified_generatio/)  

## TL;DR
DriveDreamer-Policy unifies multimodal LLM reasoning with lightweight generative experts by introducing explicit monocular depth generation as a 3D geometric scaffold, orchestrating a causal "depth → video → action" information flow to achieve high-fidelity future imagination and robust end-to-end motion planning.

## Background & Motivation
Autonomous driving systems have undergone a paradigm shift from handcrafted modular pipelines to end-to-end learned neural models, and more recently toward vision-language-action (VLA) architectures grounded in large language models. Leveraging extensive common-sense reasoning, open-vocabulary instruction-following, and contextual scene comprehension, VLA models have noticeably elevated closed-loop decision making in complex traffic environments. However, the majority of existing VLA planners optimize action prediction as an immediate direct regression problem without modeling how the surrounding world physically evolves under alternative maneuvers. This limitation harms interpretability and compromises decision reliability when confronting rare edge cases, severe occlusions, or sudden safety-critical hazards where forward counterfactual reasoning is essential. In parallel, generative driving world models have emerged to synthesize future spatio-temporal rollouts, yet most unified world-action models (WAM) formulate world prediction strictly within 2D image/video appearance or ungrounded latent spaces.

Operating purely in 2D or latent feature spaces inevitably leads to a fundamental representation mismatch with physical reality: while synthesized future frames may appear photorealistic, they often lack metric spatial consistency, precise object boundaries, and traversable free-space awareness. Consequently, planning heads cannot reliably derive safety-critical collision distances and obstacle extents from purely visual rollouts. Furthermore, tightly coupling heavy multi-frame video synthesis with high-frequency action planning introduces substantial latency and inflexible computational overhead. Autonomous driving is inherently a 4D physical process where 3D geometry continuously evolves across time; actionable foresight requires an explicit spatial geometry scaffold to govern video rollouts and anchor collision avoidance.

To resolve these tensions, DriveDreamer-Policy grounds world-action modeling upon explicit 3D monocular depth generation, bridging multimodal understanding, video imagination, and trajectory planning within a modular query interface. **The core idea is to establish a unified causal conditioning pathway—depth queries → video queries → action queries—within an LLM, allowing explicit 3D geometric representations to scaffold 2D future video generation while providing rich spatial free-space and dynamic context for 1D trajectory planning.**

## Method

### Overall Architecture
The overall DriveDreamer-Policy architecture coordinates a multimodal large language model backbone with three lightweight generative experts. At each decision time step, the system takes synchronized multi-view RGB observations, natural language driving commands, and the ego vehicle's current action. The inputs are tokenized into visual patch tokens, language tokens, and action tokens, and then fed into a multimodal LLM (Qwen3-VL-2B) alongside three fixed-capacity groups of learnable query tokens: depth queries, video queries, and action queries.

Within the LLM backbone, a structured causal attention mask enforces a single-pass directional information flow: depth queries first distill spatial geometric semantics; video queries attend to both multi-view observations and depth query context; and action queries attend to observations, depth, and video embeddings simultaneously. The resulting compact embeddings condition three dedicated generative experts via cross-attention: a pixel-space diffusion transformer generating metric monocular depth, a latent diffusion transformer synthesizing future video sequences, and a diffusion planner producing smooth future trajectories. This decoupled architecture allows flexible operational deployment: running the lightweight action expert independently for low-latency planning, or concurrently generating depth and video for safety validation and simulation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-View Images + Instructions + Current Action"] --> B["LLM Multimodal Reasoning & Query Organization<br/>Qwen3-VL-2B Unified Perception Backbone"]
    B --> C["Causal Query Attention Interaction<br/>Depth Queries → Video Queries → Action Queries"]
    C --> D["Explicit 3D Geometric Depth Generation<br/>Pixel-Space Flow Matching Diffusion Expert"]
    C --> E["Action-Conditioned Future Video Rollout<br/>Wan2.1 Latent Diffusion Transformer"]
    C --> F["Geometry & Dynamics Grounded Action Planning<br/>Lightweight Trajectory Diffusion Planner"]
    D -.->|Geometric Prior Propagation| E
    D -.->|Spatial Free-Space Constraints| F
    E -.->|Temporal Dynamics Context| F
    F --> G["Multi-Modal Decision & Simulation Outputs<br/>Smooth Trajectories / 4D World States"]
```

### Key Designs

**1. Causal Query Attention Mechanism: Single-Pass Decoupled Spatio-Temporal Information Flow**

Conventional world-action architectures frequently struggle with cyclic feature dependencies, high computation costs, and representational disparities when jointly handling dense video pixels and low-dimensional action vectors. DriveDreamer-Policy inserts fixed-size learnable query slots into the LLM and organizes inter-query cross-modal reasoning through a strict causal hierarchy:
$$\text{Query}_{\text{depth}} \longrightarrow \text{Query}_{\text{video}} \longrightarrow \text{Query}_{\text{action}}$$
Depth queries occupy the primary position to aggregate spatial distance and static layout cues without distraction from temporal hallucination. Video queries then consume depth context, ensuring that moving dynamic foregrounds respect physical boundaries and static depth discontinuities. Finally, action queries absorb both 3D depth and temporal video cues. This design prevents expensive iterative synchronization, creates a streamlined forward pass, and allows the action decoder to harvest rich foresight representations implicitly without executing full video rendering at inference time.

**2. Pixel-Space Depth Generator: Compact and High-Fidelity 3D Physical Scaffolding**

Relying exclusively on RGB appearance fails to explicitly delimit obstacle clearances and drivable surfaces. The depth expert is built as a pixel-space diffusion transformer initialized from pre-trained PPD and trained under conditional flow matching. Rather than mapping through a lossy latent VAE codec, direct pixel generation preserves crisp object silhouettes and sharp depth discontinuities. The generator samples a linear probability path between Gaussian noise $x_1 \sim \mathcal{N}(0, I)$ and normalized log-depth $x_0 \sim p_{\text{data}}$:
$$x_t = (1 - t)x_0 + t x_1, \quad t \in [0, 1]$$
The denoiser receives the noisy depth concatenated with the RGB image, cross-attending to the LLM's depth embeddings. This provides an explicit 3D metric foundation that grounds downstream video continuity and supplies accurate free-space priors to the trajectory planner.

**3. Latent Video Generator: Action-Guided Future Rollout with Geometric Priors**

To synthesize photorealistic and dynamically coherent future traffic scenarios, the video expert employs a diffusion transformer adapted from Wan-2.1-T2V-1.3B, operating on latent representations over a 9-frame target horizon. Diverging from standard text-to-video schemes that rely solely on textual prompts, the denoiser is conditioned directly on the LLM video query embeddings via cross-attention. Because these video embeddings have already incorporated action intent and upstream 3D depth semantics within the LLM backbone, the synthesized future frames accurately track commanded accelerations and lane changes while maintaining rigid structure. In addition, current-frame visual tokens extracted via a CLIP encoder are injected to preserve consistent vehicle identities, road textures, and lighting.

**4. Continuous Flow-Matching Trajectory Planner: Smooth and Unwrapped Action Decoding**

The action generator functions as a dedicated trajectory diffusion transformer mapping standard Gaussian noise into compliant waypoint sequences. To eliminate angular discontinuities and optimization singularities caused by yaw wrap-around, each waypoint along the horizon is parameterized as a continuous four-dimensional state:
$$s_\tau = (x_\tau, y_\tau, \cos \theta_\tau, \sin \theta_\tau)$$
The action expert conditions on the LLM action query embeddings through cross-attention. Because the action embedding distills upstream depth and video representations through the causal attention mask, the planner generates safe, dynamically smooth trajectories with ample clearance margins, completely bypassing the computational bottleneck of real-time video rendering.

### Loss & Training
DriveDreamer-Policy is optimized in a single end-to-end stage using a multi-task composite objective combining depth flow matching loss $\mathcal{L}_d$, video flow matching loss $\mathcal{L}_v$, and trajectory diffusion loss $\mathcal{L}_a$:
$$\mathcal{L} = \lambda_d \mathcal{L}_d + \lambda_v \mathcal{L}_v + \lambda_a \mathcal{L}_a$$
Each component follows the velocity regression formulation of conditional flow matching:
$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{x_0, x_1, t} \left[ \| v_\theta(x_t, t \mid c) - (x_1 - x_0) \|_2^2 \right]$$
Default loss weights are set to $\lambda_d = 0.1$, $\lambda_v = 1.0$, and $\lambda_a = 1.0$. Ground-truth depth targets are generated offline using the foundation model Depth Anything 3 (DA3), pre-processed with a natural logarithm transformation, and normalized to the range $[-0.5, 0.5]$. Training is executed for 100k steps with batch size 32 across 8 NVIDIA H20 GPUs using the AdamW optimizer with a learning rate of $1 \times 10^{-5}$. The query allocation utilizes 64 depth tokens, 64 video tokens, and 8 action tokens.

## Key Experimental Results

### Main Results
DriveDreamer-Policy is evaluated on the standard Navsim benchmark (navtest split) across both closed-loop planning and world generation tasks. Closed-loop metrics include the predictive driver model score (PDMS on v1, EPDMS on v2), along with core safety and comfort metrics: no-at-fault collision (NC), drivable-area compliance (DAC), time-to-collision (TTC), ego progress (EP), lane keeping (LK), and traffic light compliance (TLC).

| Method | Family / Sensors | NC (%) ↑ | DAC (%) ↑ | TTC (%) ↑ | EP (%) ↑ | PDMS / EPDMS ↑ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Human Expert (Navsim v1)** | – | 100.0 | 100.0 | 100.0 | 87.5 | 94.8 |
| TransFuser (TPAMI'23) | Classical E2E (3C+L) | 97.7 | 92.8 | 92.8 | 79.2 | 84.0 |
| UniAD (CVPR'23) | Classical E2E (6C) | 97.8 | 91.9 | 92.9 | 78.8 | 83.4 |
| DiffusionDrive (CVPR'25) | Classical E2E (3C+L) | 98.2 | 96.2 | 94.7 | 82.2 | 88.1 |
| AutoVLA (NeurIPS'25) | VLA Planner (3C) | 98.4 | 95.6 | 98.0 | 81.9 | 89.1 |
| DriveVLA-W0 (ICLR'26) | VLA Planner (1C) | 98.7 | 96.2 | 95.5 | 82.2 | 88.4 |
| WoTE (ICCV'25) | World Model (3C+L) | 98.5 | 96.8 | 94.4 | 81.9 | 88.3 |
| Epona (ICCV'25) | World Model (3C) | 97.9 | 95.1 | 93.8 | 80.4 | 86.2 |
| PWM (NeurIPS'25) | World Model (1C) | 98.6 | 95.9 | 95.4 | 81.8 | 88.1 |
| **DriveDreamer-Policy (Ours)** | **Unified WAM (3C)** | **98.4** | **97.1** | **95.1** | **83.5** | **89.2** |
| **DriveDreamer-Policy (v2)** | **Unified WAM (3C)** | **98.4** | **97.1** | **97.7** | **87.9** | **88.7 (EPDMS)** |

On Navsim v2, DriveDreamer-Policy achieves an EPDMS of 88.7, outperforming the leading baseline DriveVLA-W0 (86.1) by +2.6 points, while establishing superior drivable-area compliance (DAC: 97.1 vs 99.1) and lane keeping (LK: 97.6 vs 93.2). In world generation comparisons, DriveDreamer-Policy attains an FVD of 53.59, reducing video distortion by 32.36 relative to PWM (85.95) alongside lower LPIPS (0.20 vs 0.23).

### Ablation Study
Ablations isolating the impact of multi-modal world representations and explicit depth supervision on planning and generation highlight decisive complementary benefits:

| Configuration / World Representation | Depth Gen. | Video Gen. | NC (%) ↑ | DAC (%) ↑ | EP (%) ↑ | PDMS (v1) ↑ |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| Action-Only Baseline (No World Modeling) | ✗ | ✗ | 98.0 | 96.3 | 82.5 | 88.0 |
| Depth-Action (Geometry Only) | ✔ | ✗ | 98.1 | 96.7 | 82.8 | 88.5 |
| Video-Action (Dynamics Only) | ✗ | ✔ | 98.1 | 97.0 | 83.1 | 88.9 |
| **Full Multimodal WAM (Ours)** | **✔** | **✔** | **98.4** | **97.1** | **83.5** | **89.2** |

In the video generation ablation (Table 5 in original paper), introducing explicit depth guidance reduces FVD from 65.82 to 53.59, improves PSNR from 19.89 dB to 21.05 dB, and sharpens perceptual fidelity (LPIPS improves from 0.22 to 0.20). Furthermore, expanding the query budget from 32 depth + 32 video + 4 action tokens to 64 + 64 + 8 tokens increases PDMS from 88.9 to 89.2 while reducing depth AbsRel error from 9.7% to 8.1%.

### Key Findings
- **3D Geometry and 2D Dynamics Provide Orthogonal Gains**: Incorporating depth alone increases PDMS by +0.5 (88.0 to 88.5), while video alone adds +0.9 (88.0 to 88.9). Joint modeling yields the highest overall gain (+1.2 to 89.2), proving that geometric bounds and temporal rollouts act as complementary supervisory signals.
- **Explicit Depth Scaffolding Significantly Stabilizes Video Quality**: The causal conditioning of video queries upon depth features leads to an 18.6% relative FVD reduction (65.82 to 53.59), suppressing common hallucination artifacts like background warping and vehicle deformations.
- **Decoupled Inference Mitigates Computational Latency**: Despite multi-task joint optimization during training, real-time closed-loop execution can activate only the LLM and the lightweight trajectory diffusion head, bypassing heavy video ODE integration while retaining the full planning benefits of world modeling.

## Highlights & Insights
- **3D→2D→1D Causal Attention Pathway**: By organizing depth, video, and action queries in a strictly causal sequence within the LLM backbone, the model cleanly feeds structured geometry into appearance generation and decision-making without incurring recursive latency.
- **Pseudo-Ground-Truth Geometric Supervision**: By harvesting monocular depth labels from the off-the-shelf foundation model Depth Anything 3, the framework eliminates reliance on expensive LiDAR sensors while maintaining strong 3D physical grounding.
- **Flexible Modular Deployment**: The query-bottleneck interface decouples representation learning from generative decoding, enabling a single model to toggle seamlessly between ultra-low-latency real-time driving and high-fidelity offline simulation.

## Limitations & Future Work
- **Limitations Acknowledged by Authors**: The generative heads operate on downsampled spatial resolutions ($144 \times 256$) and single-view configurations to control training costs, leaving multi-view full-surround video rollouts constrained.
- **Additional Identified Limitations**: The planning module functions in an open-loop roll-forward manner; future imagined video and depth predictions are not actively used for test-time tree search (MCTS) or counterfactual collision verification during inference.
- **Future Directions**: Leveraging generated future scenes to score candidate trajectories through a vision-language critic, enabling search-based test-time compute (TTC) to navigate high-stakes edge cases dynamically.

## Related Work & Insights
- **vs PWM (Policy World Model)**: PWM uses an autoregressive transformer over discrete latent tokens for action-free video prediction and planning, yielding higher video distortion (FVD 85.95); DriveDreamer-Policy achieves substantially cleaner rollouts (FVD 53.59) and higher planning scores (PDMS 89.2 vs 88.1) through explicit depth guidance and continuous flow matching.
- **vs DriveVLA-W0**: DriveVLA-W0 incorporates future image prediction and an MoE action expert but lacks 3D metric depth grounding; DriveDreamer-Policy's explicit 3D geometry scaffold achieves a 2.6-point lead in Navsim v2 EPDMS (88.7 vs 86.1).

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering introduction of explicit 3D depth generation and causal multi-query information flow within autonomous driving world-action models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation spanning closed-loop planning across Navsim v1 and v2 alongside rigorous world generation metrics.
- Writing Quality: ⭐⭐⭐⭐⭐ Thoroughly motivated narrative, clean mathematical formulation, and unambiguous architectural diagrams.
- Value: ⭐⭐⭐⭐⭐ Sets an important architectural reference for grounding end-to-end autonomous driving and embodied AI in 3D physics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Bridging Scene Generation and Planning: Driving with World Model via Unifying Visual Geometry](https://en.papernotes.org/NeurIPS2026/autonomous_driving/bridging_scene_generation_and_planning_driving_with_world_model_via_unifying_vis/)
- [\[ECCV 2026\] UniDrive-WM: Unified Understanding, Planning and Generation World Model for Autonomous Driving](https://en.papernotes.org/ECCV2026/autonomous_driving/unidrive-wm_unified_understanding_planning_and_generation_world_model_for_autono/)
- [\[NeurIPS 2026\] Controllable Road Marking Generation](https://en.papernotes.org/NeurIPS2026/autonomous_driving/controllable_road_marking_generation/)
- [\[NeurIPS 2026\] UNIVERSE: Unified Video Action Models for Autonomous Driving with Flexible Mask-Modulated Modality Generation](universe_unified_video_action_models_for_autonomous_driving_with_flexible_mask-m.md)
- [\[ECCV 2026\] A Physics-Grounded Benchmark for Multi-Agent Dynamics in World Models](https://en.papernotes.org/ECCV2026/autonomous_driving/a_physics-grounded_benchmark_for_multi-agent_dynamics_in_world_models/)

</div>

<!-- RELATED:END -->
