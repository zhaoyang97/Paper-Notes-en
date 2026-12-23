---
title: >-
  [Paper Note] Evo-Depth: A Lightweight Depth-Enhanced Vision-Language-Action Model
description: >-
  [NeurIPS 2026][Robotics & Embodied AI][VLA Model] Addressing the lack of 3D spatial awareness in 2D VLAs and the excessive computational cost of explicit 3D sensing or large geometry models, this paper proposes Evo-Depth, a 0.9B lightweight framework that extracts implicit depth features from multi-view RGB via IDEM, fuses them into vision-language embeddings using FiLM-based SEM modulation, and employs progressive alignment training to achieve superior manipulation accuracy with only 3.2 GB GPU memory at 12.3 Hz.
tags:
  - "NeurIPS 2026"
  - "Robotics & Embodied AI"
  - "VLA Model"
  - "Implicit Depth Estimation"
  - "Spatial Enhancement"
  - "Flow-Matching"
date: 2026-10-30
content_hash: d23a3c67c75cdaf8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/evo_depth_a_lightweight_depth_enhanced_vision_language_action_model/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/evo_depth_a_lightweight_depth_enhanced_vision_language_action_model/) for clean math rendering, diagrams, and cross-venue search.

# Evo-Depth: A Lightweight Depth-Enhanced Vision-Language-Action Model

**Conference**: NeurIPS 2026  
**arXiv**: [2605.14950](https://arxiv.org/abs/2605.14950)  
**Code**: [https://github.com/MINT-SJTU/Evo-Depth](https://github.com/MINT-SJTU/Evo-Depth)  
**Area**: Robotics  
**Keywords**: Vision-Language-Action Model, Embodied AI, Implicit Depth, Spatial Feature Enhancement, Progressive Alignment Training  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/evo_depth_a_lightweight_depth_enhanced_vision_language_action_model/](https://en.papernotes.org/NeurIPS2026/robotics/evo_depth_a_lightweight_depth_enhanced_vision_language_action_model/)  

## TL;DR
Addressing the spatial perception limitations of 2D visual representations in VLA models and the heavy deployment overhead of explicit 3D sensors or massive geometry models, Evo-Depth proposes a 0.9B lightweight framework that extracts multi-view implicit depth cues via IDEM and modulates vision-language representations via SEM, achieving state-of-the-art manipulation success rates with minimal GPU memory (3.2 GB) and high control frequency (12.3 Hz).

## Background & Motivation
Vision-Language-Action (VLA) models have emerged as a dominant paradigm in embodied intelligence, unifying high-level multimodal understanding with low-level continuous motor control. By jointly learning language grounding and end-to-end action generation across diverse demonstration datasets, modern VLAs exhibit impressive open-vocabulary semantic generalization. However, when deployed on physical manipulation tasks governed by stringent geometric tolerances—such as precision insertion, tight peg-in-hole alignment, or multi-object stacking—their performance degrades sharply. This degradation is primarily rooted in the fact that mainstream VLAs (e.g., OpenVLA, TinyVLA, Evo-1) rely almost entirely on 2D visual backbones, which lack essential metric depth, cross-view relative spatial layout, and reliable 3D occlusion reasoning.

To overcome this spatial bottleneck, prior studies have explored two main avenues. The first incorporates explicit 3D sensory inputs such as RGB-D depth maps or raw point clouds (e.g., 3D-VLA, SpatialVLA, PointVLA). While effective in providing direct geometric grounding, explicit 3D pipelines introduce dependency on specialized active sensing hardware, suffer from severe sensing noise and dropouts on reflective or transparent objects, and incur heavy preprocessing latencies (e.g., farthest point sampling and voxelization) that hinder real-time high-frequency closed-loop execution. The second avenue extracts implicit 3D representations directly from RGB images via large geometry foundation models (such as VGGT). Yet, these multi-billion-parameter foundation models introduce massive training and inference footprints, making them impractical for resource-constrained edge robotic platforms.

Consequently, the core tension lies in the severe trade-off between **high-fidelity spatial geometric perception** and **lightweight, real-time edge deployability**: how can a compact VLA model infer reliable, cross-view consistent spatial depth cues directly from standard RGB feeds without relying on bulky external hardware or heavyweight geometry backbones? **Core idea: develop a lightweight implicit depth encoding module (IDEM) to extract compact latent depth representations from multi-view RGB images, inject these cues into vision-language embeddings via a FiLM-style spatial enhancement module (SEM), and progressively align spatial representations with flow-matching action learning across three structured training stages.**

## Method

### Overall Architecture
Evo-Depth adopts an ultra-compact decoupled architecture with only 0.9B total parameters. The input comprises $N$-view RGB image observations $\{I_t^i\}_{i=1}^N$ (e.g., an external global camera and a wrist-mounted camera), a natural language task command $L_t$, and the robot proprioceptive state $s_t$. The output is an executable continuous action trajectory $A_t$. The end-to-end forward pipeline operates through four coordinated components:
1. **Implicit Depth Encoding Module (IDEM)**: A compact 0.13B plain Vision Transformer that ingests multi-view RGB images and directly extracts latent spatial depth features $D_t$ capturing 3D layout and relative distances;
2. **Vision-Language Backbone (VLB)**: An InternVL3-1B backbone utilizing an InternViT-300M visual encoder paired with the first 14 layers of Qwen2.5-0.5B, yielding rich 2D vision-language representations $Z_t$;
3. **Spatial Enhancement Module (SEM)**: A lightweight feature-wise modulation head that projects and pools the implicit depth embeddings into a global spatial descriptor to modulate the 2D vision-language representations via FiLM affine transformations, outputting spatially enhanced features $\hat{Z}_t$;
4. **Action Expert**: A Diffusion Transformer operating under the flow-matching continuous generative paradigm, predicting executable action trajectories conditioned on the spatially enhanced representations $\hat{Z}_t$ and robot state $s_t$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-view RGB observations + Language instruction + Robot state<br/>{I_t^i}, L_t, s_t"] --> B["Multi-View Implicit Depth Encoding (IDEM)<br/>0.13B ViT with within-view pre-encoding + cross-view attention"]
    A --> C["Vision-Language Backbone (VLB)<br/>InternViT-300M + truncated 14-layer Qwen2.5-0.5B"]
    B --> D["Spatial Feature Modulation & Enhancement (SEM)<br/>Global depth pooling + FiLM channel-wise affine scaling and shifting"]
    C --> D
    D --> E["Flow-Matching Action Expert<br/>DiT conditional denoising predicting continuous velocity fields"]
    E --> F["High-Frequency Executable Action Sequence<br/>Trajectory-level output A_t"]
```

### Key Designs

**1. Multi-View Implicit Depth Encoding: Lightweight Cross-View Spatial Attention without Extra Sensors**

To bypass the need for physical depth sensors or heavy external foundation networks, Evo-Depth constructs the Implicit Depth Encoding Module (IDEM) using a plain Vision Transformer with only 0.13B parameters. Its weights are initialized from a multi-view any-view depth estimation encoder pretrained under minimal yet sufficient objectives. To resolve geometric inconsistencies between divergent viewpoints (e.g., fixed third-person workspace views and dynamic wrist-mounted egocentric views), IDEM organizes attention layers into a progressive multi-view pattern. The initial $l_0$ layers perform self-attention strictly within each separate camera view, preserving local structural details and establishing robust viewpoint-specific features. The subsequent deeper layers then alternate between within-view and cross-view attention:

$$H^{(l+1)}=\begin{cases}\mathrm{Attn}_{\mathrm{within}}\!\left(H^{(l)}\right),&l<l_{0},\\[4.0pt]
\mathrm{Attn}_{\mathrm{cross/within}}\!\left(H^{(l)}\right),&l\geq l_{0}\end{cases}$$

This alternating attention structure enables the encoder to aggregate multi-view parallax cues into a unified latent feature space, encoding object layout, relative spatial depth, and cross-view spatial consistency without constructing costly explicit volumetric or point cloud representations.

**2. Spatial Feature Modulation & Enhancement: FiLM-Style Lightweight Fusion**

A critical challenge is integrating the extracted implicit depth features into pretrained vision-language representations without disturbing their learned multimodal alignment. Standard fusion techniques like simple feature concatenation treat depth and semantic representations symmetrically, often disrupting the semantic hierarchy of vision-language tokens; conversely, full cross-attention layers introduce heavy memory and latency bottlenecks. To achieve efficient integration, the Spatial Enhancement Module (SEM) adopts a Feature-wise Linear Modulation (FiLM) strategy. SEM first maps the depth features to the hidden dimension of the vision-language representations and performs average pooling across tokens to obtain a compact global spatial descriptor $g_t$. A lightweight modulation head $f_{\mathrm{mod}}$ then predicts channel-wise scaling factors $\gamma$ and shifting offsets $\beta$:

$$\gamma,\beta=f_{\mathrm{mod}}(g_{t}), \quad \hat{Z}_{t}=\gamma\odot Z_{t}+\beta$$

By modulating visual-linguistic tokens channel-wise, the semantic tokens continue to lead the decision-making process while being softly conditioned on spatial geometry, delivering substantial geometric enrichment at negligible computational cost.

**3. Flow-Matching Action Expert & Three-Stage Progressive Alignment Training**

For downstream control, Evo-Depth employs a Diffusion Transformer (DiT) conditioned on $\hat{Z}_t$ and robot state $s_t$, trained under the continuous flow-matching formulation. Given ground-truth trajectory $A_t$ and noise $\epsilon$, an interpolated state $A_t^\tau = \tau A_t + (1-\tau)\epsilon$ is constructed for $\tau \in [0, 1]$. The neural network $v_\theta(A_t^\tau, \hat{Z}_t, s_t)$ is optimized to regress the target velocity vector field $u(A_t^\tau \mid A_t) = A_t - \epsilon$.

To prevent gradient conflicts between newly introduced modules and pretrained components during early optimization, Evo-Depth executes a three-stage Progressive Alignment Training strategy:
- **Stage 1 (Initial Alignment)**: The IDEM and Vision-Language Backbone are fully frozen, training only the SEM modulation head and Action Expert to adapt the action policy to the existing pretrained representation space;
- **Stage 2 (Spatial Alignment)**: The IDEM encoder is unfrozen while the Vision-Language Backbone remains frozen, tuning the multi-view depth representations to align with downstream visuomotor demands and focusing spatial attention onto task-relevant interaction zones;
- **Stage 3 (Joint Optimization)**: All network components (VLB, IDEM, SEM, and Action Expert) are unfrozen and optimized end-to-end, achieving complete multimodal feature coordination and task adaptation.

### Loss & Training
The flow-matching training objective for the Action Expert is defined as:

$$\mathcal{L}^{\tau}(\theta)=\mathbb{E}_{p(A_{t}\mid\hat{Z}_{t},s_{t}),\,q(A_{t}^{\tau}\mid A_{t})}\left[\left\|v_{\theta}(A_{t}^{\tau},\hat{Z}_{t},s_{t})-u(A_{t}^{\tau}\mid A_{t})\right\|^{2}\right]$$

Across all three progressive stages, the model is optimized using AdamW with a learning rate of $1\times 10^{-5}$, warmed up linearly over 1,000 steps followed by cosine learning rate decay, a weight decay of $1\times 10^{-3}$, and a gradient clipping norm of 1.0. The policy operates over an action horizon of 50 steps, with both robot state and action spaces configured to 24 dimensions.

## Key Experimental Results

### Main Results
Evo-Depth was comprehensively evaluated across four established simulation benchmarks (Meta-World, VLA-Arena, LIBERO, and LIBERO-Plus) as well as physical robot experiments on a UFACTORY xArm6 platform equipped with an external camera and a wrist camera. Physical experiments evaluated three manipulation tasks of increasing difficulty: Orange Placement, Tennis Deposit (susceptible to rolling on contact), and Cup Stacking (tight geometric insertion tolerance), under severe partial camera occlusions.

The table below summarizes real-robot deployment metrics, comparing model size, runtime efficiency, and task-wise success rates:

| Model | Params (B) | GPU Mem. (GB) | Infer. Freq. (Hz) | Orange Placement (%) | Tennis Deposit (%) | Cup Stacking (%) | Avg. Success (%) |
|-------|------------|---------------|-------------------|----------------------|--------------------|------------------|------------------|
| OpenVLA-OFT | 7.0 | 15.1 | 7.8 | 50.0 | 40.0 | 25.0 | 38.3 |
| $\pi_0$ | 3.5 | 17.9 | 10.2 | 75.0 | 70.0 | 55.0 | 66.7 |
| **Evo-Depth (Ours)** | **0.9** | **3.2** | **12.3** | **95.0** | **90.0** | **85.0** | **90.0** |

In simulation benchmarks, Evo-Depth sets new performance benchmarks despite its compact footprint. The table below details comparisons on Meta-World and VLA-Arena:

| Benchmark | Model | Params | Robo-Pretrain | Task-Specific Splits (%) | Avg. / Total Success (%) |
|-----------|-------|--------|---------------|--------------------------|--------------------------|
| **Meta-World** | TinyVLA | 1.3B | No | Easy: 77.6 / Hard: 11.4 / Very Hard: 15.8 | 31.6 |
| | $\pi_0$ | 3.5B | Yes | Easy: 71.8 / Hard: 41.7 / Very Hard: 30.0 | 47.9 |
| | SmolVLA | 2.3B | No | Easy: 87.1 / Hard: 70.0 / Very Hard: 64.0 | 68.2 |
| | RoboTron Mani | 4.0B | No | Easy: 85.5 / Hard: 76.7 / Very Hard: 81.0 | 77.7 |
| | Evo-1 | 0.8B | No | Easy: 89.2 / Hard: 77.2 / Very Hard: 79.2 | 80.6 |
| | **Evo-Depth (Ours)** | **0.9B** | No | Easy: 83.1 / Hard: **87.3** / Very Hard: **82.4** | **84.4** |
| **VLA-Arena** | SmolVLA | 2.3B | No | Safety: 16.5 / Distractor: 21.0 / Long: 24.7 | 16.4 |
| | $\pi_0$-FAST | 3.5B | Yes | Safety: 34.1 / Distractor: 39.0 / Long: 20.7 | 25.6 |
| | UniVLA | 7.0B | Yes | Safety: 45.5 / Distractor: 41.3 / Long: 22.0 | 38.7 |
| | OpenVLA-OFT | 7.0B | Yes | Safety: 43.2 / Distractor: 52.3 / Long: 26.7 | 39.9 |
| | **Evo-Depth (Ours)** | **0.9B** | No | Safety: **47.3** / Distractor: **52.7** / Long: **46.5** | **41.1** |

On the LIBERO-Plus robustness benchmark, evaluating perturbations across camera viewpoints, robot embodiments, lighting, and object layouts, Evo-Depth achieved a 69.6% overall average success rate, drastically outperforming 7B UniVLA (43.9%) and $\pi_0$-Fast (53.6%), with a particularly dominant advantage in camera viewpoint shifts (47.2% vs. $<14\%$ for baselines).

### Ablation Study
Ablations conducted on LIBERO-Plus and LIBERO Long systematically investigated the role of implicit depth perception, multi-stage alignment training, and fusion mechanisms:

| Ablation Dimension / Variant | Target Benchmark & Evaluation Setting | Observed Metric Performance / Trend | Mechanism Insight |
|---|---|---|---|
| **w/o Implicit Depth (IDEM)** | LIBERO-Plus perturbation axes (Camera/Robot/Light/Layout) | Consistent performance drop across all dimensions, with most severe drops in Camera and Layout | Confirms that RGB implicit depth features provide critical spatial anchoring under viewpoint shifts and rearranged scenes |
| **One-Stage Training** | LIBERO Long benchmark | Lowest long-horizon success rate | Direct joint end-to-end optimization leads to early representation interference and gradient disruption |
| **Two-Stage Training** | LIBERO Long benchmark | Substantial gain over one-stage, but suboptimal | Lacks intermediate alignment to adapt depth attention prior to full backbone unfreezing |
| **Three-Stage Training (Full)** | LIBERO Long benchmark | **Highest overall success rate** | Progressive unfreezing smoothly guides IDEM spatial attention to focus on manipulation-critical regions |
| **Concatenation Fusion (Concat)** | LIBERO Long benchmark | Substantially worse than modulation variants | Symmetric concatenation dilutes dominant semantic representations in the vision-language backbone |
| **Cross-Attention Fusion (Crossatten)** | LIBERO Long benchmark | Competitive success rate but high computational overhead | Captures relational features but scatters attention weights and increases inference latency |
| **SEM FiLM-Style Modulation (Ours)** | LIBERO Long benchmark | **Best overall action success rate** | Channel-wise affine scaling and shifting injects spatial conditioning while preserving core semantic features |

### Key Findings
- **Crucial Gains on High-Precision Geometry Tasks**: The advantage of Evo-Depth over 2D VLA baselines widens as spatial tolerances tighten. In real-world Cup Stacking, Evo-Depth achieved an 85.0% success rate, whereas 3.5B $\pi_0$ attained 55.0% and 7B OpenVLA-OFT reached only 25.0%.
- **Task-Focused Spatial Attention Emergence**: Qualitative attention visualisations confirmed that while the raw depth encoder attends diffusely to generic room geometries, progressive alignment training actively reorganizes IDEM attention to concentrate sharply around the gripper-object interface and the placement target.
- **Robustness Against Environmental Shifts**: In physical perturbation trials testing yellow tablecloth backgrounds, unseen distractor objects, horizontal displacements, and vertical height shifts, Evo-Depth consistently maintained high success rates, demonstrating resilience against out-of-distribution visual and physical variations.

## Highlights & Insights
- **Elegant FiLM Spatial Modulation**: Instead of introducing computationally heavy cross-attention layers or high-dimensional point cloud voxelizers, Evo-Depth injects implicit depth cues via channel-wise affine scaling and shifting, providing rich geometric modulation at virtually zero latency overhead.
- **Progressive Alignment Training Paradigm**: By staging optimization from policy adaptation (Stage 1), to spatial representation tuning (Stage 2), and finally end-to-end joint finetuning (Stage 3), the framework ensures stable convergence and prevents catastrophic forgetting in pretrained backbones.
- **Ultra-Efficient Edge Deployability**: Packing high spatial competence into a 0.9B parameter footprint with only 3.2 GB GPU memory consumption and 12.3 Hz inference frequency sets a practical milestone for deploying closed-loop foundation policies on cost-effective robotic arms.

## Limitations & Future Work
- **Residual Failure in Contact-Rich Dynamics**: Real-world failure analysis revealed that dynamic slips (e.g., rolling tennis balls) or extreme occlusions during millimeter-tolerance insertions can still cause collision protections to trigger, showing that visual depth alone cannot entirely substitute for physical tactile sensing.
- **Absence of Force/Tactile Feedback**: The policy relies entirely on visual servoing; incorporating wrist force-torque sensors or tactile finger pads directly into the flow-matching action expert represents a promising next step.
- **Extension to Mobile and Humanoid Systems**: Current evaluations focus on fixed-base tabletop manipulation; extending the implicit depth framework to bimanual mobile manipulation and humanoid locomotion-manipulation remains open for exploration.

## Related Work & Insights
- **vs OpenVLA / TinyVLA / Evo-1**: Standard 2D VLA models struggle with height perturbations and fine-grained 3D alignment; Evo-Depth augments compact 2D architectures with 0.13B IDEM depth cues, resolving spatial deficiencies without sacrificing efficiency.
- **vs 3D-VLA / SpatialVLA / PointVLA**: Explicit 3D methods demand RGB-D sensors or lidar and suffer from point cloud processing bottlenecks and sensor noise; Evo-Depth demonstrates that multi-view RGB imagery with implicit depth priors achieves superior spatial grounding without specialized hardware.
- **vs 3D-mix / GeoAware-VLA**: While existing implicit 3D methods rely on massive foundation models like VGGT (incurring heavy deployment costs), Evo-Depth proves that lightweight depth encoders combined with FiLM modulation offer a far more deployable and scalable solution.

## Rating
- Novelty: ⭐⭐⭐⭐☆ (Combines implicit depth estimation, FiLM spatial feature modulation, and progressive alignment training into a remarkably elegant and lightweight VLA framework.)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Thorough validation spanning four simulation benchmarks, three physical robot tasks, four real-world disturbance modes, failure analyses, and attention visualisations.)
- Writing Quality: ⭐⭐⭐⭐⭐ (Exceptionally well-organized, logically cohesive, with crisp technical definitions and rigorous ablations.)
- Value: ⭐⭐⭐⭐⭐ (At 0.9B parameters and 3.2 GB memory with 12.3 Hz execution, it provides an invaluable recipe for real-time edge robotic deployment.)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Evo-1: Lightweight Vision-Language-Action Model with Preserved Semantic Alignment](../../CVPR2026/robotics/evo-1_lightweight_vision-language-action_model_with_preserved_semantic_alignment.md)
- [\[NeurIPS 2026\] METIS: Multi-Source Egocentric Training for Integrated Dexterous Vision-Language-Action Model](metis_multi-source_egocentric_training_for_integrated_dexterous_vision-language-.md)
- [\[NeurIPS 2026\] Event-Grounded Sparse Autoencoders for Vision-Language-Action Policies](event_grounded_sparse_autoencoders_for_vision_language_action_policies.md)
- [\[NeurIPS 2026\] NestedVLA: Learning to Consolidate and Generate Skills for Vision-Language-Action Models](https://en.papernotes.org/NeurIPS2026/robotics/nestedvla_learning_to_consolidate_and_generate_skills_for_vision-language-action/)
- [\[NeurIPS 2026\] RotVLA: Rotational Latent Action for Vision-Language-Action Model](rotvla_rotational_latent_action_for_vision-language-action_model.md)

</div>

<!-- RELATED:END -->
