---
title: >-
  [Paper Note] CoWorld-VLA: Thinking in a Multi-Expert World Model for Autonomous Driving
description: >-
  [NeurIPS 2026][Autonomous Driving][End-to-End Autonomous Driving] CoWorld-VLA formulates intermediate world reasoning as a multi-expert Latent CoT spanning semantic, geometric, dynamic, and trajectory priors within a VLM, and leverages a two-stream hierarchical diffusion planner to directly condition continuous trajectory generation on these physical world representations.
tags:
  - "NeurIPS 2026"
  - "Autonomous Driving"
  - "End-to-End Autonomous Driving"
  - "Vision-Language-Action (VLA)"
  - "World Model"
  - "Latent CoT"
  - "Diffusion Planner"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/autonomous_driving/coworld-vla_thinking_in_a_multi-expert_world_model_for_autonomous_driving/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/autonomous_driving/coworld-vla_thinking_in_a_multi-expert_world_model_for_autonomous_driving/) for clean math rendering, diagrams, and cross-venue search.

# CoWorld-VLA: Thinking in a Multi-Expert World Model for Autonomous Driving

**Conference**: NeurIPS 2026  
**arXiv**: [2605.10426](https://arxiv.org/abs/2605.10426)  
**OpenReview**: [https://openreview.net/forum?id=19TafUAsz0](https://openreview.net/forum?id=19TafUAsz0)  
**Code**: [https://github.com/AFARI-Research/CoWorld-VLA](https://github.com/AFARI-Research/CoWorld-VLA)  
**Area**: Autonomous Driving
**Keywords**: End-to-End Autonomous Driving, Vision-Language-Action (VLA), World Model, Latent CoT, Diffusion Planner  
**Web**: [https://en.papernotes.org/NeurIPS2026/autonomous_driving/coworld-vla_thinking_in_a_multi-expert_world_model_for_autonomous_driving/](https://en.papernotes.org/NeurIPS2026/autonomous_driving/coworld-vla_thinking_in_a_multi-expert_world_model_for_autonomous_driving/)  

## TL;DR
CoWorld-VLA formulates intermediate world reasoning as a multi-expert Latent CoT spanning semantic, geometric, dynamic, and trajectory priors within a VLM, and leverages a two-stream hierarchical diffusion planner to directly condition continuous trajectory generation on these physical world representations.

## Background & Motivation
Vision-Language-Action (VLA) foundation models represent a compelling paradigm for end-to-end autonomous driving by directly bridging multimodal environmental perceptions and vehicle action planning. Effective driving decisions fundamentally require joint reasoning over multiple heterogeneous facets: high-level semantic interactions among traffic participants, 3D metric road geometry, continuous future scene dynamics, and ego-vehicle behavioral objectives. However, conventional VLA architectures collapse perception, forecasting, and trajectory generation into a single-step mapping without intermediate reasoning states, frequently failing in complex and safety-critical traffic maneuvers.

To endow driving systems with structured reasoning, recent studies have explored Chain-of-Thought (CoT) mechanisms. Nonetheless, explicit natural language CoT incurs substantial autoregressive latency and inherently discards fine-grained continuous spatio-temporal structures and physical dynamics vital for control. Conversely, emerging latent world model approaches typically treat future environment prediction as an auxiliary training objective rather than as explicit conditioning signals during test-time inference. Moreover, a monolithic latent state cannot adequately encapsulate semantic intent, 3D spatial layout, and temporal visual evolution simultaneously.

To resolve this fundamental tension, this paper proposes structuring diverse physical priors into explicit latent representations that actively guide trajectory generation. **Core idea: construct a planning-oriented Latent CoT inside the VLM latent space using four specialized expert tokens (semantic interaction, geometric structure, dynamic evolution, and ego trajectory), and employ a hierarchical multi-expert fusion diffusion planner to directly condition continuous ego trajectory generation on these complementary world representations.**

## Method

### Overall Architecture
CoWorld-VLA operates across a three-stage pipeline: First, an action-conditioned video diffusion Transformer (Wan2.2-5B) is pretrained on driving video datasets to capture future scene dynamics. Second, built upon Qwen3-VL-2B, four distinct action-expert tokens (semantic, geometric, dynamic, and trajectory) are injected into the VLM latent space and aligned with frozen external foundation models to construct the planning-oriented Latent CoT. Third, freezing the VLM and upstream feature extractors, a Hierarchical Multi-Expert Fusion (HMEF) planner performs conditional diffusion denoising to synthesize smooth, world-consistent ego trajectories.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Monocular Image $o_t$ + Nav Instruction $c_t$"] --> VLM["Qwen3-VL Latent Reasoning<br/>Inject 4 Expert Action Tokens"]
    subgraph S2["Multi-Expert Alignment & Latent CoT"]
        direction TB
        VLM --> Sem["Semantic Interaction Expert $H_{\text{sem}}$<br/>V-JEPA Feature Distillation"]
        VLM --> Geo["Geometric Structure Expert $H_{\text{geo}}$<br/>VGGT 3D Geometry Alignment"]
        VLM --> Dyn["Dynamic Evolution Expert $H_{\text{dyn}}$<br/>Wan Video World Model Flow Matching"]
        VLM --> Traj["Ego Trajectory Expert $H_{\text{traj}}$<br/>Lightweight MLP Waypoint Regression"]
    end
    Sem --> HMEF["Hierarchical Multi-Expert Fusion Diffusion Planner (HMEF)"]
    Geo --> HMEF
    Dyn --> HMEF
    Traj --> HMEF
    Scene["Scene Context Compression (Perceiver)"] --> HMEF
    HMEF --> Out["Denoised Continuous Ego Trajectory $\bar{A}_{t+1:t+T}$"]
```

### Key Designs

**1. Multi-Expert Latent Chain-of-Thought: Decoupling Heterogeneous Physical Priors**
A single latent vector cannot simultaneously represent high-level intent, metric 3D structure, and future video dynamics. CoWorld-VLA inserts four learnable action tokens ($t_{\text{sem}}, t_{\text{geo}}, t_{\text{dyn}}, t_{\text{traj}}$) into the VLM input sequence, yielding hidden states $H_{\text{sem}}, H_{\text{geo}}, H_{\text{dyn}}, H_{\text{traj}}$ aligned with specialized teacher models:
- **Semantic Interaction Expert ($H_{\text{sem}}$)**: Aligned with pooled future features from a frozen V-JEPA encoder via Smooth L1 and cosine similarity losses to capture object-level interaction intent;
- **Geometric Structure Expert ($H_{\text{geo}}$)**: Supervised with MSE loss against 3D vision foundation model (VGGT) features, grounding the agent in road layout and spatial boundaries;
- **Dynamic Evolution Expert ($H_{\text{dyn}}$)**: Serves as the conditional latent variable driving future video generation within the frozen Wan2.2-5B video world model via flow matching;
- **Ego Trajectory Expert ($H_{\text{traj}}$)**: Directly regresses future waypoints through an MLP head. This multi-expert Latent CoT provides explicit, planning-centric intermediate reasoning without textual overhead.

**2. Two-Stream Conditional Diffusion Planner: World Representations as Direct Inference Conditions**
Prior world models predominantly isolate world modeling from policy execution during inference. The HMEF planner bridges this gap by conditioning trajectory denoising directly on learned multi-expert representations. To tame long scene sequences, HMEF compresses contextual VLM tokens and current-frame JEPA/VGGT tokens into a fixed-length clean scene stream $C$ via learnable Perceiver queries. Concurrently, expert action tokens are projected through bidirectional Transformers, aligned with future planning timesteps, and concatenated with the noisy action $A_\tau$, diffusion step embedding $e_\tau$, and ego vehicle telemetry to form the noisy action stream $R$. Joint self-attention across the two streams ensures that every denoising iteration is guided by complementary physical priors and scene geometry.

**3. Learnable Decoupled Expert Fusion: Adaptive Multi-Trajectory Weighting**
To combine candidate trajectories produced by distinct expert representations while preserving training stability, HMEF predicts an individual trajectory $\hat{A}_e$ for each expert and learns global scalar weights $\alpha = \text{softmax}(w)$ to compute the fused plan $\bar{A} = \sum_{e=1}^{N_e} \alpha_e \hat{A}_e$. Crucially, individual expert trajectories are detached from the autograd graph during fusion loss computation ($\mathcal{L}_{\text{fusion}} = \|\bar{A} - A^{\text{norm}}\|_2^2$). Consequently, the fusion objective exclusively updates $\alpha$ without interfering with expert-specific denoising gradients. Upon convergence, the dynamic evolution expert and trajectory expert receive the highest weights (~0.35 and ~0.31), reflecting the primary importance of temporal dynamic forecasting and behavioral continuity.

### Loss & Training
CoWorld-VLA follows a three-stage progressive optimization strategy:
1. **Stage 1 (Video World Model Pretraining)**: Wan2.2-5B is trained on NuPlan 8 Hz video sequences using a flow-matching objective $\mathcal{L}_{\text{flow}}$, conditioned on structured text prompts integrating scene descriptions, vehicle speed, navigation commands, and trajectory coordinates;
2. **Stage 2 (Multi-Expert Representation Learning)**: Qwen3-VL-2B is fine-tuned on NAVSIM v1 using the joint objective:
   $$\mathcal{L}_{\text{total}} = w_{\text{dyn}} \mathcal{L}_{\text{dyn}} + w_{\text{sem}} \mathcal{L}_{\text{sem}} + w_{\text{geo}} \mathcal{L}_{\text{geo}} + w_{\text{traj}} \mathcal{L}_{\text{traj}}$$
   with loss weights configured as $w_{\text{dyn}}=1.0, w_{\text{sem}}=0.1, w_{\text{geo}}=0.1, w_{\text{traj}}=1.0$;
3. **Stage 3 (Diffusion Planner Training)**: Freezing the VLM and teacher feature encoders, the HMEF planner is optimized via $\mathcal{L}_{\text{act}} = \mathcal{L}_{\text{diff}} + \lambda_{\text{fusion}} \|\bar{A} - A^{\text{norm}}\|_2^2$ for 60k steps.

## Key Experimental Results

### Main Results
Under the standard NAVSIM v1 navtest open-loop evaluation protocol using only a single monocular front camera frame, CoWorld-VLA achieves state-of-the-art planning performance against leading end-to-end, world model, and VLA approaches:

| Method | Type | Sensors | Frames | NC (No Collision) ↑ | DAC (Drivable Area) ↑ | TTC (Time-to-Collision) ↑ | EP (Ego Progress) ↑ | PDMS (Overall Driving Score) ↑ |
|--------|------|---------|--------|--------------------|----------------------|--------------------------|--------------------|-------------------------------|
| UniAD (CVPR'23) | End-to-End | Camera | Multi | 97.8 | 91.9 | 92.9 | 78.8 | 83.4 |
| DiffusionDrive (CVPR'25) | End-to-End | Camera & LiDAR | Multi | 98.2 | 96.2 | 94.7 | 82.2 | 88.1 |
| FSDrive (NeurIPS'25) | World Model | Camera | Multi | 98.2 | 93.8 | 93.3 | 80.1 | 85.1 |
| ResWorld (ICLR'26) | World Model | Camera & LiDAR | Multi | 98.9 | 96.5 | 95.6 | 83.1 | 89.0 |
| DriveLaW (CVPR'26) | World Model | Camera | Multi | 99.0 | 97.1 | 96.7 | 81.3 | 89.1 |
| ReCogDrive (ICLR'26) | VLA | Camera | Single | 98.1 | 94.7 | 94.2 | 80.9 | 86.5 |
| Uni-World VLA (arXiv'26) | VLA | Camera | Multi | 98.7 | 96.7 | 96.1 | 83.2 | 89.4 |
| **CoWorld-VLA (Ours)** | **VLA + World Model** | **Camera** | **Single** | **99.1** | **97.0** | **96.5** | **84.0** | **90.0** |

On the extended NAVSIM v2 benchmark with the EPDMS metric, CoWorld-VLA also attains an EPDMS score of 90.0, outperforming multi-frame and LiDAR-augmented methods.

### Ablation Study
Ablations on NAVSIM v1 isolate the impact of the multi-expert representations in Stage 2 and the planning architectures in Stage 3:

| Config | Active Experts | Planner | NC ↑ | DAC ↑ | TTC ↑ | EP ↑ | PDMS ↑ | Note |
|--------|----------------|---------|------|-------|-------|------|--------|------|
| Baseline | EgoT only | VLM MLP | 97.7 | 92.7 | 92.7 | 78.5 | 83.7 | Waypoint regression alone without world priors |
| + Geo | EgoT + Geo | VLM MLP | 97.7 | 93.9 | 92.7 | 80.3 | 85.1 | VGGT 3D geometry boosts drivable compliance |
| + Sem | EgoT + Sem | VLM MLP | 98.1 | 93.7 | 93.8 | 79.0 | 85.2 | JEPA semantic interaction enhances safety & TTC |
| + Geo + Sem | EgoT + Geo + Sem | VLM MLP | 98.4 | 95.6 | 95.0 | 81.9 | 87.7 | Strong mutual synergy (+4.0 PDMS gain) |
| Full Experts (Stage 2) | All 4 Experts | VLM MLP | 98.4 | 96.5 | 95.3 | 82.3 | 88.7 | Wan dynamic evolution provides future dynamics |
| Full Experts + AE | All 4 Experts | ReCogDrive AE | 98.5 | 96.9 | 95.4 | 83.2 | 89.1 | External action expert head integration |
| **Full Model (Stage 3)** | **All 4 Experts** | **HMEF Planner** | **99.1** | **97.0** | **96.5** | **84.0** | **90.0** | Full hierarchical multi-expert fusion |

### Key Findings
- **Complementarity Across World Priors**: Relying solely on the ego-trajectory token yields a PDMS of 83.7. Incrementally incorporating geometric (+1.4), semantic (+1.5), and dynamic evolution tokens leads to 88.7 PDMS under the Stage 2 linear head. Geometry improves lane compliance (DAC +3.8), while semantic and dynamic supervision substantially mitigate collision risk.
- **HMEF Planner Translates Latent States into Executable Actions**: With full expert representations fixed, replacing the VLM linear head with HMEF increases PDMS by 1.3 points (88.7 → 90.0), outpacing the ReCogDrive action expert by 0.9 points.
- **Denoising Efficiency**: The diffusion planner reaches optimal performance at 10 denoising steps (90.0 PDMS, compared to 89.5 at 5 steps and 89.7 at 20 steps), establishing an effective balance between inference speed and path smoothness.

## Highlights & Insights
- **Internalizing Multiple Physical Priors as Latent CoT**: Rather than suffering from verbose autoregressive language reasoning or relying on a single incomplete latent space, CoWorld-VLA distills diverse foundation models (V-JEPA, VGGT, Wan) directly into distinct action tokens inside the VLM.
- **Gradient-Detached Expert Fusion**: Decoupling the fusion weight updates from individual expert denoising branches preserves specialized expert learning while allowing global importance weights to adapt dynamically to vehicle control requirements.
- **Extensible Action-Token Conditioning**: Structuring physical priors into tokenized conditioning signals combined via Perceiver scene compression provides a modular blueprint applicable to general embodied robotics and multi-camera platforms.

## Limitations & Future Work
- **High Training Computational Overhead**: The three-stage pipeline relies on several heavy teacher foundation models, with Stage 1 and Stage 2 requiring 64 and 32 NVIDIA A800 GPUs running for over 70 hours each.
- **Restricted Monocular Visual Input**: Current experiments are constrained to front-view camera inputs, leaving surround-view cross-camera geometry and blind-spot interactions unexplored.
- **Future Directions**: The authors suggest offline caching of teacher features, lightweight dynamics distillation, parameter-efficient LoRA fine-tuning, and extending the multi-expert Latent CoT framework to full surround-view multi-camera suites.

## Related Work & Insights
- **vs DriveLaW / Uni-World VLA**: While these methods couple world modeling with planning, they largely depend on visual RGB generation or unified latent representations without explicit 3D metric constraints. CoWorld-VLA injects explicit geometric (VGGT) and semantic (V-JEPA) priors to provide structural grounding.
- **vs ReCogDrive / LaST-VLA**: These latent thinking models train continuous representations primarily via end-to-end task loss or reinforcement learning without grounding in heterogeneous foundational world models. CoWorld-VLA grounds its latent tokens in specialized foundation models.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates multi-source world priors into a Latent CoT inside a VLM, bridged to actions via hierarchical diffusion planning.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarking on NAVSIM v1/v2, FVD video synthesis metrics, thorough expert ablations, and inference-seed robustness tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative structure, cohesive mathematical formulation, and well-designed experimental validation.
- Value: ⭐⭐⭐⭐⭐ Offers a principled solution to the dilemma of textual CoT latency and single-world model representational bottlenecks in autonomous driving.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] LaST-VLA: Thinking in Latent Spatio-Temporal Space for Vision-Language-Action in Autonomous Driving](last_vla_thinking_in_latent_spatio_temporal_space_for_vision_language_actio.md)
- [\[NeurIPS 2026\] Scene-Adaptive VLA: Efficient Autonomous Driving via Dynamic Layer Routing](https://en.papernotes.org/NeurIPS2026/autonomous_driving/scene-adaptive_vla_efficient_autonomous_driving_via_dynamic_layer_routing/)
- [\[NeurIPS 2026\] Grounding Driving VLA via Inverse Kinematics](https://en.papernotes.org/NeurIPS2026/autonomous_driving/grounding_driving_vla_via_inverse_kinematics/)
- [\[NeurIPS 2026\] MAPLE: Latent Multi-Agent Play for End-to-End Autonomous Driving](https://en.papernotes.org/NeurIPS2026/autonomous_driving/maple_latent_multi-agent_play_for_end-to-end_autonomous_driving/)
- [\[CVPR 2026\] EE-RL: Vision Language Guided Reinforcement Learning with Explorer and Expert model for End-to-End Autonomous Driving](../../CVPR2026/autonomous_driving/ee-rl_vision_language_guided_reinforcement_learning_with_explorer_and_expert_mod.md)

</div>

<!-- RELATED:END -->
