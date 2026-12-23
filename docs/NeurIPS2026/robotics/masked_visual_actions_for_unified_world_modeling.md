---
title: >-
  [Paper Note] Masked Visual Actions for Unified World Modeling
description: >-
  [NeurIPS2026][Robotics & Embodied AI] The paper proposes Masked Visual Actions, a pixel-space control interface that expresses actions as partially revealed spatiotemporal trajectories of scene entities. Finetuned with only 15 hours of video data, a single 14B video model acts as an action-conditioned forward dynamics model when revealing robot motion and as an inverse dynamics model when revealing desired object motion, achieving strong cross-embodiment generalization across policy evaluation, planning, and action extraction.
tags:
  - "NeurIPS2026"
  - "Others"
  - "Robotics & Embodied AI"
  - "Masked Visual Actions"
  - "World Model"
  - "Video Generation"
  - "Inverse Dynamics"
content_hash: a162f34cf2486132
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/masked_visual_actions_for_unified_world_modeling/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/masked_visual_actions_for_unified_world_modeling/) for clean math rendering, diagrams, and cross-venue search.

# Masked Visual Actions for Unified World Modeling

**Conference**: NeurIPS 2026  
**arXiv**: [2607.19343](https://arxiv.org/abs/2607.19343)  
**OpenReview**: [https://openreview.net/forum?id=VHMcZoypoo](https://openreview.net/forum?id=VHMcZoypoo)  
**Code**: [https://masked-visual-actions.github.io](https://masked-visual-actions.github.io)  
**Area**: Robotics  
**Keywords**: Masked Visual Actions, World Model, Robotic Manipulation, Inverse Dynamics, Controllable Video Generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/masked_visual_actions_for_unified_world_modeling/](https://en.papernotes.org/NeurIPS2026/robotics/masked_visual_actions_for_unified_world_modeling/)  

## TL;DR

This paper proposes Masked Visual Actions, which casts action as partially revealed spatiotemporal entity trajectories directly in pixel space, enabling a single video foundation model finetuned on just 15 hours of data to unify forward physical simulation and inverse action extraction in a zero-shot manner.

## Background & Motivation

Video generation models pre-trained on web-scale observations absorb remarkably rich physical priors over object motion, geometric persistence, contact mechanics, and spatial deformations, making them prime candidates for embodied world modeling. However, the vast majority of current video models function strictly as passive observers rather than interactive simulators. Prior efforts to communicate control signals into video models rely on text instructions, motion tracks, physical forces, sparse keypoints, or low-dimensional joint vectors. Such signals are either too sparse to guide fine-grained physical contact, or explicitly bound to specific robot kinematics, severely fragmenting the pre-trained spatial-temporal correspondence and preventing transfer across disparate robot embodiments.

The core tension lies in the fundamental modality mismatch between low-dimensional joint control vectors (e.g., 7-DoF or 12-DoF state commands) and the high-dimensional, continuous visual representation space native to video models. Furthermore, tying action conditioning to specific robot hardware forces forward simulation (predicting scene responses from robot movements) and inverse inference (recovering robot behavior required to achieve an intended object outcome) to be developed as two disjoint systems with separate model architectures and inductive biases, failing to leverage the bidirectional interaction priors naturally latent in video foundation models.

The paper's key insight is to recast action directly within the native pixel canvas of the video model, treating the trajectories of all active and passive entities as components of a joint spatiotemporal distribution. **Core Idea: represent actions as partially revealed spatiotemporal entity trajectories (Masked Visual Actions) in pixel space, such that revealing robot motion prompts the model to act as a forward dynamics simulator, while revealing desired object motion zero-shot converts the exact same model into an inverse dynamics model synthesizing the corresponding manipulation behavior.**

## Method

### Overall Architecture

The method conceptualizes a physical interaction scene as a joint spatiotemporal distribution over active entities (robots or humans) and passive entities (objects and environmental elements). Given an initial visual observation and a masked spatiotemporal action canvas, a unified generative diffusion backbone synthesizes the unrevealed regions. The pipeline comprises dual-stream masked action generation (SAM-based segmentation and kinematics-based mesh rendering), channel-wise latent concatenation, conditioned video diffusion, and downstream execution or evaluation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Reference Frame & Planned Action Sequence"] --> B["Dual-Stream Masked Visual Action Construction<br/>SAM Entity Segmentation / URDF Kinematic Rendering"]
    B --> C["Spatially Aligned Latent Channel Concatenation<br/>3D Video VAE Encoding + Gray Background Inpainting"]
    C --> D["Wan-Fun-Control 14B Diffusion Backbone<br/>LoRA Adaptation Injecting Dynamic Contact Priors"]
    D -->|Forward Simulation: Reveal Robot Trajectory| E["Passive Scene & Object Physical Response Video<br/>Used for Policy Evaluation / Best-of-N Planning"]
    D -->|Inverse Inference: Reveal Desired Object Motion| F["Synthesized Robot Manipulation Video<br/>Transformer Inverse Dynamics Model Extracts Low-Level Actions"]
```

### Key Designs

**1. Dual-stream masked visual action construction: unifying general spatiotemporal completion and arbitrary test-time conditioning**

To resolve the trade-off between generic cross-embodiment adaptability and test-time controllability, the authors design two complementary masking pipelines: segmentation-based and rendering-based. The segmentation stream leverages Segment Anything (SAM 3) to extract robot foreground spatio-temporal masks $M \odot V$ from uncalibrated real-world videos in DROID without requiring kinematic parameters. This trains the model to learn the joint distribution over entities and inpaint missing dynamics. However, because ground-truth future masks cannot be obtained during test-time planning and real masks can leak occluded scene dynamics, the rendering stream renders the robot's URDF mesh directly into the image plane using calibrated extrinsic matrices and kinematics. By rendering the robot semi-transparently and highlighting the gripper tips in bright red, the video model observes unambiguous action geometry without self-occlusion, enabling users to inject arbitrary candidate trajectories at inference.

**2. Pixel-aligned spatiotemporal channel concatenation: activating interaction priors with minimal adaptation overhead**

Prior approaches often inject control signals through cross-attention or auxiliary ControlNet structures, which can dilute spatial precision. Because Masked Visual Actions are natively aligned with the video frame grid, the masked condition video is encoded via the native 3D VAE of Wan-Fun-Control 2.2 14B, with unrevealed pixels filled with uniform gray, and directly concatenated along the channel dimension with the noisy video latents. To prevent catastrophic forgetting of pre-trained open-world physical dynamics, full-parameter finetuning is avoided in favor of a rank-256 LoRA adapter on attention layers. With only 15 hours of mixed interaction data (1,000 DROID real demonstrations and 4,000 RoboCasa simulation sequences, explicitly retaining failed attempts to teach counterfactual boundaries), the model transitions into a robust interactive world simulator within 10,000 steps.

**3. Zero-shot duality of forward and inverse world modeling: role reversal under unified conditional inference**

Under the joint entity distribution framework, a video depicts a collection of interacting entities $\{e_1, e_2, \dots, e_n\}$ governed by:

$$p(V) = p(e_1, e_2, \dots, e_n)$$

By conditioning on different entity subsets $\mathcal{S}$, the model solves complementary inference tasks. When conditioning on active entities $\mathcal{S} = \mathcal{A}$ (the robot), the model acts as a standard forward dynamics simulator predicting passive scene evolution $\mathcal{P}$:

$$p\bigl(\{e_i\}_{i \in \mathcal{P}} \mid \{e_j\}_{j \in \mathcal{A}}, I_0\bigr)$$

Conversely, when conditioning on passive entities $\mathcal{S} = \mathcal{P}$ (providing a user-specified or imagined object trajectory), the model predicts the requisite active robot behaviors:

$$p\bigl(\{e_i\}_{i \in \mathcal{A}} \mid \{e_j\}_{j \in \mathcal{P}}, I_0\bigr)$$

Crucially, despite being trained exclusively on forward demonstrations where only robot entities are masked, the model generalizes zero-shot to the inverse setting, faithfully generating coordinated reaching, grasping, and placement motions that satisfy the specified object trajectory.

### A Worked Example

In the RoboCasa `CoffeeServeMug` task, inverse action planning proceeds as follows: the user supplies the initial workspace image $I_0$ and specifies the target trajectory of the coffee mug sliding from the machine tray to the table surface as a passive entity mask $\mathcal{S}_{mug}$. Conditioned on this target object displacement, the video model hallucinated a physically coherent rollout $V_{pred}$ wherein the robot gripper reaches forward, aligns its fingers, securely grasps the mug handle, translates smoothly, and releases the mug at the target pose. A lightweight transformer-based inverse dynamics model (IDM) then parses $V_{pred}$ frame by frame to produce executable 12-DoF joint actions (position, orientation, and gripper status), successfully achieving autonomous physical execution.

### Loss & Training

Finetuning uses standard diffusion flow-matching / denoising mean squared error (MSE) loss. Given reference initial frame $I_0$, binary spatiotemporal mask $M \in \{0, 1\}^{T \times H \times W}$, and ground-truth video $V$:

$$\mathcal{L}_{\text{diff}}(\theta) = \mathbb{E}_{V, M, \epsilon, t} \left[ \left\| \epsilon - \epsilon_\theta(V_t; t, M \odot V, I_0) \right\|^2 \right]$$

Optimization is conducted using AdamW on 8 NVIDIA H200 GPUs with a batch size of 4 for approximately 10,000 steps (~4 days), maintaining learning rates optimized for preserving pre-trained visual generation quality.

## Key Experimental Results

### Main Results

The main experiments evaluate video reconstruction fidelity and controllability on both in-domain DROID test scenes and the out-of-distribution BEHAVIOR-1K benchmark, which features a completely unseen bimanual humanoid robot (R1-Pro). Baselines include Wan2.2-I2V (unconditioned image-to-video), Wan-Move (motion track guidance), and Ctrl-World (SOTA model conditioned on low-dimensional robot action states).

| Dataset | Metric | Ours | Ctrl-World | Wan-Move | Wan2.2-I2V |
|---|---|---|---|---|---|
| **DROID (Seen Embodiment)** | PSNR ↑<br/>SSIM ↑<br/>LPIPS ↓ | **23.74 ± 0.24**<br/>**0.887 ± 0.004**<br/>**0.095 ± 0.004** | 18.15 ± 0.16<br/>0.708 ± 0.008<br/>0.362 ± 0.006 | 12.96 ± 0.37<br/>0.558 ± 0.017<br/>0.534 ± 0.023 | 12.42 ± 0.34<br/>0.548 ± 0.017<br/>0.521 ± 0.023 |
| **BEHAVIOR-1K (Unseen Bimanual)** | PSNR ↑<br/>SSIM ↑<br/>LPIPS ↓ | **22.90 ± 0.52**<br/>**0.842 ± 0.007**<br/>**0.123 ± 0.007** | 18.39 ± 0.54<br/>0.836 ± 0.008<br/>0.196 ± 0.011 | 13.17 ± 0.30<br/>0.528 ± 0.015<br/>0.454 ± 0.016 | 10.22 ± 0.38<br/>0.457 ± 0.023<br/>0.602 ± 0.024 |

Downstream robotics applications demonstrate exceptional fidelity and control utility:
1. **Policy Evaluation**: Across RoboCasa tasks, imagined rollouts strongly correlate with ground-truth environment execution rates ($r = 0.982$). In physical robot evaluations across 4 manipulation tasks (bagging orange, stacking blocks, placing towel, closing drawer), simulated and real executions exhibit closely matching multi-stage progress distributions.
2. **Model-Based Planning**: In Best-of-N trajectory re-ranking using diffusion policies and Gemini 3.1 Pro as a physical verifier, task success monotonically scales with the number of simulated candidates ($N=1$ to $N=10$).
3. **Action Extraction**: On the challenging RoboCasa `CoffeeServeMug` task, zero-shot inverse rollout coupled with an IDM achieves a **90%** success rate, outperforming standard imitation learning baselines including Diffusion Policy (65%), ACT (55%), and SmolVLA (50%).

### Ablation Study

The authors systematically ablate the action conditioning modality, comparing dense Masked Visual Actions against sparse End-Effector (EEF) and Robot Skeleton visualizations across in-distribution and out-of-distribution domains.

| Conditioning Modality | DROID In-Domain (PSNR ↑ / LPIPS ↓) | Real Robot Custom Gripper (PSNR ↑ / LPIPS ↓) | BEHAVIOR-1K Unseen Morphology (PSNR ↑ / LPIPS ↓) |
|---|---|---|---|
| **End-Effector Visualization** | 22.64 / 0.107 | 20.32 / 0.183 | 19.23 / 0.171 |
| **Skeleton Visualization** | 22.74 / 0.106 | 21.02 / 0.169 | 19.58 / 0.162 |
| **Masked Visual Actions (Ours)** | **23.74 / 0.095** | **22.79 / 0.148** | **22.90 / 0.123** |

### Key Findings

- **Dense visual masks ensure cross-embodiment robustness**: While sparse signals (skeleton/end-effector keypoints) achieve comparable results on the training domain (DROID), they hallucinate or disfigure the robot when presented with custom 3D-printed end-effectors or bimanual morphologies; Masked Visual Actions gracefully adapt via URDF re-rendering.
- **Positive progress bias in world models**: The video model exhibits an inherent bias toward task success, occasionally hallucinating object completion without contact. This is effectively mitigated during planning and policy evaluation by enforcing strict causal VLM verification that penalizes ghost contact and post-disengagement coasting.

## Highlights & Insights

- **Action as Visual Primitives**: Transcends embodiment-specific motor command limits by re-framing control as dense spatiotemporal inpainting natively understood by pre-trained video foundation models.
- **Duality of Forward and Inverse World Modeling**: Shows that forward dynamics simulation and inverse action planning are two sides of the same conditional distribution, achievable simply by altering the conditioning mask.
- **Causality-Grounded VLM Judge**: Proposes a rigorous evaluation protocol enforcing causal process explanation before success classification, establishing a reliable automated standard for video-based test-time planning.

## Limitations & Future Work

- **Statistical Correlation vs. Physical Causality**: Like all generative models, it models observational statistical correlations rather than hard Newtonian dynamics, occasionally leading to subtle physical anomalies during complex multi-body contact.
- **Inference Latency**: The 14B diffusion backbone requires substantial sampling time, restricting current applications to open-loop planning, verification, and evaluation rather than high-frequency (50Hz) closed-loop control.
- **Future Directions**: Developing causal autoregressive spatiotemporal architectures for real-time video simulation and incorporating tactile and force modalities into the visual masking formulation.

## Related Work & Insights

- **vs Ctrl-World / DreamDojo**: Direct injection of low-dimensional joint vectors binds the model to specific kinematic topologies; Masked Visual Actions operate natively in pixel space and generalize zero-shot across embodiments.
- **vs PointWorld / Wan-Move / Track2Act**: Sparse point or flow tracks lack rigid body boundary constraints, causing geometric tearing during object manipulation; dense masked visual actions preserve object and end-effector geometries.
- **vs UVA / UWM**: Modality-level masking requires explicit architectural routing between vector actions and pixels; spatial entity masking achieves forward and inverse simulation within a single unified video backbone.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Brilliant re-conceptualization of robot action conditioning as pixel-level masked spatiotemporal trajectories.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation spanning real Franka rollouts, RoboCasa simulations, BEHAVIOR-1K out-of-distribution evaluation, planning, and inverse action extraction.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptional clarity, rigorous probabilistic formalization of entity conditioning, and reproducible experimental reporting.
- Value: ⭐⭐⭐⭐⭐ Offers a transformative paradigm for embodied foundation world models and cross-embodiment robotic learning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] UniT: Toward a Unified Physical Language for Human-to-Humanoid Policy Learning and World Modeling](unit_toward_a_unified_physical_language_for_human-to-humanoid_policy_learning_an.md)
- [\[NeurIPS 2026\] Language-Conditioned World Modeling for Visual Navigation](language-conditioned_world_modeling_for_visual_navigation.md)
- [\[NeurIPS 2026\] DiT4DiT: Jointly Modeling Video Dynamics and Actions for Generalizable Robot Control](dit4dit_jointly_modeling_video_dynamics_and_actions_for_generalizable_robot_cont.md)
- [\[NeurIPS 2026\] EA-WM: Event-Aware Generative World Model with Structured Kinematic-to-Visual Action Fields](ea_wm_event_aware_generative_world_model_with_structured_kinematic_to_visual_act.md)
- [\[ICML 2026\] From Imagined Futures to Executable Actions: Mixture of Latent Actions for Robot Manipulation](../../ICML2026/robotics/from_imagined_futures_to_executable_actions_mixture_of_latent_actions_for_robot_.md)

</div>

<!-- RELATED:END -->
