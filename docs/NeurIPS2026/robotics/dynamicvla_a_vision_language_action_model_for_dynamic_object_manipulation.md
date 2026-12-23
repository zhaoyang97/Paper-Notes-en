---
title: >-
  [Paper Note] DynamicVLA: A Vision-Language-Action Model for Dynamic Object Manipulation
description: >-
  [NeurIPS 2026][Robotics][Embodied AI] To resolve the latency-induced perception–execution mismatch in dynamic manipulation where moving object states evolve during inference, DynamicVLA introduces a compact 0.4B architecture paired with continuous non-blocking inference and Latency-aware Action Streaming (LAAS), supported by the large-scale DOM benchmark spanning 200K synthetic and 2K teleoperation-free real-world episodes.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "Embodied AI"
  - "Vision-Language-Action Models"
  - "Dynamic Object Manipulation"
  - "Latency-Aware Control"
  - "Asynchronous Streaming Inference"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/dynamicvla_a_vision_language_action_model_for_dynamic_object_manipulation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/dynamicvla_a_vision_language_action_model_for_dynamic_object_manipulation/) for clean math rendering, diagrams, and cross-venue search.

# DynamicVLA: A Vision-Language-Action Model for Dynamic Object Manipulation

**Conference**: NeurIPS 2026  
**arXiv**: [2601.22153](https://arxiv.org/abs/2601.22153)  
**Code**: [https://haozhexie.com/project/dynamic-vla](https://haozhexie.com/project/dynamic-vla)  
**Area**: Robotics  
**Keywords**: Embodied AI, Vision-Language-Action Models, Dynamic Object Manipulation, Latency-Aware Control, Asynchronous Streaming Inference  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/dynamicvla_a_vision_language_action_model_for_dynamic_object_manipulation/](https://en.papernotes.org/NeurIPS2026/robotics/dynamicvla_a_vision_language_action_model_for_dynamic_object_manipulation/)  

## TL;DR
To resolve the latency-induced perception–execution mismatch in dynamic manipulation where moving object states evolve during inference, DynamicVLA introduces a compact 0.4B architecture paired with continuous non-blocking inference and Latency-aware Action Streaming (LAAS), supported by the large-scale DOM benchmark spanning 200K synthetic and 2K teleoperation-free real-world episodes.

## Background & Motivation
Dynamic object manipulation represents a vital yet largely unresolved frontier in embodied robotics. In real-world unstructured environments, manipulation often involves objects in continuous physical motion—such as passing household items, intercepting moving articles, or stabilizing slipping containers—which fundamentally demands closed-loop reactivity at millisecond scales. While classical robotic systems have long tackled moving targets in specialized settings such as ping-pong or conveyor belts via handcrafted reactive controllers, modern Vision-Language-Action (VLA) models have largely flourished in static tabletop environments where object states remain frozen during reasoning and inference latency is largely benign.

When existing VLAs encounter dynamic environments, they suffer catastrophic performance degradation. The core tension lies in the latency-induced perception–execution mismatch: forward inference across large multi-modal backbones inherently requires substantial physical computation time, during which the target object's 6D pose and velocity continue to evolve. Under conventional chunk-based execution protocols, policies execute a predicted action chunk sequentially and wait for completion before triggering the next inference cycle, resulting in severe inter-chunk pauses. Even under naive asynchronous execution, an action chunk computed from observation at timestep $t$ becomes physically ready only at timestep $t+m$ (after an inference delay of $m$ steps). Executing this chunk from its initial action command $\mathbf{a}_t$ effectively applies commands calculated from stale observations to an object that has already moved to state $\mathbf{s}_{t+m}$, inducing fatal trajectory drift and missed contacts.

To break this bottleneck, the policy design must address both the physical duration of multi-modal inference and the temporal validity of the executed action sequence. **Core idea: combine a compact 0.4B convolutional-language VLA backbone with a continuous non-blocking inference schedule, and deploy Latency-aware Action Streaming (LAAS) to discard latency-invalid action prefixes while streaming only the temporally valid suffix, fundamentally restoring perception–execution temporal alignment under dynamic motion.**

## Method

### Overall Architecture
DynamicVLA addresses latency sensitivity across the entire control pipeline through fast multi-modal inference, continuous pipeline scheduling, and dynamic temporal alignment. The policy takes a temporal window of sparse multi-view visual observations, natural language task instructions, and proprioceptive robot states as inputs, and predicts 25 Hz 6-DoF end-effector poses and gripper state chunks. The framework integrates an efficient visual-language backbone, a conditional flow matching action expert, and an online latency-aware streaming controller.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Modal Inputs<br/>Sparse 2-Frame Multi-View RGB + Instructions + Proprioception"] --> B["Efficient Vision-Language Backbone<br/>FastViT Spatial Compression + 16-Layer SmolLM2-360M"]
    B --> C["Flow-Matching Action Expert<br/>Conditional Denoising over Cached Multimodal KV Representations"]
    C --> D["Continuous Inference Schedule<br/>Overlapping Reasoning and Physical Control with Latest-Chunk Replacement"]
    D --> E["Latency-Aware Action Streaming LAAS<br/>Online Latency Measurement, Discarding Invalid Prefix & Streaming Suffix"]
    E --> F["Real-Time End-Effector Control<br/>Strict Temporal Alignment Preserved with Evolving Object Motion"]
```

### Key Designs

**1. Compact Convolutional-Language Backbone and Flow-Matching Action Expert: Enabling Millisecond-Level Multi-Modal Reasoning**
Standard VLA models typically rely on Transformer-based vision backbones (e.g., SigLIP or ViT), which trigger a quadratic explosion in visual token sequence length when processing multi-view and multi-frame temporal inputs, inflating inference latency to several hundred milliseconds. DynamicVLA instead integrates a hierarchical convolutional vision encoder, FastViT, which achieves aggressive spatial compression via large patch downsampling and structural reparameterization (RepMixer blocks). This encoder condenses 4 RGB images across two views and two timesteps into merely 36 visual tokens of dimension 960. The language backbone adopts SmolLM2-360M truncated to its first 16 Transformer layers, bringing total model size to just 0.4B parameters. Action generation is assigned to a dedicated flow matching Transformer expert $\mathcal{E}_\theta$, which reuses the cached key-value (KV) representations from the language backbone without repeating perceptual encoding, predicting an action chunk horizon of $n=20$ (covering 0.8 seconds). End-to-end inference takes only 0.226 seconds (approx. 6 control steps) on a single NVIDIA RTX A6000 GPU.

**2. Continuous Inference Schedule: Eliminating Inter-Chunk Latency with Non-Blocking Parallelism**
Under traditional chunk-based execution, the next inference call is triggered only after the current action chunk has been fully consumed, causing the robot arm to pause and lose tracking of dynamically moving objects at chunk boundaries. DynamicVLA deploys a greedy asynchronous schedule that immediately initiates the next inference forward pass the instant the previous one finishes. This completely overlaps the model's cognitive computation with physical robot trajectory execution. When a newly generated action chunk arrives, its predictions immediately supersede the remaining unexecuted actions from the older chunk at corresponding physical timesteps, guaranteeing smooth, non-blocking control.

**3. Latency-aware Action Streaming (LAAS): Online Prefix Discarding for Temporal Index Validity**
While continuous inference prevents robot hesitation, it does not rectify the temporal index shift induced by inference delay: when inference commences at time $t$ on observation $\mathbf{O}_t$, the resulting chunk $\mathbf{A}_t = \{\mathbf{a}_t, \dots, \mathbf{a}_{t+n}\}$ becomes physically available at time $t+m$. During this latency $m$, the target object has transitioned from $\mathbf{s}_t$ to $\mathbf{s}_{t+m}$. Executing the full chunk starting from $\mathbf{a}_t$ applies stale commands planned for outdated states. LAAS measures runtime latency $\hat{m}_t$ online for each cycle and systematically discards the invalid prefix $\{\mathbf{a}_t, \dots, \mathbf{a}_{t+\hat{m}_t-1}\}$. The policy then streams only the temporally valid suffix $\{\mathbf{a}_{t+\hat{m}_t}, \dots, \mathbf{a}_{t+n}\}$. Because the action prediction horizon satisfies $n \ge 2\hat{m}_t$ ($20 \ge 12$), the executable suffix length $n - \hat{m}_t$ cleanly bridges the execution period until the subsequent chunk is delivered, ensuring every executed motor command is temporally aligned with the physical object state.

**4. DOM Benchmark and Teleoperation-Free Autonomous Data Collection: Scaling Dynamic Demonstrations**
Dynamic manipulation datasets are severely constrained because human teleoperation breaks down when objects move faster than human reaction thresholds. To overcome this limitation, the authors introduce the Dynamic Object Manipulation (DOM) benchmark and an automated data collection pipeline. In Isaac Sim, ground-truth 6D object poses and velocities feed an automated 4-stage demonstrator (approach, grasp-and-lift, place, reset) utilizing short-horizon motion forecasting and residual motion damping to gather 200K high-fidelity episodes across 2.8K scenes and 206 objects. In the real world, a twin "real-world simulator" interface uses synchronized multi-view Azure Kinect cameras, EfficientTAM segmentation, and 3D centroid triangulation coupled with least-squares velocity fitting and curvature extrapolation to run the identical automated demonstrator. This pipeline gathers 2K real-world dynamic manipulation episodes at approximately 10 seconds per episode across Franka and PiPER arms without any human teleoperation.

### Loss & Training
DynamicVLA is trained across a progressive three-stage pipeline:
1. **Pre-training Stage**: Following weight initialization of FastViT and SmolLM2-360M, large-scale vision-language pre-training is conducted using 150M English image-text pairs sampled from COYO-700M;
2. **Mid-training Stage**: Across the synthetic DOM dataset (200K episodes), the full model is trained using a sparse temporal observation window $\mathbf{O}_t = \{\mathbf{o}_{t-2}, \mathbf{o}_t\}$. The action expert $\mathcal{E}_\theta$ optimizes the conditional flow-matching objective:
$$\ell^\tau(\theta) = \mathbb{E}_{p(\mathbf{A}_t|\mathbf{f}_t), q(\mathbf{A}_t^\tau|\mathbf{A}_t)} \left[ \lVert \mathcal{E}_\theta(\mathbf{A}_t^\tau, \mathbf{O}_t) - \mathbf{u}(\mathbf{A}_t^\tau|\mathbf{A}_t) \rVert \right]$$
where $\mathbf{A}_t^\tau = \tau \mathbf{A}_t + (1-\tau)\epsilon$ with $\epsilon \sim \mathcal{N}(0, \mathbf{I})$, learning to match the vector field $\mathbf{u}(\mathbf{A}_t^\tau|\mathbf{A}_t) = \epsilon - \mathbf{A}_t$;
3. **Post-training Stage**: Fast robot-specific fine-tuning on the 2K real-world demonstration episodes. The model is trained on 32 NVIDIA A100 GPUs using the AdamW optimizer (learning rate $1\times 10^{-4}$, cosine decay with 1,000 warm-up steps) for approximately two weeks.

## Key Experimental Results

### Main Results
On the DOM simulation benchmark, all methods are benchmarked across 10 scenes and 9 evaluation sub-dimensions spanning Interaction, Perception, and Generalization over 1,800 trials. The reported metrics are Success Rate (Success, %) and Task Completion Time (Time, seconds).

| Method | Backbone / Scheduling Type | Closed-Loop Reactivity (CR) | Dynamic Adaptation (DA) | Long-Horizon Sequencing (LS) | Visual Understanding (VU) | Spatial Reasoning (SR) | Motion Perception (MP) | Visual Generalization (VG) | Motion Generalization (MG) | Disturbance Robustness (DR) | Average Success Rate (↑) | Completion Time (↓) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Diffusion Policy | Pure Imitation Diffusion | 0.50 | 0.50 | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 | 0.50 | 0.00 | 0.38% | 10.89s |
| ACT | Chunk-based Transformer | 2.50 | 1.50 | 0.00 | 1.00 | 1.50 | 0.50 | 2.50 | 2.50 | 0.00 | 1.33% | 10.80s |
| OpenVLA-OFT | 7B Autoregressive VLA | 3.50 | 0.50 | 0.50 | 0.00 | 1.50 | 0.50 | 3.50 | 2.00 | 0.00 | 1.33% | 10.83s |
| $\pi_{0.5}$ | Flow-Matching VLA (3B) | 9.50 | 17.50 | 3.50 | 5.00 | 12.50 | 9.00 | 5.00 | 19.50 | 18.00 | 11.06% | 10.62s |
| RTC | Real-Time Execution Repair | 12.00 | 15.00 | 4.00 | 7.50 | 13.50 | 8.50 | 6.50 | 14.00 | 20.00 | 11.22% | 10.63s |
| SmolVLA | Lightweight Autoregressive | 18.50 | 17.50 | 5.50 | 1.50 | 14.50 | 11.50 | 14.50 | 13.50 | 17.00 | 12.67% | 10.65s |
| GR00T-N1.5 | Embodied Foundation Model | 10.50 | 12.00 | 4.00 | 9.50 | 13.50 | 14.00 | 14.50 | 19.50 | 20.00 | 13.05% | 10.56s |
| VLA-Adapter-Pro | Lightweight Adapter Policy | 21.00 | 15.50 | 6.00 | 6.50 | 16.50 | 10.50 | 15.00 | 18.50 | 13.00 | 13.61% | 9.98s |
| VLASH | Future-State Async VLA | 9.00 | 20.50 | 7.50 | 6.50 | 7.50 | 12.00 | 7.00 | 21.00 | 20.00 | 12.33% | 10.60s |
| **DynamicVLA (Ours)** | **0.4B + CI + LAAS** | **60.50** | **38.50** | **40.50** | **51.50** | **48.00** | **33.50** | **59.50** | **65.00** | **26.50** | **47.06%** | **8.53s** |

In real-world robot evaluations across 16 tasks (covering straight rolling, curved roll trajectories, and collision deflections over 960 total trials), DynamicVLA achieves consistent, superior grasping and placement stability compared to baseline models.

### Ablation Study
The table below reports controlled ablations of the vision encoder (FViT), continuous inference schedule (CI), and Latency-aware Action Streaming (LAAS) on the DOM benchmark:

| Config | FastViT (FViT) | Continuous Inference (CI) | LAAS Streaming | DOM Success Rate (%) | Task Completion Time (s) | Note |
|---|---|---|---|---|---|---|
| [1] | ✓ | ✗ | ✗ | 30.27 | - | Standard chunk-based execution; inter-chunk pause and prefix mismatch |
| [2] | ✓ | ✗ | ✓ | 36.11 | - | LAAS prefix discarding alone improves temporal alignment (+5.84%) |
| [3] | ✓ | ✓ | ✗ | 39.72 | - | Continuous inference eliminates waiting but retains misaligned prefixes |
| [4] | ✗ (SmolVLM ViT) | ✓ | ✓ | 28.89 | - | Replacing FViT with ViT inflates latency from 0.226s to 0.523s |
| **[5]** | **✓** | **✓** | **✓** | **47.06** | **8.53** | **Full model: compact backbone + non-blocking CI + LAAS alignment** |

Furthermore, comparison of chunk overlap handling reveals that Naive async (39.72%), Time Ensemble (39.72%), and RTC inpainting (39.83%) perform comparably under LAAS-disabled settings (with jerk values of 165.22, 160.69, and 155.36). This demonstrates that trajectory smoothing over overlap intervals cannot substitute for removing temporally invalid prefixes via LAAS.

### Key Findings
- **Low-latency vision encoding is an indispensable prerequisite**: Replacing FastViT with a Transformer-based encoder (SmolVLM configuration) inflates per-chunk latency from 0.226s to 0.523s (approx. 13 control steps). Because $n < 2m$ ($20 < 26$), the non-blocking condition is violated, causing success rate to plummet from 47.06% to 28.89%.
- **CI and LAAS are strictly orthogonal and complementary**: CI addresses the physical gap caused by waiting for inference, whereas LAAS rectifies the semantic gap caused by executing outdated commands. Deploying both mechanisms together yields a leap from 30.27% to 47.06%.
- **Sparse temporal visual context is vital for implicit velocity estimation**: Inputting a single frame $\{o_t\}$ achieves only 38.22% success, while incorporating a spaced temporal window $\{o_{t-2}, o_t\}$ reaches 47.06%. Using adjacent frames $\{o_{t-1}, o_t\}$ yields a lower 43.39%, indicating that a sufficiently wide temporal baseline provides richer motion cues for internal velocity inference.

## Highlights & Insights
- **Diagnosing the hidden perception–execution gap in embodied robotics**: The paper exposes a critical limitation overlooked by static manipulation research: physical inference latency inevitably leads to temporal misalignment between visual observation and motor command execution. By formulating this issue cleanly as a prefix invalidity problem, it offers an elegant, zero-overhead mathematical solution.
- **Teleoperation-free automated data collection**: By mirroring privileged simulation states in the real world through synchronized RGB triangulation, segmentation, and velocity extrapolation, the framework bypasses the biological reaction limits of human operators, establishing a scalable data flywheel for dynamic manipulation.
- **Model-agnostic deployment**: Integrating CI and LAAS as inference-time protocols into existing models like SmolVLA immediately boosts success rate from 12.67% to 25.56% without retraining, proving broad applicability for low-latency VLA backbones.

## Limitations & Future Work
- **Author-acknowledged limitations**: DynamicVLA and the DOM benchmark currently focus on rigid-body dynamics (rolling, sliding, deflections). Extending to deformable, articulated, granular, or fluid objects presents higher-order non-linear dynamics that cannot be captured by simple centroid extrapolation.
- **Latency-horizon constraints**: LAAS relies on the condition $n \ge 2m$. When paired with heavy backbones (such as 3B $\pi_{0.5}$), inference latency exceeds this threshold, severely diminishing the valid action suffix. Additionally, sudden unmodeled external physical disturbances (the DR evaluation dimension) remain difficult for current policies.
- **Future directions**: Developing adaptive token-pruning architectures with dynamic horizon planning to balance semantic reasoning and execution speed, and extending dynamic manipulation to long-horizon multi-stage tasks with complex contact mechanics.

## Related Work & Insights
- **vs. RTC / VLASH**: RTC trains a secondary diffusion inpainting policy to stitch overlapping chunks, while VLASH uses forward world models to forecast future robot states. Both introduce heavy computational overhead and fail to remove stale action prefixes; DynamicVLA achieves superior success rates using a much simpler prefix-discarding strategy (LAAS) and a compact 0.4B backbone.
- **vs. OpenVLA / $\pi_{0.5}$**: Large 3B–7B VLAs excel at open-world semantic grounding but struggle with real-time responsiveness. DynamicVLA demonstrates that for high-speed dynamic manipulation, compact hybrid convolutional architectures provide a far better trade-off between perception capacity and closed-loop reactivity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pinpoints the latency-induced temporal misalignment in dynamic VLA policies and resolves it with the elegant LAAS and CI protocols]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Establishes the DOM benchmark, evaluating 1,800 simulation trials across 9 dimensions alongside 960 real-world trials on multiple robot arms]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exemplary technical clarity, tightly constructed arguments, and thorough experimental validation]
- Value: ⭐⭐⭐⭐⭐ [Provides a foundational framework and data flywheel for advancing embodied agents into high-speed dynamic interaction]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CofactVLA: Deconfounding Vision-Language-Action Models via Counterfactual Interventions](https://en.papernotes.org/NeurIPS2026/robotics/cofactvla_deconfounding_vision_language_action_models_via_counterfactual_interve/)
- [\[NeurIPS 2026\] RedVLA: Physical Red Teaming for Vision-Language-Action Models](redvla_physical_red_teaming_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] PriorVLA: Prior-Preserving Adaptation for Vision-Language-Action Models](priorvla_prior-preserving_adaptation_for_vision-language-action_models.md)
- [\[ECCV 2026\] PhysMani: Physics-principled 3D World Model for Dynamic Object Manipulation](https://en.papernotes.org/ECCV2026/robotics/physmani_physics-principled_3d_world_model_for_dynamic_object_manipulation/)
- [\[NeurIPS 2026\] Failing Forward: Adaptive Failure-Informed Learning for Vision-Language-Action Models](https://en.papernotes.org/NeurIPS2026/robotics/failing_forward_adaptive_failure_informed_learning_for_vision_language_action_mo/)

</div>

<!-- RELATED:END -->
