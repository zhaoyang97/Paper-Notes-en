---
title: >-
  [Paper Note] LaST-VLA: Thinking in Latent Spatio-Temporal Space for Vision-Language-Action in Autonomous Driving
description: >-
  [NeurIPS 2026][Robotics & Embodied AI][Latent Chain-of-Thought] LaST-VLA replaces discrete textual reasoning in autonomous driving with physically grounded latent spatio-temporal thinking distilled from 3D foundation models and world models, establishing state-of-the-art closed-loop planning on NAVSIM.
tags:
  - NeurIPS 2026
  - Robotics & Embodied AI
  - Autonomous Driving
  - Latent Chain-of-Thought
  - Vision-Language-Action
date: 2026-10-30
content_hash: 49615088579c88fe
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/autonomous_driving/last_vla_thinking_in_latent_spatio_temporal_space_for_vision_language_actio/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/autonomous_driving/last_vla_thinking_in_latent_spatio_temporal_space_for_vision_language_actio/) for clean math rendering, diagrams, and cross-venue search.

# LaST-VLA: Thinking in Latent Spatio-Temporal Space for Vision-Language-Action in Autonomous Driving

**Conference**: NeurIPS 2026  
**arXiv**: [2603.01928](https://arxiv.org/abs/2603.01928)  
**Code**: [https://github.com/xxxx/LaST-VLA](https://github.com/xxxx/LaST-VLA)  
**Area**: Autonomous Driving  
**Keywords**: Autonomous Driving, Vision-Language-Action Models, Latent Chain-of-Thought, Spatio-Temporal Representations, Reinforcement Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/autonomous_driving/last_vla_thinking_in_latent_spatio_temporal_space_for_vision_language_actio/](https://en.papernotes.org/NeurIPS2026/autonomous_driving/last_vla_thinking_in_latent_spatio_temporal_space_for_vision_language_actio/)  

## TL;DR
LaST-VLA shifts autonomous driving reasoning from discrete textual chains to a continuous latent spatio-temporal space, distilling 3D geometric and world model dynamic priors via dual adapters coupled with progressive two-stage SFT and GRPO, achieving new state-of-the-art performance on NAVSIM benchmarks.

## Background & Motivation
The paradigm of autonomous driving is undergoing a transformative shift from traditional modular systems to unified Vision-Language-Action (VLA) models. While modular architectures offer structured interpretability, they frequently stumble upon complex long-tail driving scenarios due to rigid rule constraints and cumulative error propagation across sequential modules. Modern VLA models consolidate perception, reasoning, and policy execution within unified multimodal backbones, delivering superior generalizability and conversational instruction-following capability. However, direct trajectory generation models lack intermediate reasoning, rendering their decisions hard to interpret; conversely, recent models incorporating explicit textual Chain-of-Thought (CoT) attempt step-by-step symbolic deduction, yet projecting dense continuous visual inputs into discrete token vocabularies unavoidably induces an acute semantic-perceptual gap. This mismatch causes severe linguistic hallucinations where downstream planners ignore visual evidence in favor of flawed textual rationales, compounded by prohibitive token generation latency and overthinking overhead.

To bypass the bottlenecks of discrete language, recent frontiers investigate latent reasoning within continuous hidden spaces, skipping lengthy token sequences to achieve low-latency inference. Nevertheless, conventional latent CoT approaches rely exclusively on supervision from downstream action losses or terminal rewards, completely omitting intermediate physical constraints. Without structured intermediate grounding, continuous latent states operate as physics-agnostic black boxes, rendering training trajectories highly volatile and vulnerable to catastrophic representation collapse during policy optimization.

The crucial tension lies in reconciling the reasoning depth of step-by-step thinking with the physical grounding and computational efficiency required for safe real-time vehicle control. **Core idea: Ground the VLA reasoning process within a continuous latent spatio-temporal manifold by distilling geometric constraints from 3D foundation models and dynamic foresight from video world models via dual-stream adapters, optimized through a two-stage progressive SFT curriculum and GRPO reinforcement learning to ensure physically compliant and safe end-to-end trajectory planning.**

## Method
LaST-VLA formalizes end-to-end autonomous driving planning as a conditional generation problem decomposed into a latent thinking phase followed by an action planning phase. Both stages are unified within an autoregressive vision-language backbone that executes continuous physical reasoning prior to generating spatial waypoints.

### Overall Architecture
At any time step $t$, the system ingests a multimodal tuple $\mathbf{Q}_t = (I_t, L)$, containing the front-view monocular camera image $I_t$, natural language navigation instructions, ego-vehicle kinematic states $s_{\text{ego}}$, and historical trajectory waypoints $h_{\text{his}}$. Visual patch tokens extracted by a vision encoder $\mathcal{V}$ are concatenated with linguistic embeddings. The multimodal backbone autoregressively outputs continuous hidden states strictly segregated into a dynamic latent stream $H^{\text{dyn}}$ and a geometric latent stream $H^{\text{geo}}$. Specialized adapters align these continuous streams with frozen representations from the Cosmos video world model and the VGGT 3D foundation model, respectively, embedding metric depth and dynamic motion foresight into the latent space before the planner decodes future waypoints.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Inputs<br/>Front Camera + Navigation Instructions + Ego State"] --> B["Latent Spatio-Temporal CoT Generation<br/>Decoupled Dynamic and Geometric Latent Streams"]
    B --> C["Dual-Feature Physical Alignment<br/>Distilling 3D Foundation and World Model Priors"]
    C --> D["Two-Stage Progressive SFT<br/>Structured Causal Masking and Representation Fusion"]
    D --> E["GRPO Reinforcement Learning Refinement<br/>Joint Optimization with PDMS + Format + Goal Rewards"]
    E --> F["Output Trajectory Waypoints"]
```

### Key Designs

**1. Latent Spatio-Temporal CoT Generation: Decoupled Physical Representations Replacing Discrete Symbols**
Traditional explicit textual CoT forces the network to describe intricate 3D physical interactions through coarse linguistic symbols, sacrificing metric fidelity and inducing semantic hallucinations. Instead, this design structures the final hidden states $H = \{h_k\}_{k=1}^K$ of the VLM backbone into two decoupled continuous reasoning sequences: a dynamic latent stream $H^{\text{dyn}}$ capturing temporal scene evolution and a geometric latent stream $H^{\text{geo}}$ encoding spatial 3D structures. The generative formulation decouples the joint probability into explicit thinking and planning stages:
$$P_\theta(\mathbf{a}_t \mid \mathbf{Q}_t) = P(H^{\text{dyn}}, H^{\text{geo}} \mid \mathbf{Q}_t) \cdot P(\mathbf{a}_t \mid H^{\text{dyn}}, H^{\text{geo}}, \mathbf{Q}_t)$$
This factorization eliminates the high computational latency of emitting dozens of textual reasoning tokens while establishing an inductive bias that guides continuous hidden states to focus specifically on physically grounded variables.

**2. Dual-Feature Physical Alignment: Distilling Geometric and Dynamic Priors from Foundation Models**
Rather than incurring extreme computational burdens by forcing the driving model to generate pixel-level depth maps or predict full future video frames, this framework introduces frozen foundation models as feature-level supervision targets during training. The Dynamics Adapter $\Phi_{\text{dyn}}$ projects $H^{\text{dyn}}$ onto the representation manifold of the Cosmos video world model, capturing multi-scale temporal dynamics of dynamic traffic agents across short, medium, and long horizons. Simultaneously, the Geometry Adapter $\Phi_{\text{geo}}$ fuses $H^{\text{geo}}$ with randomly masked visual embeddings $\tilde{E}_{\text{img}}$ to align with top-layer features from the VGGT 3D foundation model, injecting metrically accurate depth and drivable area occupancy priors. Feature alignment is enforced via mean squared error losses:
$$\mathcal{L}_{\text{WM}} = \|\mathbf{p}^{\text{dyn}} - F_{\text{Cosmos}}\|_2^2, \quad \mathcal{L}_{\text{3D}} = \|\mathbf{p}^{\text{geo}} - F_{\text{VGGT}}\|_2^2$$
Random binary masking applied to the visual embeddings prevents the adapters from memorizing trivial low-level visual shortcuts, compelling the model to construct robust geometric and dynamic representations within the latent CoT.

**3. Two-Stage Progressive SFT: Structured Causal Masking and Policy Learning Transition**
Directly optimizing physical alignment and action prediction simultaneously causes the planner to exploit superficial pixel correlations, bypassing the latent thinking tokens entirely. To eliminate this issue, training is structured into two sequential stages governed by a causal attention mask. In Phase I (Physics-Aware Alignment), high alignment weights are enforced ($\lambda_{\text{WM}} = \lambda_{\text{3D}} = 1.0 \gg \lambda_{\text{action}} = 0.01$). A Structured Causal Mask imposes latent mutual masking (isolating 3D and dynamic tokens from cross-attending to each other) and visual bottleneck masking (blocking action tokens from directly attending to raw image features). This bottleneck forces the policy to compress all spatial and temporal perceptual cues strictly into $H$. In Phase II (Latent-Grounded Planning), loss weights are inverted to $\lambda_{\text{action}} = 1.0 \gg \lambda_{\text{WM}} = \lambda_{\text{3D}} = 0.01$, and the visual bottleneck mask is lifted, allowing the planner to blend high-level grounded latent thoughts with fine-grained raw visual features for smooth, robust waypoint trajectory generation.

**4. GRPO Reinforcement Learning Refinement: Closed-Loop Metric and Rule-Compliant Optimization**
Upon establishing physically grounded representations, both adapters are frozen, and the vision-language policy is fine-tuned using Group Relative Policy Optimization (GRPO) to align directly with driving safety, rule compliance, and passenger comfort. For each scenario query, a group of candidate trajectories is sampled to evaluate advantage values relative to group statistics, dispensing with memory-heavy Critic networks. Optimization is driven by a composite reward function:
$$R = \lambda_{\text{traj}} R_{\text{traj}} + \lambda_{\text{fmt}} R_{\text{fmt}} + \lambda_{\text{goal}} R_{\text{goal}}$$
Here, $R_{\text{traj}}$ corresponds directly to the continuous Predictive Driver Model Score (PDMS $\in [0, 1]$) evaluated inside the NAVSIM closed-loop simulator, $R_{\text{fmt}}$ strictly penalizes any deviation from structural token tags and syntax, and $R_{\text{goal}}$ delivers tiered incentives based on the $L_1$ endpoint distance to ground-truth targets. Equipped with clipped objectives and KL regularizers, GRPO effectively stabilizes policy search and prevents aggressive deviation from the pre-trained SFT baseline.

### Loss & Training
The total supervised loss combines action generation and intermediate alignment: $\mathcal{L}_{\text{total}} = \lambda_{\text{action}} \mathcal{L}_{\text{CE}} + \lambda_{\text{WM}} \mathcal{L}_{\text{WM}} + \lambda_{\text{3D}} \mathcal{L}_{\text{3D}}$. Stage 1 SFT trains on the curated navtrain-hard-24k subset for 2 epochs, Stage 2 SFT trains on the complete 85k navtrain dataset for 2 epochs, and the RL stage runs for 2 epochs with group size $G=8$, temperature 2.0, and KL penalty $\beta=0.1$. The model is trained on 8 NVIDIA H20 GPUs, taking approximately 1 hour, 3.5 hours, and 48 hours across the three successive stages.

## Key Experimental Results

### Main Results
On the standardized closed-loop NAVSIM v1 benchmark, LaST-VLA-8B sets a new state-of-the-art across all evaluated planning metrics, outperforming both traditional end-to-end models and VLA models relying on explicit textual CoT.

| Dataset | Metric | LaST-VLA-8B (RL) | Prev. SOTA (Recogdrive-2B) | AdaThinkDrive-8B* (Text CoT) | Gain |
|---|---|---|---|---|---|
| NAVSIM v1 | PDMS ↑ | **91.3** | 90.8 | 90.3 | +0.5 / +1.0 |
| NAVSIM v1 | NC (No at-Fault Collision) ↑ | **98.7%** | 97.9% | 98.4% | +0.8% |
| NAVSIM v1 | DAC (Drivable Area Compliance) ↑ | **97.9%** | 97.3% | 97.8% | +0.6% |
| NAVSIM v1 | TTC (Time-to-Collision Compliance) ↑ | **95.6%** | 94.9% | 95.2% | +0.7% |
| NAVSIM v1 | EP (Ego Progress) ↑ | **86.8%** | 87.3% | 84.4% | Robust efficiency |
| NAVSIM v2 | EPDMS ↑ | **87.1** | 86.1 (DriveVLA-W0-7B) | - | +1.0 |

In open-loop nuScenes planning benchmarks, LaST-VLA-8B achieves an average L2 error of 0.38m and an ultra-low collision rate of 0.18%, distinctly surpassing AutoVLA (0.70m / 0.31%) and OpenDriveVLA (0.67m / 0.30%). Furthermore, on the 3D spatial and dynamic perception benchmarks SURDS and NuDynamics (under SFT-only settings), LaST-VLA-8B attains an average spatial score of 84.29% and a dynamic motion estimation accuracy of 81.19%, outperforming Qwen2.5-VL-72B (33.47% / 54.79%) and fine-tuned InternVL3-8B baselines (76.61% / 73.97%).

### Ablation Study
Ablation experiments systematically isolate the contributions of geometric and dynamic supervision streams, reasoning paradigms, and causal masking structures.

| Config | NC ↑ | DAC ↑ | TTC ↑ | EP ↑ | PDMS ↑ | Note |
|---|---|---|---|---|---|---|
| Full model (LaST-VLA-8B SFT+RL) | **98.7** | **97.9** | **95.6** | **86.7** | **91.3** | Grounded spatio-temporal latent CoT |
| Dynamic only (w/o 3D geometry) | 98.5 | 97.7 | 95.2 | 86.7 | 90.9 | Drops in spatial depth and boundary compliance |
| Geometric only (w/o WM dynamics) | 98.6 | 97.7 | 95.6 | 86.4 | 91.0 | Impaired motion foresight and lower progress |
| Latent w/o supervision | 98.6 | 96.8 | 95.8 | 84.6 | 89.8 | Unconstrained latent space suffers optimization oscillations |
| Textual CoT | 98.3 | 94.0 | 94.7 | 83.0 | 87.2 | Constrained by semantic gap and linguistic hallucinations |
| No Text / No Latent (Direct VLA) | 98.5 | 94.3 | 95.5 | 79.6 | 86.0 | Baseline policy lacking intermediate reasoning |
| Standard Mask (w/o Structured Mask) | 98.1 | 97.3 | 94.6 | 86.6 | 90.4 | Shortcut learning hurts latent representation quality |

### Key Findings
- The geometric and dynamic latent streams display distinct operational divisions of labor: 3D geometric supervision primarily elevates drivable area compliance (DAC increases from 94.0 to 97.9), preventing curb collisions and lane boundary violations; dynamic world model supervision sharply boosts time-to-collision safety (TTC) and travel progress (EP) through proactive foresight.
- While unsupervised latent CoT improves upon direct prediction (89.8 vs. 86.0 PDMS), its training curves exhibit severe instability and performance oscillation. Providing intermediate foundation model feature supervision stabilizes convergence and delivers a +1.5 PDMS enhancement.
- Latent token granularity achieves its optimal trade-off at $N_{\text{3D}} = 12$ and $N_{\text{WM}} = 3 \times 12$. Restricting tokens creates an informational bottleneck, whereas excessive tokens introduce redundancy that hinders autoregressive convergence.

## Highlights & Insights
- **Feature-Level Distillation Over Pixel Generation**: By projecting latent reasoning tokens directly into the feature spaces of pre-trained foundation models (Cosmos and VGGT), the framework bypasses heavy pixel-level diffusion or volumetric rendering while endowing the planner with rich 3D spatial and temporal dynamics.
- **Visual Bottleneck Masking to Prevent Shortcut Learning**: Applying a causal attention mask that prevents trajectory tokens from seeing raw image patches during Phase I forces the model to route all essential environmental knowledge through the latent thinking tokens, guaranteeing genuine reasoning rather than superficial correlation fitting.
- **Continuous Thinking as a Principled VLA Paradigm**: Demonstrates that physical systems with continuous control outputs benefit significantly more from continuous, grounded latent representations than from discrete linguistic tokens, providing an effective blueprint for embodied robotics.

## Limitations & Future Work
- **Front-Camera Field of View Constraints**: Failure analysis reveals that rare planning collapses (PDMS = 0) predominantly happen during sharp turns or complex intersections where target paths leave the field of view of the monocular front-view camera.
- **Dependence on Teacher Model Fidelity**: The physical grounding quality is bounded by the feature representations of the upstream teacher foundation models; domain shifts in rare conditions (e.g., severe blizzards or low-illumination night scenes) could degrade feature distillation quality.
- **Future Directions**: Extending the sensor perception suite to multi-camera surround-view panoramas and integrating temporal recurrent memory modules to eliminate perceptual blind zones during sharp turning maneuvers.

## Related Work & Insights
- **vs. Explicit Textual CoT (e.g., DriveVLM, AdaThinkDrive)**: Textual CoT incurs hundreds of milliseconds of sequential decoding latency and suffers from linguistic hallucinations that mislead the planner; LaST-VLA executes reasoning entirely within continuous physical manifolds, improving efficiency and geometric accuracy.
- **vs. Unsupervised Latent Reasoning (e.g., SIM-CoT, Mull-Tokens)**: Conventional latent reasoning relies solely on sparse terminal trajectory feedback, making the latent space prone to representation collapse; LaST-VLA anchors continuous tokens to structured foundation model features for stable optimization.
- **vs. Direct End-to-End Planning (e.g., UniAD, Orion)**: Direct mapping networks lack intermediate deliberation steps when tackling non-stationary multi-agent conflicts; LaST-VLA retains an explicit thinking phase that significantly enhances long-tail game-theoretic driving robustness.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering framework establishing grounded continuous latent spatio-temporal reasoning for autonomous driving VLAs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation spanning NAVSIM v1/v2, nuScenes open-loop, and specialized spatial/dynamic benchmarks (SURDS, NuDynamics).
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous conceptual formulation, clear causal motivation, and coherent architectural design.
- Value: ⭐⭐⭐⭐⭐ Highly impactful paradigm shift addressing the core computational and perceptual limitations of language-based embodied agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Grounding Driving VLA via Inverse Kinematics](https://en.papernotes.org/NeurIPS2026/autonomous_driving/grounding_driving_vla_via_inverse_kinematics/)
- [\[NeurIPS 2026\] CoWorld-VLA: Thinking in a Multi-Expert World Model for Autonomous Driving](coworld-vla_thinking_in_a_multi-expert_world_model_for_autonomous_driving.md)
- [\[NeurIPS 2026\] CausalDriveBench: Evaluating Causal Reasoning in Vision-Language-Action Models for Autonomous Driving](https://en.papernotes.org/NeurIPS2026/autonomous_driving/causaldrivebench_evaluating_causal_reasoning_in_vision-language-action_models_fo/)
- [\[CVPR 2026\] DriveMoE: Mixture-of-Experts for Vision-Language-Action Model in End-to-End Autonomous Driving](../../CVPR2026/autonomous_driving/drivemoe_mixture-of-experts_for_vision-language-action_model_in_end-to-end_auton.md)
- [\[CVPR 2026\] Counterfactual VLA: Self-Reflective Vision-Language-Action Model with Adaptive Reasoning](../../CVPR2026/autonomous_driving/counterfactual_vla_self-reflective_vision-language-action_model_with_adaptive_re.md)

</div>

<!-- RELATED:END -->
