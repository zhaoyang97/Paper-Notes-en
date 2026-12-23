---
title: >-
  [Paper Note] SUGAR: A Scalable Human-Video-Driven Generalizable Humanoid Loco-Manipulation Learning Framework
description: >-
  [NeurIPS 2026][Robotics & Embodied AI][Humanoid Robotics] To address the severe physical artifacts, contact distortions, and lack of generalization in direct video-to-humanoid imitation, this paper presents SUGAR, a three-stage framework comprising automated kinematic prior extraction, privileged physics refinement, and reference-free hierarchical policy distillation, enabling zero-shot real-world deployment with autonomous failure recovery.
tags:
  - NeurIPS 2026
  - Robotics & Embodied AI
  - Humanoid Robotics
  - Loco-manipulation
  - Video Imitation Learning
  - Diffusion Policy
  - Reinforcement Learning
date: 2026-10-30
content_hash: 58a9e73b2c140df6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/sugar_a_scalable_human-video-driven_generalizable_humanoid_loco-manipulation_lea/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/sugar_a_scalable_human-video-driven_generalizable_humanoid_loco-manipulation_lea/) for clean math rendering, diagrams, and cross-venue search.

# SUGAR: A Scalable Human-Video-Driven Generalizable Humanoid Loco-Manipulation Learning Framework

**Conference**: NeurIPS 2026  
**arXiv**: [2605.20373](https://arxiv.org/abs/2605.20373)  
**OpenReview**: [https://openreview.net/forum?id=pgPiH1SLrT](https://openreview.net/forum?id=pgPiH1SLrT)  
**Code**: [https://tianshuwu.github.io/sugar-humanoid/](https://tianshuwu.github.io/sugar-humanoid/)  
**Area**: Robotics & Embodied AI  
**Keywords**: humanoid robotics, loco-manipulation, video learning, physics refinement, diffusion policy  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/sugar_a_scalable_human-video-driven_generalizable_humanoid_loco-manipulation_lea/](https://en.papernotes.org/NeurIPS2026/robotics/sugar_a_scalable_human-video-driven_generalizable_humanoid_loco-manipulation_lea/)  

## TL;DR
Addressing the severe occlusion, contact artifacts, and poor generalization of raw video-derived kinematic priors, SUGAR establishes an end-to-end learning framework featuring automated prior extraction, privileged physics refinement, and hierarchical autonomous distillation, achieving zero-shot deployment and closed-loop failure recovery across six loco-manipulation tasks on a Unitree G1 humanoid.

## Background & Motivation
Building general-purpose humanoid assistants that autonomously perform whole-body loco-manipulation in unstructured environments represents a fundamental goal in embodied artificial intelligence. Such capabilities demand that robots not only maintain dynamic balance and locomotion across variable terrain, but also coordinate high degrees of freedom to execute contact-rich manipulation. However, existing methodologies encounter severe scalability bottlenecks: reinforcement learning from scratch requires arduous manual reward engineering and specialized task environments; conventional reference-motion tracking frameworks rigidly tie policy execution to pre-recorded trajectories, failing to generalize to spatial and geometric shifts of target objects; and teleoperation-based demonstration collection, despite its high kinematic fidelity, incurs prohibitive hardware and human labor costs that preclude scaling to diverse everyday interactions.

Vast repositories of unconstrained human-object interaction (HOI) videos provide an abundant, low-cost reservoir of behavioral priors to break this data bottleneck. Nevertheless, motion priors reconstructed from monocular RGB video via computer vision algorithms are inherently imperfect: heavy self-occlusion, depth ambiguity, physical penetration or floating contacts, and embodiment retargeting discrepancies render raw kinematic trajectories physically implausible. Consequently, prior works have either restricted themselves to non-interactive locomotion, or fallen back to brittle reference replay at test time, failing to survive the contact-rich sim-to-real gap on physical robotic hardware.

The core insight of this paper is that although raw video-extracted data suffers from substantial noise and physical artifacts, it reliably preserves the coarse yet complete task logic—namely, macroscopic limb movement trends, temporal contact sequences, and object trajectory progressions. Therefore, while unsuitable for direct imitation, coarse kinematic priors can be systematically calibrated in a physics simulator via privileged reinforcement learning into physically feasible skills, and subsequently distilled into a reference-free hierarchical policy. **Core Idea: SUGAR establishes a scalable three-stage learning framework that transforms noisy human interaction videos into reference-free, deployable humanoid loco-manipulation policies through automated kinematic prior extraction, privileged physics-based refinement with a progressive state pool, and hierarchical policy distillation (diffusion command generator paired with a whole-body command tracker).**

## Method

### Overall Architecture
The SUGAR framework converts unconstrained human videos into deployable, closed-loop autonomous loco-manipulation policies through three tightly integrated stages. In the first stage, an automated extraction pipeline leverages 3D human mesh recovery (SAMBody), object mesh registration (SAMObj), 6D pose estimation (FoundationPose), and vision-language model (VLM) prompting to curate a structured kinematic interaction prior dataset $\mathcal{P}$. In the second stage, a privileged reference-tracking RL agent (Refiner) optimizes a unified imitation reward in physics simulation, supported by a Progressive State Pool to eliminate penetration and dynamic drift, yielding a physically consistent expert skill dataset $\mathcal{R}$. In the third stage, these refined demonstrations are distilled into a hierarchical policy architecture: a high-level task-guided Diffusion Policy Command Generator predicts future movement intent commands, while a low-level Whole-Body Command Tracker tracks them via closed-loop PD control, completely dispensing with reference trajectories at inference.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Human Videos<br/>RGB Video Streams"] --> B["Automated Kinematic Prior Extraction<br/>SAMBody + FoundationPose + VLM Contact Detection"]
    B --> C["Kinematic Interaction Priors 𝒫<br/>Human & Object Trajectories + Contact Labels"]
    C --> D["Privileged Physics Refiner<br/>Unified Mimic Reward + Progressive State Pool ℬ"]
    D --> E["Physically Consistent Skill Dataset ℛ<br/>Joint Targets, Base Velocities & Contact Commands"]
    E --> F["Low-Level Command Tracker<br/>BC Warmup + RL Distillation for Intent Tracking"]
    E --> G["Closed-Loop Rollout Dataset 𝒟<br/>Actual Object States Under Tracker Execution"]
    G --> H["High-Level Command Generator<br/>12-Block DiT Diffusion Policy"]
    H -->|Predict Commands ct:t+7| F
    F --> I["Real-World Closed-Loop Deployment<br/>Unitree G1 Zero-Shot Transfer & Failure Recovery"]
```

### Key Designs

**1. Automated Kinematic Interaction Prior Extraction: Multimodal Reconstruction with VLM Contact Grounding**

Manually annotating 3D trajectories and contact timings across diverse human videos is labor-intensive and fundamentally unscalable. SUGAR establishes a fully automated pipeline to extract kinematic interaction priors without human intervention. First, SAMBody recovers 3D human mesh sequences $\hat{p}_{1:T}^{R}$, which are aligned with depth observations and refined via Iterative Closest Point (ICP) registration to eliminate spatial drift. Simultaneously, SAMObj produces 3D object meshes that are scaled using point clouds, followed by FoundationPose tracking the object's 6D pose trajectory $\hat{p}_{1:T}^{O}$. To assign accurate physical interaction timings without manual bounding boxes, SUGAR queries a Vision-Language Model (such as Qwen3-VL) with a zero-shot prompt template to detect whether specific task-relevant body parts (e.g., hands during carrying) are in direct physical contact with the object, yielding a binary contact sequence $\hat{l}_{t} \in \{0, 1\}$. For dynamic, occluded motions (such as kicking a box), contacts are inferred based on sudden object velocity surges exceeding a calibrated threshold. The smoothed trajectories form the kinematic prior dataset $\hat{\tau} = \{(\hat{p}_{t}^{R}, \hat{p}_{t}^{O}, \hat{l}_{t})\}_{t=1}^{T} \in \mathcal{P}$.

**2. Privileged Physics Refiner with Progressive State Pool: Overcoming Contact Penetration and Dynamic Drift**

Directly forcing a humanoid robot to track noisy kinematic priors $\mathcal{P}$ inevitably results in instability, as kinematic retargeting errors and inter-penetrations violate Newtonian mechanics. To bridge this gap, SUGAR trains a privileged reference-tracking PPO policy, the Refiner $\pi_{r}(a_{t}^{r} \mid o_{t}^{R}, o_{t}^{O}, o_{t}^{priv}, \hat{\tau}_{i})$, in IsaacSim. The Refiner optimizes a unified imitation reward:

$$r = r_{track} + r_{int} + r_{reg}$$

Here, $r_{track}$ measures root-relative joint and object tracking errors, isolating global camera estimation drift to preserve motion naturalness; $r_{int}$ explicitly aligns simulated contact forces with VLM labels $\mathbb{I}(F_{contact} > 1.0\text{N}) == \hat{l}_{t}$ while penalizing spatial separation between robot links and the object; and $r_{reg}$ penalizes excessive joint accelerations, torques, and foot slippage. Crucially, standard Reference State Initialization (RSI) often places the robot in unrecoverable, penetrated starting poses. SUGAR introduces the **Progressive State Pool (PSPI)** $\mathcal{B}$, which dynamically archives physically validated, stable intermediate states encountered during Refiner exploration. Re-sampling from this expanding pool during training prevents catastrophic policy divergence and ensures the successful generation of physically sound expert demonstrations $\mathcal{R}$.

**3. Hierarchical Autonomous Control Architecture: Task-Guided Diffusion Generator Coupled with a Robust Whole-Body Tracker**

To achieve reference-free autonomy at inference time, SUGAR decouples decision-making into high-level intent generation and low-level physical execution. The low-level Command Tracker $\pi_{t}(a_{t}^{t} \mid o_{t}^{R}, o_{t}^{O}, c_{t})$ tracks movement intent commands $c_{t} = [q_{t}^{cmd}, v_{t}^{cmd}, \omega_{t}^{cmd}, l_{t}]$ composed of target joint positions, base linear and angular velocities, and contact states. The tracker is initialized via Behavior Cloning (BC) from the Refiner $\pi_{r}$ and subsequently fine-tuned using reinforcement learning with privileged critic feedback. With the tracker frozen, the high-level task-guided Command Generator $\pi_{g}(c_{t:t+7} \mid o_{t}^{O}, c_{t-1}, g)$ is formulated as a conditional trajectory generator implemented using a 12-block Diffusion Transformer (DiT). To resolve the distribution mismatch between kinematic planning and execution dynamics, the generator is trained on closed-loop rollout data $\mathcal{D} = \{(\tilde{o}_{t}^{O}, c_{t}, g)\}_{t=1}^{T}$ gathered by rolling out the frozen tracker under simulated physical interactions. By predicting an 8-step command chunk and executing the first 4 steps in a receding-horizon fashion (interpolated to 50 Hz control), the policy proactively compensates for tracking lag and exhibits autonomous closed-loop recovery under unexpected external disturbances.

### Loss & Training
Both the Refiner $\pi_{r}$ and the Command Tracker $\pi_{t}$ employ 3-layer MLP architectures ([512, 256, 128] with ELU activations), trained in IsaacSim across 4,096 parallel environments using PPO over 30,000 iterations. The Tracker adopts an asymmetric Actor-Critic scheme where the Critic accesses privileged observations (future reference trajectory points, body velocities, and contact forces), while the Actor relies exclusively on onboard proprioceptive history, current object 6D pose, and high-level commands. Extensive domain randomization is applied to ground friction ([0.3, 1.6]), object mass scale ([0.5, 2.0]), and external force impulses applied during contact. The Command Generator $\pi_{g}$ is parameterized as a 12-block DiT trained via conditional diffusion score matching on a single NVIDIA GeForce RTX 5090 GPU, converging in approximately 5 GPU hours per task.

## Key Experimental Results

### Main Results
SUGAR was evaluated on six representative whole-body loco-manipulation tasks: Carry Box, Push Box, Kick Box, Pick Bottle, Stand Bottle, and Sit Chair. We compared against two state-of-the-art reference-replay baselines, Resmimic and HDMI. Evaluations were conducted on both the training distributions and unseen test datasets featuring novel initial and target object configurations. Performance metrics include Success Rate (SR %) and Euclidean final object position error (Err in meters).

| Task | Metric | Resmimic | HDMI | Ours (Sugar) |
|---|---|---|---|---|
| **Kick Box (Test)** | Success Rate (SR ↑) / Position Error (Err ↓) | 18.5% / 0.963m | 17.3% / 0.938m | **76.0%** / **0.265m** |
| **Push Box (Test)** | Success Rate (SR ↑) / Position Error (Err ↓) | 10.6% / 1.160m | 54.6% / 0.377m | **70.0%** / **0.325m** |
| **Carry Box (Test)** | Success Rate (SR ↑) / Position Error (Err ↓) | 0.0% / — | 0.0% / — | **69.6%** / **0.326m** |
| **Sit Chair (Test)** | Success Rate (SR ↑) | 20.6% | 8.2% | **99.6%** |
| **Pick Bottle (Test)** | Success Rate (SR ↑) | 0.0% | 0.0% | **99.2%** |
| **Stand Bottle (Test)** | Success Rate (SR ↑) | 0.0% | 0.0% | **86.3%** |

### Ablation Study
Ablation experiments on the unseen test dataset systematically analyzed the necessity of key framework components: removing the physics refiner (w/o refiner), replacing the progressive state pool with start-state initialization (w/o PSPI - SSI) or reference-state initialization (w/o PSPI - RSI), removing interaction rewards (w/o IR), and omitting interaction robustness enhancement (w/o IRE).

| Config | Kick Box (SR/Err) | Push Box (SR/Err) | Carry Box (SR/Err) | Pick Bottle (SR) | Stand Bottle (SR) | Note |
|---|---|---|---|---|---|---|
| **Full Model (Sugar)** | **76.0% / 0.265m** | **70.0% / 0.325m** | **69.6% / 0.326m** | **99.2%** | **86.3%** | Complete system; achieves optimal overall performance |
| **w/o refiner** | 46.3% / 0.414m | 41.7% / 0.554m | 62.0% / 0.424m | 96.7% | 79.0% | Severe performance drop without physical consistency filtering |
| **w/o PSPI (SSI)** | 61.7% / 0.316m | 71.0% / 0.328m | 63.3% / 0.337m | 94.9% | 84.3% | Start-state initialization fails to cover complex multi-stage phases |
| **w/o PSPI (RSI)** | 71.4% / 0.269m | 73.0% / 0.345m | 62.0% / 0.557m | 94.2% | 79.6% | Raw reference states induce penetrations and policy divergence |
| **w/o IR** | 76.3% / 0.260m | 63.4% / 0.338m | 60.3% / 0.513m | **0.0%** | 73.1% | Lacking contact rewards leads to total failure in contact-rich tasks |
| **w/o IRE** | 72.0% / 0.298m | 47.2% / 0.421m | 57.5% / 0.436m | 98.0% | 63.4% | Overfits to idealized physics; vulnerable to dynamic discrepancies |

### Key Findings
- **Decisive Superiority in Contact-Rich Tasks**: Baseline approaches (Resmimic and HDMI) completely failed on Carry Box, Pick Bottle, and Stand Bottle (0.0% test success rate) because rigid reference tracking cannot adjust to configuration discrepancies; in contrast, SUGAR achieved 69.6%, 99.2%, and 86.3% success rates respectively.
- **Favorable Performance Scaling with Video Data**: Increasing the number of training demonstration trajectories per task from 20 to 50 and 100 yielded monotonic performance gains across all tasks (e.g., Carry Box test SR increased from 33.5% to 61.0% and 69.6%; Kick Box rose from 32.7% to 63.1% and 76.0%), confirming that SUGAR effectively leverages expanding state-action coverage from noisy video pools.
- **Robust Zero-Shot Sim-to-Real Hardware Transfer**: Purely simulation-trained policies transferred zero-shot to a physical Unitree G1 humanoid, recording high success rates over 10 real-world trials per task (Sit Chair 9/10, Pick Bottle 9/10, Stand Bottle 8/10, Carry Box 7/10, Kick Box 7/10, Push Box 6/10). Furthermore, the robot demonstrated autonomous recovery when items were pulled away by humans or subjected to external pushes.

## Highlights & Insights
- **Repurposing Noisy Video as a Scaffold for Privileged Refinement**: Rather than struggling with reconstruction errors in computer vision pipelines, SUGAR treats raw video data as high-level intent templates, allowing a physics-based simulator and RL agent to automatically resolve contact forces and kinematic artifacts.
- **Receding-Horizon Diffusion Planning Decoupled from Agile Tracking**: Structuring control into a high-level 12-block DiT planner and a low-level 50 Hz PD tracker provides both long-horizon error correction and instantaneous whole-body dynamic balancing.
- **Execution-Distribution Data Collection Eliminates Compounding Errors**: Training the high-level diffusion generator on actual closed-loop rollout trajectories $\mathcal{D}$ rather than idealized reference demonstrations bridges the gap between kinematic trajectory planning and physical execution lag.

## Limitations & Future Work
- **Coarse-Grained Interaction Scope**: The current perception pipeline reconstructs bounding geometries and macroscopic body movements, which are well-suited for gross manipulation (pushing, carrying, sitting) but insufficient for multi-finger dexterous assembly.
- **Data Efficiency and Generative Augmentation**: While scaling favorably with data, each task still requires tens to hundreds of video demonstrations; incorporating video generative world models or physical data synthesis presents a promising avenue to reduce real-video requirements.
- **Reliance on External State Estimation**: Hardware deployment currently assumes accurate 6D object pose tracking from external motion capture; transitioning the hierarchical framework to onboard egocentric RGB-D cameras represents an essential next step for deployment in uninstrumented environments.

## Related Work & Insights
- **vs Resmimic (Zhao et al., 2025) / HDMI (Weng et al., 2025)**: Baselines strictly replay or track recorded reference motions during inference, causing catastrophic failure when objects deviate from recorded poses. SUGAR operates reference-free at test time, generating reactive commands dynamically conditioned on current object states.
- **vs HumanX (Wang et al., 2026a)**: HumanX relies on kinematic motion synthesis with manually engineered interaction anchor points, whereas SUGAR establishes an automated, data-driven pipeline that refines unconstrained HOI videos at scale.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes a complete, scalable bridge from in-the-wild human interaction videos to reference-free autonomous humanoid loco-manipulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive simulation benchmarks across six tasks, systematic ablations, data scaling analyses, and challenging real-world hardware disturbance trials on the Unitree G1.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear pipeline structure, rigorous mathematical formulation, and transparent architectural documentation.
- Value: ⭐⭐⭐⭐⭐ Offers a practical and scalable blueprint for overcoming the severe demonstration data scarcity bottleneck in whole-body humanoid manipulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] UniT: Toward a Unified Physical Language for Human-to-Humanoid Policy Learning and World Modeling](unit_toward_a_unified_physical_language_for_human-to-humanoid_policy_learning_an.md)
- [\[ECCV 2026\] RoboMirror: Understand Before You Imitate for Video to Humanoid Locomotion](https://en.papernotes.org/ECCV2026/robotics/robomirror_understand_before_you_imitate_for_video_to_humanoid_locomotion/)
- [\[NeurIPS 2026\] Embodied Neurocomputation: A Framework for Interfacing Biological Neural Cultures with Scaled Task-Driven Validation](https://en.papernotes.org/NeurIPS2026/robotics/embodied_neurocomputation_a_framework_for_interfacing_biological_neural_cultures/)
- [\[NeurIPS 2026\] Humanoid Horizon: Extending Task Horizon in Whole-Body Loco-Manipulation via Parallel Training, Dynamic Starting, and Reward Gating](https://en.papernotes.org/NeurIPS2026/robotics/humanoid_horizon_extending_task_horizon_in_whole_body_loco_manipulation_via_para/)
- [\[CVPR 2026\] Beyond Mimicry: Learning Whole-Body Human-Humanoid Interaction from Human-Human Demonstrations](../../CVPR2026/robotics/beyond_mimicry_learning_whole-body_human-humanoid_interaction_from_human-human_d.md)

</div>

<!-- RELATED:END -->
