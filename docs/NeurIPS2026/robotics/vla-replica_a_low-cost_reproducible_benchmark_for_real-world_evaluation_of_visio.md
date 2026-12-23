---
title: >-
  [Paper Note] VLA-REPLICA: A Low-Cost, Reproducible Benchmark for Real-World Evaluation of Vision-Language-Action Models
description: >-
  [NeurIPS 2026][Robotics][Vision-Language-Action Models] Addressing the high hardware cost and poor cross-laboratory reproducibility of real-world Vision-Language-Action (VLA) evaluations, VLA-REPLICA introduces a standardized ~$1,050 benchmark featuring controlled light-box illumination, dual AprilTag and video overlay calibration, universal action normalization, and 90 test scenes covering in-distribution adaptation and out-of-distribution generalization…
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "Vision-Language-Action Models"
  - "Real-World Benchmark"
  - "Robot Manipulation"
  - "Cross-Lab Reproducibility"
  - "Out-of-Distribution Generalization"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/vla-replica_a_low-cost_reproducible_benchmark_for_real-world_evaluation_of_visio/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/vla-replica_a_low-cost_reproducible_benchmark_for_real-world_evaluation_of_visio/) for clean math rendering, diagrams, and cross-venue search.

# VLA-REPLICA: A Low-Cost, Reproducible Benchmark for Real-World Evaluation of Vision-Language-Action Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.20774](https://arxiv.org/abs/2605.20774)  
**OpenReview**: [https://openreview.net/forum?id=61KKW28Kgg](https://openreview.net/forum?id=61KKW28Kgg)  
**Code**: [https://github.com/IRVLUTD/VLAReplica](https://github.com/IRVLUTD/VLAReplica)  
**Area**: Robotics  
**Keywords**: Vision-Language-Action Models, Real-World Benchmark, Robot Manipulation, Cross-Lab Reproducibility, Out-of-Distribution Generalization  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/vla-replica_a_low-cost_reproducible_benchmark_for_real-world_evaluation_of_visio/](https://en.papernotes.org/NeurIPS2026/robotics/vla-replica_a_low-cost_reproducible_benchmark_for_real-world_evaluation_of_visio/)  

## TL;DR
Addressing the high hardware cost and poor cross-laboratory reproducibility of real-world Vision-Language-Action (VLA) evaluations, VLA-REPLICA introduces a standardized ~$1,050 benchmark featuring controlled light-box illumination, dual AprilTag and video overlay calibration, universal action normalization, and 90 test scenes covering in-distribution adaptation and out-of-distribution generalization, enabling highly reproducible decentralized local robot evaluations.

## Background & Motivation
Vision-Language-Action (VLA) models such as OpenVLA, $\pi_0$, and $\pi_{0.5}$ have demonstrated remarkable promise for general-purpose robotic manipulation from natural language prompts. However, evaluating these models reliably and affordably in physical environments remains a fundamental bottleneck for embodied AI. Existing evaluation protocols face a stark dichotomy: on one hand, simulation benchmarks such as Meta-World, LIBERO, and RoboCasa offer high throughput and standardized environments, yet suffer from substantial sim-to-real physical gaps that yield overly optimistic estimates of real-world efficacy. On the other hand, real-world benchmarks often demand tens of thousands of dollars in industrial hardware (e.g., FurnitureBench, RAMP), remain restricted to narrow pick-and-grasp behaviors (e.g., REPLAB, SceneReplica), or depend on centralized remote evaluation services (e.g., RoboArena, RoboChallenge) where researchers must submit black-box policies and wait in long queues, severely impeding fast iteration.

The primary hurdle in real-world robot benchmarking is irreproducibility caused by environmental drift and physical hardware discrepancies. Variations across different laboratories in ambient lighting, table surface reflectivity, camera extrinsic offsets, and initial zero-point offsets in low-cost 3D-printed arms (such as the LeRobot SO-101) inevitably cause identical policies to behave inconsistently across different setups. Furthermore, existing evaluation protocols frequently conflate a model's target-domain adaptation capability from scarce demonstrations with its out-of-distribution generalization when faced with novel visual properties or task sequencing requirements.

To democratize real-world benchmarking and empower any research laboratory worldwide to replicate an identical physical testbed locally, this paper presents VLA-REPLICA. **Core idea: build an accessible, standardized light-box workspace using off-the-shelf components (~$1,050 USD total cost), achieve millimeter-level camera and object pose alignment via AprilTag tracking and reference video overlays, establish a universal joint-angle action mapping to cancel embodiment discrepancies, and deploy a decoupled evaluation protocol across in-distribution adaptation and multidimensional out-of-distribution generalization to enable globally reproducible real-robot benchmarking.**

## Method

### Overall Architecture
The VLA-REPLICA pipeline encompasses physical environment standardization, universal arm action space calibration, expert teleoperation demonstration collection for target-domain fine-tuning, and deterministic overlay-guided evaluation execution. The physical system integrates an affordable 6-DoF 3D-printed SO-101 follower arm (~$200), an overhead Intel RealSense D455 RGB-D camera, and a wrist-mounted Vinmooog RGB webcam inside a 32-inch photography light box providing uniform ~5600K diffused illumination that completely shields the workspace from ambient room lighting. During evaluation, users align cameras and objects to canonical coordinates using AprilTag poses and transparent reference overlays, after which policies process dual-view visual streams and natural language prompts to output normalized joint angles that are linearly mapped onto physical servo pulses to drive manipulation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    subgraph S1["Hardware Environment & Extrinsic Alignment"]
        direction TB
        A["Low-Cost Hardware & Enclosed Light Box<br/>SO-101 arm + dual cameras + 5600K light box"] --> B["Standardized Hardware & Dual Visual Calibration<br/>AprilTag pose tuning + dual-camera video overlay"]
    end
    subgraph S2["Action Space Normalization"]
        direction TB
        B --> C["Universal Action Space Normalization & Calibration<br/>Standard L-shape zero pose + diagonal scaling matrix"]
    end
    subgraph S3["Policy Fine-Tuning & Decoupled Evaluation"]
        direction TB
        C --> D["Decoupled Evaluation Protocol & Task Suite<br/>10 manipulation tasks + 500 demos + 90 test scenes"]
        D --> E["Real-World Closed-Loop Rollouts & Reproducibility Audit<br/>90s timeout + ID adaptation / OOD generalization"]
    end
```

### Key Designs

**1. Standardized Hardware & Dual Visual Calibration: Eliminating Lighting and Viewpoint Variations**

The most prominent visual confounders in real-world robot benchmarking stem from uncontrolled daylight shifts, shadows, and subtle camera mounting errors. VLA-REPLICA employs a 32×32×32-inch Glendan enclosed PVC light box equipped with three LED light panels, a diffusion sheet, and a matte white polypropylene (PP) background sheet, ensuring a consistent ~5600K color temperature and shadow-free diffuse lighting. The overhead camera is secured using a custom 3D-printed snap-hook mount to the top PVC frame, while the wrist camera is mounted directly on the gripper end-effector. To ensure identical camera views across distributed research labs, a two-stage visual calibration protocol is enforced:
- **AprilTag Rigid-Body Alignment**: A 4 cm `tag36h11` AprilTag is adhered flush against the right base of the SO-101 arm. A real-time pose estimation script guides the user to slide and tilt the overhead mount until the estimated 6-DoF camera pose $(x, y, z, R, P, Y)$ matches the target calibration specification within strict bounds ($x=-0.06\pm 0.01\text{m}$, $y=-0.39\pm 0.01\text{m}$, $z=1.25\pm 0.01\text{m}$, $R=-18.5\pm 1.0^\circ$, $P=3.0\pm 1.0^\circ$, $Y=2.5\pm 1.0^\circ$).
- **Live Video Overlay Matching**: Following tag alignment, an OpenCV GUI superimposes live video feeds from both overhead and wrist cameras onto standard reference frames as semi-transparent overlays. Users micro-adjust the camera brackets and end-effector screws until visual misalignment is virtually eliminated. The same video overlay interface is used during scene preparation before every test rollout, allowing evaluators to match object silhouettes to target initial positions precisely.

**2. Universal Action Space Normalization & Calibration: Overcoming Embodiment Discrepancies**

The open-source SO-101 robotic arm is constructed from 3D-printed plastic components and commodity STS3215 servo motors, resulting in significant assembly tolerances and disparate initial encoder offsets across individual units. Direct usage of raw motor encoder values $\hat{\mathbf{a}} \in [0, 4095]^6$ prevents policies trained on one arm from executing reliably on another. VLA-REPLICA resolves this by defining a universal joint-angle action space $\hat{\mathbf{u}} \in [-180, 180]^6$ in degrees:
- During initial calibration, each arm is extended into a standardized "L" configuration defining the canonical zero position, recording the encoder offsets $\mathbf{a}^{\text{offset}}$ and the swept physical limits $\mathbf{a}^{\text{min}}$ and $\mathbf{a}^{\text{max}}$.
- A $6 \times 6$ diagonal calibration matrix $\mathbf{D}$ is constructed with diagonal entries representing linear scaling factors derived from physical joint ranges:
  $$r_i = \frac{a_i^{\text{max}} - a_i^{\text{min}}}{2}, \quad \mathbf{D} = \frac{1}{180} \operatorname{diag}(r_1, r_2, \dots, r_6)$$
- During demonstration collection, raw actions $\hat{\mathbf{a}}$ are mapped to normalized joint angles $\hat{\mathbf{u}}$:
  $$\hat{\mathbf{u}} = \mathbf{D}^{-1}(\hat{\mathbf{a}} - \mathbf{a}^{\text{offset}}), \quad \hat{\mathbf{u}} \in [-180, 180]$$
- During deployment, policy predictions $\hat{\mathbf{u}}$ are converted back into specific motor commands via the local arm's calibration parameters:
  $$\hat{\mathbf{a}} = \mathbf{D} \hat{\mathbf{u}} + \mathbf{a}^{\text{offset}}, \quad \hat{\mathbf{a}} \in [0, 4095]$$
This formulation decouples policy learning from specific motor calibration offsets, guaranteeing that weights trained on the canonical demonstration dataset transfer seamlessly to any newly calibrated SO-101 arm.

**3. Decoupled Evaluation Protocol & Task Suite: Disentangling Adaptation from Generalization**

The benchmark comprises 10 diverse physical manipulation tasks spanning pick-and-place (e.g., bread on plate, bowl on coaster, block stacking, blocks into box), deformable and articulated object interaction (e.g., folding towel, opening oven, erasing whiteboard), and sequential memory/counting operations (e.g., pouring pepper $N$ times, lifting bowl $N$ times, pressing button $N$ times). To support target-domain fine-tuning, 500 expert teleoperated demonstrations (50 per task) were gathered using a twin leader-follower setup, enforcing fixed reset home positions to minimize trajectory divergence.
The evaluation protocol explicitly **disentangles target-domain adaptation (In-Distribution, ID) from multidimensional generalization (Out-of-Distribution, OOD)**:
- **ID Evaluation (50 test scenes)**: By analyzing the empirical spatial distribution of object centroids across all 500 training demonstrations, 5 initial object configurations per task were established within the training distribution support, measuring how effectively policies adapt to the local workspace with limited data.
- **OOD Evaluation (40 test scenes)**: Across 8 tasks, systematic distribution shifts were introduced into object attributes (novel colors such as yellow plates or pink boxes; novel geometries such as croissants or donuts) and task logic (e.g., training covered shaking pepper 1 and 3 times; OOD asks for 2, 4, or 5 times), probing whether policies possess genuine semantic generalization and temporal action memory rather than rote pattern memorization.

## Key Experimental Results

### Main Results
All methods were implemented within the unified LeRobot framework, using the same 500 demonstrations for training/fine-tuning over 40K steps across 7 representative architectures (imitation learning from scratch: ACT, DiT-D, DiT-F; VLA fine-tuning: SmolVLA, X-VLA, $\pi_0$, $\pi_{0.5}$). Below are the average success rates across 10 ID tasks and 8 OOD tasks (5 trials per variant, exceeding 800 real-world rollouts total).

| Policy Model | Training Type | Backbone Architecture | ID Avg Success Rate (10 Tasks) | OOD Avg Success Rate (8 Tasks) | Generalization Shift |
|---|---|---|---|---|---|
| ACT | From Scratch | Action Chunking Transformer | 0.18 | 0.075 | -58.3% |
| DiT-D | From Scratch | Multi-task Diffusion Transformer | 0.16 | 0.050 | -68.8% |
| DiT-F | From Scratch | Flow-Matching DiT | 0.12 | 0.025 | -79.2% |
| SmolVLA | Pretrained Fine-tuned | Lightweight VLA Backbone | 0.26 | 0.300 | +15.4% |
| X-VLA | Pretrained Fine-tuned | Fully Tuned Vision-Language-Action | 0.14 | 0.075 | -46.4% |
| $\pi_0$ | Pretrained Fine-tuned | Frozen Vision Encoder + VLM Flow | 0.34 | 0.300 | -11.8% |
| $\pi_{0.5}$ | Pretrained Fine-tuned | Open-World Generalized VLA | **0.54** | **0.350** | -35.2% |

### Ablation Study & Cross-Lab Reproducibility
To rigorously verify reproducibility across independent physical sites and operators, an independent setup was constructed at an alternate location by a novice user following only the assembly instructions. Four representative policies were evaluated on the top 5 ID tasks ({1, 2, 5, 6, 7}) and top 3 OOD tasks ({1, 2, 5}).

| Evaluation Environment & Task Subset | ACT | SmolVLA | $\pi_0$ | $\pi_{0.5}$ | Subset Average |
|---|---|---|---|---|---|
| Original Setup ID Tasks {1, 2, 5, 6, 7} | 0.28 | 0.40 | 0.56 | 0.72 | 0.49 |
| Reproduced Setup ID Tasks {1, 2, 5, 6, 7} | 0.32 | 0.44 | 0.48 | 0.68 | 0.48 |
| **ID Cross-Setup Absolute Difference** | +0.04 | +0.04 | -0.08 | -0.04 | **-0.01** |
| Original Setup OOD Tasks {1, 2, 5} | 0.20 | 0.60 | 0.67 | 0.73 | 0.55 |
| Reproduced Setup OOD Tasks {1, 2, 5} | 0.20 | 0.53 | 0.60 | 0.67 | 0.50 |
| **OOD Cross-Setup Absolute Difference** | 0.00 | -0.07 | -0.07 | -0.06 | **-0.05** |

### Key Findings
- **VLA pretraining provides a significant cold-start advantage**: When fine-tuned on the same 500 target-domain demonstrations, pretrained VLA models ($\pi_0$ at 0.34, $\pi_{0.5}$ at 0.54) substantially outperform imitation learning baselines trained from scratch (ACT at 0.18, DiT models at 0.12–0.16), confirming that web-scale robotic pretraining offers critical visual-motor priors for fast embodiment adaptation.
- **Visual attributes generalize well, but temporal counting fails completely**: Under novel colors or shapes, $\pi_0$, $\pi_{0.5}$, and SmolVLA preserve success rates comparable to ID settings. However, on memory-counting tasks requiring repeated actions (e.g., shaking pepper $N$ times), all models exhibit near-zero success rates in OOD trials, qualitatively falling into infinite oscillation loops because they fail to track historical action counts.
- **High cross-site evaluation consistency**: Across two independently constructed physical platforms, the mean task success rates differed by only 1% for ID tasks (0.49 vs 0.48) and 5% for OOD tasks (0.55 vs 0.50), preserving identical model rankings ($\pi_{0.5} > \pi_0 > \text{SmolVLA} > \text{ACT}$) and validating the efficacy of light-box enclosure and dual calibration.

## Highlights & Insights
- **Democratized hardware cost and exceptional reproducibility**: By pairing 3D-printed parts with commodity consumer goods (SO-101 arm, photo tent, RealSense D455, standard webcam, toy sets), the benchmark lowers the setup budget to ~$1,050 USD and enables complete assembly within one hour.
- **Dual visual calibration eliminates environmental drift**: The synergy of AprilTag 6-DoF pose alignment and live video transparent overlay matching resolves subtle camera misalignment and object placement discrepancies across labs.
- **Plug-and-play universal action normalization**: Calibrating arms against a canonical L-shape and normalizing joint angles via diagonal scaling ensures that policies remain invariant to servo offsets across different manufacturing batches.

## Limitations & Future Work
- **Single tabletop manipulator scope**: Currently restricted to tabletop manipulation with a single low-payload 6-DoF arm, not yet addressing bimanual coordination, mobile bases, or heavy-duty industrial tasks.
- **Manual scene reset overhead**: Scene reset across 90 scenes relies on manual overlay matching, requiring significant human supervision over extended rollout evaluations.
- **Mechanical wear and minor tolerances**: Long-term gear wear and minor backlight reflections on 3D-printed joints may introduce slight drift over hundreds of trials; future iterations could incorporate automated mechanical resets (e.g., tilt trays or pneumatic lifters).

## Related Work & Insights
- **vs RoboArena / RoboChallenge**: Centralized or remote evaluation services suffer from slow feedback cycles and opaque execution; VLA-REPLICA enables fully local, transparent, and decentralized benchmarking.
- **vs REPLAB / SceneReplica**: Previous low-cost benchmarks concentrated almost exclusively on isolated pick-and-place grasping; VLA-REPLICA provides 10 rich manipulation tasks involving deformable items, articulated mechanisms, and temporal counting.
- **vs FurnitureBench / RAMP**: Industrial-grade benchmark setups demand expensive robot arms and specialized assemblies; VLA-REPLICA demonstrates that low-cost compliant hardware paired with rigorous calibration achieves high scientific fidelity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering low-cost, decentralized real-world benchmarking with enclosed illumination and dual calibration.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated 7 distinct models across 10 tasks, 90 ID/OOD scenes, 800+ real-world trials, including multi-site cross-replication.
- Writing Quality: ⭐⭐⭐⭐⭐ Exemplary assembly instructions, clear mathematical normalization derivations, and complete reproducible BOM checklists.
- Value: ⭐⭐⭐⭐⭐ Substantially lowers the barrier for embodied AI researchers to conduct rigorous, reproducible physical evaluations locally.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] VLA-Pro: Cross-Task Procedural Memory Transfer for Vision-Language-Action Models](vla-pro_cross-task_procedural_memory_transfer_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] ATI-VLA: Action-Centric Predictive Vision–Language–Action Models via Actionable Alignment Then Adaptive Injection](https://en.papernotes.org/NeurIPS2026/robotics/ati-vla_action-centric_predictive_visionlanguageaction_models_via_actionable_ali/)
- [\[NeurIPS 2026\] RePO-VLA: Recovery-Driven Policy Optimization for Vision-Language-Action Models](repo-vla_recovery-driven_policy_optimization_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] RedVLA: Physical Red Teaming for Vision-Language-Action Models](redvla_physical_red_teaming_for_vision-language-action_models.md)
- [\[NeurIPS 2026\] CofactVLA: Deconfounding Vision-Language-Action Models via Counterfactual Interventions](https://en.papernotes.org/NeurIPS2026/robotics/cofactvla_deconfounding_vision_language_action_models_via_counterfactual_interve/)

</div>

<!-- RELATED:END -->
