---
title: >-
  [Paper Note] Tactile MNIST: Benchmarking Active Tactile Perception
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][robotics][active tactile perception] Introduces the first Gymnasium-compatible active tactile perception benchmark suite (TMBS & ap_gym) with 13.5k 3D printable meshes and 153k real GelSight contacts.
tags:
  - NeurIPS 2026
  - robotics
  - active tactile perception
  - GelSight
  - benchmark
date: 2026-10-26
content_hash: 575fb6aa969d616e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/tactile_mnist_benchmarking_active_tactile_perception/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/tactile_mnist_benchmarking_active_tactile_perception/) for clean math rendering, diagrams, and cross-venue search.

# Tactile MNIST: Benchmarking Active Tactile Perception

**Conference**: NeurIPS 2026  
**arXiv**: [2506.06361](https://arxiv.org/abs/2506.06361)  
**Code**: [https://github.com/TimSchneider42/tactile-mnist](https://github.com/TimSchneider42/tactile-mnist)  
**Area**: robotics  
**Keywords**: active tactile perception, GelSight, benchmarking, tactile reinforcement learning, 3D MNIST  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/tactile_mnist_benchmarking_active_tactile_perception/](https://en.papernotes.org/NeurIPS2026/robotics/tactile_mnist_benchmarking_active_tactile_perception/)  

## TL;DR
Introduces the first open-source, Gymnasium-compatible benchmark suite for active tactile perception (TMBS and ap_gym), accompanied by 13,580 high-resolution 3D-printable digit models, 153,600 real-world robotic GelSight Mini contacts, and a standardized dual-efficiency evaluation protocol.

## Background & Motivation
Tactile perception is indispensable for dexterous robotic manipulation and physical world interaction, offering high-resolution local geometric deformation, texture profile, and contact force feedback that effectively complement vision in occluded, reflective, or visually degraded environments. However, physical touch is inherently localized—a single contact glimpse captures surface details strictly confined to the sensor's immediate contact pad, precluding holistic spatial perception in one shot. Drawing inspiration from human haptic exploration, active perception provides an intuitive remedy: strategically moving the sensor toward informative geometric features and accumulating observations sequentially over time to infer global object properties.

Despite rapid advancements, the active tactile perception domain has long suffered from the lack of standardized benchmarks, unified mathematical task abstractions, and reproducible evaluation protocols. While computer vision accelerated exponentially through datasets like MNIST, ImageNet, and active vision suites (such as NBV_Bench and AVD), existing tactile datasets focus almost exclusively on passive recognition tasks (e.g., surface texture classification, material identification, or slip detection) or rely on specialized, custom-built hardware platforms that are difficult to reproduce. The few pioneering efforts exploring active touch lack standardized Gymnasium environments, preventing reinforcement learning and active inference methods from being fairly evaluated under identical budgets.

To break this bottleneck and establish an accessible, high-fidelity platform bridging simulation and physical deployment, a standardized active touch benchmark is essential. The core idea is **to formulate active tactile perception as a POMDP process where state prediction is decoupled from physical transitions, establish the open-source Gymnasium-compatible TMBS suite and generic ap_gym framework, and provide 13,580 3D MNIST meshes, 153,600 real-world robotic contacts, and CycleGAN-based tactile rendering to systematically evaluate exploration efficiency and sample efficiency**.

## Method

### Overall Architecture
TMBS abstracts active tactile perception into sequential interactions between an agent and a Partially Observable Markov Decision Process (POMDP). In each episode, the agent operates a simulated vision-based tactile sensor (GelSight Mini) without visual input, actively gathering touch impressions within a strict step budget to predict target properties (such as digit identity, 6D pose, volume, or object counts). At each time step, the agent receives the local tactile image and sensor proprioception, executing a spatial displacement while simultaneously outputting an updated prediction of the target attribute.

The framework integrates environment task definitions (ap_gym and TMBS), multi-modal tactile simulation pipelines (Depth, Taxim, and CycleGAN), and foundational physical assets (the MNIST 3D mesh library and the real-world robotic contact dataset).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Environment Initialization & Hidden Targets<br/>3D meshes / spatial poses / clutter"] --> B["POMDP Interaction with Decoupled Action Space<br/>Base physical displacement & property prediction"]
    B --> C["Vision-Based Tactile Rendering Modes<br/>Depth / Taxim / CycleGAN image synthesis"]
    C --> D["Sequential Evidence Accumulation & Policy Update<br/>Transformer encoder + Actor-Critic RL"]
    D --> E["Dual Efficiency Evaluation Protocol<br/>Exploration efficiency & sample efficiency metrics"]
```

### Key Designs

**1. Decoupled State-Action POMDP Formulation: Preventing Prediction Feedback from Contaminating the Environment**

Standard reinforcement learning implementations frequently combine perceptual estimation and environment transitions in an ad-hoc manner, confounding exploratory control with task inference. TMBS formalizes active perception as a constrained POMDP tuple $(S, A, T, R, \Omega, O, \gamma)$. The underlying state space is strictly partitioned into the base physical environment state and the static prediction target $S = S_{\text{base}} \times Y^*$ (where $Y^*$ represents class labels, 2D/6D poses, or object volumes). Crucially, the action space is decomposed into base physical motions and prediction logits $A = A_{\text{base}} \times Y$. The transition probability is governed purely by the base action:

$$T(s, a, s') = T\big((s_{\text{base}}, y^*), (a_{\text{base}}, y), s'\big) = T_{\text{base}}(s_{\text{base}}, a_{\text{base}}, s')$$

The prediction output $y$ does not affect the physical environment. The reward function is formulated as the base action penalty minus a differentiable prediction loss: $R(s, a) = -10^{-3}\|a_{\text{base}}\| - \ell(y^*, y)$. This structured reward provides dense gradient feedback at every time step, penalizing hesitation and incentivizing the policy to maximize information gain as early as possible.

**2. Hierarchical Environments and Multi-Fidelity Tactile Simulation: Bridging Fast Prototyping and Photorealistic Touch**

To facilitate rapid algorithmic iteration alongside high-fidelity sim-to-real research, the framework introduces a tiered environment hierarchy. The lightweight tier, ap_gym, offers 11 Gymnasium-compliant non-contact or limited-glimpse environments spanning restricted-glimpse classification (CircleSquare, MNIST, CIFAR10, TinyImageNet), glimpse patch localization (CIFAR10Loc, TinyImageNetLoc), and non-visual 2D navigation (LightDark, LIDARLocRooms, LIDARLocMaze). The high-dimensional tier, TMBS, provides four tactile challenges: TactileMNIST (16-step classification of 3D handwritten digits), TactileMNISTVolume (32-step regression of 3D mesh volume), Toolbox (64-step pose regression of tools providing 2D coordinates and yaw rotation $(\sin\theta, \cos\theta)$), and Starstruck (32-step star counting amidst distractors).

Addressing the sim-to-real gap of optical tactile sensors, TMBS supports three rendering modes: clipped depth maps (truncated to the 4.25mm elastomer thickness), Taxim data-driven elastic deformation simulation, and CycleGAN neural style transfer. Trained on unpaired real GelSight Mini images and synthetic depth maps, the CycleGAN incorporates a 3-channel coordinate heightmap $[x, y, z]$ combining 2D pixel coordinates with depth. This explicit spatial encoding preserves the directional shading induced by GelSight's internal red, green, and blue LEDs, enabling realistic contact rendering and smooth sim-to-real transfer.

**3. Large-Scale 3D Mesh Generation and Real-World Physical Interaction Datasets: Grounding Active Touch in Solid Assets**

Tactile research has long been constrained by the scarcity of 3D printable meshes and the labor cost of physical touch collection. The paper develops an automated pipeline to synthesize the MNIST 3D dataset: high-resolution ($500\times 500$) handwritten digits undergo progressive binary erosion, generating stacked contours converted into a symmetric 3D occupancy grid, which is then extracted via Marching Cubes, smoothed, and scaled to a $10\times 10$ cm footprint (5 pixels per millimeter). The resulting dataset comprises 13,580 high-quality meshes (11,480 training, 1,000 evaluation, and 1,100 holdout/printed meshes).

Furthermore, the authors 3D-printed 600 digit meshes and deployed a Franka Emika Research 3 robot arm equipped with a GelSight Mini sensor to collect 153,600 real-world tactile contacts (256 sequential touches per object) under a 5N normal force threshold. The elastomer gel pad was replaced halfway through collection (after 76,800 touches) to avoid material wear artifacts. Both dynamic video sequences and peak-contact still frames are provided with spatial annotations. Random planar perturbations are introduced during physical and simulated touches, forcing learning algorithms to build invariance to contact slippage.

**4. Dual-Efficiency Decoupled Evaluation Protocol: Disentangling Episode Exploration from Training Sample Consumption**

Prior work often reported only the final task success rate, confounding the agent's intra-episode exploration policy with the learning algorithm's convergence speed. TMBS establishes a decoupled evaluation protocol across two orthogonal axes:
- **Exploration Efficiency**: Evaluates how rapidly and thoroughly a fixed policy gathers task-relevant information within a single episode. This is quantified via the Average Accuracy across all steps (reflecting early information gain) and Final Accuracy at the terminal step (reflecting asymptotic certainty).
- **Sample Efficiency**: Evaluates the cumulative environment steps required by the learning algorithm to discover an optimal policy (e.g., convergence curves up to 5M–10M interaction steps).

The benchmark logs per-step classification accuracies, target class posterior probabilities, first correct prediction step, last incorrect prediction step, pose regression mean-squared errors, and Euclidean distances.

### A Worked Example
Consider an agent deployed in the `TactileMNIST` environment tasked with identifying an unknown 3D digit:
1. **Episode Reset**: A 3D mesh of digit "8" is randomly placed on the platform with randomized position perturbation. The GelSight Mini sensor initializes at a random workspace coordinate $(x_0, y_0, z_0)$ above the platform. The initial touch registers no contact, yielding a uniform prior over all 10 digit classes.
2. **Initial Exploration**: Guided by its actor network, the sensor executes relative linear motion $\Delta a_0$ and touches down. At step 3, contact occurs on a curved edge segment. The visual tactile image produces ambiguous predictions, with candidate probabilities divided between "0", "3", and "8".
3. **Contour Tracking**: Rather than making random jumps, the agent tracks along the tactile surface gradient toward the central intersection. By step 8, encountering the central crossover point eliminates digits "3" and "0". The posterior probability for digit "8" surges beyond 0.85.
4. **Terminal Decision**: At the 16th and final allowed touch, the agent confirms the lower loop, outputting a confident prediction for digit "8" with 0.98 probability. The episode concludes, contributing to both step-wise exploration efficiency and terminal accuracy metrics.

### Loss & Training
The reward at step $t$ is defined as:

$$R_t = R_{\text{base}}(s_{\text{base}, t}, a_{\text{base}, t}) - \ell(y^*, y_t)$$

where for classification tasks (TactileMNIST, Starstruck, CircleSquare), $\ell$ is cross-entropy:

$$\ell_{\text{CE}}(y^*, y_t) = -\sum_{k=0}^{K-1} y^*_k \log \big(\text{softmax}(y_t)_k\big)$$

For continuous regression tasks (Toolbox, TactileMNISTVolume), $\ell$ is mean-squared error:

$$\ell_{\text{MSE}}(y^*, y_t) = \|y^* - y_t\|_2^2$$

All baseline agents (TAP-SAC, TAP-CrossQ, TAP-PPO, HAM) are implemented in JAX and Flax with JIT compilation. Optimal hyperparameters (such as learning rate schedules and update-to-data UTD ratios) were determined via HEBO Bayesian optimization. To avoid host-device transfer bottlenecks, replay buffers are housed directly in GPU memory, holding 3M transitions for vision-encoder environments.

## Key Experimental Results

### Main Results
The benchmark evaluates off-policy Transformer agents (TAP-CrossQ, TAP-SAC), on-policy baselines (TAP-PPO, HAM), and a random exploration baseline (TAP-RND) across five random seeds up to 10M environment steps.

| Environment | Task Objective | Observation Shape | Budget | TAP-CrossQ (Final) | TAP-SAC (Final) | TAP-RND (Random) |
|---|---|---|---|---|---|---|
| CircleSquare | 2D Shape Classification (2-class) | $5\times 5\times 1$ | 16 | **0.99 ± 0.01** | 0.96 ± 0.03 | 0.52 ± 0.04 |
| TactileMNIST | 3D Digit Classification (10-class) | $64\times 64\times 3$ | 16 | **0.88 ± 0.04** | 0.84 ± 0.05 | 0.12 ± 0.03 |
| Starstruck | Cluttered Object Counting (3-class) | $64\times 64\times 3$ | 32 | **0.71 ± 0.06** | 0.65 ± 0.07 | 0.34 ± 0.05 |
| Toolbox (Linear Error) | Wrench 2D Pose Regression (m) | $64\times 64\times 3$ | 64 | **0.024 ± 0.005** | 0.082 ± 0.015 | 0.145 ± 0.020 |
| Toolbox (Angular Error)| Wrench Yaw Angle Regression (rad) | $64\times 64\times 3$ | 64 | **0.18 ± 0.04** | 0.58 ± 0.12 | 1.54 ± 0.21 |
| TactileMNISTVolume | Normalized Volume Regression (Rel Err) | $64\times 64\times 3$ | 32 | **0.16 ± 0.03** | 0.17 ± 0.04 | 0.22 ± 0.04 |

### Hyperparameters and Dataset Splits
Table 2 details the hyperparameter configurations identified by the HEBO Bayesian optimizer for TAP-SAC and TAP-CrossQ. Table 3 outlines the data splits for MNIST 3D and the real-world dataset.

| Hyperparameter | TAP-SAC (No Vision) | TAP-SAC (With Vision) | TAP-CrossQ (No Vision) | TAP-CrossQ (With Vision) |
|---|---|---|---|---|
| Optimizer | ADAMW | ADAMW | ADAMW | ADAMW |
| Actor Learning Rate | $5\times 10^{-5}$ | $5\times 10^{-4}$ | $1\times 10^{-5}$ | $3\times 10^{-4}$ |
| Critic Learning Rate | $5\times 10^{-4}$ | $5\times 10^{-5}$ | $1\times 10^{-4}$ | $6\times 10^{-5}$ |
| LR Schedule | None | Cosine Decay | None | None |
| Cosine Warm-up Ratio | N/A | 0.15 | N/A | N/A |
| Initial UTD Ratio | 0.75 | 0.25 | 5.0 | 0.25 |
| Final UTD Ratio | 4.0 | 1.5 | 0.5 | 3.5 |
| UTD Warm-up Ratio | 0.90 | 0.40 | 0.30 | 0.45 |

| Dataset Split | Objects / Class | Total Objects | Percentage | Description |
|---|---|---|---|---|
| train | 1,148 | 11,480 | 84.5% | Simulation training split (TactileMNIST) |
| test | 100 | 1,000 | 7.4% | Unseen evaluation split (TactileMNIST-test) |
| holdout | 50 | 500 | 3.7% | Holdout split for validation |
| printed_train | 50 | 500 | 3.7% | Physical 3D-printed training set (128,000 real touches) |
| printed_test | 10 | 100 | 0.7% | Physical 3D-printed test set (25,600 real touches) |
| **Total** | 1,358 | **13,580** | 100.0% | 153,600 real contact interactions |

### Key Findings
- **Robustness of Batch-Normalized Off-Policy RL**: Across all environments, TAP-CrossQ outperforms TAP-SAC and on-policy methods, exhibiting faster convergence and higher final accuracy. In the Toolbox pose estimation task, only TAP-CrossQ discovered an active search pattern—sweeping circular motions to locate the tool followed by targeted endpoint touches to resolve angular ambiguity.
- **Instability of On-Policy Methods under High-Dimensional Touch**: On-policy algorithms (HAM and TAP-PPO) failed to converge when integrated with convolutional vision encoders, suffering from policy collapse due to an inability to reuse historical contact data.
- **Unsolved Challenges in Volume and Clutter Perception**: Even the leading TAP-CrossQ policy leaves substantial performance headroom in continuous volume estimation (TactileMNISTVolume) and multi-object counting (Starstruck), confirming that active tactile perception remains an open challenge requiring more sample-efficient exploration strategies.

## Highlights & Insights
- **Standardized Foundation for Active Touch**: Formulates active touch under a Gymnasium-compatible POMDP framework, offering ready-to-use benchmarks that decouple physical dynamics from perceptual inference.
- **Sim-to-Real Pipeline with High-Fidelity Data**: Pairs 13,580 3D models with 153,600 real robot contacts, utilizing a heightmap-conditioned CycleGAN to render realistic GelSight contact patterns.
- **Decoupled Dual-Efficiency Metrics**: Explicitly separates within-episode exploration efficiency from training sample efficiency, providing clear diagnostic criteria for active perception algorithms.

## Limitations & Future Work
- **Absence of a Dynamic Physics Engine**: To maximize simulation throughput, contacts do not simulate physical multi-body dynamics; rigid body slippage is approximated with heuristic pose perturbations, leaving contact-rich manipulation tasks (such as in-hand rotation or grasp acquisition) outside current scope.
- **Lack of Online Closed-Loop Real-World Benchmarking**: The real-world dataset is currently static; closed-loop online physical evaluation on physical robots remains to be developed.
- **Single-Sensor Scope**: Focuses strictly on a single GelSight Mini sensor, without support for multi-fingered dexterous hands.

## Related Work & Insights
- **vs TacBench / Touch100k / TVL**: Existing tactile datasets focus on passive classification or multimodal alignment; TMBS is the first to benchmark active touch where movement decisions drive perceptual inference.
- **vs Active Vision Benchmarks (AVD / NBV_Bench)**: While active vision leverages wide fields of view and smooth photometric priors, touch provides extremely sparse, local contact evidence; TMBS addresses this distinct regime.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first standardized active tactile benchmark suite with rich 3D and physical touch assets.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 15 environments, 150k+ physical touches, 5 random seeds, and extensive hyperparameter optimization.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically rigorous POMDP formulation, clean task hierarchy, and detailed technical documentation.
- Value: ⭐⭐⭐⭐⭐ Foundational infrastructure for embodied tactile exploration, reinforcement learning, and sim-to-real tactile transfer.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] AnyTouch 2: General Optical Tactile Representation Learning For Dynamic Tactile Perception](../../ICLR2026/robotics/anytouch_2_general_optical_tactile_representation_learning_for_dynamic_tactile_p.md)
- [\[NeurIPS 2026\] EgoTac: In-the-wild Tactile Prediction from Egocentric Vision](egotac_in_the_wild_tactile_prediction_from_egocentric_vision.md)
- [\[NeurIPS 2026\] LIBERO-PeRM: Benchmarking Personalized Robotic Manipulation](https://en.papernotes.org/NeurIPS2026/robotics/libero_perm_benchmarking_personalized_robotic_manipulation/)
- [\[ECCV 2026\] AdaDexGrasp: Adaptive Dexterous Grasping via 3D Visuo-Tactile Representation Fusion](https://en.papernotes.org/ECCV2026/robotics/adadexgrasp_adaptive_dexterous_grasping_via_3d_visuo-tactile_representation_fusi/)
- [\[ICLR 2026\] TaCo: A Benchmark for Lossless and Lossy Codecs of Heterogeneous Tactile Data](../../ICLR2026/robotics/taco_a_benchmark_for_lossless_and_lossy_codecs_of_heterogeneous_tactile_data.md)

</div>

<!-- RELATED:END -->
