---
title: >-
  [Paper Note] Point Tracking Improves World Action Models
description: >-
  [NeurIPS 2026][Robotics & Embodied AI][World Action Models] JOPAT proposes a joint pixel-and-track world-action model within a diffusion transformer that jointly denoises visual latents, 2D point tracks with visibility, and robot actions, achieving 97.8% success rate on LIBERO.
tags:
  - NeurIPS 2026
  - Robotics & Embodied AI
  - World Action Models
  - Point Tracking
  - Robot Manipulation
date: 2026-10-30
content_hash: d3a9b1c7e4f8025a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/point_tracking_improves_world_action_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/point_tracking_improves_world_action_models/) for clean math rendering, diagrams, and cross-venue search.

# Point Tracking Improves World Action Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.23856](https://arxiv.org/abs/2605.23856)  
**OpenReview**: [https://openreview.net/forum?id=sVFAjZ4nrj](https://openreview.net/forum?id=sVFAjZ4nrj)  
**Area**: Robotics & Embodied AI  
**Keywords**: Embodied AI, World Action Models, Point Tracking, Diffusion Models, Robot Manipulation  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/point_tracking_improves_world_action_models/](https://en.papernotes.org/NeurIPS2026/robotics/point_tracking_improves_world_action_models/)  

## TL;DR
This paper introduces JOPAT, a JOint Pixel-And-Track world-action model that jointly denoises visual latents, 2D point tracks with visibility, and robot actions within a single diffusion transformer, establishing explicit motion correspondences as the future-state interface for control and achieving a state-of-the-art 97.8% success rate across 40 LIBERO tasks.

## Background & Motivation
Robotic manipulation in the open world demands policies capable of generalizing across varied objects, diverse scenes, and shifting viewpoints while maintaining high fidelity under partial observability, self-occlusion, and long-horizon dependencies. Recent vision-language-action (VLA) models offer formidable semantic understanding by grounding pretrained VLMs into policy learning. However, because VLAs are primarily trained on static image-text corpora, they inherently lack physical intuition and an understanding of environment dynamics, which are indispensable for continuous, contact-rich robot interactions. To bridge this gap, World Action Models (WAMs) have emerged as an appealing paradigm to convert large-scale video generative priors into actionable robot controls by predicting future environmental states.

Despite this promise, existing world-action models almost exclusively formulate their future states within pixel, latent-image, or token spaces. Such pixel-centric state interfaces entangle essential physical dynamics with task-irrelevant visual nuisance factors such as background clutter, changing illumination, and varying surface textures. Crucial motion variables that dictate action decisions—identifying precisely which object part moved, tracking its spatial displacement, and determining whether contact points vanished due to occlusion or camera boundary transitions—must be recovered implicitly from appearance-dominated tokens. Consequently, pretraining world models purely on action-free video pixels often fails to translate into tangible gains in downstream policy success rates.

Addressing this fundamental bottleneck of future-state interface design, the authors observe that action-free video supervision becomes genuinely beneficial for control when expressed through an abstraction that preserves semantic grounding while exposing explicit, controllable motion correspondences. **Core idea: jointly denoise 2D point tracks with visibility alongside visual latents and executable robot actions within a unified diffusion transformer, turning correspondence-level motion into an explicit generative interface between perception and control.**

## Method

### Overall Architecture
JOPAT processes an observation context window consisting of two consecutive RGB frames $o_{t-1:t}$. An observation encoder extracts a global conditioning embedding injected into each Diffusion Transformer (DiT) block via Adaptive Layer Normalization (AdaLN), paired with modality-specific diffusion timesteps. Rather than segregating action prediction into an auxiliary or downstream head, JOPAT constructs a single unified token sequence concatenating noisy action tokens, future visual latent tokens, point-track coordinate tokens, and learnable register tokens. Bidirectional full self-attention across this shared sequence enables action tokens to directly interact with imagined future scene appearance and explicit point trajectories throughout the iterative denoising process.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current Observation Window ot-1:t<br/>Two-frame RGB Input"] --> B["Sliding-Window Track Construction<br/>Grid Query Point Anchoring & Tracking"]
    B --> C["Track-as-Video & 3D Patchification<br/>Spatiotemporal Grid Reshaping & Convolution"]
    A --> D["Observation Encoder Ec<br/>Global Conditioning Feature ct"]
    C --> E["Unified Pixel-Track-Action Joint Denoising<br/>Shared DiT Blocks with Full Self-Attention"]
    D -->|AdaLN Condition Injection & Timesteps τ| E
    E --> F["Multi-Head Decoding & Visibility Prediction<br/>Action / Latent / Track Noise & Visibility Logits"]
    F --> G["Receding-Horizon Action Execution<br/>Extract First Action Prefix & Re-plan"]
```

### Key Designs

**1. Sliding-Window Track Construction: Decoupling Motion from Appearance Drift**
To capture persistent long-horizon interaction dynamics without accumulating unconstrained spatial drift, JOPAT uses a sliding-window formulation anchored at the current observation. The final frame of the observation context $o_t$ is selected as the reference frame. Over this reference image, a regular grid of $N = 25 \times 25 = 625$ query points is initialized and tracked across future steps $t+1:t+H_p$ ($H_p = 19$) using an off-the-shelf tracker, producing a coordinate trajectory matrix $\mathbf{P}^{(t)} \in \mathbb{R}^{H_p \times N \times 2}$ and binary visibility indicators $\mathbf{V}^{(t)} \in \{0,1\}^{H_p \times N}$. This local anchoring ensures that point tracks directly characterize relative displacements and contact-induced scene movements initiated from the current state.

**2. Track-as-Video Representation and 3D Patchification: Preserving Spatiotemporal Topology**
Directly treating unordered point tracks as discrete sequences disrupts spatial neighborhood relationships on the 2D image plane. JOPAT reorganizes the $N$ tracked coordinates back into their 2D spatial grid arrangement, creating a spatiotemporal pseudo-video tensor $\mathbf{G}^p \in \mathbb{R}^{2 \times H_p \times H_g \times W_g}$ with 2 coordinate channels ($H_g = W_g = 25$). A 3D convolutional patchifier with kernel and stride $(2, 5, 5)$ maps this tensor into a compact track latent sequence $\mathbf{z}^p \in \mathbb{R}^{L_p \times d}$. This architecture preserves the spatial smoothness of neighboring point trajectories and temporal continuity, allowing DiT attention to operate efficiently over dense motion correspondences.

**3. Unified Pixel-Track-Action Joint Denoising: Direct Action Grounding in Imagined Dynamics**
Rather than treating future prediction as a detached auxiliary task whose representations are discarded at inference, JOPAT constructs a joint sequence $\mathbf{Z} = [\tilde{\mathbf{z}}^a_{t:t+K-1}, \tilde{\mathbf{z}}^o_{t+H:t+H+1}, \tilde{\mathbf{z}}^p_{t:t+H_p-1}, \mathbf{r}]$ consisting of noisy action chunks, visual observation latents ($H=16$ steps ahead), point-track tokens, and 8 register tokens. A 12-layer DiT applies full bidirectional attention across all modalities simultaneously. During training and sampling, action tokens iteratively adjust based on concurrent predictions of geometric correspondences and visual appearance. Distinct prediction heads then decode action noise, visual latent noise, track coordinate noise, and visibility logits.

**4. Independent Visibility Supervision: Explicit Modeling of Missing Evidence and Occlusions**
During robotic manipulation, end-effectors frequently occlude target objects, or manipulated items briefly move outside the camera frame. Forcing a generative model to predict precise spatial coordinates for invisible points causes hallucinations and instability. JOPAT decouples visibility from track inputs: the track encoder processes purely coordinate channels, while an independent MLP prediction head consumes denoised track features $\hat{\mathbf{z}}^p$ to predict visibility probabilities $\hat{\mathbf{V}}^{(t)}$. Supervised with binary cross-entropy, this head explicitly enforces missing-evidence constraints, informing the policy when visual evidence has disappeared rather than confusing occlusion with stationary hold.

### Loss & Training
For each modality $m \in \{a, o, p\}$ (action, visual latent, track coordinates), diffusion timesteps $\tau_m$ are sampled independently. The diffusion objective minimizes mean squared error on predicted Gaussian noise:

$$\mathcal{L}_m = \left\|\hat{\boldsymbol{\epsilon}}^m - \boldsymbol{\epsilon}^m\right\|_2^2$$

The track visibility head is supervised via binary cross-entropy (BCE) over all query points and future timesteps:

$$\mathcal{L}_{\mathrm{vis}} = \frac{1}{H_p N} \sum_{\tau=0}^{H_p-1} \sum_{i=1}^N \mathrm{BCE}(\hat{\mathbf{V}}_{t+\tau,i}, \mathbf{V}_{t+\tau,i})$$

When training on action-labeled robot demonstrations $\mathcal{D}$, the overall loss combines all components:

$$\mathcal{L}_{\mathcal{D}} = \mathcal{L}_a + \lambda_o \mathcal{L}_o + \lambda_p \mathcal{L}_p + \lambda_{\mathrm{vis}} \mathcal{L}_{\mathrm{vis}}$$

On large-scale action-free videos $\mathcal{V}$, the action loss is masked, providing scalable self-supervised pretraining for visual-track dynamics:

$$\mathcal{L}_{\mathcal{V}} = \lambda_o \mathcal{L}_o + \lambda_p \mathcal{L}_p + \lambda_{\mathrm{vis}} \mathcal{L}_{\mathrm{vis}}$$

At inference time, tokens are iteratively denoised with 10 DDIM steps given the context $\mathbf{c}_t$. The action chunk $\hat{a}_{t:t+K-1}$ is decoded, and its initial prefix is executed under a receding-horizon replanning loop.

## Key Experimental Results

### Main Results
On the standardized LIBERO benchmark (comprising Spatial, Object, Goal, and Long suites, with 10 tasks and 50 demonstrations per task), JOPAT establishes a new state of the art:

| Method | Spatial (SR %) | Object (SR %) | Goal (SR %) | Long (SR %) | Average (SR %) |
|--------|---------------|--------------|------------|------------|---------------|
| Diffusion Policy | 78.3 | 92.5 | 68.3 | 50.5 | 72.4 |
| Octo fine-tuned | 78.9 | 85.7 | 84.6 | 51.1 | 75.1 |
| OpenVLA | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 |
| $\pi_0$ fine-tuned | 96.8 | 98.8 | 95.8 | 85.2 | 94.2 |
| OpenVLA-OFT | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 |
| CogVLA | 98.6 | 98.8 | 96.6 | 95.4 | 97.4 |
| UWM (Pixel-only WAM) | 82.3 | 92.2 | 86.8 | 77.6 | 84.7 |
| **JOPAT (Ours)** | **97.2** | **98.9** | **98.4** | **96.4** | **97.8** |

On the physical LeRobot SO-101 robotic platform across 4 challenging manipulation tasks:

| Method | Cook-Soup | Insert-Peg | Push-Tomato | Pick-Grocery | Average (Avg.) |
|------|-----------|------------|-------------|--------------|----------------|
| ACT | 40% | 0% | 70% | 50% | 40.0% |
| UWM | 10% | 0% | 80% | 40% | 32.5% |
| **JOPAT (Ours)** | **60%** | **10%** | **100%** | **60%** | **57.5%** |

### Ablation Study
Ablation of predictive modalities on LIBERO-Long (all models pretrained on action-free DROID videos under identical schedules):

| Config | Average Success Rate (SR %) | Note |
|--------|----------------------------|------|
| **Joint (Full Model)** | **96.4%** | Visual latents + point tracks + visibility + actions |
| Latent-only | 77.4% | Removing point tracks drops success by 19.0% |
| Track-only | 26.2% | Removing visual latents collapses performance by 70.2% |

Ablation of visibility prediction on physical LeRobot tasks:

| Config | Cook-Soup | Insert-Peg | Push-Tomato | Pick-Grocery | Average (Avg.) |
|--------|-----------|------------|-------------|--------------|----------------|
| w/o visibility | 40% | 0% | 90% | 60% | 47.5% |
| **w/ visibility (Ours)** | **60%** | **10%** | **100%** | **60%** | **57.5%** |

Action-free video pretraining under varying demonstration budgets on LIBERO-Long:

| Pretraining Source | 10 Demos (SR %) | 25 Demos (SR %) | 50 Demos (SR %) |
|--------------------|-----------------|-----------------|-----------------|
| From Scratch (w/o PT) | 11.9% | 31.6% | 66.1% |
| DROID Pretraining (Robot domain) | 64.2% | 82.7% | 96.4% |
| OpenVid-1M Pretraining (Generic domain) | 48.5% | 84.6% | 95.1% |

### Key Findings
- **Crucial Complementarity of Pixels and Tracks**: Single-modality baselines suffer catastrophic limitations: Track-only drops to 26.2% because tracks lack semantic grounding to identify specific target objects, whereas Latent-only drops 19.0% on long-horizon tasks due to the absence of explicit correspondence constraints. Joint modeling successfully binds semantics with motion geometry.
- **Visibility Prevents Occlusion-Induced Drift**: Eliminating the visibility head drops real-robot Cook-Soup performance from 60% to 40%. Modeling unobservable states explicitly prevents the policy from treating hidden, occluded points as static surfaces.
- **Generic Video Unlocks Extreme Sample Efficiency**: Under a low-data regime of just 10 demonstrations, pretraining on action-free videos lifts LIBERO-Long success from 11.9% to 64.2% (DROID) and 48.5% (OpenVid-1M). With 50 demonstrations, the gap between in-domain DROID (96.4%) and generic OpenVid-1M (95.1%) almost vanishes, confirming that tracking captures universal physical dynamics across disparate visual domains.
- **Superior Out-of-Distribution Robustness**: In stress tests with unseen distractors, expanded workspace bounds, and object substitutions on modified LIBERO-Long, JOPAT achieves 66% average success, comfortably outperforming Diffusion Policy (32%), UWM (34%), and $\pi_{0.5}$ (53%).

## Highlights & Insights
- **Correspondence as the Primary Control Interface**: Elevates point tracking from a passive representation or auxiliary loss to an active, generative future-state interface sampled jointly with robot control actions.
- **Track-as-Video Architecture**: Exploits 2D spatial grid structures and 3D patchification to compress point tracks into compact tokens that naturally align with DiT computation.
- **Domain-Agnostic Physical Transfer**: Demonstrates that action-free human or natural video datasets can be directly repurposed for robot policy learning through geometric point tracks, bypassing the visual domain gap.

## Limitations & Future Work
- **Coarse Grid Resolution Limits Fine-Grained Contact**: Fixed $25 \times 25$ grid tracking lacks sub-centimeter geometric fidelity, hindering high-precision tasks like millimeter-level peg insertion.
- **Tracker Dependency and Error Propagation**: JOPAT relies on pretrained off-the-shelf point trackers (e.g., CoTracker); failure cases in tracking specular, transparent, or fast-deforming objects propagate into the policy.
- **Inference Latency and Static Camera Assumption**: 10 DDIM diffusion steps over multi-modal tokens limit loop frequencies below high-speed dynamic control (>20 Hz), and the formulation currently assumes static camera mountings without ego-motion compensation.

## Related Work & Insights
- **vs Unified World Models (UWM)**: UWM models future states strictly in latent visual space, where motion is conflated with texture and lighting; JOPAT augments visual latents with explicit point tracks and visibility, dramatically improving long-horizon manipulation.
- **vs Standard VLAs ($\pi_0$, OpenVLA)**: VLAs rely heavily on web-scale semantic priors but struggle with multi-step physical mechanics; JOPAT leverages action-free video pretraining on track dynamics to achieve vastly superior sample efficiency.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of point tracks and visibility into a unified generative world-action diffusion transformer.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across 40 LIBERO tasks, OOD disturbance stress tests, real-robot LeRobot deployments, and cross-domain video ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear conceptual motivation, crisp architectural diagrams, and compelling empirical analysis.
- Value: ⭐⭐⭐⭐⭐ Provides an impactful blueprint for bridging generative video world modeling and physical robotic control.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MolmoMotion: Forecasting Point Trajectories in 3D with Language Instruction](molmomotion_forecasting_point_trajectories_in_3d_with_language_instruction.md)
- [\[NeurIPS 2026\] Learning Visual Feature-Based World Models via Residual Latent Action](learning_visual_feature_based_world_models_via_residual_latent_action.md)
- [\[NeurIPS 2026\] Fast-WAM: Do World Action Models Need Test-Time Future Imagination?](fast_wam_do_world_action_models_need_test_time_future_imagination.md)
- [\[NeurIPS 2026\] VLA-REPLICA: A Low-Cost, Reproducible Benchmark for Real-World Evaluation of Vision-Language-Action Models](vla-replica_a_low-cost_reproducible_benchmark_for_real-world_evaluation_of_visio.md)
- [\[ECCV 2026\] Stabilizing Real-World Visual Active Tracking with Action-Smooth Test-Time Adaptation](https://en.papernotes.org/ECCV2026/robotics/stabilizing_real-world_visual_active_tracking_with_action-smooth_test-time_adapt/)

</div>

<!-- RELATED:END -->
