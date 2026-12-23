---
title: >-
  [Paper Note] DriveFuture: Future-Aware Latent World Models for Autonomous Driving
description: >-
  [NeurIPS 2026][Autonomous Driving][Latent World Model] Conditions diffusion trajectory planning on future latent world states via LatentAlign curriculum and progressive foresight guidance, achieving 55.5 EPDMS on NAVSIM-v2 navhard.
tags:
  - Autonomous Driving
  - Autonomous Driving
  - World Model
  - Diffusion Planning
  - NAVSIM
date: 2026-10-27
content_hash: 001de979e23549a8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/autonomous_driving/drivefuture_future-aware_latent_world_models_for_autonomous_driving/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/autonomous_driving/drivefuture_future-aware_latent_world_models_for_autonomous_driving/) for clean math rendering, diagrams, and cross-venue search.

# DriveFuture: Future-Aware Latent World Models for Autonomous Driving

**Conference**: NeurIPS 2026  
**arXiv**: [2605.09701](https://arxiv.org/abs/2605.09701)  
**OpenReview**: [https://openreview.net/forum?id=tITD5xFjY8](https://openreview.net/forum?id=tITD5xFjY8)  
**Area**: Autonomous Driving
**Keywords**: Autonomous Driving, Latent World Model, Diffusion Trajectory Planning, Future-Conditioned Foresight, NAVSIM Benchmark  
**Web**: [https://en.papernotes.org/NeurIPS2026/autonomous_driving/drivefuture_future-aware_latent_world_models_for_autonomous_driving/](https://en.papernotes.org/NeurIPS2026/autonomous_driving/drivefuture_future-aware_latent_world_models_for_autonomous_driving/)  

## TL;DR
DriveFuture addresses the fundamental limitation in autonomous driving where latent world models treat future states merely as prediction targets rather than planning conditions, proposing to condition diffusion trajectory generation directly on future world states alongside LatentAlign training and Progressive Foresight Guidance (PFG) to break inference circularity, achieving 55.5 EPDMS on NAVSIM-v2 navhard.

## Background & Motivation
World models have emerged as a foundational paradigm for scalable and generalizable autonomous driving. Unlike conventional imitation-based end-to-end driving systems that directly map current sensor inputs to control signals or geometric waypoints, world models learn the underlying dynamics of the driving environment. This enables autonomous vehicles to anticipate future consequences under diverse candidate actions prior to execution. In particular, latent world models operate within compact representations (such as Bird's-Eye-View latent spaces), bypassing computationally prohibitive high-fidelity pixel or dense 3D occupancy reconstruction while naturally filtering out low-level visual distractions in favor of planning-critical road semantics, agent interactions, and kinematic consequences.

Despite rapid advancements across models like LAW, World4Drive, and WorldRFT, existing latent world models share a systemic structural flaw: they predominantly treat future latent states as passive prediction targets or auxiliary feature-regression objectives (e.g., supervised by mean squared error against future representations). Consequently, future information is decoupled from the current action synthesis pipeline, causing current and future representations to become entangled in latent space without providing direct causal foresight to trajectory planning. While recent generative planners introduce multi-modal trajectory proposals or post-hoc scoring, they still fail to reshape how the current scene latent itself is contextualized by anticipated future outcomes during trajectory generation.

To resolve this limitation, DriveFuture draws inspiration from the core concept of bringing future knowledge back to the present. The essential value of world modeling lies not in passively simulating how the world might evolve, but in establishing reverse conditioning where anticipated future states directly constrain and steer current decision-making. **Core idea: transform future latent world states from passive prediction targets into explicit dual-conditioning contexts for a diffusion-based trajectory planner, utilizing cross-attention grounding with LatentAlign curriculum annealing during training and Progressive Foresight Guidance (PFG) during inference to resolve intent circularity and enable future-aware closed-loop planning.**

## Method

### Overall Architecture
The overall architecture of DriveFuture establishes a tightly coupled pipeline: current perception representation $\to$ compact trajectory-conditioned future simulation $\to$ future-conditioned diffusion planning. Given multi-view camera streams $\mathbf{I}_t$ and ego status $\mathbf{s}_t$, a shared BEV perception encoder first extracts the current scene latent $\mathbf{Z}_t \in \mathbb{R}^{65 \times 256}$ (64 spatial BEV tokens plus 1 ego status token). The Latent Dynamics Predictor takes $\mathbf{Z}_t$ alongside a tokenized trajectory intent to forecast a compact future latent $\hat{\mathbf{Z}}_{t+T} \in \mathbb{R}^{16 \times 256}$. During training, ground-truth future frames $\mathbf{I}_{t+T}$ are passed through the stop-gradient encoder, and the Future Alignment Adapter extracts planning-relevant semantics via cross-attention, smoothly transitioning to self-predicted forecasts via LatentAlign annealing. At inference time, the adapter is bypassed, and the Planning Decoder denoises multi-modal trajectory proposals conditioned jointly on current scene geometry and progressive foresight guidance.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    In["Multi-View Cameras I_t + Ego Status s_t"] --> BEVEnc["Shared Perception Encoder<br/>Extract Current Scene Latent Z_t"]
    BEVEnc --> LDP["Latent Dynamics Predictor<br/>Forecast Compact Future Latent Z_hat"]
    
    subgraph TrainAlign["Training Grounding & Curriculum (LatentAlign)"]
        direction TB
        GTFuture["GT Future Frame I_t+T<br/>Stop-gradient Encoding Z_t+T"] --> FAA["Future Alignment Adapter<br/>Cross-Attention Grounding Z_c"]
        FAA --> Anneal["Sigmoid Annealing Mix<br/>α(e)Z_c + (1-α(e))Z_hat"]
    end
    
    LDP --> TrainAlign
    LDP -->|Inference: Bypass Ground Truth| PFG["Progressive Foresight Guidance (PFG)<br/>Kinematic Extrapolation + Tweedie Intent"]
    
    TrainAlign --> PlanDec["Diffusion Planning Decoder<br/>Dual-Context Cross-Attention Denoising"]
    PFG --> PlanDec
    PlanDec --> Out["Planned Trajectory τ (4s Horizon / 8 Poses)"]
```

### Key Designs

**1. Latent Dynamics Predictor & Conditioning Source Randomisation: Compact Future Simulation with Calibrated Unconditional Baseline**
The Latent Dynamics Predictor generates compact foresight latents in BEV space without incurring observation-space rendering overhead. Given current scene tokens $\mathbf{Z}_t$ and tokenized trajectory intent $\mathbf{E}_\tau = \phi_\tau(\boldsymbol{\tau})$, a learnable query bank $\mathbf{Q}_f \in \mathbb{R}^{16 \times 256}$ processes the concatenated context through 4 Transformer decoder layers, producing $\hat{\mathbf{Z}}_{t+T} \in \mathbb{R}^{16 \times 256}$. Restricting the query budget to $K=16$ tokens forms an explicit informational bottleneck, preventing the world model from memorizing low-level visual appearance while preserving critical route affordances and interaction boundaries.

To accommodate inference where ground-truth future trajectories are unavailable, and to provide a calibrated null baseline for Classifier-Free Guidance (CFG), the framework trains with conditioning source randomisation across three branches:
$$
\mathbf{E}_\tau \sim \begin{cases} \phi_\tau(\boldsymbol{\tau}^{\text{gt}}), & \text{w.p. } p_{\text{gt}}=0.4, \\ \phi_\tau(\boldsymbol{\tau}^{\text{kin}}), & \text{w.p. } p_{\text{kin}}=0.4, \\ \mathbf{E}^\varnothing, & \text{w.p. } p_\varnothing=0.2 \end{cases}
$$
Here, $\boldsymbol{\tau}^{\text{kin}}$ is a physically grounded constant-acceleration kinematic rollout extrapolated from current ego velocity and acceleration ($x_k = v_x t_k + \frac{1}{2}a_x t_k^2$), and $\mathbf{E}^\varnothing$ is a learned null embedding. The ground-truth branch provides expert supervision, the kinematic branch trains the model on coarse deployable priors, and the null branch establishes a proper unconditional reference for classifier-free guidance.

**2. Future Alignment Adapter & LatentAlign: Grounded Semantic Transfer and Seamless Train-Inference Transition**
Relying solely on gradients back-propagated from the diffusion planning loss leaves the latent predictor vulnerable to semantic drift during early training. The Future Alignment Adapter grounds the predicted future latent by querying ground-truth future observations $\mathbf{I}_{t+T}$. Passing future images through the stop-gradient perception encoder yields $\mathbf{Z}_{t+T} = \text{sg}(\phi_{\text{enc}}(\mathbf{I}_{t+T})) \in \mathbb{R}^{64 \times 256}$. A single multi-head cross-attention layer treats predicted latents $\hat{\mathbf{Z}}_{t+T}$ as Queries and true future latents $\mathbf{Z}_{t+T}$ as Keys/Values, outputting grounded feature tokens $\tilde{\mathbf{Z}}_{t+T}$.

To close the distribution shift between oracle training conditions and autonomous inference, DriveFuture introduces LatentAlign, a sigmoid-based curriculum annealing schedule:
$$
\alpha(e) = 1 - \frac{1}{1 + \exp\left[-\beta(e - e_0)\right]}, \quad \tilde{\mathbf{Z}}_{t+T}^c = \alpha(e)\mathbf{Z}_{t+T}^c + (1 - \alpha(e))\hat{\mathbf{Z}}_{t+T}
$$
In early epochs ($e \ll e_0$), $\alpha(e) \approx 1$, allowing the diffusion planner to learn from high-fidelity oracle future semantics; in late epochs ($e \gg e_0$), $\alpha(e) \approx 0$, transferring the conditioning responsibility entirely to self-predicted foresight tokens and matching test-time execution.

**3. Progressive Foresight Guidance (PFG): Resolving Denoising Circular Dependency**
At test time, the oracle adapter is bypassed, exposing a fundamental circular dependency: generating the foresight latent $\hat{\mathbf{Z}}_{t+T} = f_\psi(\mathbf{Z}_t, \mathbf{E}_\tau)$ requires an action intent $\mathbf{E}_\tau$, but the trajectory $\boldsymbol{\tau}$ is the very output being denoised by the planner.

Progressive Foresight Guidance resolves this circularity by phasing two surrogate intents across diffusion timesteps $r = s / (S - 1) \in [0, 1]$. At high noise levels ($r < \nu = 0.3$), Tweedie reconstruction error is amplified by $\sqrt{\frac{1 - \bar{\alpha}_s}{\bar{\alpha}_s}}$, making sample estimates erratic; hence, PFG relies on the noise-free kinematic rollout $\boldsymbol{\tau}^{\text{kin}}$ to anchor trajectory direction. At low noise levels ($r > \rho = 0.7$), sample tokens crystallize, and the self-consistent Tweedie estimate $\boldsymbol{\tau}^{\text{tw}} = \text{cumsum}\left(\frac{\mathbf{a}_s - \sqrt{1 - \bar{\alpha}_s}\hat{\boldsymbol{\epsilon}}_\varnothing}{\sqrt{\bar{\alpha}_s}}\right)$ becomes highly reliable, dominating fine-grained planning refinement.

The combined noise estimate is composed via dual CFG guidance terms:
$$
\hat{\boldsymbol{\epsilon}} = \hat{\boldsymbol{\epsilon}}_\varnothing + w_{\text{kin}}(r)\left(\hat{\boldsymbol{\epsilon}}_{\text{kin}} - \hat{\boldsymbol{\epsilon}}_\varnothing\right) + w_{\text{tw}}(r)\left(\hat{\boldsymbol{\epsilon}}_{\text{tw}} - \hat{\boldsymbol{\epsilon}}_\varnothing\right)
$$
Cosine envelope functions ensure that $w_{\text{kin}}(r)$ decays from 1.5 to 0 while $w_{\text{tw}}(r)$ ramps from 0 to 2.5, achieving a smooth handover over $[0.3, 0.7]$ from inertial guidance to self-consistent foresight.

### A Worked Example
Consider an unprotected left-turn intersection scenario with oncoming traffic:
1. **Training Pass**: The shared BEV encoder processes front and rear panoramic camera streams into scene latent $\mathbf{Z}_t$. The conditioning dropout selects the expert ground-truth turn $\boldsymbol{\tau}^{\text{gt}}$ with $p=0.4$, generating predicted future latent $\hat{\mathbf{Z}}_{t+T}$. The adapter cross-attends to the actual future observation $t+1.5$s ahead, retrieving real vehicle clearance. At epoch 90 ($e > e_0$), LatentAlign sets $\alpha(e)=0.12$, feeding a condition predominantly composed of the self-predicted forecast into the diffusion transformer. The denoiser predicts Gaussian perturbation $\hat{\boldsymbol{\epsilon}}$ under joint scene and foresight conditioning.
2. **Inference Execution**: At test time, $\mathbf{Z}_t$, unconditional latent $\mathbf{Z}_\varnothing^+$, and kinematic latent $\mathbf{Z}_{\text{kin}}^+$ are computed once. Denoising begins from Gaussian noise at step $S$. For the first 30% of steps, $w_{\text{kin}}$ steers 100 noisy trajectories along the vehicle's initial turning radius. Mid-way through denoising, Tweedie estimates $\boldsymbol{\tau}^{\text{tw}}$ stabilize, activating $\mathbf{Z}_{\text{tw}}^+$ to adapt to oncoming vehicle trajectories and lane boundaries. Finally, 100 refined collision-free trajectories are output, from which the GTRS-Dense scorer selects the globally optimal candidate.

### Loss & Training
The overall training objective combines trajectory diffusion denoising loss and auxiliary BEV semantic occupancy loss:
$$
\mathcal{L} = \lambda_{\text{plan}} \mathcal{L}_{\text{plan}} + \lambda_{\text{bev}} \mathcal{L}_{\text{BEV}}, \quad \lambda_{\text{plan}} = \lambda_{\text{bev}} = 10
$$
where $\mathcal{L}_{\text{plan}} = \mathbb{E}_{s, \boldsymbol{\epsilon}, \mathbf{a}_0} \|\boldsymbol{\epsilon} - \epsilon_\theta(\mathbf{a}_s, s, \mathbf{C}_{\text{scene}}, \tilde{\mathbf{Z}}_{t+T}^c)\|_2^2$ supervises the 5-layer Diffusion Transformer head, and $\mathcal{L}_{\text{BEV}}$ enforces 7-class cross-entropy on upsampled BEV tokens to prevent latent collapse and preserve metric geometric grounding.

The model is trained on 8 NVIDIA RTX 5090 GPUs for 100 epochs using Adam with learning rate $10^{-4}$, mixed precision bf16, and gradient clipping at 1.0.

## Key Experimental Results

### Main Results
DriveFuture is evaluated across the NAVSIM-v2 navhard, NAVSIM-v2 navtest, and NAVSIM-v1 navtest benchmarks. NAVSIM-v2 navhard is the most rigorous split, evaluating models across original observations (Stage 1) and synthesized future observations around the Stage-1 endpoint (Stage 2), with final EPDMS computed as their product ($s_1 \cdot s_2$).

| Method | Category | Backbone | Stage 1 EPDMS | Stage 2 EPDMS | Final EPDMS (%) |
|---|---|---|---|---|---|
| TransFuser [39] | End-to-End (E2E) | ResNet-34 | 23.1 | 75.9 | 23.1 |
| DiffusionDrive [8] | End-to-End (E2E) | ResNet-34 | 24.2 | 71.2 | 24.2 |
| GuideFlow [11] | End-to-End (E2E) | ResNet-34 | 27.1 | 44.5 | 27.1 |
| Senna-E2E [53] | End-to-End (E2E) | ResNet-50 | 27.2 | 65.8 | 27.2 |
| DriveSuprim [54] | End-to-End (E2E) | V2-99 | 42.1 | 56.1 | 42.1 |
| ZTRS [55] | End-to-End (E2E) | V2-99 | 48.1 | 66.1 | 48.1 |
| GTRS-E [49] | End-to-End (E2E) | V2-99+EVA-ViT-L | 49.4 | 56.8 | 49.4 |
| SimScale [56] | End-to-End (E2E) | V2-99 | 53.2 | 43.2 | 53.2 |
| DrivoR [57] | End-to-End (E2E) | ViT-S | 54.6 | 44.7 | 54.6 |
| DiffVLA [59] | Vision-Language-Action (VLA) | V2-99+ViT-L | 45.0 | 80.4 | 45.0 |
| SpanVLA [58] | Vision-Language-Action (VLA) | Qwen2.5-VL-3B | 40.1 | 67.4 | 40.1 |
| MindDrive [14] | World Model (WM) | ResNet-34 | 30.9 | 71.0 | 30.9 |
| World4Drive [18] | World Model (WM) | ResNet-34 | 34.9 | 62.8 | 34.9 |
| **DriveFuture (Ours)** | **World Model (WM)** | **V2-99** | **99.8** | **55.5** | **55.5** |

Across standard test splits, DriveFuture establishes new state-of-the-art benchmarks:

| Benchmark & Metric | Ours (DriveFuture) | Previous SOTA | Margin |
|---|---|---|---|
| NAVSIM-v2 navtest (Corrected EPDMS) | **89.9** | Latent-WAM (89.3) / DiffusionDriveV2 (87.5) | +0.6 / +2.4 |
| NAVSIM-v2 navtest (Legacy EPDMS*) | **86.4** | DiffusionDriveV2 (85.5) / DriveSuprim (83.1) | +0.9 / +3.3 |
| NAVSIM-v1 navtest (PDMS) | **90.7** | GoalFlow (90.3) / DriveSuprim (89.9) / DriveLaW (89.1) | +0.4 / +0.8 / +1.6 |
| NAVSIM-v1 No-at-fault Collision (NC) | **98.8%** | LAW (96.4%) / World4Drive (97.4%) | Significant collision reduction |
| NAVSIM-v1 Drivable Area Compliance (DAC) | **99.1%** | LAW (95.4%) / TransFuser (92.8%) | Robust boundary keeping |

### Ablation Study
Table 4 evaluates future supervision targets and PFG heuristic guidance strategies on NAVSIM-v2 navhard (without GTRS-Dense scorer):

| Future Frames (FF) | Implicit Cross-Attn (Impl) | Explicit MSE Loss (MSE) | Kinematic Guidance (KS) | GT Trajectory Intent (GT) | EPDMS (%) | NC (%) | DAC (%) | TTC (%) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ✗ | ✗ | ✗ | ✗ | ✗ | 30.9 | 81.8 | 72.6 | 79.7 |
| ✓ | ✗ | ✓ | ✓ | ✓ | 32.1 | 81.7 | 77.0 | 78.4 |
| ✓ | ✓ | ✗ | ✗ | ✗ | 32.0 | 81.1 | 75.2 | 78.1 |
| **✓** | **✓** | **✗** | **✓** | **✓** | **34.6** | **82.3** | **78.8** | **79.6** |

Table 5 provides hyper-parameter sensitivity analysis on navhard:

| Future Horizon $t_f$ (s) | EPDMS (%) | Query Size $q_s$ | EPDMS (%) | Annealing Inflection $e_0$ | EPDMS (%) |
|---|---|---|---|---|---|
| 0.5s | 30.2 | 4 | 28.2 | 0.75 | 29.2 |
| 1.0s | 31.2 | **16 (default)** | **34.6** | **0.83 (default)** | **34.6** |
| **1.5s (default)** | **34.6** | 64 | 33.7 | 0.95 | 28.9 |

### Key Findings
- **Implicit Condition Outperforms Feature MSE**: Cross-attention grounding yields 34.6% EPDMS compared to 32.1% under explicit feature MSE regression (+2.5%), demonstrating that world models should provide planning affordances rather than pixel-level or dense feature reconstructions.
- **PFG Dual-Source Guidance is Critical**: Disabling kinematic and Tweedie guidance causes a drop from 34.6% to 32.0%, severely degrading Stage-2 DAC and TTC in interactive rollouts.
- **Balanced Bottleneck and Horizon**: A 1.5s future horizon and 16 query tokens strike an optimal balance between capturing actionable future scene dynamics and preventing overfitting to visual noise.

## Highlights & Insights
- **Inverting the World Model Causal Flow**: Instead of using world models purely as downstream simulation tools, DriveFuture routes future latent states back to condition current trajectory diffusion, turning passive prediction into active foresight.
- **Elegant Resolution of Intent Circularity**: Progressive Foresight Guidance maps diffusion signal-to-noise ratio to a smooth transition between physics-based kinematics and self-consistent Tweedie estimates.
- **Compact and Deployable Design**: Operating with just 16 latent tokens and a 4-layer Transformer decoder, DriveFuture avoids the multi-gigabyte footprints and latency bottlenecks of video generation models.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: Trajectory generation relies on predicted future latents at inference time, meaning severe prediction errors under out-of-distribution long-tail cases could misguide the planner. Furthermore, the model currently focuses on near-future horizons (~1.5s).
- **Identified Weaknesses**: Final deployment benefits from the GTRS-Dense scorer; while the un-scored model achieves competitive 34.6 EPDMS, proposal scoring introduces extra inference compute.
- **Improvement Directions**: Integrating uncertainty-aware latent predictions (e.g., ensemble or variance heads) to fall back to conservative reactive policies when future uncertainty is elevated.

## Related Work & Insights
- **vs World4Drive [18]**: World4Drive incorporates intention-aware latent world modeling but optimizes future states as auxiliary prediction objectives, reaching 34.9 EPDMS on NAVSIM-v2 navhard; DriveFuture conditions planning directly on future latents, improving score to 55.5 EPDMS (+59.0% relative gain).
- **vs DiffusionDrive [8] / GuideFlow [11]**: Generative planners denoise trajectories conditioned solely on present observations; DriveFuture equips the denoiser with an explicit future latent branch, grounding trajectories in causal environmental evolution.
- **vs Latent-WAM [63] / DriveWorld-VLA [20]**: Unlike large multi-modal or discrete action models, DriveFuture utilizes compact BEV tokens and a 5-layer DiT head, outperforming both on NAVSIM-v2 navtest (89.9 vs 89.3 / 86.8).

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Inverts the standard world-modeling paradigm by conditioning trajectory diffusion on future latents, coupled with the PFG sampler.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across NAVSIM-v1 and NAVSIM-v2 splits, featuring thorough ablation and stage-wise analysis.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear conceptual motivation, rigorous mathematical derivations, and structured presentation.
- Value: ⭐⭐⭐⭐⭐ Ranked 1st on NAVSIM-v2 navhard, providing a practical blueprint for integrating world models into end-to-end autonomous driving.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICCV 2025\] World4Drive: End-to-End Autonomous Driving via Intention-aware Physical Latent World Model](../../ICCV2025/autonomous_driving/world4drive_end-to-end_autonomous_driving_via_intention-aware_physical_latent_wo.md)
- [\[ICML 2026\] CoIRL-AD: Collaborative-Competitive Imitation-Reinforcement Learning in Latent World Models for Autonomous Driving](../../ICML2026/autonomous_driving/coirl-ad_collaborative-competitive_imitation-reinforcement_learning_in_latent_wo.md)
- [\[ICLR 2026\] DriveVLA-W0: World Models Amplify Data Scaling Law in Autonomous Driving](../../ICLR2026/autonomous_driving/drivevla-w0_world_models_amplify_data_scaling_law_in_autonomous_driving.md)
- [\[ECCV 2026\] LiSTAR: Ray-Centric World Models for 4D LiDAR Sequences in Autonomous Driving](https://en.papernotes.org/ECCV2026/autonomous_driving/listar_ray-centric_world_models_for_4d_lidar_sequences_in_autonomous_driving/)
- [\[CVPR 2026\] DLWM: Dual Latent World Models enable Holistic Gaussian-centric Pre-training in Autonomous Driving](../../CVPR2026/autonomous_driving/dlwm_dual_latent_world_models_enable_holistic_gaussian-centric_pre-training_in_a.md)

</div>

<!-- RELATED:END -->
