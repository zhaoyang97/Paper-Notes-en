---
title: >-
  [Paper Note] GeoWAM: Visual Geometry World Action Models for Autonomous Driving
description: >-
  [ICLR 2027][Autonomous Driving][World Action Model] GeoWAM replaces pixel-space future video generation with dense 3D metric point-map forecasting and inverse-dynamics trajectory decoding, achieving 39.6 EPDMS on navhard and 0.12% zero-shot collision rate on nuScenes.
tags:
  - ICLR 2027
  - Autonomous Driving
  - World Action Model
  - Visual Geometry
  - End-to-End Planning
date: 2026-12-19
content_hash: beca9cb3b9fb6ea0
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/autonomous_driving/geowam_visual_geometry_world_action_models_for_autonomous_driving/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/autonomous_driving/geowam_visual_geometry_world_action_models_for_autonomous_driving/) for clean math rendering, diagrams, and cross-venue search.

# GeoWAM: Visual Geometry World Action Models for Autonomous Driving

**Conference**: ICLR 2027  
**arXiv**: [2608.23486](https://arxiv.org/abs/2608.23486)  
**OpenReview**: [https://openreview.net/forum?id=gIBoM6mOIQ](https://openreview.net/forum?id=gIBoM6mOIQ)  
**Paper**: [Project Page](https://yiren-lu.com/project_pages/geowam/)  
**Area**: Autonomous Driving  
**Keywords**: World Action Models, Visual Geometry, End-to-End Planning, Future Point-Map Forecasting, Geometry Pretraining  
**Web**: [https://en.papernotes.org/ICLR2027/autonomous_driving/geowam_visual_geometry_world_action_models_for_autonomous_driving/](https://en.papernotes.org/ICLR2027/autonomous_driving/geowam_visual_geometry_world_action_models_for_autonomous_driving/)  

## TL;DR
GeoWAM shifts autonomous driving world action models from pixel space to explicit 3D metric point maps, pretraining on unlabeled multiview driving videos to forecast future scene geometry and conditioning an inverse-dynamics-like action head on the predicted dynamics to achieve 39.6 EPDMS on navhard and a 0.12% zero-shot collision rate on nuScenes.

## Background & Motivation
Recent end-to-end autonomous driving systems increasingly build on pretrained foundation models to anticipate scene evolution and plan safe maneuvers. Vision-Language-Action (VLA) models such as EMMA, DriveVLM, and OpenDriveVLA transfer high-level semantic reasoning to trajectory prediction, yet their action-centric objectives leave future scene dynamics implicit inside the policy representation. World action models (WAMs)—including VaVAM, Epona, DriveVLA-W0, PWM, DriveLaW, and EponaV2—address this by coupling future-state forecasting with trajectory generation, but almost all inherit pixel-space representations from video generation backbones and model driving dynamics through future RGB frame prediction.

The central tension is that pixels provide only an indirect, entangled representation of driving dynamics: 3D geometry and rigid or non-rigid motion are mixed with appearance, texture, and illumination, forcing the planner to recover 3D spatial transformations from 2D image predictions. Occupancy-based world models such as OccWorld operate in 3D, yet they rely on expensive ground-truth 3D occupancy annotations that prevent scaling across raw driving videos. Meanwhile, feed-forward visual geometry foundation models (DUSt3R, VGGT, DVGT, and DVGT-2) have demonstrated scalable metric point-map reconstruction, but they primarily reconstruct observed frames rather than forecasting future 3D scene evolution for downstream planning.

Because autonomous driving trajectories live natively in the ego 3D coordinate frame, point-based metric geometry offers a state space directly aligned with motion planning while remaining invariant to appearance shifts. **Core idea: replace future video generation with future dense 3D metric point-map forecasting as a data-scalable geometry pretraining objective, then infer future ego trajectories via an inverse-dynamics-like action branch conditioned on the predicted future geometry through a stop-gradient boundary.**

## Method

### Overall Architecture
GeoWAM follows a two-stage training pipeline with a one-way geometric conditioning pathway from historical multiview observations to future 3D geometry and ego trajectories. In Stage 1 (visual geometry world model pretraining), the model encodes historical multiview image sequences into a multi-level geometric memory and learns to forecast dense future 3D metric point maps and future geometric features over $F$ steps without trajectory labels. In Stage 2 (world action model finetuning), a geometry-conditioned action branch is attached and jointly trained with the forecasting objectives so that future ego tokens and trajectories are inferred from both historical memory and predicted future geometry.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Historical Multiview Images<br/>K frames × V cameras"] --> B["Multi-Level Historical Geometry Memory<br/>DVGT-2 geometry & ego tokens"]
    B --> C["Future Geometry Decoding & Dual Supervision<br/>Causal temporal self-attn + memory cross-attn"]
    C -->|Dense point-map head| D["Future 3D Point Maps & Confidence<br/>(MoGe-2 pseudo-GT supervision)"]
    C -->|Future geometry latent + stop-grad| E["Inverse-Dynamics Action Branch<br/>Future ego-token decoding & causal trajectory head"]
    B --> E
    E --> F["Predicted Future Ego Trajectory"]
```

### Key Designs

**1. Multi-Level Historical Geometry Memory: Encoding Spatial Structure and Ego-Motion Context Together**

To avoid inferring 3D transformations from raw pixels, GeoWAM encodes a $K$-frame, $V$-view historical image sequence using DVGT-2 as the visual geometry backbone and retains representations across $L$ feature levels. At every historical time step and feature level, the encoder produces two complementary token streams per camera view: geometry tokens capturing dense 3D scene structure, and ego tokens capturing ego-motion context.

Concatenating the geometry and ego tokens along the token dimension across all historical steps and selected levels yields a multi-level historical geometry memory $\mathcal{Z}_t$. Retaining multiple levels preserves fine spatial details needed for dense point-map decoding alongside deeper motion context needed for planning, giving both the world-modeling branch and the action branch a shared 3D-grounded representation.

**2. Future Geometry Decoding & Dual Supervision: Scalable 3D Dynamics Pretraining Without Trajectory Labels**

Rather than predicting future pixels, the future-geometry branch forecasts the next $F$ steps from a learned query seed replicated across future time steps, camera views, and 2D spatial locations, augmented with learned temporal, view, and 2D positional embeddings. Inside each decoder layer, these queries first apply causal temporal self-attention so each spatial location evolves sequentially across the $F$ future steps, and then cross-attend to the projected historical memory $\mathcal{Z}_t$ to retrieve past scene context. Level-specific linear projections map the resulting future geometry latents $\hat{\mathcal{U}}_{t+1:t+F}$ back to multi-level future features $\hat{\mathbf{X}}_{t+k}^{\ell}$, which a shared geometry head decodes into per-pixel 3D metric point maps (in the ego coordinate frame at time $t+k$) and confidence maps.

Supervision requires only multiview video sequences, enabling large-scale pretraining without ground-truth trajectories or 3D occupancy labels. First, a target branch feeds the ground-truth future images through the same geometry encoder to obtain target geometry tokens, supervising the predicted future features via a stop-gradient cosine distance loss. Second, dense metric point maps and validity masks generated by MoGe-2 supervise both the predicted future point maps and the encoded current frame through Euclidean regression, confidence-aware regression, and multi-scale surface-normal consistency; supervising the current frame anchors the encoder so its geometric grounding does not drift while learning to forecast.

$$\mathcal{L}_{\mathrm{feat}} = \frac{1}{FL}\sum_{k=1}^{F}\sum_{\ell=1}^{L}\left(1 - \cos\!\left(\hat{\mathbf{X}}_{t+k}^{\ell}, \operatorname{sg}\!\left(\bar{\mathbf{X}}_{t+k}^{\ell}\right)\right)\right)$$

**3. Inverse-Dynamics Action Branch: Inferring Ego Trajectories From Predicted Future Geometry**

Once the world model can forecast how 3D scene geometry evolves, Stage 2 introduces a future pose decoder (sharing the same block design as the geometry decoder) and a trajectory regression head. Following an inverse-dynamics-like pathway, the model constructs future ego queries from per-slot learned ego seeds plus temporal and view embeddings, updates them with causal temporal self-attention, and cross-attends to both the historical memory $\mathcal{Z}_t$ and the predicted future geometry latents $\hat{\mathcal{U}}_{t+1:t+F}$:

$$\hat{\mathbf{E}}_{t+1:t+F} = \mathcal{D}_{\eta}^{\mathrm{ego}}\!\left(\mathbf{Q}^{\mathrm{ego}}, \mathcal{Z}_t, \operatorname{sg}\!\left(\hat{\mathcal{U}}_{t+1:t+F}\right)\right)$$

Placing a stop-gradient operator on the predicted future geometry is critical: it prevents trajectory supervision from corrupting the pretrained geometric forecasting representations while enforcing a clean one-way flow from predicted 3D scene evolution to ego action. Finally, the deepest-level historical ego tokens and predicted future ego tokens are concatenated along time and refined by a causal temporal transformer, after which a learned trajectory query cross-attends to the refined sequence and regresses the future ego trajectory.

### Loss & Training
Stage 1 geometry pretraining uses multiview image sequences from NAVSIM `navtrain` and the NVIDIA PhysicalAI-Autonomous-Vehicles (PAI) training set (scaled up to all 832 hours) without trajectory annotations, minimizing:

$$\mathcal{L}_{\mathrm{pre}} = \mathcal{L}_{\mathrm{feat}} + \mathcal{L}_{\mathrm{point}}^{\mathrm{future}} + \mathcal{L}_{\mathrm{point}}^{\mathrm{current}}$$

where each point-map loss combines Euclidean regression, confidence-aware regression, and multi-scale normal consistency ($\mathcal{L}_{\mathrm{point}} = \mathcal{L}_{\mathrm{reg}} + \mathcal{L}_{\mathrm{conf}} + \mathcal{L}_{\mathrm{normal}}$). Stage 2 planning finetuning runs on NAVSIM `navtrain`, retaining $\mathcal{L}_{\mathrm{pre}}$ while adding an $\ell_1$ trajectory regression loss $\mathcal{L}_{\mathrm{traj}}$ and an auxiliary $\ell_1$ relative historical pose loss $\mathcal{L}_{\mathrm{pose}}$, without any PDMS-score supervision or reinforcement learning:

$$\mathcal{L}_{\mathrm{plan}} = \mathcal{L}_{\mathrm{pre}} + \lambda_{\mathrm{traj}}\mathcal{L}_{\mathrm{traj}} + \lambda_{\mathrm{pose}}\mathcal{L}_{\mathrm{pose}}$$

GeoWAM contains 1.9B parameters—substantially fewer than DriveVLA-W0 and EponaV2—and forecasts $F=8$ future frames at 2 Hz by default to match the 4 s planning horizon.

## Key Experimental Results

### Main Results

**Table 1: Summary across zero-shot future geometry prediction (nuScenes), NAVSIM v2 planning (`navtest` open-loop and `navhard` two-stage pseudo-closed-loop), and nuScenes zero-shot planning**

| Benchmark / Task | Metric | GeoWAM (w/o PAI) | GeoWAM (w/ PAI) | Representative Baselines | Note |
|------|------|------|------|------|------|
| nuScenes Future Geometry (Zero-shot) | Mean Abs Rel ↓ / $\delta<1.25$ ↑ | 0.208 / 0.789 | **0.202** / **0.802** | Epona+DVGT: 0.274 / 0.655<br/>VGGT-World: 0.325 / 0.544 | Outperforms all video-reconstructed and geometry WMs at every horizon (1–4 s) |
| NAVSIM v2 `navtest` (Open-loop) | EPDMS ↑ | 90.2 | **90.7** | DVGT-2: 89.6<br/>EponaV2: 88.9 / DriveLaW: 88.6 | Sets new SOTA even without PAI pretraining; +0.5 further gain with PAI |
| NAVSIM v2 `navhard` (Pseudo-closed-loop) | Comb. EPDMS ↑ | 36.6 | **39.6** | RAP-DINO†: 36.9 / EponaV2†: 36.1<br/>LTFv6: 31.9 / DVGT-2: 31.7 | Beats all non-PDMS baselines and surpasses all PDMS/RL-supervised baselines† |
| nuScenes Zero-shot Planning (navtrain only) | Avg. L2 (m) ↓ / Collision (%) ↓ | 1.28 / 0.24% | **0.89** / **0.12%** | DriveVLA-W0 (zero-shot): 1.43 / 0.77%<br/>UniAD (finetuned): 1.03 / 0.31%<br/>GenAD (finetuned): 0.91 / 0.43% | Zero-shot GeoWAM beats every nuScenes-finetuned baseline on both L2 and collision |

**Table 2: Scaling unlabeled geometry pretraining data (PhysicalAI 0–832 hours, fixed 1.9B parameters and trajectory labels)**

| PAI Data (hours) | navhard S1 ↑ | navhard S2 ↑ | navhard Comb. ↑ | nuScenes Avg. L2 (m) ↓ | nuScenes Avg. Collision (%) ↓ |
|------|------|------|------|------|------|
| 0 | 80.7 | 43.5 | 36.6 | 1.28 | 0.24 |
| 100 | 81.3 | 45.5 | 37.8 | 0.92 | 0.19 |
| 496 | 81.2 | 45.8 | 38.2 | **0.86** | 0.16 |
| 832 | **83.1** | **46.7** | **39.6** | 0.89 | **0.12** |

### Ablation Study

**Table 3: Component ablation (current geometry, future geometry, PAI pretraining) and forecast horizon $F$ ablation (horizon study without PAI pretraining)**

| Config | navtest EPDMS ↑ | navhard EPDMS ↑ | Note |
|------|------|------|------|
| Full model (Current + Future Geometry + PAI) | **90.7** | **39.6** | Best performance across both open-loop and pseudo-closed-loop |
| w/o PAI Pretraining ($F=8$, 4 s) | 90.2 | 36.6 | Removing PAI pretraining drops navhard by 3.0 points |
| w/o Future Geometry (Current geometry only) | 89.2 | 31.7 | Removing future geometry drops navhard by 4.9 points |
| Forecast horizon $F=2$ (1 s) | 89.2 | 30.7 | 1 s horizon yields no gain; underperforms w/o Future Geometry on navhard |
| Forecast horizon $F=4$ (2 s) | 89.5 | 32.2 | +1.5 on navhard over $F=2$ |
| Forecast horizon $F=6$ (3 s) | 89.9 | 34.3 | +2.1 on navhard over $F=4$ |
| Forecast horizon $F=8$ (4 s) | 90.2 | 36.6 | Matches 4 s planning horizon; +2.3 further gain on navhard |

### Key Findings
- **Future geometry forecasting drives the largest gain, especially under closed-loop error compounding**: Keeping only current-frame geometry supervision yields 31.7 on `navhard`, whereas adding future-geometry forecasting jumps to 36.6 (+4.9) and PAI pretraining raises it to 39.6 (+3.0, +8.2% relative). Explicit future 3D dynamics matter most when early planning errors alter subsequent observations.
- **Forecast horizon must align with the planning horizon**: Extending the 2 Hz forecast from $F=2$ (1 s) to $F=8$ (4 s) produces accelerating per-step gains on `navhard` (+1.5, +2.1, +2.3), while forecasting only 1 s ahead actually degrades `navhard` below the no-future baseline (30.7 vs. 31.7), confirming the improvement comes from long-horizon dynamic exposure rather than extra decoder capacity.
- **Unlabeled geometry pretraining yields a clean safety scaling law**: Scaling PhysicalAI pretraining from 0 to 832 hours with no extra trajectory supervision or parameters monotonically halves the zero-shot nuScenes collision rate from 0.24% to 0.12% (with 3 s collision dropping from 0.60% to 0.23%).
- **Future geometry exposes ego motion far more directly than predicted video**: Qualitative ego-motion recovery in Section 4.7 shows that rigid Kabsch alignment over GeoWAM's predicted 3D point maps closely tracks ground-truth ego trajectories, whereas recovering motion from PWM's generated RGB frames via epipolar geometry or VGGT suffers substantially larger drift.

## Highlights & Insights
- **Label-free 3D world-model scaling via monocular metric pseudo-labels and feature distillation**: Combining MoGe-2 dense point-map/normal targets with stop-gradient future feature supervision from the shared encoder frees 3D world modeling from costly occupancy or LiDAR labels, unlocking video-scale pretraining in metric 3D space.
- **Stop-gradient inverse-dynamics coupling**: Blocking trajectory gradients from flowing back into the future-geometry latents protects pretrained 3D forecasting fidelity from single-dataset trajectory overfitting while preserving a clean geometry-to-action causal interface; this pattern transfers directly to 3D embodied manipulation WAMs.
- **Cross-dataset zero-shot transfer grounded in geometric invariance**: While appearance and lighting shift heavily across cities and camera rigs, 3D metric structure remains invariant, enabling a planner finetuned solely on NAVSIM to beat all nuScenes-finetuned baselines zero-shot on both L2 error and collision rate.

## Limitations & Future Work
- **Long-horizon degradation and deterministic unimodal forecasting**: In Table 1, PAI pretraining substantially improves 1–3 s geometry accuracy but slightly worsens 4 s Abs Rel (0.276 vs. 0.245); moreover, both the future-geometry decoder and trajectory head are deterministic, which can blur inherently multimodal driving futures such as merges or unprotected turns.
- **Dependence on pseudo-GT accuracy and the DVGT-2 encoder**: Pretraining quality is bounded by MoGe-2's monocular metric accuracy under challenging conditions (nighttime, rain, glare, distant small agents), and robustness to non-standard camera rigs or sensor dropouts beyond DVGT-2's design remains untested.
- **Lack of action-conditioned rollouts and closed-loop RL post-training**: GeoWAM currently performs unconditional future-geometry forecasting followed by one-way inverse-dynamics planning; extending it to action-conditioned counterfactual 3D rollouts for trajectory scoring or combining it with PDMS/RL post-training are promising next steps.

## Related Work & Insights
- **vs Video World Action Models (EponaV2 / DriveLaW / PWM / DriveVLA-W0)**: These methods forecast future RGB frames or video latents and implicitly extract 3D motion for planning; GeoWAM predicts explicit 3D metric point maps with fewer parameters (1.9B) and achieves stronger pseudo-closed-loop (`navhard`) and zero-shot cross-dataset performance.
- **vs Visual Geometry Foundation Models (DVGT-2 / VGGT-World)**: DVGT-2 focuses on current-frame geometric encoding for action modeling without explicit future forecasting (`navhard` 31.7 vs. GeoWAM 39.6), while VGGT-World forecasts autoregressively in feature space without dense metric point-map supervision or planning integration (nuScenes Mean Abs Rel 0.325 vs. GeoWAM 0.202).
- **vs 3D Occupancy World Models (OccWorld / OccNet)**: Occupancy models also forecast in 3D but require ground-truth voxel occupancy supervision; GeoWAM's dense point-map formulation with MoGe-2 pseudo-labels scales to 832 hours of unlabeled driving videos.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Compelling paradigm shift from pixel-space to dense metric point-map world action modeling with clean inverse-dynamics coupling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation spanning future geometry prediction, open-loop `navtest`, pseudo-closed-loop `navhard`, zero-shot nuScenes transfer, 832-hour scaling, horizon ablations, and ego-motion recovery.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, well-scoped notation, and tight alignment between hypotheses, ablations, and qualitative evidence.
- Value: ⭐⭐⭐⭐⭐ Establishes scalable 3D geometry pretraining as a practical, data-efficient, and safer alternative to video world modeling for autonomous driving.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2024\] Neural Volumetric World Models for Autonomous Driving](../../ECCV2024/autonomous_driving/neural_volumetric_world_models_for_autonomous_driving.md)
- [\[ICLR 2027\] Drive3R: Block-wise Streaming Geometric Foundation Models for Autonomous Driving](drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving.md)
- [\[NeurIPS 2026\] DriveDreamer-Policy: A Geometry-Grounded World–Action Model for Unified Generation and Planning](../../NeurIPS2026/autonomous_driving/drivedreamer_policy_a_geometry_grounded_world_action_model_for_unified_generatio.md)
- [\[ICLR 2026\] Discrete Diffusion for Reflective Vision-Language-Action Models in Autonomous Driving](../../ICLR2026/autonomous_driving/discrete_diffusion_for_reflective_vision-language-action_models_in_autonomous_dr.md)
- [\[NeurIPS 2026\] DriveFuture: Future-Aware Latent World Models for Autonomous Driving](../../NeurIPS2026/autonomous_driving/drivefuture_future-aware_latent_world_models_for_autonomous_driving.md)

</div>

<!-- RELATED:END -->
