---
title: >-
  [Paper Note] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation
description: >-
  [ICLR 2027][Robotics & Embodied AI][World Action Model] P3-WAM unifies 3D hand-camera reconstruction, action-conditioned video prediction, and goal-directed planning in one Mixture-of-Transformers video diffusion model via randomized modality visibility, outperforming specialized baselines across four egocentric datasets.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - World Action Model
  - Egocentric Dexterous Manipulation
  - 3D Hand Reconstruction
date: 2026-12-19
content_hash: 7db04d74320811b8
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_/) for clean math rendering, diagrams, and cross-venue search.

# Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation

**Conference**: ICLR 2027  
**arXiv**: [2610.22363](https://arxiv.org/abs/2610.22363)  
**OpenReview**: [https://openreview.net/forum?id=ZuDltyeOOs](https://openreview.net/forum?id=ZuDltyeOOs)  
**Paper**: [Project Page](https://p3-wam.pages.dev/)  
**Area**: Robotics  
**Keywords**: World Action Model, Egocentric Dexterous Manipulation, Mixture of Transformers, 3D Hand Reconstruction, Action-Conditioned Video Prediction  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_/](https://en.papernotes.org/ICLR2027/robotics/perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_/)  

## TL;DR
P3-WAM introduces a unified world action model built on a pretrained video diffusion transformer with a Mixture-of-Transformers action expert and randomized modality visibility training, jointly mastering 3D hand-camera reconstruction (Perceive), action-conditioned video prediction (Predict), and goal-directed planning (Plan) while outperforming specialized baselines across four egocentric manipulation datasets and transferring to a physical dexterous robot.

## Background & Motivation
Egocentric dexterous manipulation requires an embodied agent to answer three tightly coupled questions: what happened in an observed interaction, what will happen under a prescribed action, and what sequence of actions will achieve a desired goal. Yet prior research has progressed along three largely separate tracks: 3D egocentric reconstruction methods (e.g., HaMeR, Dyn-HaMR, HaWoR) recover articulated hand poses and camera trajectories from video; action-conditioned world models (e.g., EgoSim, Hand2World, DreamDojo) roll out future frames given motion inputs; and world action models (e.g., DreamZero, LingBot-VA) jointly generate actions and visual futures for control but rarely integrate explicit 3D interaction reconstruction.

The core tension is that perception, prediction, and planning rely on the same underlying knowledge of hand-object-viewpoint dynamics. Standalone reconstruction models struggle with occlusion, monocular depth ambiguity, missed detections, and left-right hand confusion; standalone video predictors and planners lack structured 3D action grounding, leading to hand-object deformations, identity drift, and accumulated spatial placement errors over long horizons. Closing the loop among all three capabilities within one generative backbone allows them to reinforce each other through shared representations.

To achieve this, the authors build upon the rich visual and motion priors of a pretrained video diffusion transformer (Wan2.2-Fun-A14B-Control), encoding bimanual MANO poses and camera states as compact tokens processed by a dedicated action expert that shares base weights with the video stream. **Core idea: unify Perceive, Predict, and Plan in a single Mixture-of-Transformers (MoT) video-action architecture trained with clip-level and frame-level randomized modality visibility masks, while supporting visual subgoals to anchor long-horizon spatial arrangements.**

## Method

### Overall Architecture
P3-WAM models an egocentric manipulation clip as aligned RGB frames and a 3D action sequence (bimanual MANO hand states plus camera poses relative to the first frame), always conditioned on a text instruction and initial frame, with an optional terminal goal image in Plan mode. Built on Wan2.2-Fun-A14B-Control, the model encodes RGB video and 2D rendered hand skeletons with the frozen Wan2.1 VAE, injects relative camera geometry via per-pixel Plücker ray maps, and compresses 3D hand and camera observations into three compact tokens per frame via a frozen action autoencoder for bidirectional joint attention inside an MoT backbone. During training, randomized modality visibility masks dynamically switch between full-clip and temporally mixed Perceive, Predict, and Plan patterns; at inference time, Perceive predicts the entire 3D trajectory in one forward pass, Predict and Plan run 50-step flow-matching denoising (retaining the final-step action trajectory in Plan), and long-horizon tasks chain planning windows using image-generated visual subgoals.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Initial Frame + Text + Optional Goal<br/>& Observed Video / 3D Actions"] --> VIS["Randomized Modality Visibility Masking<br/>Clip-Level & Per-Frame Perceive / Predict / Plan"]
    VIS --> CTRL["Dual-Path Action Conditioning<br/>2D Hand Skeletons + Plücker Camera Rays<br/>+ Frozen Action Codec Tokens"]
    CTRL --> MOT["Shared-Base Mixture of Transformers<br/>RGB Expert + LoRA Action Expert Joint Attention"]
    MOT -->|Iterative Flow-Matching Denoising| VOUT["Future RGB Video<br/>Wan2.1 VAE Decoder"]
    MOT -->|Single-Pass Query Prediction| AOUT["3D Bimanual MANO & Camera Trajectory<br/>Action Decoder & Differentiable MANO"]
    AOUT -->|Optional Visual Subgoal Windows| ROB["Long-Horizon Planning & Robot Retargeting"]
```

### Key Designs

**1. Randomized Modality Visibility Masking: unifying Perceive, Predict, and Plan through one input interface**

Rather than maintaining separate networks or task-specific heads, P3-WAM defines a per-latent-frame visibility triplet over video, hands, and camera corresponding to Perceive `(1, 0, 0)`, Predict `(0, 1, 1)`, and Plan `(0, 0, 0)`, sampled with expected probabilities 0.2, 0.5, and 0.3 respectively. Half of the training clips sample a single mode for the entire sequence to match full-task evaluation, while the other half sample modes independently at every latent frame, exposing the model to partially observed, temporally mixed interactions.

Observed RGB latents (always including the initial frame and any supplied goal image) remain clean with a zero-noise timestep embedding, whereas unobserved video latents receive flow-matching noise and supervision. Because the action branch predicts trajectories directly rather than via iterative denoising, withheld actions are replaced by learned query embeddings carrying role (camera, left hand, right hand) and frame encodings, and the same visibility masks gate the spatial control pathways. This formulation routes both video flow-matching gradients and 3D action supervision gradients through shared transformer weights.

**2. Dual-Path Action Conditioning: pairing spatially aligned controls with compact 3D action tokens**

Compact latent vectors alone struggle to align fine finger geometry and camera perspective to high-resolution image patches, while rendered 2D controls alone omit exact metric 3D structure and bidirectional action readout. P3-WAM therefore feeds observed actions through two complementary pathways. On the spatial control path, aligned hand trajectories are rendered as 2D skeleton videos, encoded by the Wan2.1 VAE, and concatenated with noisy RGB latents before patch embedding; meanwhile, camera-to-world poses are expressed in the first frame's coordinate system and converted with camera intrinsics into per-pixel Plücker ray maps, temporally packed and added to patch embeddings through a lightweight convolutional adapter.

On the state token path, a separately pretrained deterministic residual-MLP action autoencoder (width 512, three residual blocks, frozen during joint training) encodes each hand's 21-joint observation via a shared hand encoder and the camera rotation, translation, and field of view via a camera encoder into three 64-dimensional tokens per frame appended to the video token stream. On held-out validation splits across the four datasets, this codec achieves 0.868–2.600 mm camera-space joint error and 0.323–0.882 px image-space error, supplying a nearly lossless 3D representation.

**3. Shared-Base Mixture of Transformers: lightweight LoRA action expert with bidirectional joint attention**

Duplicating a 14B-parameter transformer for the action modality is computationally prohibitive and risks losing pretrained video motion priors, whereas fully sharing all parameters struggles with the distribution gap between pixel latents and 3D geometric states. Within both the high-noise and low-noise diffusion experts of Wan2.2, P3-WAM shares the base self-attention Q/K/V and output projections plus both FFN projections across RGB and action streams, while equipping the action expert with rank $r=128, \alpha=128$ LoRA updates on those six projections and on text cross-attention Q and output projections, along with dedicated normalization and adaptive modulation parameters.

In every transformer block, queries from both modalities attend jointly to concatenated RGB and action keys and values:

$$\operatorname{Attn}(Q_m, K, V) = \operatorname{softmax}\!\left(\frac{Q_m [K_v; K_a]^{\top}}{\sqrt{d}}\right)[V_v; V_a], \quad m \in \{v, a\}$$

Action RoPE uses fractional video-latent timestamps $(t-1)/4$ at the spatial patch grid center so action tokens align temporally with RGB frames. Optimizing both the shared base weights and action-specific LoRA adaptations allows video features to inform 3D hand-camera recovery and structured 3D actions to guide future video synthesis simultaneously.

**4. Single-Pass MANO-Camera Decoding and Visual-Subgoal Long-Horizon Planning**

Unlike the RGB branch, which denoises over 50 steps, the action branch regresses the entire hand and camera trajectory in a single forward pass from the query tokens. For each hand, it predicts global and local rotations, sequence-level shared shape, camera-space wrist root position, and hand-presence probability, then reconstructs 21 camera-space 3D joints through a fixed differentiable MANO layer (while the frozen action decoder also outputs per-joint visibility probabilities for hand-in-frame detection); the camera head outputs relative rotation, translation, and horizontal/vertical field of view. In Plan mode, pairing the final-step action prediction with the generated video yields tight cross-modal agreement (4.79 mm camera-space and 2.31 mm wrist-relative discrepancy on EgoDex when re-perceived).

Because natural language instructions often leave exact object spacing and intermediate layouts ambiguous, P3-WAM locks an optional terminal goal image as an observed end-frame latent. For multi-step long-horizon tasks, an external image generator synthesizes intermediate visual subgoals, and P3-WAM generates consecutive video-and-action planning windows between successive subgoals, preventing the spatial placement drift observed in goal-free autoregressive rollouts.

### Loss & Training
The total training objective combines flow-matching velocity prediction over unobserved video latents with multi-term 3D action supervision across all modes:

$$\mathcal{L} = \mathcal{L}_{\mathrm{video}} + \mathcal{L}_{\mathrm{param}} + \mathcal{L}_{\mathrm{spatial}} + \mathcal{L}_{\mathrm{temporal}} + \mathcal{L}_{\mathrm{presence}} + \mathcal{L}_{\mathrm{camera}}$$

Here $\mathcal{L}_{\mathrm{video}}$ applies weighted flow-matching MSE strictly on unobserved RGB latents. On the action side, $\mathcal{L}_{\mathrm{param}}$ supervises MANO rotations via geodesic distance and shape via smooth $L_1$; $\mathcal{L}_{\mathrm{spatial}}$ supervises 3D camera-space joints and intrinsic-projected 2D image coordinates; $\mathcal{L}_{\mathrm{temporal}}$ supervises multi-scale local articulation changes, wrist displacements, and accelerations; $\mathcal{L}_{\mathrm{presence}}$ applies binary cross-entropy to hand presence; and $\mathcal{L}_{\mathrm{camera}}$ supervises relative camera rotation, translation, and field of view.

The model is trained on EgoDex, EgoLive, and ARCTIC clips (81 frames at 16 fps, $848 \times 480$ resolution, with FoV augmentation) using AdamW (learning rate $10^{-5}$, 200 warmup steps, weight decay 0.01, global batch size 16, EMA 0.999) for roughly 7,200 GPU hours (plus ~110 H100 GPU hours for the action codec). At inference, Perceive uses one zero-noise forward pass; Predict and Plan use 50 denoising steps with high/low-noise expert boundary $\tau=0.9$ and text guidance scales of 6 and 2, respectively.

## Key Experimental Results

### Main Results

**Table 1: Macro-averaged Perceive (presence-aware 3D hand reconstruction) and Predict (action-conditioned video prediction) results across EgoDex, ARCTIC, HOT3D, and EgoLive**

| Task & Metric | Ours (P3-WAM) | Prev. SOTA | Best Baseline | Gain |
|---|---|---|---|---|
| Perceive: MPJPE-p (mm) ↓ | **63.05** | 145.34 | HaMeR | -56.6% |
| Perceive: RR-MPJPE-p (mm) ↓ | **22.54** | 45.25 | Dyn-HaMR | -50.2% |
| Perceive: PA-MPJPE-p (mm) ↓ | **11.79** | 16.75 | HaMeR | -29.6% |
| Perceive: Hand F1 (%) ↑ | **99.16** | 91.78 | HaMeR | +7.38 pt |
| Predict Full-Frame: PSNR (dB) ↑ | **19.020** | 15.927 | Wan2.2-Fun-Control | +3.093 |
| Predict Full-Frame: SSIM ↑ | **0.6547** | 0.5950 | Wan2.2-Fun-Control | +0.0597 |
| Predict Full-Frame: LPIPS ↓ | **0.3891** | 0.4720 | Wan2.2-Fun-Control | -0.0829 |
| Predict Full-Frame: FVD ↓ | **621.73** | 1217.56 | Wan2.2-Fun-Control | -595.83 |
| Predict Hand Region: LPIPS ↓ | **0.4099** | 0.4851 | Wan2.2-Fun-Control | -0.0752 |
| Predict Hand Region: Hand IoU ↑ | **0.6709** | 0.6178 | Wan2.2-Fun-Control | +0.0531 |

**Table 2: Method-blind VLM evaluation of Plan-generated videos (188 videos across 17 task categories, 1–5 scale)**

| Method | Goal Image | Action Process ↑ | Instruction Adherence ↑ | Physical Interaction ↑ | Temporal / Identity ↑ | Goal Transition ↑ |
|---|---|---|---|---|---|---|
| Cosmos 3-Nano | ✓ | 2.279 | 2.703 | 3.190 | 2.852 | 2.080 |
| Cosmos 3-Nano | ✗ | 2.725 | 2.817 | 4.146 | **4.684** | 2.732 |
| Wan2.2 I2V-A14B | ✓ | 2.647 | 2.847 | 3.251 | 2.741 | 2.273 |
| Wan2.2 I2V-A14B | ✗ | 3.120 | 3.119 | 4.119 | 4.406 | 3.178 |
| **P3-WAM (Ours)** | **✓** | **3.591** | **3.739** | **4.350** | 4.651 | **3.841** |

### Ablation Study

**Table 3: Unified vs. single-mode training (matched 5,000 updates and initialization; macro-averaged across 4 datasets and Plan VLM/human ratings)**

| Config | Perceive MPJPE (mm) ↓ | Perceive RR-MPJPE ↓ | Predict PSNR ↑ | Predict FVD ↓ | Plan Action Process (VLM/Human) ↑ | Plan Goal Transition (VLM/Human) ↑ |
|---|---|---|---|---|---|---|
| Single-mode | 113.537 | 30.932 | 17.356 | 1105.95 | 1.88 / 2.23 | 1.98 / 1.72 |
| **Unified training** | **86.898** (-23.5%) | **26.531** (-14.2%) | **18.138** | **1009.84** | **2.89 / 3.12** | **3.29 / 3.55** |

### Key Findings
- **Mutual reinforcement across all three modes**: Under an identical 5,000-step update budget—despite lower direct exposure to any individual complete mode—unified training beats single-mode training across Perceive (-23.46% MPJPE, -14.23% RR-MPJPE), Predict (+0.782 dB PSNR, -96.11 FVD), and Plan (strictly positive 95% bootstrap CIs across all five VLM and human evaluation dimensions).
- **Matched-backbone verification**: To rule out backbone advantages over EgoSim (which uses Wan2.1), retraining P3-WAM on Wan2.1-Fun-Control under EgoSim's setting still yields 18.020 dB mean PSNR and 0.4251 LPIPS versus EgoSim's 15.384 dB and 0.4974, confirming gains come from the unified architecture and conditioning design.
- **Zero-shot domain transfer and robot deployment**: HOT3D is held out from training, yet P3-WAM leads substantially in both Predict (15.912 vs. 12.521 dB PSNR; 761.35 vs. 1458.29 FVD against Wan2.2-Fun-Control) and presence-aware Perceive (132.09 vs. 202.02 mm MPJPE-p; 98.10% vs. 84.78% Hand F1 against HaMeR). Following the Do as I Do paradigm, retargeting Plan-generated human hand trajectories onto a physical dexterous robot successfully executes two real-world manipulation tasks.
- **Action-guidance sensitivity and video-action consistency**: Raising action conditioning scale $\gamma$ from 0 to 1 boosts full-image PSNR from 20.644 to 25.327 dB on EgoDex, while $\gamma=1.5$ slightly improves hand PSNR (+0.175 dB) at a minor full-image trade-off. Re-running Perceive on Plan-generated videos shows only 4.79–4.99 mm camera-space discrepancy against Plan's direct trajectory outputs, confirming tight cross-modal consistency.

## Highlights & Insights
- **Decoupling continuous video diffusion from single-pass action regression**: Rather than diffusing low-dimensional 3D hand and camera states alongside high-dimensional video latents, P3-WAM uses flow matching for video and learned-query single-pass prediction for actions inside the same coupled transformer. This enables one-step Perceive inference while providing clean 3D geometric feedback throughout video denoising.
- **Clip-level plus frame-level randomized visibility masking**: Mixing whole-clip task modes (50%) with per-frame independent mode sampling (50%) teaches the backbone to handle partial observability and temporal infilling, driving the positive transfer observed over single-mode baselines.
- **Visual subgoals as spatial anchors for video-action planners**: Locking image-generated stage targets as clean terminal RGB latents bridges the gap between ambiguous text instructions and precise spatial arrangements, offering a generalizable strategy for multi-stage manipulation planning.

## Limitations & Future Work
- **Monocular global 3D depth ambiguity**: As the authors note, recovering metric global hand translation from monocular RGB remains inherently ambiguous (on unseen HOT3D, unpenalized camera-space MPJPE is 84.54 mm versus HaMeR's 71.22 mm); incorporating depth or tactile sensing could tighten geometric grounding.
- **Open-loop real-robot execution**: Physical robot validation currently covers two open-loop replay demonstrations via scene/object reconstruction and motion retargeting without online closed-loop feedback, leaving robustness to contact perturbations and longer-horizon errors unquantified.
- **Inference latency and external subgoal dependence**: Each planning window requires 50 denoising steps of a 14B dual-expert video model, and multi-stage planning depends on the physical feasibility of externally generated visual subgoals. Few-step distillation or latent-future acceleration (as in Fast-WAM) is a natural next step.

## Related Work & Insights
- **vs HaMeR / Dyn-HaMR (3D Hand Reconstruction)**: Single-frame transformers and SLAM-based optimizers suffer from missed detections and left-right swaps under occlusion; P3-WAM leverages pretrained video priors, full-sequence context, and joint prediction/planning supervision to reach 99.16% visibility F1, though at a much higher compute footprint.
- **vs EgoSim / DreamDojo / Hand2World (Action-Conditioned World Models)**: EgoSim relies on an updatable 3D scene cache, DreamDojo uses latent actions without explicit 3D hand geometry, and Hand2World drifts toward ARCTIC-like backgrounds; P3-WAM's dual-path conditioning (rendered skeletons + Plücker rays + 3D MANO tokens) outperforms all of them on full-frame and hand-region fidelity while adding Perceive and Plan modes.
- **vs DreamZero / Aether (Unified World Action Models)**: DreamZero focuses on robot policy flow matching without egocentric 3D hand reconstruction, while Aether unifies 4D reconstruction and camera planning without articulated bimanual hand dynamics. P3-WAM brings the three-way Perceive-Predict-Plan loop specifically to dexterous egocentric manipulation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly unifies 3D hand-camera perception, action-conditioned prediction, and goal-directed planning via a shared-base MoT architecture and randomized spacetime visibility.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across four datasets (including zero-shot HOT3D), matched-budget ablations, matched-backbone comparisons, human and VLM blind studies, consistency checks, and real-robot deployment.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, transparent architectural and loss specifications, and thorough statistical reporting in the appendices.
- Value: ⭐⭐⭐⭐⭐ Demonstrates strong positive synergy across perception, prediction, and planning, offering a compelling unified foundation for transferring human egocentric video priors to dexterous robotics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Video Prediction Policy 2: Predict Better, Act Better](video_prediction_policy_2_predict_better_act_better.md)
- [\[ICLR 2027\] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models](flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models.md)
- [\[ICLR 2027\] World Action Modeling with Progressive Visual Planning](world_action_modeling_with_progressive_visual_planning.md)
- [\[ICLR 2027\] EgoMatrix: Physically Faithful Dexterous Robot Demonstrations from Egocentric Human Videos](egomatrix_physically_faithful_dexterous_robot_demonstrations_from_egocentric_hum.md)
- [\[ICLR 2027\] OpenWAM: An Open, Modular Exploration Towards Systematic World–Action Model Pretraining](openwam_an_open_modular_exploration_towards_systematic_worldaction_model_pretrai.md)

</div>

<!-- RELATED:END -->
