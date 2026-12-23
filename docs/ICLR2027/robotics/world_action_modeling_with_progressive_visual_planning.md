---
title: >-
  [Paper Note] World Action Modeling with Progressive Visual Planning
description: >-
  [ICLR 2027][Robotics & Embodied AI][World Action Model] ProWAM natively predicts an ordered sequence of progress-indexed sparse visual sub-goals inside a video-action MoT and caches single-pass sub-goal KV features for efficient closed-loop control, achieving 85.8% on LIBERO-Plus, 75.7% on randomized RoboTwin, and 70.0% zero-shot real-world success.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - World Action Model
  - Visual Planning
  - Long-Horizon Manipulation
date: 2026-12-19
content_hash: 5125d045b97c9533
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/world_action_modeling_with_progressive_visual_planning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/world_action_modeling_with_progressive_visual_planning/) for clean math rendering, diagrams, and cross-venue search.

# World Action Modeling with Progressive Visual Planning

**Conference**: ICLR 2027  
**arXiv**: [2610.02508](https://arxiv.org/abs/2610.02508)  
**OpenReview**: [https://openreview.net/forum?id=HdtDzNLZoY](https://openreview.net/forum?id=HdtDzNLZoY)  
**Paper**: [Project Page](https://sii-ferenas.github.io/ProWAM-page)  
**Area**: Robotics  
**Keywords**: World Action Model, Progressive Visual Planning, Visual Sub-goals, Long-Horizon Manipulation, Mixture-of-Transformers  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/world_action_modeling_with_progressive_visual_planning/](https://en.papernotes.org/ICLR2027/robotics/world_action_modeling_with_progressive_visual_planning/)  

## TL;DR
This paper introduces ProWAM, a progressive world action model that natively predicts an ordered sequence of sparse visual sub-goals indexed by normalized task progress and reuses single-pass cached sub-goal KV features to guide lightweight action denoising, achieving strong out-of-distribution generalization on LIBERO-Plus (85.8%), randomized RoboTwin (75.7%), and zero-shot real-world manipulation (70.0%).

## Background & Motivation
Vision-language-action (VLA) models inherit semantic knowledge from multimodal pretraining, yet remain heavily reliant on costly robot demonstration datasets. World action models (WAMs) offer a complementary inductive bias by transferring visual-dynamics priors from large-scale video generation models to robotic control, jointly modeling future visual transitions and physical actions to improve data efficiency and out-of-distribution (OOD) generalization.

However, existing WAMs face a sharp trade-off between long-horizon visual guidance and inference efficiency. Full-imagination WAMs (such as DreamZero and mimic-video) generate dense future video rollouts via repeated denoising passes through a large video backbone, providing fine short-term dynamics at prohibitive latency and risk of video artifacts. Zero-imagination WAMs (such as Fast-WAM) skip future frame generation at test time for real-time control, sacrificing explicit visual foresight. Intermediate approaches (such as Image-WAM) predict only a single horizon endpoint frame, indicating where the segment ends without specifying how to progress toward it. Meanwhile, classical hierarchical planners rely on decoupled goal-generation modules or online trajectory search, which increase system complexity and suffer from cascading errors across stages.

ProWAM aims to unify long-horizon visual planning, scalable pretraining on action-free videos, and low-latency closed-loop control inside a single end-to-end WAM. **Core idea: generalize single-frame goal prediction into an ordered sequence of sparse visual sub-goals indexed by normalized relative progress $r \in [0, 1]$, embedded directly into the video expert's latent sequence and coupled to the action expert via asymmetric attention and single-pass KV caching.**

## Method

### Overall Architecture
Built on the pretrained Wan2.2-TI2V-5B flow-matching video backbone, ProWAM adopts a vision-action Mixture-of-Transformers (MoT) architecture pairing a video generation expert $\mathcal{V}$ with a lightweight diffusion-based action expert $\mathcal{A}$. Given a language instruction and the current observation frame, the training pipeline jointly denoises near-term transition video latents, progressive visual sub-goal slots, and low-level action chunks. At closed-loop inference, ProWAM runs the video expert only once per replanning step to compute and cache sparse sub-goal key-value (KV) features, which the action expert reuses across all action-denoising steps without generating dense video rollouts.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Current Observation + Language Instruction"] --> B["Progress-Indexed Sub-goal Parameterization<br/>Sample k targets at r∈(0,1] & append to video latents"]
    B --> C["Progress-Conditioned Modulation<br/>Sinusoidal embedding + MLP adds adaLN offset"]
    C --> D["Asymmetric Vision-Action Coupling<br/>MoT shared attention + structured visibility mask"]
    D -->|Training: joint flow matching| E["Output: Transition Clip + Sub-goals + Action Chunk"]
    D -->|Inference| F["Single-Pass Sub-goal KV Caching<br/>One video forward pass caches sub-goal KVs"]
    F --> G["T-Step Lightweight Action Denoising → Closed-Loop Execution"]
```

### Key Designs

**1. Progress-Indexed Sub-goal Parameterization: anchoring intermediate milestones across variable trajectory lengths**

Predicting only a single final goal frame (Final-Goal Prediction, FGP) specifies the task destination while leaving intermediate manipulation stages unguided, whereas fixed-frame offsets fail to generalize across episodes of varying duration. ProWAM parameterizes intermediate sub-goals with a normalized progress coordinate $r \in [0, 1]$ measured relative to the current observation ($r = 0$, index $\tau_0$) and the trajectory endpoint ($r = 1$, index $\tau_{\mathrm{end}}$). For $k$ monotonically increasing progress levels $0 < r_1 < \dots < r_k \le 1$, the $i$-th sub-goal selects the frame at:

$$\tau(r_i) = \tau_0 + \left\lfloor r_i (\tau_{\mathrm{end}} - \tau_0) \right\rceil, \qquad i = 1, \dots, k$$

Each selected frame is encoded independently by the frozen VAE into a latent slot $\bm{\mathsfit{G}}_i$ and appended directly after the clean reference observation $\bm{\mathsfit{X}}_0$ and near-term transition latents, forming the unified visual sequence $\bm{\mathsfit{Z}} = [\bm{\mathsfit{X}}_0 \,\|\, \bm{\mathsfit{X}}_1, \dots, \bm{\mathsfit{X}}_{f/4-1} \,\|\, \bm{\mathsfit{G}}_1, \dots, \bm{\mathsfit{G}}_k]$. During training, $k$ is sampled uniformly from $\{1, \dots, K_{\max}\}$; at inference, each replanning step dynamically re-anchors the latest observation to $r = 0$, providing consistent multi-stage guidance at any point in task execution.

**2. Progress-Conditioned Modulation: enabling flexible sub-goal schedules with shared weights**

Because sub-goal slots share the same backbone parameters and rotary positional encoding interface as video frames (using zeroed rotary positions referenced to the first frame), sequence index alone cannot communicate the intended temporal horizon of each slot. ProWAM encodes each scalar progress coordinate $r_i \in [0, 1]$ via a sinusoidal embedding and an MLP into an adaptive LayerNorm (adaLN) modulation offset $\Delta_{\mathrm{mod}}(r_i)$, added directly to the standard flow-matching timestep modulation:

$$\text{mod}(\bm{\mathsfit{G}}_i) = \text{mod}(t) + \Delta_{\mathrm{mod}}(r_i)$$

This lightweight modulation ties every latent slot to its exact relative task stage. Combined with variable-$k$ coverage sampling during training, a single trained model supports arbitrary inference-time sub-goal counts (e.g., $k = 1$ to $k = 6$) and near/mid/far progress schedules without architectural changes.

**3. Asymmetric Vision-Action Coupling: preserving generative video priors for action-free pretraining**

Allowing the video expert to attend to action tokens during joint fine-tuning risks distorting its pretrained visual-dynamics representations and prevents leveraging action-free video corpora. ProWAM implements $\mathcal{V}$ and $\mathcal{A}$ as an MoT with shared attention heads governed by three structured visibility rules: sub-goal slots attend bidirectionally to each other and to the current observation ($\bm{\mathsfit{G}} \leftrightarrow \bm{\mathsfit{G}}, \bm{\mathsfit{G}} \to \bm{\mathsfit{X}}_0$) so milestones exchange context rather than being predicted in isolation; transition video frames attend bidirectionally while conditioning on both the current observation and sub-goals ($\bm{\mathsfit{X}} \leftrightarrow \bm{\mathsfit{X}}, \bm{\mathsfit{X}} \to \{\bm{\mathsfit{X}}_0, \bm{\mathsfit{G}}\}$) to align local motion with planned targets; and the visual pathway is strictly blocked from attending to action tokens ($\bm{\mathsfit{X}} \not\to \bm{A}$), whereas action tokens attend bidirectionally and cross-attend to the visual anchor chain $\mathcal{C}(\bm{\mathsfit{Z}}) = \{\bm{\mathsfit{X}}_0\} \cup \{\bm{\mathsfit{G}}_1, \dots, \bm{\mathsfit{G}}_k\}$. This asymmetry grounds low-level control in planned sub-goals while keeping the video expert's forward pathway completely action-independent.

**4. Single-Pass Sub-goal KV Caching: eliminating repeated video-backbone passes at inference**

Synchronously denoising visual latents and action chunks across all $T = 10$ diffusion steps requires invoking the 5B video expert at every step, causing severe latency. The authors observe that downstream action generation does not require photorealistic sub-goal pixels—coarse sub-goal features from a single video-expert evaluation already preserve task-relevant scene structure, object interactions, and spatial transitions. ProWAM therefore decouples the two branches at inference: at each replanning step, $\mathcal{V}$ executes one forward pass to predict sub-goals and cache their KV features, and $\mathcal{A}$ reuses this fixed cache across all $T$ action-denoising steps before refreshing on the next observation. This cuts video-expert evaluations by roughly $10\times$, matching or exceeding full joint denoising in OOD success at a fraction of the compute.

### Loss & Training
ProWAM trains the video and action experts via flow matching with independently sampled timesteps $t, t' \sim \mathcal{U}[0, 1]$ (sub-goals share $t$ with the video branch), minimizing a weighted sum of three velocity-regression MSE losses:

$$\mathcal{L}_{\mathrm{final}} = \lambda_{\mathrm{video}} \mathcal{L}_{\mathrm{video}} + \lambda_{\mathrm{sub}} \mathcal{L}_{\mathrm{sub}} + \lambda_{\mathrm{act}} \mathcal{L}_{\mathrm{act}}$$

All loss weights default to $1.0$. Training follows a two-stage paradigm to exploit action-free videos: in Stage 1 (Video-only Pretraining), the T5 text encoder and VAE remain frozen while the video expert optimizes $\mathcal{L}_{\mathrm{video}} + \mathcal{L}_{\mathrm{sub}}$ on a large-scale robot video mixture of DROID (60%), AgiBot-Beta (30%), and 57 OpenX-Embodiment tasks (10%) rendered as $512 \times 512$ letterboxed multi-view composites with up to $K = 8$ coverage-sampled sub-goals (trained on 128 H100 GPUs for ~79k steps, global batch size 256, lr $1\times 10^{-5}$). For each downstream benchmark, a brief Stage 1 video-only cold-start adapts the visual domain, followed by Stage 2 (Joint Video-Action Fine-tuning) attaching the action DiT and jointly optimizing $\mathcal{L}_{\mathrm{final}}$ with differential learning rates ($1\times 10^{-4}$ for the action head, $5\times 10^{-5}$ for the video expert).

## Key Experimental Results

### Main Results
ProWAM is evaluated across LIBERO / LIBERO-Plus (single-arm zero-shot perturbations), RoboTwin (bimanual manipulation trained on clean demonstrations only and tested under heavy randomization), RoboCasa365 (long-horizon kitchen tasks), and zero-shot real-world Franka FR3 deployment (trained solely on DROID and tested on 4 unseen physical tasks). Average task success rates (SR %) are summarized below:

| Benchmark / Setting | Metric | Ours (ProWAM) | Ours (ProWAM-Base) | Prev. SOTA / Strongest Baseline | Gain |
|---|---|---|---|---|---|
| LIBERO (ID) | SR (%) | 98.8 | 99.2 | 99.2 (Being-H0.7) | Near-saturated parity |
| LIBERO-Plus (OOD Zero-Shot) | SR (%) | **85.8** | 80.3 | 83.1 (Image-WAM) | +2.7 abs. (+3.2%) |
| RoboTwin Clean (ID) | SR (%) | 85.8 | 87.6 | 85.0 (Image-WAM) | +0.8 abs. |
| RoboTwin Random (OOD) | SR (%) | **75.7** | 67.4 | 55.7 (MV-WAM) | +20.0 abs. (+35.9%) |
| RoboCasa365 Overall | SR (%) | 48.1 (Rank 4) | - | 58.1 (Paimon-0) / 46.6 (ABot-M0.6) | Strong gain over prior WAMs |
| RoboCasa365 Composite-Unseen | SR (%) | 18.2 | - | 36.7 (Paimon-0) / 9.0 (WorldDreamer) | Doubles prior WAM baseline |
| Real-World Zero-Shot Franka FR3 (4 tasks) | SR (%) | **70.0** (5B) | - | 55.0 (DreamZero, 14B) / 50.0 ($\pi_{0.5}$, 3B) | +15.0 abs. (+27.3%) |

In addition, on the appendix ABC bimanual `put-bottles-in-bin` closed-loop benchmark (20 worlds, strict 6/6 completion), ProWAM achieves 35.0% strict SR and 4.85/6 mean bottles placed, outperforming the official ABC policy (5.0% SR, 4.10/6).

### Ablation Study
The table below consolidates ablations on KV-cached inference and explicit sub-goal conditioning on LIBERO (Table 12), alongside efficiency, sub-goal count $k$, and progress horizon ablations on RoboTwin (Figure 4 and §4.4):

| Ablation Axis | Config | ID SR (%) | OOD SR (%) | Compute / Latency | Note |
|---|---|---|---|---|---|
| Caching & Sub-goal Conditioning (LIBERO) | ProWAM (Joint-10) | 99.0 | 85.8 | 113.4 TFLOPs | 10-step joint video-action denoising |
| Caching & Sub-goal Conditioning (LIBERO) | ProWAM (KV-3) | 98.8 | 85.6 | 20.6 TFLOPs | 3 video denoising steps then KV cache |
| Caching & Sub-goal Conditioning (LIBERO) | ProWAM (KV-1, default) | 98.8 | **85.8** | **15.1 TFLOPs** | 86.7% less compute, zero OOD drop |
| Caching & Sub-goal Conditioning (LIBERO) | ProWAM-Light (no sub-goals) | 98.6 | 80.3 | 13.8 TFLOPs | Masking sub-goals drops OOD by 5.5 pts |
| Inference Efficiency (RoboTwin, H100) | Naive Joint Denoising | - | 72.4 | 115.5 TFLOPs / 581 ms | 16-step action chunk |
| Inference Efficiency (RoboTwin, H100) | ProWAM KV-Cache (default) | 85.8 | **75.7** | **18.7 TFLOPs / 313 ms** | 84% lower FLOPs, 46% lower latency, +3.3 OOD |
| Sub-goal Count (RoboTwin) | $k = 1$ / $k = 4$ | ~86 | 73.8 / **75.7** | 15.2 / 18.7 TFLOPs | +3.5 TFLOPs from $k=1$ to $4$; $k=4$ peaks |
| Planning Horizon (RoboTwin) | Far ($r \in [0.5, 0.9]$) | ~86 | 68.4 | 18.7 TFLOPs | Distant goals leave wide unguided gaps |
| Planning Horizon (RoboTwin) | Mid ($r \in [0.3, 0.7]$) | ~86 | 70.2 | 18.7 TFLOPs | Moderate intermediate grounding |
| Planning Horizon (RoboTwin) | Near ($r \in [0.1, 0.5]$, default) | ~86 | **75.7** | 18.7 TFLOPs | Tighter visual grounding, +7.3 over Far |

### Key Findings
- **Action-free video pretraining drives OOD robustness**: Comparing ProWAM against ProWAM-Base (no Stage 1 pretraining), in-domain scores are nearly identical (98.8% vs 99.2% on LIBERO; 85.8% vs 87.6% on RoboTwin Clean), but ProWAM gains +5.5 points on LIBERO-Plus and +8.3 points on RoboTwin Random, confirming that sub-goal dynamics learned without action labels transfer strongly to control.
- **Explicit sub-goal conditioning cannot be replaced by implicit backbone features**: Even with the same pretrained video backbone, masking sub-goal tokens (ProWAM-Light) reduces LIBERO-Plus OOD SR from 85.8% to 80.3% while saving only 1.3 TFLOPs. On RoboTwin, even $k = 1$ (15.2 TFLOPs) reaches 73.8% OOD SR, far surpassing zero-imagination Fast-WAM (6.3% at 13.2 TFLOPs).
- **Near-horizon sub-goals outperform distant targets**: Shifting the schedule from Far to Near yields a monotonic +7.3-point OOD gain on RoboTwin while ID stays near 86%, showing that closer visual milestones provide tighter geometric anchoring for chunk-level control.
- **Control tolerates coarse textures but remains sensitive to contact geometry**: Failure analysis on real-world Cube Stacking reveals that blurred textures do not derail execution, whereas ambiguous contact boundaries between the two cubes in the predicted sub-goal lead to premature, off-center gripper release.

## Highlights & Insights
- **Relative progress indexing unifies closed-loop planning across horizons**: Defining $r \in [0, 1]$ over the remaining trajectory from the current observation lets sub-goals re-anchor naturally at every replanning step, avoiding the brittleness of fixed absolute frame offsets under variable execution speeds.
- **Single-pass KV caching reframes the imagination-efficiency trade-off**: Demonstrating that 1-step sub-goal features match 10-step joint denoising while cutting compute by ~85% shows that visuomotor policies need geometric progression cues rather than photorealistic video synthesis—a directly reusable inference trick for diffusion-based world models.
- **Asymmetric MoT masking decouples visual scaling from action supervision**: Blocking $\bm{\mathsfit{X}} \not\to \bm{A}$ preserves the video expert's generative prior so it can absorb large-scale heterogeneous action-free videos (DROID, AgiBot, OpenX) and randomized unlabeled scenes before binding to limited clean demonstrations.
- **Unified multi-view letterboxing**: Automatically compositing 1-to-4 camera rigs into a fixed aspect-ratio-preserving canvas lets a single video backbone train across diverse robot embodiments without dataset-specific architectural heads.

## Limitations & Future Work
- **Manually specified inference schedules**: Although ProWAM supports variable $k$ and progress coordinates, optimal schedules vary noticeably across benchmarks (LIBERO uses $k = 1$ at $\{0.7\}$, RoboTwin uses $k = 4$ in $[0.1, 0.5]$, RoboCasa365 uses $k = 6$ in $[0.3, 0.9]$); learning to select sub-goal count and placement adaptively remains open.
- **Geometric precision in contact-rich manipulation**: Single-step sub-goals can blur fine contact boundaries (e.g., cube stacking or grasping the last bottle in ABC), causing execution failures; adaptive multi-step refinement near contact transitions or explicit 3D geometric cues could mitigate this.
- **Limited real-world task diversity and backbone scaling**: Real-world zero-shot evaluation covers 4 tabletop tasks (5 trials each) without deformable or high-DoF dexterous manipulation, and scaling beyond the 5B video backbone or to web-scale human video corpora is left to future work.
- **Minor leaderboard-rank inconsistency in the manuscript**: Sections 1 and 4.2 describe ProWAM as ranking 2nd on RoboCasa365, whereas the Abstract and Tables 3 & 11 (updated Oct 1, 2026) report 4th overall (48.1%); readers should reference the Table 3/11 figures.

## Related Work & Insights
- **vs DreamZero / mimic-video (Full-Imagination WAMs)**: They iteratively denoise dense future video clips at test time, incurring high latency (14B parameters for DreamZero); ProWAM replaces dense rollouts with single-pass cached sparse sub-goals, outperforming DreamZero by +15.0 points in zero-shot real-world tasks with a 5B backbone.
- **vs Fast-WAM (Zero-Imagination WAM)**: Fast-WAM drops future visual prediction at inference for speed; ProWAM shows that retaining explicit sub-goal conditioning adds minimal compute (~2 TFLOPs at $k = 1$) yet delivers massive OOD robustness gains under domain randomization (73.8% vs 6.3%).
- **vs Image-WAM (Single-Frame WAM)**: Image-WAM conditions control on a single horizon endpoint frame without intermediate milestones; ProWAM generalizes this into a progress-indexed multi-step sub-goal sequence, yielding consistent OOD improvements on LIBERO-Plus and RoboTwin.
- **vs HALO / $\pi_{0.7}$ (Hierarchical VLAs)**: Hierarchical VLAs typically rely on separate high-level planners that add multi-stage latency and error propagation; ProWAM natively generates progressive visual plans inside the video expert and couples them end-to-end via shared attention.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly bridges full- and zero-imagination WAMs by embedding progress-indexed sparse visual sub-goals natively into a video-action MoT with single-pass KV caching.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across LIBERO-Plus, RoboTwin, RoboCasa365, ABC, and DROID-to-Franka zero-shot real-world tasks, backed by pilot FGP studies and thorough ablations.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, well-specified architecture and training details, and candid failure analysis (with only a minor unupdated rank phrasing in the main text vs Table 3/11).
- Value: ⭐⭐⭐⭐⭐ Establishes a practical, scalable interface between action-free video pretraining and fast closed-loop robotic control with high engineering reusability.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] CogWAM: Aligning Semantic Cognition with World Action Modeling via Event-Driven Interfaces](cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i.md)
- [\[ICLR 2027\] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation](perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_.md)
- [\[NeurIPS 2026\] Masked Visual Actions for Unified World Modeling](../../NeurIPS2026/robotics/masked_visual_actions_for_unified_world_modeling.md)
- [\[ICLR 2027\] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models](flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models.md)
- [\[ICLR 2027\] Long-WAM: Scaling the Context of World-Action Models](long-wam_scaling_the_context_of_world-action_models.md)

</div>

<!-- RELATED:END -->
