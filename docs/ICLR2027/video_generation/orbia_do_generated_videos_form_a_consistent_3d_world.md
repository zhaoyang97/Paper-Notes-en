---
title: >-
  [Paper Note] Orbia: Do Generated Videos Form a Consistent 3D World?
description: >-
  [ICLR 2027][Video Generation][3D Consistency] Orbia benchmarks 3D consistency in 27 interactive video world models and TI2V generators across 720 short and minute-long exploration-and-revisit cases.
tags:
  - ICLR 2027
  - Video Generation
  - World Models
  - 3D Consistency
  - Benchmark
date: 2026-12-19
content_hash: b241e3fa14cd5415
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/orbia_do_generated_videos_form_a_consistent_3d_world/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/orbia_do_generated_videos_form_a_consistent_3d_world/) for clean math rendering, diagrams, and cross-venue search.

# Orbia: Do Generated Videos Form a Consistent 3D World?

**Conference**: ICLR 2027  
**arXiv**: [2610.20693](https://arxiv.org/abs/2610.20693)  
**OpenReview**: [https://openreview.net/forum?id=Ml7SujKmPd](https://openreview.net/forum?id=Ml7SujKmPd)  
**Paper**: [https://orbia-bench.github.io](https://orbia-bench.github.io)  
**Code**: [https://github.com/worldbench/Orbia](https://github.com/worldbench/Orbia)  
**Area**: Video Generation  
**Keywords**: video world models, 3D consistency evaluation, exploration and revisit, benchmark dataset, long-horizon stability  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/orbia_do_generated_videos_form_a_consistent_3d_world/](https://en.papernotes.org/ICLR2027/video_generation/orbia_do_generated_videos_form_a_consistent_3d_world/)  

## TL;DR
This paper introduces Orbia, a systematic benchmark of 720 exploration-and-revisit cases across indoor and outdoor scenes that decomposes 3D consistency into input preservation, generated-content persistence, and 3D self-consistency, evaluating 27 interactive world models and TI2V generators over short and minute-long horizons.

## Background & Motivation
As video generators evolve from passive visual synthesis into interactive world simulators for games, generative rendering, and embodied agents, observations across viewpoints and time must remain compatible with a single persistent 3D environment. Visually sharp and temporally smooth frames do not guarantee structural reliability: a player returning to a starting room may find landmarks displaced, or newly explored areas may change layout and texture upon revisit.

Existing benchmarks only probe isolated facets of this requirement. Suites like VBench focus on perceptual quality and smoothness, WorldScore and WorldMark emphasize local geometric coherence or trajectory adherence, and memory benchmarks such as MIND, WRBench, and LoopBench rely largely on same-view appearance matching or vision-language model (VLM) judgments. These protocols leave key blind spots: local geometric agreement does not ensure that input landmarks survive exploration, returning to the origin does not test whether newly invented regions persist, and conflated scores cannot separate poor camera control from an internally inconsistent 3D scene.

Answering whether generated videos truly form a consistent 3D world requires separating what the input constrains, what the model is free to invent, and whether all generated views agree on one underlying 3D geometry—both on short paths and across minute-long repeated revisits. **Core idea: construct a multi-source exploration-and-revisit benchmark (Orbia) with registered RGB-D anchors and controlled revisits, and decompose 3D consistency into input preservation, generated-content persistence, and 3D self-consistency alongside control alignment, visual quality, and temporal stability.**

## Method

### Overall Architecture
Orbia combines a reference-guided data construction pipeline with a six-tier quantitative evaluator. On the data side, it draws from public real-world datasets, self-captured outdoor recordings, and Unreal Engine (UE) simulations, running geometry-guided view selection, cross-view anchor verification, trajectory synthesis across six motion protocols, and manual curation to produce 720 standardized 720p/16 FPS cases (480 ~22 s short cases and 240 paired 60 s extensions). On the evaluation side, native-interface adapters translate each requested camera trajectory into camera poses, discrete actions, or segmented text scripts for 27 models; Depth Anything 3 (DA3) then recovers cameras, depth, and feedforward 3D Gaussians from each generated video, which together with DINOv2 and SAM3.1 yield six tier scores and an overall ranking.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Source Inputs<br/>Public / Self-Captured / UE"] --> B["Reference-Guided Data Construction<br/>Views → Anchors → Paths → Review"]
    B --> C["Six Exploration-and-Revisit Protocols<br/>480 Short + 240 Minute-Long Cases"]
    C --> D["Unified Control-Interface Adapters<br/>Camera Pose / Action / Text Script"]
    D --> E["Evaluated Video Generation<br/>19 World Models + 8 TI2V"]
    E --> F["Decomposed 3D Consistency Evaluation<br/>Input / Persistence / Self-Consistency"]
    F --> G["Long-Horizon Stability & Aggregation<br/>5 s Window Decay → Six-Tier Score"]
```

### Key Designs

**1. Reference-Guided Data Construction: pairing sparse registered RGB-D endpoints with synthesized revisit paths**

Recording dense frame-by-frame RGB-D ground truth for arbitrary interactive exploration is impractical in real scenes, so Orbia anchors each case on two registered RGB-D views—an input pose $P_0$ and a cross-view query pose $P_q$—linked by a synthesized trajectory that returns to $P_r = P_0$. The pipeline curates 240 cases from 110,406 samples across ScanNet++, SpatialVID, Sekai, and MiraData, 60 from 85 self-captured outdoor videos, and 180 from 365 rendered videos across 48 UE environments, totaling 720 cases and 859 anchors after 300+ hours of manual curation. Missing geometry is recovered via ViPE or DA3, and pose pairs are filtered by template-specific translation and rotation thresholds. A VLM proposes bounded static landmarks across five frames; SAM3 segments them independently at both endpoints, followed by connectivity/completeness filtering, cross-frame tracking, and depth back-projection to verify shared visible surfaces. Collision-checked trajectories are then fitted through $P_0$ and $P_q$, and voxelized raycasting excludes input-visible neighborhoods to identify pairs $(P_{\mathrm{first}}, P_{\mathrm{revisit}})$ that observe the same newly revealed region twice.

**2. Six Exploration-and-Revisit Protocols: stressing parallax, occlusion, and minute-long drift**

Simple forward-and-back reversals underestimate viewpoint-change failures, so Orbia defines six motion templates with 80 short cases (357 frames, 22.25 s, 1 revisit pair) and 40 paired long extensions (961 frames, 60 s, 3 revisit pairs; median revisit interval rising from 8.5 s to 29.5 s) each. Forward-backward probes scale and occlusion consistency; lateral return tests parallax and relative depth; yaw return rotates in place to test memory after objects leave the field of view; arc return and orbit around an anchor (median $47.5^\circ$ rotation) continuously expose new object sides; and peek-and-return moves past an anchor into an unseen area, retracts, and peeks again to isolate newly generated content retention. Minute-long extensions preserve the exact input image, anchors, and reference poses of the short case while lengthening travel or expanding yaw sweeps to $180^\circ$–$300^\circ$ with three temporally separated revisits ($\ge 5$ s apart), enabling controlled short-vs-long degradation analysis.

**3. Unified Control-Interface Adapters: benchmarking camera-, action-, and text-conditioned models on identical tasks**

Because interactive world models and TI2V generators expose incompatible control surfaces, Orbia translates the same canonical trajectory into each model's native interface. Sixteen camera-conditioned world models receive rebased camera-to-world extrinsics (relative to $P_0$) and resize-adjusted intrinsics. Three discrete-action models (ABot-World, Genie3, HappyOyster) receive smoothed trajectories compiled into WASD movement and timed look commands using pilot-calibrated turning rates, and their control tier uses only Move and Look directional accuracy to avoid confounding quantization scale with directional control. Eight TI2V models receive a factual VLM scene caption concatenated with window-specific motion scripts segmented into travel, turning, pause, and return phases at each model's native frame rate, chained across segments via the preceding generated last frame (or 13 context frames for LongCat).

**4. Decomposed 3D Consistency Evaluation: separating observed fidelity, invented-region memory, and internal 3D coherence**

Given a generated video, DA3 Giant 1.1 estimates camera poses and depth (using 120-frame streaming chunks with 30-frame overlap and SALAD loop closure for long sequences). Orbia then evaluates three orthogonal consistency tiers (Tiers 3–5), each anchored to a distinct reference:
- **Input Preservation (Tier 3)** compares the return frame $P_r$ and input-visible surfaces of the query frame $P_q$ against registered RGB-D references. Because anchors occupy a median of only 5.2% of the frame, whole-image averages hide missing landmarks; Orbia therefore scores scene and per-anchor appearance (DINO, PSNR, SSIM, LPIPS) and depth AbsRel under a shared median scene scale separately, while tracking input masks with SAM3.1 at four checkpoints to measure DINO identity consistency, combining them as $0.30 S_{\mathrm{return}} + 0.40 S_{\mathrm{query}} + 0.30 S_{\mathrm{identity}}$.
- **Generated-Content Persistence (Tier 4)** treats the model's own first observation at $P_{\mathrm{first}}$ as ground truth for the revisit at $P_{\mathrm{revisit}}$. Same-pose revisits compare pixels, LPIPS, patch DINO, and depth directly; different-pose revisits use global DINO plus 3D depth-reprojected co-visible patch DINO and depth AbsRel, alongside a bidirectional nearest-point F-score on aligned point clouds with adaptive threshold $\tau = \max(0.02, 0.05 d_{\mathrm{med}})$, averaging direct and geometric branches equally.
- **3D Self-Consistency (Tier 5)** ignores the requested trajectory and tests whether generated frames describe one coherent 3D scene. It combines bidirectional reprojected depth AbsRel and unique-patch DINO similarity across short (8-frame) and medium (32-frame) intervals, regional scale agreement $E_{\mathrm{scale}}$ measuring log depth-ratio dispersion across a $4\times 4$ grid, and a held-out reconstruction test where DA3 predicts a feedforward 3D Gaussian scene from 64 context frames and renders 16 disjoint held-out views (scored via PSNR, SSIM, LPIPS) to expose accumulated scene-level contradictions.

**5. Long-Horizon Temporal Stability & Aggregation: jointly measuring window-level performance and retention**

To catch gradual drift hidden by full-video averages, Tier 6 evaluates visual quality (HPS, MUSIQ, aesthetic), control, and local geometry (depth, feature, regional scale) in five-second windows. Each indicator combines its all-window mean $A_m$ with retention $R_m$ (100 minus the mean positive drop relative to the initial five-second window) as $S_d^{\mathrm{long}} = 0.30 A_d + 0.70 R_d$, weighting short and long videos 30% and 70%. The overall benchmark score combines control alignment (Tier 1), visual quality (Tier 2), the three consistency dimensions (Tiers 3–5), and temporal stability (Tier 6):

$$S_{\mathrm{overall}} = 0.25 S_{\mathrm{T1}} + 0.25 S_{\mathrm{T2}} + 0.10 S_{\mathrm{T3}} + 0.10 S_{\mathrm{T4}} + 0.10 S_{\mathrm{T5}} + 0.20 S_{\mathrm{T6}}$$

## Key Experimental Results

### Main Results
Orbia evaluates 27 models (19 world models and 8 TI2V models). The table below summarizes top-ranked and diagnostically contrasting models across all six tiers (0–100 scale, higher is better):

| Model | Group | 3D Repr. | Control (T1) | Quality (T2) | Input (T3) | Persist. (T4) | Self-Cons. (T5) | Temp. Stab. (T6) | Overall |
|-------|-------|----------|--------------|--------------|------------|---------------|-----------------|------------------|---------|
| SolarWM-H3 | World | No | 79.93 | 74.76 | 69.26 | **70.28** | 68.84 | **84.05** | **76.32** |
| Lyra2 | World | Yes | **81.64** | 71.37 | 68.79 | 70.25 | 61.51 | 82.31 | 74.77 |
| EVOKE | World | Yes | 66.47 | **76.48** | 68.81 | 66.43 | 68.02 | 83.18 | 72.70 |
| Echo-WM | World | No | 70.74 | 75.02 | 65.91 | 61.42 | 65.26 | 82.69 | 72.24 |
| Gen3C | World | Yes | 75.51 | 67.55 | **75.23** | 68.58 | 60.16 | 78.96 | 71.95 |
| LingBot-World v2 | World | No | 58.48 | 75.34 | 61.54 | 52.00 | 57.11 | 77.28 | 65.98 |
| HY-WorldPlay | World | No | 45.26 | 72.06 | 66.84 | 69.84 | **70.34** | 77.32 | 65.50 |
| Seedance2.5 | TI2V | – | **43.23** | 76.97 | **72.84** | 67.70 | 72.54 | **80.39** | **67.44** |
| Kling3.0 | TI2V | – | 38.58 | 77.38 | 69.14 | 63.32 | 71.30 | 79.30 | 65.23 |
| Cosmos3-Super | TI2V | – | 27.92 | **79.04** | 66.04 | **69.75** | **74.55** | 79.73 | 63.72 |

### Ablation Study
Rather than architectural ablations, the paper validates metric complementarity, long-horizon decay, and alignment with human preferences (20 raters ranking 6 models across 90 cases):

| Analysis Axis | Comparison / Scope | Key Quantitative Result | Note |
|---------------|--------------------|-------------------------|------|
| Human Alignment | Automatic tier scores vs human ranks | Spearman $\rho \in [0.859, 0.921]$ | Temporal stability achieves the highest agreement with raters |
| Quality vs 3D Consistency | Visual quality vs mean of T3–T5 | World $\rho=0.33$, TI2V $\rho=0.21$ | High perceptual quality (e.g., LingBot-World v2, 2nd) does not ensure 3D consistency |
| Control vs 3D Self-Cons. | Tier 1 vs Tier 5 across world models | Short $\rho=0.09$, Long $\rho=-0.04$ | Nearly orthogonal; TI2V models lead T5 by +10.14 despite weak control |
| Input vs Gen. Persistence | Model-level vs within-model cases | Model $\rho=0.87$, Case $\rho=0.35$ | Preserving the input scene does not reliably predict revisit retention |
| Minute-Long Control Decay | First vs final 5 s window in 60 s runs | Top-5 World -26.98, Top-3 TI2V -23.25 | Control degrades more sharply than visual quality or local geometry |
| Long-Horizon Forgetting | Tier 4 drop from short to long videos | Fwd-back -25.25 / -23.16; Peek -26.97 / -26.69 | Persistence drops 15–27 points across all six motion templates |

### Key Findings
- **No single model dominates, while explicit 3D memory pays off**: SolarWM-H3 leads overall (76.32), yet individual tiers are led by Lyra2 (control), EVOKE (quality), Gen3C (input preservation), and HY-WorldPlay (3D self-consistency). Three of the top five world models (Lyra2, EVOKE, Gen3C) leverage explicit 3D geometry or persistent caches, substantially boosting return recovery and camera adherence.
- **Camera control is the sharpest divide between world models and TI2V**: World models outperform TI2V in control by 24.80 points on average (57.29 vs 32.48), widening to 53.15 vs 12.95 on orbit paths. Conversely, TI2V models exceed world models in 3D self-consistency by 10.14 points (69.88 mean), showing they synthesize internally coherent scenes that simply fail to follow the requested trajectory.
- **Local and perceptual metrics conceal structural failures**: MiniMax-H3 scores 77.27 on different-view DINO yet only 17.32 on same-view LPIPS (semantic match with altered textures); FantasyWorld ranks 2nd in cross-view feature consistency yet second-to-last in held-out Gaussian PSNR; and during 60 s rollouts, 7 of 8 TI2V models lose far more in local geometry (-7.13 mean) than in visual quality (-2.08).
- **Complex viewpoints and long horizons expose forgetting**: Among short world-model rollouts, orbit trajectories yield the lowest control (53.15), input preservation (61.83), and persistence (60.97). On long rollouts, peek-and-return achieves the highest control (55.09) yet the worst persistence (37.32), proving that accurate path following alone cannot prevent spatial forgetting.

## Highlights & Insights
- **Reference-anchored decomposition of 3D consistency**: Separating fidelity to registered input references (Tier 3), retention of a model's own first observation (Tier 4), and trajectory-free internal coherence (Tier 5) cleanly untangles failures that prior benchmarks conflate.
- **Sparse-reference + synthesized-revisit data pipeline**: By combining two registered RGB-D endpoints, VLM/SAM3 anchor verification, and voxel-raycast unseen-surface mining, Orbia turns 110k ordinary public videos into controlled revisit cases without dense ground-truth capture—a recipe directly transferable to embodied navigation and 4D benchmarks.
- **Held-out 3DGS reconstruction and 5 s window retention**: Using feedforward DA3 Gaussian rendering on held-out views catches global drift missed by pairwise reprojection, while pairing mean level with positive drop from the initial window exposes hidden long-horizon degradation beneath visually stable frames.

## Limitations & Future Work
- **Static-scene focus**: The curation pipeline explicitly filters out prominent moving subjects and shot changes, so Orbia evaluates static 3D world persistence rather than dynamic object interactions or causal state changes across revisits.
- **Dependence on geometry estimators and interface adapters**: Metrics rely on DA3 for pose, depth, and Gaussian recovery, which can introduce noise on severely degraded or textureless generations; discrete-action and segmented-text adapters also introduce quantization and phrasing approximations for non-camera interfaces.
- **Future directions**: Extending the exploration-and-revisit protocol to dynamic 4D environments with interactive object state changes, and using Orbia's diagnostics to design training objectives with explicit spatial memory and long-horizon loop-closure constraints.

## Related Work & Insights
- **vs WorldScore / WorldMark / WorldOlympiad**: Prior suites focus on local or global geometric coherence and control on single-pass trajectories without per-anchor input verification or controlled revisits to unseen generated regions; Orbia unifies all three consistency dimensions with minute-long drift analysis.
- **vs MIND / WRBench / MemoBench / WorldRoamBench**: Existing memory benchmarks largely rely on synthetic environments, same-view appearance checks, or VLM judges; Orbia blends real public datasets, self-captured scenes, and UE simulation with 3D-aligned revisit depth, point-cloud F-score, and held-out Gaussian rendering.
- **vs VBench / WorldLens**: VBench targets general perceptual video quality and WorldLens focuses on autonomous-driving world models; Orbia fills the gap for open-domain interactive video world models by diagnosing the disconnect between visual realism and persistent 3D structure.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly decomposes 3D world consistency into input preservation, generated-content persistence, and 3D self-consistency with paired minute-long revisit protocols.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Benchmarks 27 models across three control interfaces on 720 multi-source cases, backed by human-alignment studies and granular component tables.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear structure, thorough appendix formulas, and sharp empirical contrasts that directly substantiate every claim.
- Value: ⭐⭐⭐⭐⭐ Provides a high-signal diagnostic standard for video world models, highlighting actionable bottlenecks in long-horizon control decay and spatial memory.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory](l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory.md)
- [\[ICLR 2027\] MoviEdit: Long-form Multi-Shot Video Editing Made Easy](moviedit_long-form_multi-shot_video_editing_made_easy.md)
- [\[CVPR 2025\] World-Consistent Video Diffusion with Explicit 3D Modeling](../../CVPR2025/video_generation/world-consistent_video_diffusion_with_explicit_3d_modeling.md)
- [\[ICLR 2026\] Geometry Forcing: Marrying Video Diffusion and 3D Representation for Consistent World Modeling](../../ICLR2026/video_generation/geometry_forcing_marrying_video_diffusion_and_3d_representation_for_consistent_w.md)
- [\[ICLR 2027\] Can Video World Models Track Unobserved World States?](can_video_world_models_track_unobserved_world_states.md)

</div>

<!-- RELATED:END -->
