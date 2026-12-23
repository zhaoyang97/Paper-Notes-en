---
title: >-
  [Paper Note] Drive3R: Block-wise Streaming Geometric Foundation Models for Autonomous Driving
description: >-
  [ICLR 2027][Autonomous Driving][Geometric Foundation Model] Drive3R combines block-wise causal attention with KV-cache reuse and confidence-aware SE(3) re-anchoring for long-horizon surround-view 3D reconstruction, cutting nuScenes AbsRel to 0.1081 and KITTI average ATE to 41.7.
tags:
  - ICLR 2027
  - Autonomous Driving
  - Geometric Foundation Model
  - Streaming 3D Reconstruction
  - Ego-Motion Estimation
date: 2026-12-19
content_hash: e99b3049b8350ad5
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/autonomous_driving/drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/autonomous_driving/drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving/) for clean math rendering, diagrams, and cross-venue search.

# Drive3R: Block-wise Streaming Geometric Foundation Models for Autonomous Driving

**Conference**: ICLR 2027  
**arXiv**: [2610.15112](https://arxiv.org/abs/2610.15112)  
**OpenReview**: [https://openreview.net/forum?id=4hJ82iauw9](https://openreview.net/forum?id=4hJ82iauw9)  
**Paper**: [Project Page](https://silence-ai423.github.io/Drive3R/)  
**Area**: Autonomous Driving  
**Keywords**: Geometric Foundation Models, Block-wise Streaming, Dense 3D Reconstruction, Confidence-Aware Re-Anchoring, Autonomous Driving Simulation  
**Web**: [https://en.papernotes.org/ICLR2027/autonomous_driving/drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving/](https://en.papernotes.org/ICLR2027/autonomous_driving/drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving/)  

## TL;DR
Drive3R introduces a block-wise streaming geometric foundation model for long-horizon autonomous driving that pairs intra-block bidirectional / inter-block KV-cached causal attention with confidence-aware dynamic $\mathrm{SE}(3)$ re-anchoring, surpassing offline, per-frame streaming, and chunk-then-align baselines on nuScenes, Waymo, and KITTI.

## Background & Motivation
Scalable training and closed-loop evaluation of end-to-end autonomous driving systems increasingly depend on high-fidelity neural simulators, where 3D Gaussian Splatting pipelines require dense, metric-scale 3D geometry and ego-motion recovered directly from surround-view cameras. Traditional SfM and per-scene iterative optimization are computationally prohibitive at fleet scale. Recent feed-forward geometric foundation models such as DUSt3R, VGGT, $\pi^3$, and DVGT collapse reconstruction into a single forward pass, yet real driving logs easily span thousands of frames. Because these offline models rely on global bidirectional attention with $\mathcal{O}(N^2)$ complexity, single-pass inference over continuous long-horizon sequences rapidly hits GPU memory walls.

Existing attempts to scale feed-forward geometry to long sequences split into two paradigms, both of which break down in dynamic driving environments. Strictly causal per-frame streaming models (such as CUT3R, StreamVGGT, and DVGT-2) propagate implicit states or KV caches incrementally, but discarding local future context causes minor per-frame errors to compound monotonically into severe scale drift and trajectory deviation—and unbounded caches still trigger OOM on kilometer-scale logs. Conversely, "chunk-then-align" heuristics (such as VGGT-Long and DA3-Streaming) preserve bidirectional attention inside isolated fixed-length windows and stitch them via post-hoc $\mathrm{Sim}(3)$ alignment, yet rigid chunking blindly severs continuous dynamic motion and lacks cross-chunk feature propagation, producing jarring trajectory discontinuities at chunk boundaries.

Drive3R bridges these competing paradigms inside a single feed-forward architecture while explicitly exploiting the calibrated camera intrinsics and rig extrinsics available on autonomous vehicles. **Core idea: partition continuous surround-view driving streams into multi-frame temporal blocks with intra-block bidirectional attention and inter-block KV-cache causal propagation, and attach a block-level confidence head that monitors streaming drift online to proactively flush stale caches, restart from overlapping frames, and stitch refreshed segments back via $\mathrm{SE}(3)$ alignment.**

## Method

### Overall Architecture
Given a continuous $T$-frame, $V$-camera surround-view stream alongside calibrated camera intrinsics $K_{t,v}$ and camera-to-ego extrinsics $T^{\mathrm{ego}}_{t,v}$, Drive3R predicts metric-scale ego trajectories $\{E_t\}_{t=1}^T$ and per-view dense 3D point clouds $\{P_{t,v}\}$ online. The stream is processed in consecutive temporal blocks of $K$ full-view frames: each block passes through an intrinsic-aware image encoder that injects normalized ray embeddings, followed by a spatio-temporal Transformer decoder alternating between intra-view spatial attention and inter-block causal attention backed by a streamed KV cache. Shared decoder features feed five lightweight heads for dense point clouds, metric scale, auxiliary camera poses, extrinsic-guided ego poses, and block-level confidence. At inference time, high-confidence blocks extend the current KV cache, whereas a drop below threshold $\tau$ triggers confidence-aware re-anchoring—discarding stale history, re-initializing from overlapping frames, and aligning the refreshed segment into the global coordinate frame via $\mathrm{SE}(3)$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Surround-View Block B_b<br/>+ Calibrated K & Extrinsics T_ego"] --> B["Intrinsic-Aware Encoding<br/>ViT Tokens + Normalized Camera-Ray Embeddings"]
    B --> C["Block-wise Causal Spatio-Temporal Decoder<br/>Intra-View Spatial ↔ Intra-Block Bidir / Inter-Block KV Cache"]
    C --> D["Multi-Task Geometry Heads<br/>Dense Points + Metric Scale + Extrinsic-Fused Ego Pose"]
    C --> E["Block-Level Confidence Head<br/>Predict Streaming Reliability Score c_b"]
    E -->|c_b >= tau: Retain & Append KV Cache| F["Global Metric Point Clouds & Ego Trajectory"]
    E -->|c_b < tau: Confidence-Aware Re-Anchoring| G["Flush Stale Cache → Restart on Overlap Frames<br/>→ SE(3) Rigid Alignment to Global Frame"]
    G --> F
```

### Key Designs

**1. Intrinsic-Aware Encoding & Extrinsic-Guided Multi-Task Heads: Injecting Calibrated Vehicle Priors into Feed-Forward Reconstruction**

Generic multi-view reconstruction models assume uncalibrated cameras and must infer focal lengths and inter-camera geometry solely from appearance, wasting capacity and risking scale inconsistency on textureless roads or sharp turns. Drive3R converts known camera intrinsics $K_{t,v}$ into normalized camera-ray embeddings and adds them directly to ViT patch tokens, grounding dense 3D regression in explicit projection geometry.

On top of the shared spatio-temporal decoder features, task-specific lightweight branches specialize the representation: a dense point branch predicts per-view 3D point clouds, a metric scale branch estimates a global scale factor mapping normalized predictions to physical metric space, and an auxiliary camera pose branch enforces geometric consistency during training. For vehicle-level localization, an ego-centric pose branch explicitly incorporates camera-to-ego extrinsics $T^{\mathrm{ego}}_{t,v}$ as a rig-geometry prior during multi-camera feature aggregation, fusing surround-view observations directly into unified ego-motion estimates without brittle per-camera pose stitching.

**2. Block-wise Streaming Transformer & Causal Attention: Unifying Local Bidirectional Precision with Scalable Streaming**

Offline global attention scales quadratically and fails on long driving logs, while strictly causal per-frame streaming sacrifices local lookahead and amplifies single-frame errors monotonically. Drive3R partitions the input stream into consecutive blocks of $K$ timestamps across all $V$ cameras ($K=3$ in the final system). Inside each inter-block spatio-temporal attention layer, offline multi-block training applies a block-wise causal mask so every token attends bidirectionally to all timestamps and camera views within its own block while future blocks remain masked:

$$M(q,k)=\begin{cases}0, & \text{if } b(k)\leq b(q),\\ -\infty, & \text{if } b(k)>b(q).\end{cases}$$

This mask aligns training exactly with online streaming inference. At test time, the model processes one block at a time, attending current-block queries against both current-block keys/values and cached historical keys/values before appending the block to the cache. Intra-block bidirectional reasoning stabilizes local triangulation and suppresses instantaneous scale jitter, while inter-block KV-cache reuse preserves long-range feature continuity without isolated chunk boundaries or repeated history recomputation.

**3. Confidence-Aware Dynamic Re-Anchoring: Detecting Cache Drift Online and Stitching via $\mathrm{SE}(3)$**

Even with block-wise bidirectional context, continuous vehicle motion and complete scene turnover gradually decouple the implicit state stored in the KV cache from current observations, inducing trajectory drift and unbounded cache growth. Rather than enforcing rigid fixed-length chunks, Drive3R adds a lightweight block-level confidence head that decodes geometry-state features, aggregates across spatial and camera dimensions, and outputs a scalar reliability score $c_b$ per block. Unlike pixel-level depth confidence, $c_b$ acts as an online control signal measuring whether the accumulated streaming state remains consistent with the current block.

After each block, if $c_b \ge \tau$, the model retains and extends the KV cache. Whenever $c_b < \tau$, Drive3R proactively discards the stale cache and re-initializes a fresh local segment starting from overlapping frames near the current block. Using predicted poses $(R_i^{\mathrm{old}}, t_i^{\mathrm{old}})$ and $(R_i^{\mathrm{new}}, t_i^{\mathrm{new}})$ over the overlap set $\Omega_b$, the model computes a closed-form rigid transform $T_b^\star = (R_b^\star, t_b^\star) \in \mathrm{SE}(3)$:

$$R_b^\star = \Pi_{\mathrm{SO}(3)}\!\left(\frac{1}{|\Omega_b|}\sum_{i\in\Omega_b} R_i^{\mathrm{old}}(R_i^{\mathrm{new}})^\top\right), \quad t_b^\star = \frac{1}{|\Omega_b|}\sum_{i\in\Omega_b}\left(t_i^{\mathrm{old}} - R_b^\star t_i^{\mathrm{new}}\right)$$

Applying $T_b^\star$ to the refreshed segment's poses and dense point clouds seamlessly re-anchors them into the global frame, adapting restart points to scene difficulty while naturally bounding peak KV-cache memory.

### Loss & Training
Following $\pi^3\mathrm{x}$, Drive3R jointly trains with valid-pixel dense geometry loss $\mathcal{L}_{\mathrm{geo}}$, metric scale loss $\mathcal{L}_{\mathrm{scale}}$, auxiliary camera pose loss $\mathcal{L}_{\mathrm{cam}}$, and ego pose loss $\mathcal{L}_{\mathrm{ego}}$ combining translation and geodesic rotation errors.

Supervision for the block-level confidence branch is derived directly from trajectory drift: taking the first frame of a training segment as reference, the weighted translation and rotation discrepancy between predicted and ground-truth relative ego poses is averaged over block $b$ to obtain drift error $e_b$. This error is mapped to a soft target $y_b = \exp(-\alpha_{\mathrm{conf}} e_b)$ with fixed temperature $\alpha_{\mathrm{conf}} = 25$, assigning values near $1$ to low-drift blocks and near $0$ to drifted blocks, and optimized via binary cross-entropy $\mathcal{L}_{\mathrm{conf}} = \mathrm{BCEWithLogits}(s_b, y_b)$.

## Key Experimental Results

### Main Results

**Table 1: 15-frame full-view dense geometry and ego-motion comparison on nuScenes and Waymo** (`*` denotes relative-scale models aligned to recover metric scale).

| Dataset | Model | Paradigm | AbsRel ↓ | $\delta<1.25$ ↑ | Acc. ↓ | Comp. ↓ | AUC@30 ↑ | ATE ↓ |
|---------|-------|----------|----------|-----------------|--------|---------|----------|-------|
| nuScenes | VGGT* | Offline | 0.1967 | 0.6835 | 0.8315 | 1.5516 | 85.47 | 0.9151 |
| nuScenes | DA3-Nested | Offline | 0.2261 | 0.6778 | 0.8521 | 0.9007 | 86.86 | 1.1709 |
| nuScenes | DVGT | Offline | 0.1397 | 0.8211 | 0.6158 | 0.6013 | **88.64** | 1.1012 |
| nuScenes | StreamVGGT* | Per-frame | 0.2623 | 0.4928 | 1.1090 | 2.4368 | 80.98 | 1.5748 |
| nuScenes | DVGT-2 | Per-frame | 0.1806 | 0.7285 | 0.6750 | 0.6230 | 85.08 | 1.5812 |
| nuScenes | **Drive3R (Ours)** | **Block-wise** | **0.1081** | **0.9077** | **0.5344** | **0.5374** | 86.92 | **0.9092** |
| Waymo | VGGT* | Offline | 0.2386 | 0.7657 | 0.9033 | 1.4851 | 86.78 | **3.2108** |
| Waymo | DVGT | Offline | 0.4698 | 0.4183 | 0.9653 | 1.6218 | 85.58 | 3.6566 |
| Waymo | LongStream | Per-frame | 0.2065 | 0.7849 | 0.9836 | 4.7566 | 40.88 | 9.7395 |
| Waymo | DVGT-2 | Per-frame | 0.4356 | 0.4774 | 1.4894 | 0.9539 | 84.73 | 3.8579 |
| Waymo | **Drive3R (Ours)** | **Block-wise** | **0.1947** | **0.8429** | **0.5941** | **0.5894** | **86.84** | 3.9387 |

**Table 2: Long-sequence ego-motion estimation on KITTI Stereo 2Hz (11 full sequences, up to 5.1 km / 933 frames; ATE ↓ after Sim(3) alignment).**

| Model | Paradigm | Seq 00 (3.7km) | Seq 02 (5.1km) | Seq 08 (3.2km) | Seq 09 (1.7km) | Seq 10 (0.9km) | 11-Seq Avg. ATE ↓ |
|-------|----------|----------------|----------------|----------------|----------------|----------------|-------------------|
| CUT3R | Per-frame | 181.0 | 271.6 | 256.1 | 155.6 | 63.0 | 186.6 |
| TTT3R | Per-frame | 181.1 | 243.2 | 126.3 | 110.4 | 43.3 | 102.4 |
| StreamVGGT | Per-frame | OOM | OOM | OOM | 208.0 | 157.2 | 211.8† |
| DVGT-2 | Per-frame | 148.4 | 252.9 | 181.2 | 105.5 | 18.2 | 75.5 |
| DA3-Streaming | Chunk-Align | 125.2 | 215.8 | 100.2 | 127.1 | 46.1 | 85.9 |
| VGGT-Long | Chunk-Align | 181.6 | 189.9 | 96.8 | 120.9 | 21.0 | 69.6 |
| $\pi$-Long | Chunk-Align | **71.7** | **129.2** | **61.4** | 27.7 | 15.0 | 49.3 |
| **Drive3R (Ours)** | **Block-wise** | 89.8 | 135.8 | 65.6 | **17.5** | **12.7** | **41.7** |

Note: `†` indicates StreamVGGT ran out of memory on sequences 00, 02, 05, and 08; its average reflects only the 7 completed sequences.

### Ablation Study

**Table 3: Confidence-aware re-anchoring ablation on 36-frame, 6-view nuScenes sequences.**

| Config | AbsRel ↓ | $\delta<1.25$ ↑ | Acc. ↓ | Comp. ↓ | AUC@30 ↑ | ATE ↓ | Note |
|--------|----------|-----------------|--------|---------|----------|-------|------|
| w/o Conf. | 0.1730 | 0.8274 | 0.8320 | 0.7918 | 70.66 | 18.1769 | severe long-range drift without re-anchoring |
| **w/ Conf. (full model)** | **0.1063** | **0.9039** | **0.7129** | **0.6137** | **88.16** | **4.1422** | -77.2% ATE and -38.6% AbsRel |

### Key Findings
- **Confidence-aware re-anchoring is decisive for long-horizon stability**: On 36-frame 6-view nuScenes sequences, removing re-anchoring causes ATE to surge more than 4x (from 4.1422 to 18.1769), drops AUC@30 by 17.5 points, and degrades AbsRel from 0.1063 to 0.1730. KV-cache propagation alone cannot eliminate long-range drift; proactive cache flushing and $\mathrm{SE}(3)$ stitching are essential.
- **Block length $K$ governs an accuracy-completeness trade-off**: Increasing block size from $K=1$ (per-frame causal) to $K=3$ monotonically improves Accuracy, Completeness, and their sum (CD), confirming the value of local multi-frame bidirectional context. Larger blocks continue improving Accuracy slightly but hurt Completeness, while fully offline processing triggers OOM, making $K=3$ the best operating point.
- **Strong cross-dataset and kilometer-scale generalization**: On 15-frame nuScenes, Drive3R beats both per-frame DVGT-2 (AbsRel 0.1806 → 0.1081, Acc. 0.6750 → 0.5344, ATE 1.5812 → 0.9092) and offline DVGT. On full KITTI sequences, it lowers average ATE by 44.8% over DVGT-2 (75.5 → 41.7) with zero OOM failures. Its only relative weakness is 15-frame Waymo ATE (3.9387 vs. 3.2108 for offline VGGT* and 3.6566 for DVGT), despite leading Waymo depth and point-cloud metrics by wide margins.

## Highlights & Insights
- **Block-wise causal masking eliminates train-test mismatch for streaming geometry**: By training with a block-wise causal mask that mirrors inference-time KV-cache access, Drive3R captures intra-block multi-view triangulation without sacrificing streaming scalability. This pattern transfers directly to online 4D Gaussian Splatting and real-time embodied mapping.
- **Repurposing confidence from pixel quality to KV-cache health**: Supervising a block-level scalar head with exponentially decayed relative trajectory error turns confidence into an explicit self-diagnostic trigger for cache resets. The learnable "detect drift → flush cache → rigid stitch" loop is broadly reusable for long-horizon KV-cached world models and streaming VLA policies.
- **Exploiting calibrated sensor priors natively**: Injecting normalized intrinsic ray embeddings at input and camera-to-ego extrinsics in the ego pose head yields metric-scale trajectories out of the box, removing external scale-calibration heuristics required by generic reconstruction models.

## Limitations & Future Work
- **No explicit loop closure or global pose-graph optimization**: On kilometer-scale KITTI sequences with major loops (00, 02, 08), Drive3R trails $\pi$-Long (89.8 / 135.8 / 65.6 vs. 71.7 / 129.2 / 61.4), and monocular loop modules were disabled for stereo evaluation. Local $\mathrm{SE}(3)$ re-anchoring aligns adjacent segments well but cannot correct multi-kilometer global loop drift.
- **Missing sensitivity analysis for re-anchoring hyperparameters and runtime profiling**: While $\alpha_{\mathrm{conf}}=25$ and $K=3$ are specified, the paper does not ablate the confidence trigger threshold $\tau$ or overlap length $|\Omega_b|$, nor does it provide end-to-end FPS and peak VRAM comparisons against DVGT-2 and StreamVGGT to quantify onboard deployment cost.
- **Dynamic foreground handling and closed-loop 3DGS integration remain open**: Re-anchoring relies on rigid $\mathrm{SE}(3)$ alignment over overlapping frames, which could be perturbed in dense dynamic traffic; integrating dynamic-object masking, lightweight loop closure, and direct online Gaussian Splatting simulation are clear next steps.

## Related Work & Insights
- **vs DVGT / VGGT (offline global bidirectional models)**: They achieve strong short-clip accuracy via full bidirectional attention, but $\mathcal{O}(N^2)$ complexity causes OOM on long driving logs; Drive3R bounds compute via block-wise causal attention and resettable KV caches while surpassing offline baselines on nuScenes and Waymo dense reconstruction.
- **vs DVGT-2 / StreamVGGT (per-frame causal streaming models)**: They support incremental inference but sacrifice local future context, leading to compounding scale drift (75.5 avg. ATE for DVGT-2 on KITTI) or OOM under unbounded caches (StreamVGGT); Drive3R's intra-block bidirectional reasoning and dynamic re-anchoring cut KITTI ATE to 41.7.
- **vs VGGT-Long / $\pi$-Long / DA3-Streaming (chunk-then-align pipelines)**: They reconstruct isolated fixed-length chunks offline and stitch them via post-hoc $\mathrm{Sim}(3)$ alignment, severing continuous motion and cross-chunk features; Drive3R maintains continuous cross-block KV propagation during normal driving and triggers metric $\mathrm{SE}(3)$ re-anchoring only when drift is detected.

## Rating
- Novelty: ⭐⭐⭐⭐ Cleanly unifies block-wise causal streaming with drift-supervised adaptive KV-cache re-anchoring to resolve long-horizon driving reconstruction bottlenecks.
- Experimental Thoroughness: ⭐⭐⭐⭐ Evaluates nuScenes, Waymo, and kilometer-scale KITTI with decisive re-anchoring and block-length analyses, though runtime/VRAM tables and threshold $\tau$ ablations are missing.
- Writing Quality: ⭐⭐⭐⭐ Clear paradigm comparisons, crisp formulation, and well-structured experiments, with minor omissions in backbone scale and training setup details.
- Value: ⭐⭐⭐⭐⭐ Provides a practical, scalable feed-forward geometric backbone for vision-only autonomous driving neural simulation and online 3D/4D scene reconstruction.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] GeoWAM: Visual Geometry World Action Models for Autonomous Driving](geowam_visual_geometry_world_action_models_for_autonomous_driving.md)
- [\[CVPR 2026\] VGGDrive: Empowering Vision-Language Models with Cross-View Geometric Grounding for Autonomous Driving](../../CVPR2026/autonomous_driving/vggdrive_empowering_vision-language_models_with_cross-view_geometric_grounding_f.md)
- [\[ICLR 2027\] Grounding What Shapes the Plan: Rethinking Groundedness for Physical Intelligence in Autonomous Driving](grounding_what_shapes_the_plan_rethinking_groundedness_for_physical_intelligence.md)
- [\[ECCV 2024\] Neural Volumetric World Models for Autonomous Driving](../../ECCV2024/autonomous_driving/neural_volumetric_world_models_for_autonomous_driving.md)
- [\[NeurIPS 2026\] DriveFuture: Future-Aware Latent World Models for Autonomous Driving](../../NeurIPS2026/autonomous_driving/drivefuture_future-aware_latent_world_models_for_autonomous_driving.md)

</div>

<!-- RELATED:END -->
