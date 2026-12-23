---
title: >-
  [Paper Note] CrossSeg3D: Segment 3D Instances Online across Embodiments via Nonlinear Spatiotemporal State Estimation
description: >-
  [AAAI 2027][3D Understanding][Online 3D Instance Segmentation] CrossSeg3D calibrates incoming queries and predicts memory states before association, improving 3D mask AP on three benchmarks.
tags:
  - AAAI 2027
  - 3D Understanding
  - Online 3D Instance Segmentation
  - Scale Calibration
  - Spatiotemporal State Estimation
content_hash: b3a40b5ce34027c9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/3d_understanding/crossseg3d_segment_3d_instances_online_across_embodiments_via_nonlinear_spatiote/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/3d_understanding/crossseg3d_segment_3d_instances_online_across_embodiments_via_nonlinear_spatiote/) for clean math rendering, diagrams, and cross-venue search.

# CrossSeg3D: Segment 3D Instances Online across Embodiments via Nonlinear Spatiotemporal State Estimation

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.10305](https://arxiv.org/abs/2612.10305)  
**Area**: 3D Representation & Scene Understanding  
**Keywords**: online 3D instance segmentation, cross-embodiment perception, scale calibration, spatiotemporal state estimation  
**Web**: [https://en.papernotes.org/AAAI2027/3d_understanding/crossseg3d_segment_3d_instances_online_across_embodiments_via_nonlinear_spatiote/](https://en.papernotes.org/AAAI2027/3d_understanding/crossseg3d_segment_3d_instances_online_across_embodiments_via_nonlinear_spatiote/)  

## TL;DR

CrossSeg3D calibrates instance queries from a posed RGB-D stream, then predicts and associates historical instance states to produce incremental 3D instance masks, achieving the highest mask AP among the compared methods on ClaraVid, SHIFT, and ScanNet.

## Background & Motivation

Offline 3D instance segmentation can delineate objects on a complete reconstruction, whereas an online system sees only the partial observations that have arrived so far. Even a good single-frame mask must be matched to an existing instance before its newly visible regions can be integrated. AutoSeg3D uses long- and short-term query memory for this purpose, but switching platforms introduces two distinct biases in the match between queries and memory.

First, sensing range and viewpoint can change the scale-dependent query features of objects in the same class or even the same instance. A conditioning signal based on absolute depth does not carry over naturally from indoors to outdoors. Second, even after camera ego-motion has been compensated for, an object may have moved relative to its stored state. If a mismatched query is written back, the next match starts from an already corrupted state.

The goal is therefore not to rescale the 3D coordinates of different platforms, but to make queries more comparable and bring memory up to the current time. **Core idea**: treat instance queries as measurements and instance memory as state; calibrate measurements and predict state before associating and updating memory according to prediction confidence.

## Method

### Overall Architecture

The system receives one posed RGB-D frame at a time: frozen FastSAM produces 2D masks, the front end pools over superpoints using projection and voxel features, and a 3D segmenter produces raw queries, 3D centers, and valid mean depths over supporting superpoints. Spatial Measurement Calibration changes only the query features; Temporal State Prediction reads the calibrated queries and aligns and advances the old memory. Confidence-Gated Association and Recurrent Memory Update decide which instance receives the current evidence, producing incremental 3D instance masks and carrying memory forward to the next frame.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Posed RGB-D<br/>3D query front end"] --> B["Spatial Measurement<br/>Calibration"]
    B --> C["Temporal State<br/>Prediction"]
    B --> D["Confidence-Gated<br/>Association"]
    E["Previous memory"] --> C
    C --> D
    D --> F["Recurrent Memory<br/>Update"]
    F --> G["Current memory and 3D masks"]
```

The diagram shows the online inference flow; training supervision is described below. Each frame reuses the updated memory from the preceding frame without waiting for the full sequence.

### Key Designs

**1. Spatial Measurement Calibration: condition queries on relative depth within the frame**

The Spatial Measurement Calibrator (SMC) computes the mean camera-frame depth of each valid query's supporting superpoint. It takes the logarithm, subtracts the mean log-depth over valid queries in the frame, normalizes by a stabilized standard deviation, and clips the result. If all depths are multiplied by the same positive factor, log-depths shift by the same constant, which mean subtraction removes. The invariance in Eqs. (1)–(2) requires the valid set to remain unchanged and the depth floor to be inactive before and after scaling. It does not imply strict scale invariance of the raw queries, 3D centers, or final masks.

The calibration network uses a Fourier encoding of the canonicalized depth to predict channel-wise scales and shifts for each query. Both are bounded by $\tanh$ and applied to the layer-normalized query as an affine modulation; the result is then added back to the raw query with a small coefficient. This allows relative depth to shape the features without replacing existing appearance and geometry cues with a depth embedding. The calibration network's last layer is zero-initialized, and queries without valid depth follow the identity path.

**2. Temporal State Prediction: advance centers and features before matching**

A memory state stores an instance's query features, 3D center, and velocity. The Temporal State Predictor (TSP) first uses known inter-frame camera motion to transform the old center and velocity into the current frame, separating ego-motion compensation from object motion prediction. It uses the memory features with 3D center encodings as cross-attention queries and the calibrated current measurements as keys and values. Each memory can gather evidence from current observations without committing to a hard assignment yet.

An advection–reaction prior models motion of an instance center separately from the evolution of query features along its trajectory. The implementation uses one first-order characteristic step between successive processed frames rather than solving for the entire dense feature field. The prediction heads produce bounded velocity corrections and query residuals, and the velocity gives a bounded displacement of the aligned center (at most 0.20 m). A separate gate moderates the query residual, and prediction confidence is phased into the step size after warm-up. With zero initialization the model initially preserves the query and takes a constrained constant-velocity step from the aligned velocity prior.

**3. Confidence-Gated Association: fall back when extrapolation is unreliable**

Before assignment, each current query is compared with each memory twice: once against the predicted state and once against the ego-motion-aligned prior. Let $i$ index the measurement query, $k$ the memory instance, and $\eta_{t,k}$ the prediction confidence for that memory. Assignment uses the affinity

$$
A_{t,i,k}=\eta_{t,k}\widehat A_{t,i,k}+(1-\eta_{t,k})A^0_{t,i,k}.
$$

When prediction confidence is low, association relies more on the aligned prior rather than committing to a potentially incorrect displacement. The Hungarian algorithm maximizes total affinity to produce one-to-one query-to-memory assignments. This differs from cross-attention, which can pool evidence from several observations.

**4. Recurrent Memory Update: write observations into memory rather than persisting extrapolated positions**

After matching, the system combines the new and old queries and the new and aligned old centers by observation count. If the memory already contains $n$ observations, the current observation has weight $1/(n+1)$. The velocity update retains the predicted velocity but corrects it with an observed velocity derived from the displacement between the measured center and the aligned prior center. The predicted query and center guide association but are not written directly into persistent memory; unassigned measurements initialize new instances at zero velocity.

### A Worked Example

Consider a chair that has been moved during an indoor scan (illustrative, not a measured result). After a viewpoint change, the new superpoints may cover only the chair back, and the change in range may make the raw query differ from the stored query. SMC adjusts the query based on the chair back's depth relative to other observations in the frame. TSP compensates for camera motion before using current candidate queries to adjust the memory state. If the prediction is unreliable, Hungarian matching can still lean on the aligned prior. On a successful match, the update merges the current measurement with the old state rather than moving the chair directly to the extrapolated position.

### Loss & Training

The spatial stage trains the 3D segmenter and SMC on single-view RGB-D inputs using classification cross-entropy, mask binary cross-entropy, and Dice loss. The temporal stage freezes SMC and trains TSP and the remaining trainable components on consecutive RGB-D clips. In addition to current-frame segmentation, the objective supervises predicted centers and queries, discourages large velocity deviations from the aligned prior, and penalizes confidence collapse. The center, query, and velocity smoothness losses have a weight floor of 0.6 so low-confidence predictions cannot entirely escape supervision. FastSAM is frozen in both stages.

## Key Experimental Results

### Main Results

ClaraVid, SHIFT, and ScanNet represent aerial, ground-level, and indoor scenes, respectively; all were converted to continuous RGB-D streams. AP25 and AP50 are average precision at 3D mask IoU thresholds of 0.25 and 0.50, respectively. The table uses the paper's reproduced comparison; AP is reported as a percentage and gains in percentage points. FPS was measured on one RTX 4090.

| Dataset | CrossSeg3D AP25 / AP50 | Best baseline AP25 / AP50 | AP gain | FPS (ours / AutoSeg3D) |
|---|---:|---|---:|---:|
| ClaraVid | 33.6 / 12.7 | 29.2 / 10.2 (AutoSeg3D) | +4.4 / +2.5 | 4.5 / 4.8 |
| SHIFT | 34.4 / 17.0 | 29.3 / 14.6 (AutoSeg3D) | +5.1 / +2.4 | 4.8 / 5.0 |
| ScanNet | 77.8 / 61.8 | 77.4 / 61.5 (ESAM++-Large; AutoSeg3D ties at AP50) | +0.4 / +0.3 | 9.2 / 9.8 |

CrossSeg3D reaches AP25 of 33.6 on ClaraVid and 34.4 on SHIFT, exceeding AutoSeg3D by 4.4 and 5.1 percentage points, respectively. This is not a speedup: FPS is slightly lower than that baseline in all three scenarios.

Unified training in Table 2 shares only the spatial stage; the temporal stage is still fine-tuned per scenario. Retention is defined as $\mathrm{Ret}=\mathrm{AP}_{\mathrm{uni}}/\mathrm{AP}_{\mathrm{spec}}$ and reported as a percentage. CrossSeg3D retains 83.8%–96.9%; its AP25 / AP50 margins over AutoSeg3D widen to 8.4 / 3.3, 8.2 / 4.5, and 2.5 / 4.6 percentage points, respectively, although its absolute AP is still below that of its own scenario-specific training.

### Ablation Study

Table 3 switches SMC and TSP on or off over the same AutoSeg3D baseline. Each cell reports AP25 / AP50 (%).

| Config | ClaraVid | SHIFT | ScanNet |
|---|---:|---:|---:|
| Neither SMC nor TSP | 29.2 / 10.2 | 29.3 / 14.6 | 77.3 / 61.5 |
| SMC only | 33.2 / 12.3 | 33.8 / 16.6 | 77.6 / 61.7 |
| TSP only | 33.1 / 12.1 | 33.6 / 16.3 | 77.5 / 61.5 |
| Both SMC and TSP | 33.6 / 12.7 | 34.4 / 17.0 | 77.8 / 61.8 |

### Key Findings

- Combining both modules works best on all three benchmarks, but their individual gains are not additive. On ScanNet, adding only TSP ties the base model on AP50.
- The finer-grained ablations in Fig. 3 identify local modulation as the main source of the SMC gain and state prediction as the largest contributor on the two outdoor datasets. On ScanNet, state prediction alone costs 0.1 AP25 points; adding velocity smoothness and confidence gating yields a net gain of 0.2 points.
- On the ClaraVid validation set, Fig. 4 shows that same-instance cosine affinity gains tend to increase with depth-bin separation, whereas different-instance gains remain near zero. In a role-aligned aggregate, prediction also corrects the ordering of a true match that ranked below a hard negative. The affinity figure provides evidence about the mechanism, not a separate measure of identity consistency.

## Highlights & Insights

- SMC removes a common within-frame scale shift rather than forcing every scene into the same physical 3D scale. Retaining a path for the raw query matters for matching because objects at comparable depths still need to remain distinguishable.
- Predicted centers influence assignment but do not become persistent state directly, so association and memory writes use different standards of evidence. Online fusion systems could adopt this separation to avoid letting one unreliable extrapolation permanently change an object's location or identity.

## Limitations & Future Work

- The method depends on posed RGB-D input; using depth and camera ego-motion is not the same as estimating them. Monocular and open-vocabulary extensions are proposed but not evaluated.
- Unified training is not direct transfer of a single complete model to a new platform. A follow-up could evaluate one shared temporal model on an unseen platform and perturb depth and poses independently to diagnose failures.
- AP measures mask quality and FPS measures throughput; neither independently quantifies identity recovery after occlusion or long-term drift. The cached main text has no appendix to corroborate finer implementation details, so this note is limited to the main text.

## Related Work & Insights

- **vs AutoSeg3D**: Both maintain online instance memory with queries; CrossSeg3D adds measurement calibration and pre-association state prediction, with the largest gains on the two outdoor benchmarks.
- **vs ESAM++-Large**: ESAM++-Large improves online perception efficiency with a lightweight feature pyramid. CrossSeg3D emphasizes consistency between measurements and prior states. Its ScanNet mask AP is slightly higher, but its throughput is below the baseline's 14.0 FPS.

## Rating

- Novelty: 4/5; combines relative scale calibration and confidence-aware state prediction in one online instance memory.
- Experimental Thoroughness: 4/5; three scenarios and several ablations support the claims, but long-term identity is not evaluated separately.
- Writing Quality: 4/5; the ablations map clearly onto the method, though a shared spatial stage should be distinguished from a fully unified model.
- Value: 4/5; offers a reusable design for handling misalignment between measurements and memory.
