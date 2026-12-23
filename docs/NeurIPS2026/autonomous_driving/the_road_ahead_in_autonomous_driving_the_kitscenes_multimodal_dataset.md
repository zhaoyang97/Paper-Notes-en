---
title: >-
  [Paper Note] The Road Ahead in Autonomous Driving: The KITScenes Multimodal Dataset
description: >-
  [NeurIPS 2026][Autonomous Driving][Multimodal Dataset] KITScenes Multimodal is a high-fidelity European autonomous driving dataset featuring a synchronized 72.5 MP global-shutter camera suite, 400 m long-range lidars, and 4D imaging radars, paired with production-grade Lanelet2 HD maps covering 62 km² with pixel-accurate 3D regulatory elements and four deployment-oriented spatial benchmarks.
tags:
  - "NeurIPS 2026"
  - "Autonomous Driving"
  - "Multimodal Dataset"
  - "HD Maps"
  - "Lanelet2"
  - "Long-range Monocular Depth"
  - "End-to-End Driving"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/autonomous_driving/the_road_ahead_in_autonomous_driving_the_kitscenes_multimodal_dataset/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/autonomous_driving/the_road_ahead_in_autonomous_driving_the_kitscenes_multimodal_dataset/) for clean math rendering, diagrams, and cross-venue search.

# The Road Ahead in Autonomous Driving: The KITScenes Multimodal Dataset

**Conference**: NeurIPS 2026  
**arXiv**: [2606.02956](https://arxiv.org/abs/2606.02956)  
**Paper**: [https://arxiv.org/abs/2606.02956](https://arxiv.org/abs/2606.02956)  
**Code**: [https://kitscenes.com/](https://kitscenes.com/)  
**Area**: Autonomous Driving
**Keywords**: Multimodal Dataset, HD Maps, Lanelet2, Long-range Monocular Depth, End-to-End Driving  
**Web**: [https://en.papernotes.org/NeurIPS2026/autonomous_driving/the_road_ahead_in_autonomous_driving_the_kitscenes_multimodal_dataset/](https://en.papernotes.org/NeurIPS2026/autonomous_driving/the_road_ahead_in_autonomous_driving_the_kitscenes_multimodal_dataset/)  

## TL;DR
KITScenes Multimodal is a high-fidelity European autonomous driving dataset featuring a synchronized 72.5 MP global-shutter camera suite, 400 m long-range lidars, and 4D imaging radars, paired with production-grade Lanelet2 HD maps covering 62 km² with pixel-accurate 3D regulatory elements and four deployment-oriented spatial benchmarks.

## Background & Motivation
Over the past decade, multimodal benchmark datasets such as nuScenes, Waymo Open Dataset, and Argoverse 2 have driven rapid advances across autonomous driving perception, prediction, and end-to-end planning. However, existing public datasets remain geographically and geometrically skewed toward the gridded, wide roadways of North America and Asia. Their sensor rigs predominantly rely on rolling-shutter cameras and mid-range lidar units with effective ranges rarely exceeding 100 to 200 meters, suffering from severe point-density drop-offs and temporal mismatch between sensor modalities. Concurrently, public HD maps in these datasets omit regulatory road structure and semantic connectivity, restricting lane representations to simplified geometric polylines without explicit links to 3D traffic lights and regulatory traffic signs. Consequently, the intricate spatial layouts of European cities—characterized by irregular radial street networks, complex roundabouts, narrow corridors, and dense multimodal traffic—remain largely absent from modern driving benchmarks.

As embodied spatial AI moves toward Level 4 autonomy, perception and planning models are hitting apparent performance plateaus on legacy benchmarks that mask critical failure modes in real-world deployment. Online HD map construction models saturate on simple geometric lane dividers while remaining unable to infer lane-to-sign regulatory topology; state-of-the-art monocular depth foundation models degrade precipitously past 100 meters due to the absence of distant lidar ground truth; neural novel view synthesis methods achieve high photometric reconstruction on driven paths but suffer catastrophic 3D structural distortions under lateral viewpoint shifts; and end-to-end trajectory planners evaluated primarily via open-loop displacement errors overlook map compliance, obstacle collisions, and multi-modal maneuver admissibility.

To bridge the gap between idealized perception benchmarks and the rigorous spatial demands of real-world urban navigation, researchers from the Karlsruhe Institute of Technology (KIT) and the FZI Research Center for Information Technology introduced KITScenes Multimodal. **Core idea: build a European high-fidelity multimodal dataset anchored by production-grade Lanelet2 HD maps with reprojection-accurate 3D regulatory structures and full topological connectivity, paired with a 72.5 MP global-shutter camera suite and 400 m lidar sensing to establish rigorous spatial intelligence benchmarks across online topological mapping, long-range depth, novel view synthesis, and map-grounded end-to-end driving.**

## Method

### Overall Architecture
The KITScenes Multimodal ecosystem integrates a production-grade sensor platform, high-fidelity post-processing pipelines, a dual-layer Lanelet2 HD mapping architecture, and four downstream embodied spatial learning benchmarks. The recording platform features 9 industrial global-shutter cameras (72.5 MP total resolution per frame), 7 lidars spanning both 905 nm and 1550 nm wavelengths (exceeding 400 m range), 3 long-range 4D imaging radars, and redundant dual RTK GNSS/INS localization. Raw data undergoes chromatic-aberration-corrected demosaicing (AMaZE), visually lossless JPEGLI compression, and privacy-preserving natural inpainting (DNAT). The accompanying HD maps integrate 6 cm municipal aerial orthophotos with georeferenced onboard sensor scans to generate 3D polylines across 29 road-feature classes and 120 German StVO traffic sign classes, topologically bound to individual lanelets and validated closed-loop in the open-source Autoware stack.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    subgraph S1["Sensing Platform & Data Acquisition"]
        direction TB
        A["Multimodal Sensor Suite<br/>9 Cameras + 7 Lidars + 3 Imaging Radars + Dual GNSS/INS"] --> B["Hardware Synchronization & Calibration<br/>Global shutter alignment + Joint ICP & Differentiable Splatting"]
    end
    subgraph S2["High-Fidelity Processing & HD Mapping"]
        direction TB
        B --> C["High-Fidelity Processing & Privacy<br/>AMaZE demosaicing + JPEGLI compression + DNAT inpainting"]
        C --> D["Dual-Layer Semantic Lanelet2 Mapping<br/>Aerial-ground fusion + Reprojection-accurate 3D elements + Topological links"]
    end
    subgraph S3["Spatial Benchmarks & Validation"]
        direction TB
        D --> E["Geo-Disjoint Split Protocol<br/>Polygon-based allocation with 70m/100m buffers"]
        E --> F["Four Spatial Intelligence Benchmarks<br/>MapQR-Topo mapping / 400m depth / Lateral NVS / Map-grounded E2E"]
        D --> G["Closed-Loop Autoware Validation<br/>ROS 2 simulation and real-world robotaxi trials"]
    end
```

### Key Designs

**1. Fully Synchronized Ultra-High-Resolution Long-Range Sensor Suite: Eliminating Rolling-Shutter Distortions and Range Truncation**
To overcome motion blur, rolling-shutter jelly effects, and cross-modal temporal lag, KITScenes deploys six 7.1 MP surround cameras, one 16.2 MP long-range front camera, and a tilted stereo pair, all utilizing Lucid Vision hardware with Sony global-shutter sensors and low-distortion Fujinon lenses. The lidar suite integrates one 128-channel top mechanical scanner (Velodyne VLS128 / Hesai OT128), two tilted corner units (Hesai XT32), and four 1550 nm Seyond Falcon K1 automotive solid-state lidars. The fused point cloud averages 906.4k points per frame (peaking over 1.2M points) with an effective sensing horizon extending to 409.2 m. Calibration uses stationary standstill reference frames to solve joint multi-lidar and radar ICP, alongside differentiable splatting alignment of retro-reflective lidar returns against segmented traffic signs and plates, achieving sub-pixel camera intrinsics and extrinsic errors below 0.1° and 1 cm.

**2. Production-Grade Dual-Layer Lanelet2 HD Maps: Grounding Online Perception in Regulatory Logic and Autoware Compatibility**
Rather than providing disconnected geometric polylines, KITScenes models 62 km² of urban terrain using the open-source Lanelet2 graph standard. Map generation follows a two-tier annotation protocol: top-down road layout, lane geometry, 29 surface marking categories, and lane centerlines are drafted from 6 cm municipal aerial photography; elevated features—including 120 observed German StVO traffic sign classes, 4 traffic light categories, and support poles—are localized directly from calibrated onboard lidar and camera scans to achieve reprojection-accurate pixel alignment. Every regulatory sign and signal is explicitly linked to its governing lanelets. The resulting maps are validated through automated topology checkers and directly executed in closed-loop autonomous driving trials using the Autoware ROS 2 stack.

**3. Online Topological Map Construction with Geo-Disjoint Partitioning: Exposing Generalization Gaps Beyond Simple Geometric Primitives**
To benchmark full relational map inference and prevent models from memorizing geographic map priors, the dataset introduces the MapQR-Topo baseline and a geo-disjoint split protocol. MapQR-Topo augments a query-based vectorized map detector with a Graph Neural Network (GNN) relation head that predicts pairwise edges across detected road borders, centerlines, and traffic signs. Evaluation employs Hungarian matching with Chamfer distance cost to compute a topology average precision ($\text{AP}_{\text{Topo}}$) decoupled from rigid Euclidean distance thresholds. Furthermore, scenes are partitioned across non-overlapping geographic polygons with strict spatial buffers (70 m for validation, 100 m for testing), with all ground-truth map layers strictly withheld in the test split.

**4. Map-Grounded and Geometry-Consistent Benchmark Formulation: Revealing Concealed Failure Modes in Depth, NVS, and Planning**
To bridge the gap between aggregate metrics and physical safety in autonomous driving, three novel evaluation protocols are established. In monocular depth estimation, a temporal multi-lidar fusion ground truth extending past 400 m enables range-stratified evaluation across close (0–100 m), medium (100–200 m), and far (>200 m) intervals. In novel view synthesis, where photometric metrics overlook fine structural warping, the dataset introduces a map-based lateral NVS benchmark: 3D traffic signs from the HD map are reprojected into synthesized views shifted laterally by $\Delta y \in \{-3, \dots, +3\}\text{ m}$, and open-vocabulary detection recall (OWLv2) is measured under lidar-based occlusion filtering. In end-to-end driving, trajectory predictions are evaluated against HD map boundaries and dynamic occupancy to measure drivable-surface survival, collision-free rate, centerline distance, and the Multi-Maneuver Score (MMS) across multi-modal admissible paths.

### Loss & Training
The benchmark tasks formalize learning and evaluation objectives as follows:
1. **Online Map Topology Prediction (MapQR-Topo)**: Given predicted tokens $\hat{\mathcal{V}}$ and ground-truth elements $\mathcal{V}$, global bipartite matching yields assignment $\sigma = \arg\min_{\sigma} \sum_{i} \mathcal{L}_{\text{match}}(v_i, \hat{v}_{\sigma(i)})$. The GNN edge prediction head is optimized via binary cross-entropy with a negative-edge weighting factor $\lambda_{\text{neg}}$ to counter class imbalance:
$$\mathcal{L}_{\text{topo}} = -\sum_{(i,j) \in \mathcal{E}} \log P(e_{ij}=1) - \sum_{(i,j) \notin \mathcal{E}} \lambda_{\text{neg}} \log (1 - P(e_{ij}=0))$$
2. **Range-Stratified Depth Evaluation**: Evaluated using absolute relative error ($\text{AbsRel}$) and threshold accuracy ($\delta_1 = \max(d/\hat{d}, \hat{d}/d) < 1.25$):
$$\text{AbsRel} = \frac{1}{|M|} \sum_{p \in M} \frac{|d(p) - \hat{d}(p)|}{d(p)}$$
3. **Multi-Maneuver Score (MMS)**: Predicted 3-second trajectories are linearly extrapolated to 5 seconds and scored against the best matching admissible human maneuver among at least three candidates per scene, evaluating kinodynamic feasibility, comfort, and instruction adherence.

## Key Experimental Results

### Main Results
The authors benchmarked leading representative models across the four proposed spatial tasks.

**Table 1: Online HD Map Perception Evaluation on KITScenes Multimodal (Chamfer AP at 0.5/1.0/1.5 m thresholds and Topology AP)**

| Model | $\text{AP}_{\text{LM}}$ (Lane Markings) | $\text{AP}_{\text{LC}}$ (Centerlines) | $\text{AP}_{\text{RI}}$ (Road Infra.) | $\text{AP}_{\text{TL}}$ (Traffic Lights) | $\text{AP}_{\text{TS}}$ (Traffic Signs) | $\text{AP}_{\text{RM}}$ (Road Markings) | $\text{AP}_{\text{Topo}}$ (Topology) |
|---|---|---|---|---|---|---|---|
| MapTRv2 | 5.1 | 18.0 | 6.7 | 5.8 | 3.0 | 8.1 | — |
| SDTagNet | 4.5 | 19.4 | 7.1 | 6.3 | 2.4 | 9.0 | — |
| MapQR-Topo | 4.1 | 16.0 | 5.9 | 3.6 | 1.9 | 5.6 | 16.4 |

*Note: Classes are grouped into 6 categories: LM (11 classes including borders/dividers/crossings), LC (centerlines), RI (8 classes including curbstones/barriers/walls), TL (4 classes of 3D traffic lights), TS (120 German traffic sign classes), and RM (11 road arrows and speed markings). Performance drops sharply compared to legacy benchmarks.*

**Table 2: Range-Stratified Metric Depth Estimation Revealing Critical Ranking Inversions**

| Method | 0–100 m $\text{AbsRel} \downarrow$ | 0–100 m $\delta_1 \uparrow$ | 100–200 m $\text{AbsRel} \downarrow$ | 100–200 m $\delta_1 \uparrow$ | >200 m $\text{AbsRel} \downarrow$ | >200 m $\delta_1 \uparrow$ | Overall $\text{AbsRel} \downarrow$ | Overall $\delta_1 \uparrow$ |
|---|---|---|---|---|---|---|---|---|
| UniDAC | 0.386 | 24.12% | **0.302** | **40.17%** | **0.540** | **1.78%** | 0.384 | 24.36% |
| Depth Anything 3 | 0.278 | 48.64% | 0.472 | 12.32% | 0.689 | 0.86% | 0.282 | 47.91% |
| MapAnything | **0.149** | **83.04%** | 0.485 | 16.34% | 0.772 | 0.03% | **0.156** | **81.70%** |

**Table 3: Zero-Shot End-to-End Driving Results on 200 Nine-Second Samples (Evaluated at the 3 s Horizon)**

| Model | FDE@3s $\downarrow$ | ADE@3s $\downarrow$ | Drivable Survival $\uparrow$ (%) | Collision-Free $\uparrow$ (%) | Centerline Dist. $\downarrow$ (m) | MMS (Multi-Maneuver) $\uparrow$ |
|---|---|---|---|---|---|---|
| UniAD | 4.85 | 2.43 | 55.5 | 80.9 | 0.84 | 3.44 |
| DMAD | 4.49 | 2.30 | 58.4 | 85.0 | 0.59 | 3.43 |
| SSR (non-temp.) | 7.57 | 3.97 | 65.9 | 78.0 | 0.68 | **3.99** |
| SSR (temporal) | 5.05 | 2.49 | 67.6 | 79.8 | 0.78 | 3.90 |
| Epona (AR, 10 steps) | 7.70 | 3.62 | 63.0 | 81.5 | 0.62 | 2.70 |
| Epona (AR, 100 steps) | 6.04 | 2.86 | 57.2 | 82.1 | 0.66 | 3.20 |
| Epona (SS, 10 steps) | 3.98 | 1.99 | **81.5** | 97.7 | **0.46** | 3.29 |
| Epona (SS, 100 steps) | **3.99** | **1.97** | 78.6 | **98.3** | 0.47 | 3.38 |

### Ablation Study

**Table 4: Traffic Sign Detection Recall of ReconDrive Under Lateral Viewpoint Shifts**

| Evaluation Scale | Real Photo (Upper Bound) $\uparrow$ | -3 m | -2 m | -1 m | 0 m (Driven Path) | +1 m | +2 m | +3 m |
|---|---|---|---|---|---|---|---|---|
| Low Res ($280 \times 518$) | 19.7% | 4.1% (-79.2%) | 6.7% (-66.0%) | 11.4% (-42.1%) | 18.2% (-7.6%) | 11.0% (-44.2%) | 5.5% (-72.1%) | 3.7% (-81.2%) |
| High Res ($1600 \times 2844$) | 21.6% | 3.4% (-84.3%) | 5.5% (-74.5%) | 9.5% (-56.0%) | 15.6% (-27.8%) | 9.4% (-56.5%) | 4.6% (-78.7%) | 3.0% (-86.1%) |

*Note: Percentages in parentheses indicate relative performance loss compared to detector recall on real photographs.*

### Key Findings
- **Aggregate Metrics Obscure Severe Depth Ranking Inversions**: MapAnything dominates near-range estimation (0–100 m $\delta_1 = 83.04\%$) and achieves the top overall score, yet degrades completely beyond 200 m ($\delta_1 = 0.03\%$). Conversely, UniDAC—ranked lowest overall—achieves the strongest long-range metric depth estimation ($40.17\%$ and $1.78\%$ $\delta_1$). Crucially, no foundation model reliably predicts depth beyond 200 m.
- **Full Regulatory Semantics Collapse Online Mapping Performance**: Whereas online map construction models achieve APs near 70% on simplified legacy benchmarks, their precision drops into single digits on KITScenes (centerline AP tops at 19.4%), demonstrating that predicting real-world 3D elements and regulatory signs is far from solved. Incorporating SD navigation priors (SDTagNet) proves essential for stabilizing predictions.
- **Photometric Consistency Fails to Guarantee 3D Geometric Fidelity in NVS**: While ReconDrive achieves a high reconstruction PSNR of 32.42 dB on the driven path, lateral translation reveals sharp structural collapse: sign detection recall drops by more than 80% at $\pm 3\text{ m}$, exposing severe multi-view geometric inconsistency concealed by conventional photometric metrics.
- **Tension Between Open-Loop Tracking and Multimodal Intent Alignment**: Diffusion world models with large-scale pretraining (Epona) yield the lowest ADE/FDE and highest collision-free rates due to strong kinematic priors, but trail behind navigation-conditioned models (UniAD, SSR) under the Multi-Maneuver Score (MMS) when matching diverse admissible turn maneuvers.

## Highlights & Insights
- **Production-Grade Lanelet2 Maps with Open-Source Stack Verification**: This is the first public autonomous driving dataset providing full 3D reprojection-accurate regulatory elements across 62 km² that are validated through closed-loop driving trials in the open-source Autoware stack.
- **Uncovering the Long-Range Depth Illusion**: Leveraging 400 m lidars and 16.2 MP cameras, the benchmark systematically proves that current vision foundation models fail in highway-speed stopping distances (100–200 m+), establishing an indispensable testbed for long-range spatial learning.
- **Task-Driven Geometry Probing for Neural Rendering**: Replacing passive image-space metrics with map-anchored object detection recall under lateral shifts provides an elegant, reproducible methodology for diagnosing geometric distortions in autonomous driving simulation.

## Limitations & Future Work
- **Absence of 3D Dynamic Object Bounding Boxes in Initial Release**: The authors note that 3D bounding boxes, multi-object tracks, and dynamic agent instance segmentations are omitted in this release and will be provided in subsequent iterations.
- **Dataset Duration Relative to Pretraining Corpora**: At 5.7 recorded hours (162 km), the dataset is smaller in total volume than raw sensor corpora like nuPlan (~120 h), positioning it primarily as a high-fidelity evaluation and fine-tuning benchmark rather than an uncurated pretraining pool.
- **Open-Loop Evaluation in End-to-End Driving**: While the released Lanelet2 HD maps natively support closed-loop simulation in Autoware, the headline end-to-end driving benchmark reports open-loop trajectory predictions on logged episodes, leaving interactive closed-loop evaluation for future work.

## Related Work & Insights
- **vs nuScenes & Argoverse 2**: nuScenes spans only 5 km² with ~100 m lidar range and 8.4 MP rolling-shutter cameras, while AV2 lacks explicit 3D traffic light/sign regulatory topology. KITScenes provides triple the lidar point density, twice the sensing range, 72.5 MP global-shutter surround vision, and production-grade Lanelet2 maps.
- **vs OpenLane-V2**: OpenLane-V2 overlays 2D graph linkages on legacy nuScenes/AV2 sensor frames; KITScenes delivers metric 3D Lanelet2 topological maps directly compatible with robotics planning software.
- **vs KITTI & KITTI-360**: Building upon the pioneering legacy of KITTI from the same institution, KITScenes expands from small-scale forward-facing stereos to full 360° high-resolution multimodal sensing across three distinct metropolitan areas with complex European layouts.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering European dataset featuring full Lanelet2 regulatory topology, 72.5 MP global-shutter vision, and 400 m lidar ground truth.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarking across four distinct spatial domains with rigorous diagnostic analyses of long-range depth and lateral NVS geometry.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured paper with meticulous hardware specifications, clear calibration workflows, and exhaustive appendix details.
- Value: ⭐⭐⭐⭐⭐ A landmark benchmark establishing critical spatial challenges for L4 embodied autonomous driving and neural simulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Intend, Reflect, Refine: An Adaptive Multimodal Reflection Framework for Autonomous Driving](https://en.papernotes.org/NeurIPS2026/autonomous_driving/intend_reflect_refine_an_adaptive_multimodal_reflection_framework_for_autonomous/)
- [\[NeurIPS 2026\] nuReasoning: A Reasoning-Centric Dataset and Benchmark for Long-Tail Autonomous Driving](nureasoning_a_reasoning-centric_dataset_and_benchmark_for_long-tail_autonomous_d.md)
- [\[NeurIPS 2026\] Controllable Road Marking Generation](https://en.papernotes.org/NeurIPS2026/autonomous_driving/controllable_road_marking_generation/)
- [\[CVPR 2026\] URScenes: A Multi-scenario Dataset for Unstructured Road Environments](../../CVPR2026/autonomous_driving/urscenes_a_multi-scenario_dataset_for_unstructured_road_environments.md)
- [\[CVPR 2026\] MindDriver: Introducing Progressive Multimodal Reasoning for Autonomous Driving](../../CVPR2026/autonomous_driving/minddriver_introducing_progressive_multimodal_reasoning_for_autonomous_driving.md)

</div>

<!-- RELATED:END -->
