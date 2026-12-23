---
title: >-
  [Paper Note] GMOS: Grounding Moving Object Segmentation in 3D Space and Time
description: >-
  [NeurIPS 2026][segmentation][moving object segmentation] Proposes GMOS, an auxiliary-free framework that grounds moving object segmentation in 3D space and time, achieving state-of-the-art accuracy on MOS and MOS-I benchmarks.
tags:
  - NeurIPS 2026
  - segmentation
  - moving object segmentation
  - 3D-aware perception
  - video object segmentation
date: 2026-10-30
content_hash: d922e29f87efbbfc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/segmentation/gmos_grounding_moving_object_segmentation_in_3d_space_and_time/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/segmentation/gmos_grounding_moving_object_segmentation_in_3d_space_and_time/) for clean math rendering, diagrams, and cross-venue search.

# GMOS: Grounding Moving Object Segmentation in 3D Space and Time

**Conference**: NeurIPS 2026  
**arXiv**: [2605.30352](https://arxiv.org/abs/2605.30352)  
**Code**: [https://www.robots.ox.ac.uk/vgg/research/gmos/](https://www.robots.ox.ac.uk/vgg/research/gmos/)  
**Area**: Segmentation  
**Keywords**: Moving Object Segmentation, 3D-aware, Instantaneous Motion, Proposer-Propagator Framework, Video Object Segmentation  
**Web**: [https://en.papernotes.org/NeurIPS2026/segmentation/gmos_grounding_moving_object_segmentation_in_3d_space_and_time/](https://en.papernotes.org/NeurIPS2026/segmentation/gmos_grounding_moving_object_segmentation_in_3d_space_and_time/)  

## TL;DR
Addressing the heavy reliance of conventional moving object segmentation on pre-computed 2D optical flow/trajectories and coarse sequence-level motion assumptions, GMOS grounds segmentation directly in 3D space and time from raw RGB video, achieving new state-of-the-art results across MOS and fine-grained MOS-I benchmarks while running significantly faster.

## Background & Motivation
Moving Object Segmentation (MOS) aims to discover, segment, and track objects that move independently of the camera, serving as a core component in autonomous driving, camouflaged object detection, robotic surveillance, and dynamic 3D/4D scene reconstruction. Despite substantial recent progress, existing MOS methods exhibit two fundamental bottlenecks: first, they lack 3D spatial awareness and remain vulnerable to strong camera-induced depth parallax. This fragility stems from their rigid dependency on pre-computed 2D auxiliary modalities, such as optical flow or long-range point trajectories, which fail to capture true 3D spatial geometry and incur hefty computational overhead. Second, established benchmarks implicitly presume that objects remain in motion across entire video clips, leading models to treat motion as a static sequence-level property and completely ignore each object's per-frame instantaneous motion dynamics.

The core tension lies in the challenge of separating camera parallax from independent physical motion: while 2D optical flow and point tracks attempt to cluster motion patterns on the 2D pixel plane, camera rotations and parallax inevitably contaminate these cues, generating severe false-positive predictions on static backgrounds. Furthermore, relying on long-term trajectory smoothing prevents models from responding to instantaneous state switches (e.g., an animal resting, a pedestrian pausing, or a placed item stopping). Meanwhile, feed-forward 3D reconstruction foundations demonstrate that rich geometric representations extracted over a brief temporal window (approximately 0.5s) can already disentangle camera egomotion from object displacement without auxiliary inputs.

This paper tackles both issues by grounding moving object segmentation directly in 3D space and continuous time without pre-computed optical flow or tracking. **The core idea is to fuse 4D geometric priors from a feed-forward 3D encoder ($\pi^3$) with dense objectness priors from SAM2 to jointly predict instance masks and instantaneous motion states, modulated by an adversarial confidence objective to suppress transition label noise and linked across time via an online/offline stateful propagator.**

## Method

### Overall Architecture
GMOS adopts a modular proposer-propagator paradigm operating purely on RGB video frames. For any given timestamp $t$, the GMOS proposer processes a short sliding temporal window (typically 5 frames spanning $\sim 0.5$s) centered at $t$. It jointly predicts $N$ per-object candidate proposals consisting of binary segmentation masks, instantaneous motion state probabilities, estimated mask IoUs, and learnable confidence scores. Subsequently, the GMOS propagator leverages a SAM2 video predictor state machine to associate these instantaneous frame proposals into coherent, identity-preserving spatiotemporal tracks. For latency-critical streaming scenarios, GMOS also introduces GMOS-S, a lightweight foreground-background variant that eliminates the transformer query decoder and propagator, directly outputting instantaneous per-frame binary motion masks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw RGB Video Sliding Window<br/>5 frames (~0.5s duration)"] --> B["Dual Geometric & Segmentation Encoders<br/>Frozen π³ + Frozen SAM2"]
    B --> C["Cross-Modal Feature Fusion & Self-Attention<br/>Bilinear alignment + channel projection"]
    C --> D["Two-Way Transformer Decoder & Multi-Head Outputs<br/>Masks / Motion States / IoU / Confidence"]
    D --> E["Adversarial Confidence-Modulated Loss<br/>Dynamic attenuation of transition label noise"]
    E --> F["Stateful Propagation & Temporal Association<br/>SAM2-based track addition & reinforcement"]
    F --> G["Temporally Fine-Grained Segmentation & Tracking"]
```

### Key Designs

**1. Dual-Branch Spatiotemporal Geometry and Objectness Fusion**

Prior methods depend on pre-computed 2D optical flow or trajectory heuristics that struggle when moving cameras induce large parallax. GMOS discards all auxiliary 2D pre-processing and instead extracts 3D-aware features directly from a short temporal window $[t-n, t+n]$ using a frozen feed-forward geometric foundation encoder ($\pi^3$). Cross-frame attention within $\pi^3$ naturally embeds 3D correspondence, allowing GMOS to retain only the central frame's bottleneck feature $f_t^{\text{geo}} \in \mathbb{R}^{h_g \times w_g \times d_g}$ to disentangle egomotion parallax from true physical object movement. To compensate for the lack of fine-grained instance boundary details in geometric representations, a frozen SAM2 visual encoder simultaneously processes the central frame $I_t$, producing high-resolution segmentation features $f_t^{\text{seg}} \in \mathbb{R}^{h \times w \times d}$. By bilinearly interpolating the geometric features to match the spatial dimensions of the segmentation features, concatenating them along channels, and passing them through a lightweight transformer self-attention block, GMOS establishes a rich representation marrying 3D spatial awareness with precise visual objectness.

**2. Query-Based Joint Proposal Decoding with Split Confidence Regularization**

Over the fused representation, GMOS instantiates $N$ learnable object queries $\{q^{(i)}\}_{i=1}^N$ within a two-way transformer decoder, alternately updating query embeddings $q_t^{*(i)}$ and dense visual features. Each query drives a hypernetwork MLP that dot-products with upsampled feature maps to yield an instance mask $\hat{M}_t^{(i)}$, while independent linear heads predict instantaneous motion probability $\hat{m}_t^{(i)} \in [0, 1]$, expected mask quality $\hat{u}_t^{(i)}$, and a scalar confidence $\hat{c}_t^{(i)} \in [0, 1]$. To overcome the inevitable label ambiguity occurring at transitions between motion and rest (such as a pedestrian coming to a halt, where sharp 0/1 binary boundaries introduce severe gradient noise), the training objective dynamically scales supervision using rescaled confidence $\tilde{c} = (c_{\max}-1)\hat{c} + 1 \in [1, c_{\max}]$:

$$\mathcal{L} = \lambda_{\text{iou}}\mathcal{L}_{\text{iou}} + \tilde{c}\bigl(\lambda_{\text{mask}}\mathcal{L}_{\text{mask}} + \lambda_{\text{motion}}\mathcal{L}_{\text{motion}}\bigr) - \bigl[\lambda_{\text{conf}}^{\text{mov}}m + \lambda_{\text{conf}}^{\text{sta}}(1-m)\bigr]\log \tilde{c}$$

On unambiguous frames, the logarithmic penalty forces the model to raise confidence to obtain regularizer rewards. On noisy transition frames where mask and motion errors surge, the model lowers $\tilde{c}$ to attenuate gradient disruption in exchange for a modest penalty. Because predicting empty masks for static scenes is trivial compared to delineating active moving boundaries, the regularizer explicitly decouples moving ($m=1$) and static ($m=0$) coefficients ($\lambda_{\text{conf}}^{\text{mov}}$ vs. $\lambda_{\text{conf}}^{\text{sta}}$), preventing trivial static frames from dominating the confidence scale.

**3. State-Machine Temporal Tracking with Online Injection and Bidirectional Refinement**

To associate per-frame proposals across long video horizons without introducing drifting, GMOS deploys a tracking engine built upon SAM2's prompt memory state. At each frame, propagated masks $\tilde{M}_t$ are matched against filtered high-quality proposals via Hungarian assignment. When an incoming moving proposal exhibits low overlap with all active tracks (below new-track threshold $\tau_{\text{new}}$), it is instantiated as an independent new object track (**Addition**). When a proposal matches an active track with high IoU (above match threshold $\tau_{\text{match}}$), its mask is injected into SAM2 as an updated conditioning prompt, effectively suppressing long-term appearance drift (**Reinforcement**). If an active track receives no matching moving proposal in frame $t$, its spatial track is maintained while its instantaneous motion label is marked static ($\tilde{m}_t^{(i)} = 0$). In the offline setting, an anchor frame $t^\star$ exhibiting the highest aggregate predicted IoU is selected from the initial online pass, followed by bidirectional propagation that guarantees complete lifespan mask coverage for conventional MOS benchmarks.

### Loss & Training
GMOS is trained on a combined dataset of 14,171 videos (782K annotated frames) spanning synthetic animations (Kubric, PointOdyssey, DynamicReplica), real-world dynamic sequences from the newly curated GMOS-2K benchmark, and static clips from Mannequin Challenge. Crucially, the Mannequin Challenge clips present camera motions around static subjects, training the model to suppress parallax false positives. Training uses AdamW with learning rate $1 \times 10^{-4}$, weight decay 0.01, and cosine decay with 2,000 warmup steps over 2 days on 2 NVIDIA RTX A6000 GPUs. The loss coefficients are set to $(\lambda_{\text{mask}}, \lambda_{\text{motion}}, \lambda_{\text{iou}}, \lambda_{\text{conf}}^{\text{mov}}, \lambda_{\text{conf}}^{\text{sta}}) = (20, 1, 1, 0.1, 0.001)$ with confidence ceiling $c_{\max} = 5$.

## Key Experimental Results

### Main Results
Evaluation is conducted on both the novel fine-grained MOS-I benchmark (measuring active-frame accuracy $\mathcal{J}_{\text{mov}}$, false-positive count FP count, and mean temporal IoU mtIoU) and standard sequence-level MOS benchmarks.

| Benchmark | Metric | GMOS (Ours) | GMOS (Online) | SegAnyMo (CVPR25) | FlowSAM (ACCV24) | Gain vs. Prev. SOTA |
|---|---|---|---|---|---|---|
| **YTVOS19-IM** | mtIoU $\uparrow$ | **63.4** | **64.2** | 55.9 | 21.1 | **+8.3%** |
| YTVOS19-IM | $\mathcal{J}_{\text{mov}} \uparrow$ | 76.6 | 76.4 | 63.2 | 62.8 | **+13.4%** |
| YTVOS19-IM | FP count $\downarrow$ | 0.238 | **0.197** | 0.320 | 3.085 | **-0.123** |
| **DAVIS17-IM** | mtIoU $\uparrow$ | **72.9** | **72.9** | 67.0 | 22.7 | **+5.9%** |
| DAVIS17-IM | $\mathcal{J}_{\text{mov}} \uparrow$ | **84.2** | 83.5 | 81.7 | 75.3 | **+2.5%** |
| DAVIS17-IM | FP count $\downarrow$ | 0.079 | **0.075** | 0.253 | 4.101 | **-0.178** |

In conventional sequence-level MOS evaluation, GMOS establishes commanding leads on YTVOS19-M ($\mathcal{J}=79.9\% / \mathcal{F}=82.2\%$, gaining $+13.3\%$ and $+14.0\%$ over SegAnyMo) and MoCA camouflaged animal detection (Success Rate of 0.837 vs. 0.675, a $+0.162$ margin). Furthermore, GMOS delivers per-frame inference in 0.38s (and 0.26s for GMOS-S), representing an order-of-magnitude speedup over SegAnyMo's 4.06s latency.

### Ablation Study
Ablation experiments conducted on DAVIS17-IM isolate the contributions of model encoders, supervision sources, and confidence modulation (evaluated on proposer outputs alone):

| Configuration | mtIoU $\uparrow$ | $\mathcal{J}_{\text{mov}} \uparrow$ | FP count $\downarrow$ | Note |
|---|---|---|---|---|
| **Full Proposer (Default)** | **68.7** | **82.2** | **0.147** | Complete pipeline with $\pi^3$ + SAM2 + confidence loss |
| w/o Geometric Encoder ($\pi^3$) | 57.9 | 74.8 | 0.174 | Severe parallax confusion and degraded grounding |
| Geometric replaced with VGGT | 67.4 | 80.4 | 0.112 | Suboptimal 4D disentanglement compared to $\pi^3$ |
| w/o Segmentation Encoder (SAM2) | 62.1 | 77.1 | 0.075 | Sharp drop in mask quality despite low false positives |
| w/o Confidence Loss | 65.4 | 81.9 | 0.192 | Label noise at transition boundaries degrades mtIoU |
| Synthetic Data Only | 53.0 | 65.0 | 0.097 | Synthetic-to-real domain gap impairs segmentation |
| w/o Static Data (Mannequin) | 67.4 | 82.1 | 0.170 | Higher false-positive count due to unpenalized parallax |

### Key Findings
- **3D Geometry is Indispensable for Disentanglement**: Removing the geometric encoder induces a catastrophic 10.8% drop in mtIoU, demonstrating that 2D segmentation models cannot inherently distinguish physical motion from camera motion.
- **Static Scene Supervision Mitigates Parallax**: Introducing the Mannequin Challenge frozen sequences reduces the false-positive rate from 0.170 to 0.147, teaching the network that camera sweeps across static geometry should produce empty motion masks.
- **Online Streaming Parallels Offline Accuracy**: In the MOS-I setting, the online causal procedure achieves identical mtIoU (72.9%) and an even lower FP count (0.075 vs. 0.079) compared to the bidirectional offline pass, confirming that a 0.5s local geometric window contains ample instantaneous motion evidence without risking backward false-positive leakage.

## Highlights & Insights
- **Auxiliary-Free 3D Grounded Paradigm**: GMOS departs from decades of reliance on external 2D optical flow estimators, demonstrating that modern feed-forward 3D reconstruction encoders provide cleaner, parallax-free motion signals at a fraction of the runtime.
- **Instantaneous Motion Formalization (MOS-I & GMOS-2K)**: By replacing the artificial assumption that moving objects stay active across whole clips with frame-level motion interval annotations, the work aligns benchmark evaluation with real-world dynamic perception.
- **Asymmetric Adversarial Confidence Tuning**: Decoupling the confidence regularizer across moving and static ground-truth states prevents the network from collapsing into trivial empty-mask confidence hacking.

## Limitations & Future Work
- **Admitted Limitations**: Objects undergoing extremely subtle, slow deformations or heavily obscured by dense foreground clutter within the 0.5s temporal window can occasionally be missed during initial track registration.
- **Future Directions**: Integrating explicit metric 3D bounding box predictions or fusing raw LiDAR/depth streams could bridge GMOS masks directly into 3D occupancy forecasting for embodied physical agents.

## Related Work & Insights
- **vs. FlowSAM / SegAnyMo**: While FlowSAM and SegAnyMo rely on error-prone external optical flow or long-term point trajectories requiring seconds of computation per frame, GMOS directly infuses 3D geometric foundation representations into SAM2, achieving real-time streaming capability and superior parallax resistance.
- **vs. GeoMotion**: GeoMotion similarly leverages 3D latent geometry but restricts itself to single-mask binary motion segmentation; GMOS expands the paradigm to multi-instance query decoding, state-machine tracking, and fine-grained instantaneous state estimation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering formulation that grounds moving object segmentation in 3D geometry and instantaneous time without auxiliary inputs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous validation across traditional MOS, novel MOS-I, unsupervised VOS, and multi-component ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear narrative, elegant mathematical formulations, and thorough structural clarity.
- Value: ⭐⭐⭐⭐⭐ Eliminates the optical flow dependency bottleneck, offering an invaluable motion segmentation foundation for dynamic 4D Gaussian Splatting and robotics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] When Predicting Nothing Beats SAM 3: Revisiting Evaluation in Video Object Segmentation](https://en.papernotes.org/NeurIPS2026/segmentation/when_predicting_nothing_beats_sam_3_revisiting_evaluation_in_video_objec/)
- [\[CVPR 2026\] DIMOS: Disentangling Instance-level Moving Object Segmentation](../../CVPR2026/segmentation/dimos_disentangling_instance-level_moving_object_segmentation.md)
- [\[NeurIPS 2026\] Geometry-Guided Semantic Reconstruction for 3D Instance Segmentation](https://en.papernotes.org/NeurIPS2026/segmentation/geometry_guided_semantic_reconstruction_for_3d_instance_segmentation/)
- [\[ECCV 2024\] Unsupervised Moving Object Segmentation with Atmospheric Turbulence](../../ECCV2024/segmentation/unsupervised_moving_object_segmentation_with_atmospheric_turbulence.md)
- [\[NeurIPS 2026\] Pixels to Tokens: Token Space Efficient Active Learning for Low-Budget Semantic Segmentation](https://en.papernotes.org/NeurIPS2026/segmentation/pixels_to_tokens_token_space_efficient_active_learning_for_low-budget_semantic_s/)

</div>

<!-- RELATED:END -->
