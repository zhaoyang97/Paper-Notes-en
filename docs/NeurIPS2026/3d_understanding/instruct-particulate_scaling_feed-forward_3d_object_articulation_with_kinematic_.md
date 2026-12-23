---
title: >-
  [Paper Note] Instruct-Particulate: Scaling Feed-Forward 3D Object Articulation with Kinematic Control
description: >-
  [NeurIPS 2026][3D Representation & Scene Understanding][Articulated 3D Objects] Addressing training data scarcity and part-granularity ambiguity, Instruct-Particulate introduces kinematic specification conditioning (text prompts, 3D point prompts, and kinematic trees) to scale feed-forward 3D part segmentation and joint parameter estimation across 150k+ heterogeneous assets.
tags:
  - "NeurIPS 2026"
  - "3D Representation & Scene Understanding"
  - "Articulated 3D Objects"
  - "Kinematic Control"
  - "Feed-Forward Part Segmentation"
  - "Joint Parameter Estimation"
  - "Multimodal Instruction"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/3d_understanding/instruct-particulate_scaling_feed-forward_3d_object_articulation_with_kinematic_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/3d_understanding/instruct-particulate_scaling_feed-forward_3d_object_articulation_with_kinematic_/) for clean math rendering, diagrams, and cross-venue search.

# Instruct-Particulate: Scaling Feed-Forward 3D Object Articulation with Kinematic Control

**Conference**: NeurIPS 2026  
**arXiv**: [2606.14699](https://arxiv.org/abs/2606.14699)  
**Paper**: [https://arxiv.org/abs/2606.14699](https://arxiv.org/abs/2606.14699)  
**Code**: [https://instruct-particulate.github.io](https://instruct-particulate.github.io)  
**Area**: 3D Representation & Scene Understanding
**Keywords**: Articulated 3D Objects, Kinematic Control, Feed-Forward Part Segmentation, Joint Parameter Estimation, Multimodal Instruction  
**Web**: [https://en.papernotes.org/NeurIPS2026/3d_understanding/instruct-particulate_scaling_feed-forward_3d_object_articulation_with_kinematic_/](https://en.papernotes.org/NeurIPS2026/3d_understanding/instruct-particulate_scaling_feed-forward_3d_object_articulation_with_kinematic_/)  

## TL;DR
Addressing training data scarcity and part-granularity ambiguity, Instruct-Particulate introduces kinematic specification conditioning (text prompts, 3D point prompts, and kinematic trees) to scale feed-forward 3D part segmentation and joint parameter estimation across 150k+ heterogeneous assets.

## Background & Motivation
Perceiving, decomposing, and manipulating articulated 3D objects—such as microwave doors, drawers, stove knobs, and kitchen appliances—constitutes a foundational capability for embodied AI agents, robotics simulations, and interactive gaming. Despite rapid advances in neural 3D modeling, existing feed-forward articulation estimation pipelines remain severely bottlenecked by the extreme scarcity of high-quality training assets. Prior benchmarks predominantly rely on manual annotations from small-scale collections like PartNet-Mobility (containing merely around two thousand objects) or category-constrained procedural synthesis, leading to catastrophic failure when transferring to out-of-distribution categories, intricate geometries, or AI-generated meshes.

The primary obstacle preventing dataset scaling lies in the fundamental ambiguity of articulation granularity and part semantics. Millions of static 3D assets exist across public repositories, but they completely lack kinematic metadata. Furthermore, for any given static geometry, multiple valid articulation decompositions exist simultaneously (e.g., decomposing only the oven door versus further segmenting individual buttons and knobs). Training unconditioned feed-forward models across heterogeneous sources inevitably forces the network to average over conflicting annotations, degrading crisp part boundaries into blurred and degenerate predictions.

This paper tackles the challenge by formulating articulation estimation as a kinematically conditioned feed-forward task. By conditioning on target part texts, optional 3D point prompts, and a kinematic tree, the model cleanly disambiguates the intended breakdown granularity. This formulation unlocks the ability to supervise the network on vast mixtures of pseudo-labeled and agent-synthesized heterogeneous data. **Core Idea: reformulate 3D articulation estimation into a feed-forward model conditioned on explicit kinematic specifications, enabling pre-training over 150k+ multi-source assets to achieve robust cross-category part segmentation and high-fidelity joint motion parameter recovery.**

## Method

### Overall Architecture
Instruct-Particulate receives a static 3D mesh surface point cloud alongside a target kinematic specification, predicting dense part assignments for surface query points and 6-DoF joint motion parameters (joint axis direction, pivot anchor point, and motion range limits) in a single feed-forward pass.

The system executes across three interconnected stages: first, geometric shapes and conditioning prompts are tokenized into latent shape tokens, prompt-fused part tokens, and point query tokens; next, a custom dual-path cross-attention transformer propagates geometric and kinematic cues without query-to-query self-attention; finally, lightweight decoders output part logits and over-parameterized motion targets, followed by an algebraic and kinematic fitting routine that recovers unified joint axes and valid physical motion limits.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Static 3D Mesh and Kinematic Specification"] --> B["Kinematic Specification Tokenization<br/>Prompt Fusion and Kinematic Tree Representation"]
    B --> C["Dual-Path Decoupled Attention Transformer<br/>Shape-Part-Query Cross-Modal Interaction"]
    C --> D["Over-Parameterized Joint Prediction and Fitting<br/>Per-Point Axis Regression and Kinematic Optimization"]
    D --> E["Output: Articulated Part Meshes and Simulation Joint Parameters"]
```

### Key Designs

**1. Kinematic Specification Tokenization: Disambiguating Heterogeneous Granularity via Prompt Conditioning**

To resolve semantic conflicts and differing decomposition granularities across heterogeneous data sources, the framework introduces an explicit kinematic condition $\mathcal{C} = (\{(t_p, \mathbf{x}_p)\}_{p=1}^P, \mathcal{K})$. Here, $\mathcal{K} = \{(u_e, v_e, \tau_e)\}_{e=1}^{P-1}$ specifies a directed tree over $P-1$ joints connecting parent parts $u_e$ to child parts $v_e$, with joint types $\tau_e \subset \{\text{pri}, \text{rev}\}$ indicating prismatic or revolute motions. For each target part $p$, the condition pairs a descriptive text prompt $t_p$ with an optional 3D surface point prompt $\mathbf{x}_p$. The text prompt is encoded via a frozen CLIP model and mapped by an MLP $\phi_t$, while the 3D prompt point combines its surface normal $\mathbf{n}_p$ and geometric feature vector $\mathbf{f}_p$:

$$\tilde{\mathbf{l}}_p^0 = \phi_t(\text{CLIP}(t_p)) + \text{embed}(\mathbf{x}_p, \mathbf{n}_p, \mathbf{f}_p) \in \mathbb{R}^D$$

This hybrid formulation provides precise, unambiguous control: natural language supplies high-level semantic categories, while point prompts break spatial symmetry for identical parts (such as chair legs or dual drawers). At test time, when explicit user prompts are unavailable, the entire kinematic specification can be inferred automatically from a general-purpose vision-language model.

**2. Dual-Path Decoupled Attention Transformer: Efficient Query Decoding without Self-Attention**

To handle dense query point sets over complex surfaces without quadratic memory explosion, the architecture decouples representation updating across tokens. An input surface $M$ sampled with $N=10,240$ points is first compressed via VecSet cross-attention into $L=2,048$ latent shape tokens $\mathbf{Z}^S$. Across $B=6$ transformer layers, part tokens $\tilde{\mathbf{l}}_p$ attend to shape tokens and undergo self-attention within the compact part set:

$$\{\tilde{\mathbf{l}}_p^b\}_{p=1}^P = \text{SelfAttn}\left(\text{CrossAttn}(\{\tilde{\mathbf{l}}_p^{b-1}\}_{p=1}^P, \mathbf{Z}^S)\right)$$

Simultaneously, $M$ surface query point tokens $\mathbf{q}_j$ attend hierarchically to the global shape tokens and the updated part tokens:

$$\{\tilde{\mathbf{q}}_j^b\}_{j=1}^M = \text{CrossAttn}\left(\text{CrossAttn}(\{\tilde{\mathbf{q}}_j^{b-1}\}_{j=1}^M, \mathbf{Z}^S), \{\tilde{\mathbf{l}}_p^b\}_{p=1}^P\right)$$

Crucially, self-attention among surface query tokens is entirely omitted. This design achieves extreme computational efficiency, permitting real-time inference over 100k+ dense query points, while systematically preventing transformer length variance collapse when scaling up evaluation resolutions.

**3. Over-Parameterized Joint Prediction and Fitting: Robust Motion Parameter Recovery from Local Votes**

Directly predicting global joint axes and bounded motion ranges from pooled latent vectors often leads to unstable convergence under complex non-linear spatial constraints. The model adopts an over-parameterized local decoding strategy: for every surface query point $\mathbf{q}_j$ belonging to a moving child part $v_e$, an MLP decoder $\psi_{\text{joint}}$ predicts four local motion targets—a unit axis direction $\tilde{\mathbf{d}}_{j,e}^\tau$, the closest perpendicular foot point $\tilde{\mathbf{c}}_{j,e}^\tau$ on the axis, and the displaced 3D positions $\tilde{\mathbf{q}}_{j,e}^{\tau,-}, \tilde{\mathbf{q}}_{j,e}^{\tau,+}$ when the joint reaches its minimum and maximum motion bounds:

$$(\tilde{\mathbf{d}}_{j,e}^\tau, \tilde{\mathbf{c}}_{j,e}^\tau, \tilde{\mathbf{q}}_{j,e}^{\tau,-}, \tilde{\mathbf{q}}_{j,e}^{\tau,+}) = \psi_{\text{joint}}(\tilde{\mathbf{q}}_j^B, \tilde{\mathbf{l}}_{u_e}^B, \tilde{\mathbf{l}}_{v_e}^B, \mathbf{e}_\tau)$$

During post-processing, global joint parameters are recovered through a stable two-step aggregation: the shared joint axis $\mathbf{a}_e = (\mathbf{d}_e, \mathbf{p}_e)$ is computed via straightforward average voting over predicted directions and foot points from candidate query points $\mathcal{Q}(e)$; next, the scalar motion bounds $[\theta_e^-, \theta_e^+]$ are solved via non-linear least squares based on the forward kinematics function $F(\mathbf{q}_j, \mathbf{a}_e, \theta_e, \tau_e)$:

$$\arg\min_{\theta_e^-, \theta_e^+} \sum_{j \in \mathcal{Q}(e)} \left( \|\tilde{\mathbf{q}}_{j,e}^{\tau,-} - F(\mathbf{q}_j, \mathbf{a}_e, \theta_e^-, \tau_e)\|_2^2 + \|\tilde{\mathbf{q}}_{j,e}^{\tau,+} - F(\mathbf{q}_j, \mathbf{a}_e, \theta_e^+, \tau_e)\|_2^2 \right)$$

Decoupling axis orientation from motion range optimization eliminates local minima and ensures physical plausibility.

### Loss & Training
The network is trained end-to-end via multi-task supervision: $\mathcal{L} = \mathcal{L}_{\text{part}} + \mathcal{L}_{\text{joint}}$.
Part segmentation is supervised by standard multi-class cross-entropy loss:

$$\mathcal{L}_{\text{part}} = \frac{1}{M} \sum_{j=1}^M \text{CE}(\tilde{S}_j, m(\mathbf{q}_j))$$

Joint motion parameters are supervised using an $L_1$ objective across valid query points:

$$\mathcal{L}_{\text{joint}} = \frac{1}{P-1} \sum_{e=1}^{P-1} \sum_{\tau \in \tau_e} \sum_{m(\mathbf{q}_j)=v_e} \left( \lambda_d \|\tilde{\mathbf{d}}_{j,e}^\tau - \mathbf{d}_e^\tau\|_1 + \lambda_c \|\tilde{\mathbf{c}}_{j,e}^\tau - \mathbf{c}_{j,e}^\tau\|_1 + \lambda_q \|\tilde{\mathbf{q}}_{j,e}^{\tau,-} - \mathbf{q}_{j,e}^{\tau,-}\|_1 + \lambda_q \|\tilde{\mathbf{q}}_{j,e}^{\tau,+} - \mathbf{q}_{j,e}^{\tau,+}\|_1 \right)$$

Hyper-parameters are configured as $\lambda_d = 5$, $\lambda_c = 5$, and $\lambda_q = 10$. The optimization uses AdamW with a peak learning rate of $6.4 \times 10^{-5}$, 1,000 warm-up steps, and a global batch size of 128 across 16 NVIDIA Blackwell GPUs for 100,000 steps. The curated data mixture comprises PartNet-Mobility (2.3k, weight 0.17), GRScenes (1.8k, weight 0.10), HY3D-Bench-Part-Level (117k, weight 0.18), HY3D-Bench-Synthetic (27k, weight 0.22), and Articraft agent-generated assets (10k, weight 0.33). Data augmentation includes random rotations, scaling, translations, normal dropouts, random kinematic part merging (probability 0.15), and prompt dropouts (text prompt at 0.2, point prompt at 0.25).

## Key Experimental Results

### Main Results
Instruct-Particulate is comprehensively evaluated on the challenging Lightwheel benchmark spanning 14 everyday articulated categories across Image Only, Mesh, and Mesh + Kinematic setups. Metrics include part precision and recall (Prec/Rec), rest-pose segmentation mIoU and Chamfer distance (PC), articulated geometry generalized IoU (gIoU) and Chamfer metrics (PC/OC), as well as joint axis angle error (AE in degrees) and location error (LE).

| Input Mode | Method | Part Prec↑ | Part Rec↑ | Rest mIoU↑ | Rest PC↓ | Artic. gIoU↑ | Artic. PC↓ | Axis AE(°)↓ | Axis LE↓ |
|---|---|---|---|---|---|---|---|---|---|
| Image Only | SINGAPO | 37.6% | 25.4% | 0.182 | 0.200 | -0.263 | 0.295 | 30.3 | 0.077 |
| Image Only | PAct | 24.6% | 16.8% | 0.092 | 0.230 | -0.434 | 0.404 | 42.9 | 0.188 |
| Image Only | PhysX-Anything | 20.3% | 19.2% | 0.093 | 0.247 | -0.459 | 0.334 | 38.8 | 0.123 |
| Image Only | URDF-Anything+ | 70.7% | 23.9% | 0.260 | 0.259 | -0.138 | 0.305 | 50.4 | 0.128 |
| Image Only | **Instruct-Particulate** | **73.4%** | **57.6%** | **0.405** | **0.102** | **0.164** | **0.161** | **18.1** | **0.139** |
| Mesh | Articulate AnyMesh | 89.2% | 42.5% | 0.452 | 0.190 | 0.158 | 0.237 | 21.7 | 0.043 |
| Mesh | PartField | 61.2% | 62.6% | 0.264 | 0.106 | — | — | — | — |
| Mesh | Particulate | 89.9% | 51.5% | 0.576 | 0.168 | 0.305 | 0.208 | 20.9 | 0.040 |
| Mesh | **Instruct-Particulate** | **94.3%** | **74.8%** | **0.724** | **0.091** | **0.542** | **0.108** | **13.9** | **0.018** |
| Mesh + Kinematic | P3SAM | 41.6% | 79.7% | 0.411 | 0.177 | — | — | — | — |
| Mesh + Kinematic | **Instruct-Particulate** | **97.3%** | **95.9%** | **0.821** | **0.010** | **0.747** | **0.039** | **9.5** | **0.015** |

### Ablation Study
The ablations evaluate the additive benefits of scaling heterogeneous data sources (Table 2) and removing conditioning modalities (Table 3):

| Experiment Group | Training Mixture / Conditioning Setting | Part Prec↑ | Part Rec↑ | Rest mIoU↑ | Artic. gIoU↑ | Axis AE(°)↓ | Axis LE↓ |
|---|---|---|---|---|---|---|---|
| Data Ablation $\mathbb{A}$ | PM + GRS (Baseline) | 89.3% | 71.2% | 0.620 | 0.446 | 13.0 | 0.036 |
| Data Ablation $\mathbb{B}$ | + Part-augmented assets (S.3.2) | 95.3% | 89.2% | 0.743 | 0.652 | 12.3 | 0.025 |
| Data Ablation $\mathbb{C}$ | + Synthetic pseudo-labels (S.3.1) | 96.8% | 95.3% | 0.813 | 0.745 | 13.1 | 0.020 |
| Data Ablation $\mathbb{D}$ | + Coding agent assets (S.3.3) (Full) | **96.9%** | **95.4%** | **0.825** | **0.757** | **11.0** | **0.018** |
| Modality Ablation $\mathbb{A}$ | Without kinematic conditioning (Hungarian match) | 64.1% | 74.7% | 0.463 | 0.226 | 22.9 | 0.048 |
| Modality Ablation $\mathbb{B}$ | Text prompts only (w/o point prompts) | 87.7% | 66.5% | 0.576 | 0.398 | 13.8 | 0.079 |
| Modality Ablation $\mathbb{C}$ | Point prompts only (w/o text prompts) | 95.6% | 91.1% | 0.663 | 0.594 | 18.8 | 0.035 |
| Modality Ablation $\mathbb{D}$ | Full conditioning (Text + Point prompts) | **96.9%** | **95.4%** | **0.825** | **0.757** | **11.0** | **0.018** |

### Key Findings
- **Data Scaling Synergy**: Models trained solely on existing small datasets (Data Group $\mathbb{A}$) severely overfit and fail on novel objects. Adding diverse part-segmented and pseudo-labeled data (Groups $\mathbb{B}$ & $\mathbb{C}$) boosts rest-pose mIoU from 0.620 to 0.813. Injecting Articraft CAD assets with full joint supervision (Group $\mathbb{D}$) specifically drives down joint axis orientation error from 13.1° to 11.0°.
- **Necessity of Kinematic Disambiguation**: Removing kinematic conditioning (Modality Group $\mathbb{A}$) causes performance collapse (rest mIoU drops to 0.463 and articulated gIoU drops to 0.226) because the unconditioned model is forced to average across contradictory part granularities.
- **Complementary Modalities**: Point prompts anchor geometric localization and boost part recall, whereas text prompts inject semantic category guidance that suppresses joint orientation errors (AE degrades from 11.0° to 18.8° when text prompts are omitted).

## Highlights & Insights
- **Scalable Weak Supervision via Specification Conditioning**: Formulating articulation estimation as instruction-following resolves the granularity conflict, unlocking 150k+ weakly annotated and generated meshes for deep representation learning.
- **Decoupled Two-Step Kinematic Parameter Optimization**: Rather than directly regressing nonlinear rotation axes, the model predicts per-point geometric projections and solves axes and motion limits via algebraic voting and forward kinematics fitting, drastically improving robustness.
- **Practical Pipeline for Image-to-Articulated-3D**: By decoupling static mesh generation from articulation parsing, the system pairs seamlessly with off-the-shelf 3D generators (e.g., HY3D-3.1) to produce simulation-ready articulated assets directly from in-the-wild single images.

## Limitations & Future Work
- **Sensitivity to Mesh Topology Artifacts**: The model relies on clean surface geometry; noisy AI-generated meshes containing disconnected floating pieces or fused non-manifold surfaces can corrupt local voting and propagate errors to joint axes.
- **Absence of Inertial and Dynamic Parameters**: Predictions are strictly kinematic (tree structure, axes, and motion limits) and do not estimate physical parameters such as mass distribution, friction, or stiffness required for full turnkey physics simulations.
- **Handling Extremely Crowded Mini-Parts**: For meshes with dozens of adjacent miniature buttons or dense internal mechanisms, severe self-occlusion and finite point cloud sampling density can still cause missed detections.

## Related Work & Insights
- **vs Particulate**: Particulate estimates articulation without conditioning and was trained on narrow datasets; Instruct-Particulate introduces kinematic prompting to resolve granularity conflicts, scales the training corpus by nearly two orders of magnitude, and achieves substantial gains on Lightwheel (Mesh mIoU increases from 0.576 to 0.724).
- **vs URDF-Anything+**: URDF-Anything+ employs autoregressive generation that incurs heavy latency and struggles with delicate sub-parts; Instruct-Particulate uses a feed-forward parallel transformer with over-parameterized fitting, vastly outperforming in small-part recall and axis precision.
- **vs PartField / P3SAM**: PartField and P3SAM focus on semantic or instance part segmentations that ignore kinematic tree hierarchies and physical joint constraints; Instruct-Particulate jointly solves semantic decomposition and 6-DoF joint mechanics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Introduces kinematic instruction-following into feed-forward 3D articulation estimation, unlocking massive heterogeneous data scaling.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Extensive comparisons against 8 baselines across 3 input modes, comprehensive ablations over data mixtures and prompt modalities, and real-image generation validation.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical formalization, compelling logical flow from motivation to architecture, and meticulous implementation details.
- Value: ⭐⭐⭐⭐⭐ Provides a vital open-source foundation for scalable embodied AI asset generation and interactive 3D robotics simulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Particulate: Feed-Forward 3D Object Articulation](https://en.papernotes.org/CVPR2026/3d_understanding/particulate_feed-forward_3d_object_articulation/)
- [\[NeurIPS 2026\] Emergence of a Shared Canonical Object Frame from In-the-Wild Videos](https://en.papernotes.org/NeurIPS2026/3d_understanding/emergence_of_a_shared_canonical_object_frame_from_in_the_wild_videos/)
- [\[ICML 2026\] EPS3D: End-to-End Feed-Forward 3D Panoptic Segmentation](https://en.papernotes.org/ICML2026/3d_understanding/eps3d_end-to-end_feed-forward_3d_panoptic_segmentation/)
- [\[ECCV 2026\] Map-Det3D: Metric Feed-Forward 3D Reconstruction Prior for Multi-view 3D Object Detection from Streaming Inputs](https://en.papernotes.org/ECCV2026/3d_understanding/map-det3d_metric_feed-forward_3d_reconstruction_prior_for_multi-view_3d_object_d/)
- [\[CVPR 2026\] EmbodiedSplat: Online Feed-Forward Semantic 3DGS for Open-Vocabulary 3D Scene Understanding](https://en.papernotes.org/CVPR2026/3d_understanding/embodiedsplat_online_feed-forward_semantic_3dgs_for_open-vocabulary_3d_scene_und/)

</div>

<!-- RELATED:END -->
