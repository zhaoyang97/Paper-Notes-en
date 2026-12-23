---
title: >-
  [Paper Note] EgoTac: In-the-wild Tactile Prediction from Egocentric Vision
description: >-
  [NeurIPS 2026][Robotics][tactile prediction] EgoTac establishes the first 5.7M-sample visual-tactile corpus unified on a shared bimanual MANO topology and presents a transformer model combining temporal cross-attention and AdaLN modulation, enabling zero-shot, full-hand continuous force and contact prediction directly from egocentric RGB video.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "tactile prediction"
  - "egocentric vision"
  - "MANO hand topology"
  - "multimodal learning"
  - "embodied AI"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/egotac_in_the_wild_tactile_prediction_from_egocentric_vision/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/egotac_in_the_wild_tactile_prediction_from_egocentric_vision/) for clean math rendering, diagrams, and cross-venue search.

# EgoTac: In-the-wild Tactile Prediction from Egocentric Vision

**Conference**: NeurIPS 2026  
**arXiv**: [2608.15060](https://arxiv.org/abs/2608.15060)  
**Code**: [https://egotac.github.io/](https://egotac.github.io/)  
**Area**: Robotics  
**Keywords**: tactile prediction, egocentric vision, MANO hand topology, multimodal learning, embodied AI  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/egotac_in_the_wild_tactile_prediction_from_egocentric_vision/](https://en.papernotes.org/NeurIPS2026/robotics/egotac_in_the_wild_tactile_prediction_from_egocentric_vision/)  

## TL;DR
EgoTac establishes the first 5.7M-sample visual-tactile corpus unified on a shared bimanual MANO topology and presents a transformer model combining temporal cross-attention and AdaLN modulation, enabling zero-shot, full-hand continuous force and contact prediction directly from egocentric RGB video.

## Background & Motivation
Touch is fundamental to dexterous manipulation in physical intelligence. Everyday manipulation skills—such as wiping a delicate object, rotating a door handle, or inserting a plug—demand that an agent not only perceives visual geometries but also continuously modulates physical contact: localizing contact regions, regulating normal force magnitudes, and determining release transitions as interactions unfold. However, directly capturing large-scale tactile ground truth on robotic end-effectors or human hands is severely bottlenecked by sensor durability, delicate wiring, calibration drift, and physical wearability. Consequently, modern vision-language-action (VLA) foundation models mostly learn manipulation priors from visual tokens, hand poses, and trajectories, completely missing the physical force supervision essential for closed-loop dexterity.

To circumvent the fundamental bottleneck of direct tactile collection at scale, recent research has increasingly turned to large-scale egocentric human manipulation videos. Yet existing first-person hand-object interaction (HOI) datasets either rely purely on analytical contact heuristics derived from 3D mesh proximity thresholds (e.g., HOI4D, HOT3D, ARCTIC)—which lack genuine physical force magnitudes—or remain restricted to constrained laboratory benches, isolated single fingertips, or single-hand setups (e.g., PressureVision, OpenTouch). This raises a critical and natural question: can dense, continuous full-hand tactile force and contact dynamics be inferred purely from unconstrained egocentric RGB video streams?

The core challenge lies in the severe modality gap between sparse, continuous physical force measurements and abundant yet discrete analytical contact annotations across diverse visual domains. **Core idea: unify high-resolution bimanual tactile glove measurements with eight analytical contact datasets onto a shared MANO mesh topology (creating a 5.7M-pair corpus) and train an encoder-decoder network via AdaLN modulation and consistency-regularized multi-task learning to predict continuous force fields and discrete contact logits simultaneously.**

## Method

### Overall Architecture
EgoTac accepts a sequence of $T$ consecutive egocentric RGB frames and directly predicts dense normal force values and contact classification logits across both hands over a prediction horizon of $K$ steps. The visual input is first processed by a pretrained DINOv2 vision transformer to extract patch-level spatial-semantic tokens. A learnable temporal token then interacts with the multi-frame visual sequence via cross-attention, synthesizing a compact global context vector $z$. Subsequently, learnable tactile query tokens anchored to the prediction horizon are iteratively updated through a 12-layer Transformer decoder modulated by Adaptive Layer Normalization (AdaLN). Finally, the decoded features pass into two task-specific heads: a continuous tactile regression head and a contact classification head, producing predictions over all 1,556 MANO vertices for both hands.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Egocentric RGB Observation Frames<br/>T×3×H×W (Consecutive Video)"] --> B["DINOv2 Spatial-Semantic Vision Encoding"]
    B --> C["Cross-Attention Temporal Fusion<br/>Synthesize Global Context Vector z"]
    C --> D["Shared MANO Hand Topology Alignment<br/>Anchor Both Hands to 2V=1556 Vertices"]
    D --> E["AdaLN-Modulated Transformer Tactile Decoder<br/>Iterative Conditioning of Learnable Queries"]
    E --> F["Heterogeneous Joint Supervision & Consistency<br/>Masked MSE + Weighted BCE + Smooth-L1 + Cons Loss"]
    F --> G["Dense Tactile & Contact Output<br/>Continuous Force F^ and Contact Probability C^"]
```

### Key Designs

**1. Shared MANO Topology Alignment and Large-Scale Heterogeneous Tactile Corpus: Bridging Physical Force and Analytical Contact**
Direct physical force measurements and analytical mesh contacts have historically operated under incompatible data structures, coordinate spaces, and sensor layouts. To bridge this divide, the authors built EgoTac-Dataset, encompassing over 5.7 million image-tactile pairs. The anchor component is the newly collected EgoTac-SC dataset: human participants wearing custom flexible tactile gloves (featuring 264 piezoresistive sensing points and 9-axis IMUs) alongside wrist trackers performed 70+ diverse manipulation tasks across 24 real-world environments while recorded by a head-mounted ZED 2i camera at 30 FPS. Raw 132-dimensional force readings per hand are spatially interpolated onto standard MANO mesh vertices ($V=778$ per hand, $2V=1556$ vertices total) via predefined local neighborhood weights:
$$F_v = \sum_{k \in \mathcal{W}(v)} w_{v,k} s_k, \quad \sum_{k \in \mathcal{W}(v)} w_{v,k} = 1$$
For eight external HOI datasets lacking force sensors (such as HOT3D, TACO, HOI4D, and ARCTIC), vertex-level binary contact labels are derived by thresholding the Euclidean distance between hand vertices and object meshes at $\delta = 1\,\text{cm}$. Mapping both force-rich and contact-only sources onto the identical 1,556-vertex topological surface creates a unified training target across heterogeneous datasets.

**2. AdaLN-Modulated Spatiotemporal Tactile Decoder: Efficient Temporal Grounding across Dense Topologies**
Inferring tactile states purely from static images suffers heavily from hand-object occlusions and fails to resolve physical force dynamics during pressing, sliding, or release transitions. EgoTac encodes $T=4$ consecutive frames with DINOv2-Base. To avoid the extreme computational overhead of performing dense spatial cross-attention between thousands of visual tokens and 1,556 mesh vertices across multiple layers, the model extracts a single global interaction vector $z \in \mathbb{R}^d$ via temporal cross-attention. Within the 12-layer Transformer decoder, Adaptive Layer Normalization (AdaLN) dynamically modulates the tactile query tokens $h$ using scale and shift factors projected from $z$:
$$\mathrm{AdaLN}_\ell(h; z) = (1 + \gamma_\ell(z)) \odot h + \beta_\ell(z)$$
This enables the network to broadcast rich visual-temporal context across the entire hand topology in a single, lightweight forward pass while avoiding vertex-level spatial attention bottlenecks.

**3. Masked Multi-Objective Joint Training with Force-Contact Consistency: Overcoming Sparse Activation and Missing Labels**
In a 5.7M dataset comprising mixed supervision sources, contact-only samples completely lack continuous force magnitudes ($\mathbf{M}^F = 0$), and non-contact vertices dominate over 90% of hand surfaces during active manipulation. To prevent the regression branch from collapsing to a trivial zero-output state and to avoid conflicting predictions between heads, EgoTac optimizes a decoupled multi-task objective:
$$\mathcal{L} = \lambda_F \mathcal{L}_F + \lambda_C \mathcal{L}_C + \lambda_A \mathcal{L}_A + \lambda_{\mathrm{cons}} \mathcal{L}_{\mathrm{cons}}$$
Here, $\mathcal{L}_F$ computes masked MSE on normalized force for samples where continuous supervision is valid ($\mathbf{M}^F = 1$). $\mathcal{L}_C$ applies binary cross-entropy with a positive-class reweighting factor ($\alpha = 2.0$) over contact-valid vertices ($\mathbf{M}^C = 1$). Crucially, $\mathcal{L}_A$ penalizes vertices with ground-truth force $> 0.05\,\text{N}$ using Smooth-L1 loss, ensuring force fidelity in active contact regions. Finally, the consistency loss $\mathcal{L}_{\mathrm{cons}}$ maps predicted continuous force into pseudo-contact logits $\hat{\mathbf{Z}}^F = (\hat{\mathbf{F}}^{\mathrm{raw}} - \theta) / \tau_c$ and aligns them with the detached probabilities of the contact head via soft BCE, regularizing physical plausibility between geometric contact and force magnitude.

### Loss & Training
The entire architecture is trained end-to-end using AdamW on 4 NVIDIA A10 GPUs with a batch size of 128. The learning rate warms up over the first 5% of training before decaying from $1 \times 10^{-4}$ to $1 \times 10^{-5}$ following a cosine schedule. The vision backbone is fine-tuned at a 0.1 learning-rate multiplier. Loss weights are fixed at $\lambda_F = 1.0, \lambda_C = 1.0, \lambda_A = 0.2$, and $\lambda_{\mathrm{cons}} = 0.05$. To prevent large datasets from starving smaller ones, the dataloader uses temperature-scaled sampling ($\tau=0.5$) with per-source minimum quotas.

## Key Experimental Results

### Main Results
EgoTac was evaluated on both in-domain test splits and zero-shot out-of-domain (OOD) benchmarks. On unseen OOD contact estimation benchmarks (OAKINK2 and FPHA), EgoTac was compared against leading RGB-based 3D contact estimators, including BSTRO, DECO, and the state-of-the-art contact estimator HACO:

| Dataset | Method | AUROC ↑ | IoU ↑ | Precision ↑ | Recall ↑ | F1 ↑ |
|---|---|---|---|---|---|---|
| **OAKINK2** | BSTRO | 0.537 | 0.076 | 0.172 | 0.139 | 0.134 |
| | DECO | 0.655 | 0.144 | 0.291 | 0.329 | 0.243 |
| | HACO (SOTA) | 0.772 | 0.259 | 0.356 | **0.568** | 0.400 |
| | **EgoTac (Ours)** | **0.844** | **0.285** | **0.498** | 0.441 | **0.435** |
| **FPHA** | BSTRO | 0.535 | 0.017 | 0.080 | 0.033 | 0.032 |
| | DECO | 0.635 | 0.041 | 0.161 | 0.092 | 0.075 |
| | HACO (SOTA) | 0.699 | 0.160 | 0.187 | **0.716** | 0.268 |
| | **EgoTac (Ours)** | **0.758** | **0.178** | **0.304** | 0.401 | **0.290** |

On the in-domain EgoTac-SC test set, EgoTac achieved an overall global $\text{MAE} = 0.004\,\text{N}$, an active-region force error $\text{MAE}_{\text{act}} = 0.056\,\text{N}$ (comfortably below the 0.06N error threshold), and a temporal Pearson correlation of 0.506.

### Ablation Study
Ablation experiments on the held-out EgoTac-SC dataset validate the design of the temporal context, active-region supervision, and continuous force objectives:

| Config | Global MAE ↓ | Active $\text{MAE}_{\text{act}}$ ↓ | Temporal Pearson ↑ | Note |
|---|---|---|---|---|
| **EgoTac (Full model)** | **0.004** | **0.056** | **0.506** | Balanced force scale and dynamic consistency |
| w/o temporal context (EgoTac-i) | 0.005 | 0.056 | 0.463 | Temporal correlation drops by 8.5% |
| w/o active-region loss ($\mathcal{L}_A$) | **0.004** | 0.097 | 0.482 | Active contact force error worsens by +73.2% |
| w/o force supervision (Contact-only) | 0.322 | 0.108 | 0.240 | Model fails to recover continuous physical scale |

Furthermore, dataset composition ablations reveal that training exclusively on EgoTac-SC yields an OOD contact F1 of only 0.12 on OAKINK2 due to the glove domain gap. Combining EgoTac-SC with the 5 contact-only datasets boosts OAKINK2 F1 to 0.44 while raising OpenTouch force-cosine similarity from 0.745 to 0.777.

### Key Findings
- **Force and contact supervision exhibit powerful synergy**: Glove-based force data provides physical magnitude grounding, while diverse bare-hand contact datasets inject broad visual, scene, and viewpoint invariance. Co-training on both allows the model to generalize accurate contact localization to unseen bare-hand videos while preserving temporal force dynamics.
- **Active-region loss $\mathcal{L}_A$ prevents non-contact domination**: Without $\mathcal{L}_A$, the model prioritizes predicting near-zero values across the vast majority of inactive vertices, causing peak interaction forces to be smoothed out ($\text{MAE}_{\text{act}}$ rises sharply from 0.056N to 0.097N).
- **Clear data scaling laws govern tactile inference**: Scaling the number of training datasets from 1 to 6 improves OOD contact F1 from 0.120 to 0.435. Concurrently, scaling data volume from 10% to 100% consistently improves spectral convergence and force rise/fall event F1 on OpenTouch.

## Highlights & Insights
- **Shared MANO topological anchoring as a universal interface**: Projecting heterogeneous sensor layouts and mesh distances onto 1,556 standardized vertices creates a unified representation, turning disparate egocentric HOI collections into a shared tactile pretraining ground.
- **AdaLN queries circumvent quadratic attention costs**: Rather than executing dense cross-attention between 2D feature maps and 3D mesh points, modulating query tokens with a single global temporal context vector achieves high-fidelity tactile prediction with low latency.
- **Frequency-domain spectral diagnostics**: The paper goes beyond standard time-domain error metrics by evaluating Hann-windowed DFT log-magnitude Pearson correlation and dominant frequency errors, confirming that EgoTac faithfully reproduces the natural vibration and manipulation cadence of human interaction.

## Limitations & Future Work
- **Visual domain gap from sensing gloves**: EgoTac-SC requires participants to wear tactile gloves, which obscure skin tones, fingernail blanching, and biological skin deformation. Simple recoloring with Grounded SAM-2 failed to bridge this gap, leaving geometry-preserving appearance translation as an important future direction.
- **Severe occlusion and high-speed motion blur**: Rapid head rotations or complete occlusions behind manipulated objects can lead to temporary tactile misestimations or dropouts.
- **Closed-loop embodiment verification**: The current model operates primarily as an offline physical labeler for human manipulation videos. Integrating real-time EgoTac inference as virtual tactile feedback into real robot dexterity policies represents the critical next step.

## Related Work & Insights
- **vs HACO (NeurIPS 2025)**: HACO is a state-of-the-art contact estimator that crops only the right hand via an external detector, completely failing to handle bimanual interactions and over-predicting contact regions (yielding high recall but poor precision, e.g., 0.187 on FPHA). EgoTac simultaneously infers both hands across the entire video frame, achieving much cleaner contact separation (0.304 precision on FPHA) while extending from binary contact to continuous force regression.
- **vs OpenTouch (2025)**: OpenTouch introduced real-world tactile sensing but focused primarily on single-hand interactions under a specific hardware setup. EgoTac demonstrates zero-shot cross-sensor transfer on OpenTouch (achieving 0.777 force-cosine similarity) and unifies it within a larger multi-dataset pretraining paradigm.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First framework to achieve dense, continuous bimanual force and contact prediction from egocentric video.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage spanning in-domain force accuracy, OOD contact benchmarks, cross-sensor dynamics, frequency-domain fidelity, and wild zero-shot transfer.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured, mathematically rigorous, and transparently grounded in ablation studies.
- Value: ⭐⭐⭐⭐⭐ Provides an essential bridge for extracting physical manipulation priors from vast unannotated human video archives for embodied AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Tactile MNIST: Benchmarking Active Tactile Perception](tactile_mnist_benchmarking_active_tactile_perception.md)
- [\[ECCV 2026\] Panoramic Affordance Prediction](https://en.papernotes.org/ECCV2026/robotics/panoramic_affordance_prediction/)
- [\[NeurIPS 2026\] RescueBench: Can Embodied Agents Save Lives in the Wild?](https://en.papernotes.org/NeurIPS2026/robotics/rescuebench_can_embodied_agents_save_lives_in_the_wild/)
- [\[NeurIPS 2026\] Next Forcing: Causal World Modeling with Multi-Chunk Prediction](next_forcing_causal_world_modeling_with_multi_chunk_prediction.md)
- [\[ICLR 2026\] AutoFly: Vision-Language-Action Model for UAV Autonomous Navigation in the Wild](../../ICLR2026/robotics/autofly_vision-language-action_model_for_uav_autonomous_navigation_in_the_wild.md)

</div>

<!-- RELATED:END -->
