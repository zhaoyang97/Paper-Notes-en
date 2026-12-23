---
title: >-
  [Paper Note] IMU4D: 4D Human-Object Understanding from Wearable IMUs
description: >-
  [ICLR 2027][Human Understanding][Wearable IMU] IMU4D repurposes a pretrained LLM as a vision-free spatiotemporal reasoner to jointly recover 4D SMPL-X human motion, activity captions, and interacted 3D objects with per-frame trajectories from sparse wearable IMUs.
tags:
  - ICLR 2027
  - Human Understanding
  - Wearable IMU
  - 4D Human-Object Interaction
  - Multimodal LLM
date: 2026-12-19
content_hash: 903f764708fa49b3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/human_understanding/imu4d_4d_human-object_understanding_from_wearable_imus/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/human_understanding/imu4d_4d_human-object_understanding_from_wearable_imus/) for clean math rendering, diagrams, and cross-venue search.

# IMU4D: 4D Human-Object Understanding from Wearable IMUs

**Conference**: ICLR 2027  
**arXiv**: [2604.21926](https://arxiv.org/abs/2604.21926)  
**OpenReview**: [https://openreview.net/forum?id=FEqJ91D8ql](https://openreview.net/forum?id=FEqJ91D8ql)  
**Area**: Human Understanding  
**Keywords**: Wearable IMU, 4D Human-Object Interaction, Human Motion Estimation, Multimodal LLM, Vision-Free Perception  
**Web**: [https://en.papernotes.org/ICLR2027/human_understanding/imu4d_4d_human-object_understanding_from_wearable_imus/](https://en.papernotes.org/ICLR2027/human_understanding/imu4d_4d_human-object_understanding_from_wearable_imus/)  

## TL;DR
IMU4D repurposes a pretrained LLM (Phi-1.5 initialized from Show-o) into a vision-free spatiotemporal reasoner that jointly infers 4D SMPL-X body motion, textual activity captions, and interacted 3D object categories with per-frame 6-DoF trajectories from just 3 to 5 everyday wearable IMUs, outperforming cascaded SOTA pipelines across motion, text, and static/dynamic object benchmarks.

## Background & Motivation
Understanding human activities and the objects people interact with has long relied on cameras or LiDAR, which raise persistent barriers in privacy, safety, energy consumption, and everyday scalability. Meanwhile, commodity wearables—wireless earbuds, smartwatches, and pocketed smartphones—already carry low-power, privacy-preserving inertial measurement units (IMUs). This raises a natural question: how much of our 4D body motion and surrounding object interactions can be recovered purely from sparse inertial streams without capturing a single image?

Existing methods only solve fragments of this problem. Commodity IMU motion estimators such as IMUPoser and MobilePoser recover local poses or global trajectories but output neither activity semantics nor interacting objects. Egocentric multimodal models like EgoLM jointly predict motion and captions, yet still depend on egocentric video and reintroduce camera privacy costs. Conversely, motion-to-text models (MotionGPT3) and motion-to-object models (SUMMON, Pose2Room, Object Pop-up, TriDi) assume clean ground-truth motion capture as input. Chaining these specialized stages into an IMU-to-motion-to-text/object cascade is straightforward, but front-end inertial pose errors compound through every downstream module, and isolated training prevents scarce human-object interaction data from sharing representations with large-scale motion-text priors.

This paper exploits the physical and semantic coupling between body dynamics and objects: sparse inertial measurements constrain how a person moves, while learned motion-object priors narrow down which objects and 6-DoF configurations are physically compatible with that motion. **Core idea: repurpose a pretrained LLM as a cross-modal spatiotemporal reasoner that formulates vision-free 4D perception as a single unified sequence prediction problem (`IMU -> Motion -> Text -> Objects`), combining parallel motion decoding with autoregressive caption and variable-length 3D object trajectory decoding under two-stage multi-task training.**

## Method

### Overall Architecture
Built on Phi-1.5 (1.3B) initialized from a pretrained Show-o checkpoint, IMU4D maps 30 fps inertial streams from 1 to 5 wearable devices (ears, wrists, thighs; no magnetometer) into the LLM embedding space and arranges all modalities in order of decreasing observational constraint: $[\mathbf{S}, \mathbf{q}_{1:N}, \mathbf{D}, \mathcal{O}]$. From the encoded IMU prefix, the transformer first decodes equal-length 4D human motion in a single parallel pass via learnable window queries (discretized root trajectory increments plus continuous local joint rotations), then autoregressively generates an activity caption, and finally autoregressively predicts a variable-size list of interacted objects (category, instance ID, and first-frame pose) whose per-frame 6-DoF tracks and moving states are decoded by a dynamic decoder conditioned on the motion query features.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Sparse Wearable IMU Streams<br/>1-5 devices × 15D (30 fps)"] --> B["Unified Cross-Modal Sequence Modeling<br/>Window MLP Encoding + Inactive MASK"]
    B --> C["Split Parallel Motion Decoding<br/>Bidirectional Learnable Queries<br/>Windowed VQ/Binned Root + Continuous Joints"]
    C --> D["Autoregressive Activity Captioning<br/>Phi-1.5 Vocabulary + &lt;EOT&gt;"]
    D --> E["Autoregressive Object & Dynamic Track Decoding<br/>Category/Instance + Anchor Pose + Per-Frame Track & State"]
    C -.->|motion query features| E
    E --> F["4D Human Motion + Text Caption<br/>+ 3D Interacted Objects & Trajectories"]
```

### Key Designs

**1. Unified Cross-Modal Sequence Modeling: Ordering Modalities by Observational Constraint**

Placing IMU signals, human motion, captions, and 3D objects into one transformer raises two practical issues: real users rarely wear all five devices at once, and each modality obeys different length and causal structures. IMU4D splits each sensor's 15D stream (3D linear acceleration, 3D angular velocity, and a $3\times 3$ rotation matrix, deliberately omitting magnetometers that are unavailable or corrupted on consumer devices) into non-overlapping windows of $d_{\mathrm{win}}=4$ frames, projects each device independently through an MLP, and replaces inactive device slots with learned `<MASK>` embeddings so one model handles any 1-to-5 sensor subset.

The unified sequence follows the strict order `IMU -> Motion -> Text -> Objects`: motion is most directly constrained by inertial physics, text summarizes the high-level activity, and objects—being the most ambiguous—are inferred last conditioned on both motion and text (which also enables text-conditioned object editing by swapping object nouns before re-decoding). Crucially, the motion span avoids teacher-forcing ground-truth motion tokens; instead, it uses $N = T / d_{\mathrm{win}}$ learnable queries that attend causally to the IMU prefix and bidirectionally to one another. Downstream caption and object heads therefore attend to the model's own motion representations during both training and inference, eliminating the train-test mismatch and error propagation inherent to cascaded pipelines.

**2. Split Parallel Motion Decoding: Eliminating Long-Horizon Global Drift**

4D SMPL-X motion combines 21 local joint rotations (6D representation) with a 9-channel global root trajectory (per-frame translation and orientation increments). These two components have incompatible numerical statistics: local joint angles stay within bounded ranges and regress smoothly with an MLP, whereas root increments span a wide dynamic range and are integrated over time, causing tiny continuous regression errors to accumulate into severe global drift. Decoding motion autoregressively frame by frame would similarly suffer from exposure bias on 480-frame (16 s) clips.

IMU4D resolves this by decoding all motion windows in one parallel pass while splitting the parameterization. Each 4-frame motion query regresses the 21 local 6D joint poses continuously via an MLP, while discretizing the 9 root increment channels with a per-window time-domain tokenizer: each channel in a window is normalized by its own mean $\mu$ and standard deviation $\sigma$, the normalized shape is quantized by a frozen pretrained time-series VQ-VAE (4,096-entry codebook, TOTEM-style) into shape token $\mathbf{e}_1$, and $\mu \in [-3, 3]$ and $\sigma \in [0, 0.5]$ are quantized into 1,024 bins spaced uniformly in signed square-root space (providing finer resolution near zero) to yield tokens $\mathbf{e}_2, \mathbf{e}_3$ (27 root tokens per window). Per-window normalization keeps local waveform shapes compact for accurate VQ lookup while $\mathbf{e}_2, \mathbf{e}_3$ restore scale and offset. At inference, a two-pass shifted-window average (offset by 2 frames) further smooths local poses.

**3. Autoregressive Object & Dynamic Track Decoding: Variable-Count Objects and Static-Dynamic Switching**

Inferring 3D objects without vision must accommodate an unknown number of interacted objects, large intra-class size variation (e.g., dining chair vs. low stool), and transitions between static and carried states. After emitting `<EOT>`, IMU4D autoregressively decodes objects until `<EOOBJ>`: at each step it predicts an object category token (sharing vocabulary with text), embeds and feeds it back, and from the resulting hidden state regresses the object's first-frame 6-DoF pose (6D orientation + 3D translation in the canonical first-frame pelvis frame) and classifies a closed-set asset instance ID that fixes the bounding box dimensions. Feeding the embedded anchor pose back conditions subsequent object placements on earlier ones.

To handle moving objects, a temporal track decoder takes each object's feature together with the full motion-query sequence and root trajectory to predict per-frame object poses $\mathbf{P}_i^t$ in the body frame and binary moving states $m_i^t \in \{0,1\}$. Static objects remain anchored at their first-frame pose, while moving objects follow the predicted body-relative track, unifying static furniture layouts and dynamic handheld manipulation in a single framework.

### Loss & Training
The model is trained end-to-end with a multi-task objective where each loss term activates only for modalities annotated in the given sample:

$$\mathcal{L} = \mathcal{L}_{\mathrm{motion}} + \lambda_{\mathrm{text}}\mathcal{L}_{\mathrm{text}} + \mathcal{L}_{\mathrm{cat}} + \lambda_{\mathrm{anc}}\mathcal{L}_{\mathrm{anc}} + \lambda_{\mathrm{id}}\mathcal{L}_{\mathrm{id}} + \mathcal{L}_{\mathrm{track}} + \lambda_{\mathrm{st}}\mathcal{L}_{\mathrm{state}}$$

Motion supervision combines cross-entropy on the three root token groups with SmoothL1 regression on local 6D joint rotations:

$$\mathcal{L}_{\mathrm{motion}} = \frac{1}{3}\left(\mathcal{L}_{\mathrm{CE}}^{\mu} + \mathcal{L}_{\mathrm{CE}}^{\sigma} + \mathcal{L}_{\mathrm{CE}}^{s}\right) + \lambda_{\theta}\,\mathrm{SmoothL1}_{\beta=0.02}(\hat{\bm{\theta}}, \bm{\theta})$$

Dynamic object tracks are supervised on moving frames with position, velocity, and acceleration terms $\mathcal{L}_{\mathrm{track}} = \lambda_{\mathrm{tr}}(\mathcal{L}_{\mathrm{pos}} + 2\mathcal{L}_{\mathrm{vel}} + 2\mathcal{L}_{\mathrm{acc}})$, and moving states use binary cross-entropy $\mathcal{L}_{\mathrm{state}}$. Loss weights are $\lambda_{\theta}=15.6$, $\lambda_{\mathrm{text}}=\lambda_{\mathrm{anc}}=\lambda_{\mathrm{id}}=1$, $\lambda_{\mathrm{tr}}=50$, and $\lambda_{\mathrm{st}}=5$.

Training proceeds in two stages. **Stage 1 (Mixed-dataset pretraining)** starts from Show-o and jointly trains on large-scale motion-text data (MotionMillion + LINGO: 913,308 training sequences, 2,180.2 hours) mixed with HOI datasets, synthesizing virtual IMU signals for mocap-only corpora. Modality adapters and heads are warmed up for 1k steps with the backbone frozen, followed by 500k full-parameter AdamW steps (lr $10^{-4}$, EMA decay 0.999) with random sensor-subset masking, 0.8–16 s temporal cropping, and $p=0.3$ random text dropout to prevent erroneous captions from corrupting object prediction. **Stage 2 (Task-specific finetuning)** adapts the pretrained checkpoint separately to each HOI or real-IMU benchmark (50k steps on HUMOTO/OMOMO, 100k steps on HiPhi).

## Key Experimental Results

### Main Results
On real-world wearable IMU benchmarks (3pt: ear, wrist, thigh), IMU4D outperforms IMUPoser and MobilePoser across every motion and text metric (MPJPE / PA-MPJPE / MPJVE / MTE in mm; MPJRE in degrees):

| Dataset | Method | MPJPE ↓ | PA-MPJPE ↓ | MPJRE ↓ | MPJVE ↓ | MTE ↓ | ROUGE-L ↑ | CIDEr ↑ |
|---------|--------|---------|------------|---------|---------|-------|-----------|---------|
| DIP-IMU (3pt) | IMUPoser | 64.25 | 53.13 | 9.06 | 85.83 | — | — | — |
| DIP-IMU (3pt) | MobilePoser | 62.91 | 51.33 | 7.95 | 81.34 | — | — | — |
| DIP-IMU (3pt) | **Ours** | **47.31** | **39.97** | **5.31** | **58.71** | — | — | — |
| IMUPoser (3pt) | IMUPoser | 66.86 | 52.62 | 9.81 | 84.24 | — | — | — |
| IMUPoser (3pt) | MobilePoser | 61.96 | 50.07 | 8.44 | 75.59 | — | — | — |
| IMUPoser (3pt) | **Ours** | **42.45** | **37.43** | **5.70** | **54.71** | — | — | — |
| IMU4D-Real (3pt) | IMUPoser | 94.83 | 66.89 | 13.53 | 121.59 | N/A | — | — |
| IMU4D-Real (3pt) | MobilePoser + MGPT3 | 87.46 | 62.77 | 14.46 | 113.94 | 979.77 | 31.5 | 89.8 |
| IMU4D-Real (3pt) | **Ours** | **37.12** | **31.30** | **7.46** | **50.18** | **302.41** | **35.5** | **100.4** |

On 480-frame 5pt IMU-to-MotionText (I2MT), IMU4D drastically curbs trajectory drift and improves caption quality over the cascaded baseline Mod-I2MTO (MobilePoser + MotionGPT3):

| Dataset | Method | MPJPE ↓ | MPJRE ↓ | MTE ↓ | ROUGE-L ↑ | CIDEr ↑ | BLEU@4 ↑ | BERT ↑ |
|---------|--------|---------|---------|-------|-----------|---------|----------|--------|
| HumanML | Mod-I2MTO | 43.70 | 11.32 | 275.39 | 36.80 | 133.15 | 4.85 | 26.50 |
| HumanML | **Ours** | **14.69** | **3.06** | **48.50** | **43.35** | **197.96** | **11.00** | **35.17** |
| HUMOTO | Mod-I2MTO | 50.08 | 11.59 | 277.02 | 33.21 | 88.27 | 4.43 | 19.43 |
| HUMOTO | **Ours** | **31.41** | **7.51** | **61.67** | **34.09** | **104.85** | **5.79** | **22.87** |
| OMOMO | Mod-I2MTO | 43.06 | 9.97 | 235.57 | 74.21 | 537.99 | 50.22 | 53.66 |
| OMOMO | **Ours** | **31.25** | **6.93** | **59.23** | **79.74** | **619.57** | **59.63** | **63.45** |
| HiPhi | Mod-I2MTO | 43.52 | 11.73 | 228.42 | 36.16 | 115.94 | 6.68 | 20.67 |
| HiPhi | **Ours** | **21.59** | **6.96** | **52.11** | **41.66** | **186.81** | **14.16** | **24.66** |

On 3D object prediction (I2MTO, 5pt, 480 frames), IMU4D surpasses modular cascades on both static layouts (HUMOTO) and dynamic tracks (OMOMO, HiPhi), even though dynamic baselines receive ground-truth object counts:

| Benchmark & Type | Method | 3D-IoU / Moving F1@0.25 ↑ | ID-P / Recall ↑ | ID-R / Vel. err. (mm/s) ↓ |
|------------------|--------|---------------------------|-----------------|---------------------------|
| HUMOTO (Static) | Mod-I2MTO (SUMMON) | 1.65 (3D-IoU) | 15.22 (ID-P) | 14.14 (ID-R ↑) |
| HUMOTO (Static) | Mod-I2MTO (Pose2Room) | 4.61 (3D-IoU) | 8.84 (ID-P) | 16.16 (ID-R ↑) |
| HUMOTO (Static) | **Ours** | **10.75** (3D-IoU) | **26.87** (ID-P) | **36.36** (ID-R ↑) |
| OMOMO (Dynamic) | Mod-I2MTO (Object Pop-up) | 9.73 (F1@0.25) | 40.42 (Recall) | 543.87 (Vel. err.) |
| OMOMO (Dynamic) | Mod-I2MTO (TriDi) | 13.55 (F1@0.25) | 40.42 (Recall) | 1580.35 (Vel. err.) |
| OMOMO (Dynamic) | **Ours** | **24.35** (F1@0.25) | **54.27** (Recall) | **535.37** (Vel. err.) |
| HiPhi (Dynamic) | Mod-I2MTO (Object Pop-up) | 15.33 (F1@0.25) | 42.70 (Recall) | 349.59 (Vel. err.) |
| HiPhi (Dynamic) | Mod-I2MTO (TriDi) | 16.08 (F1@0.25) | 42.70 (Recall) | 1621.91 (Vel. err.) |
| HiPhi (Dynamic) | **Ours** | **26.85** (F1@0.25) | **50.64** (Recall) | **337.97** (Vel. err.) |

### Ablation Study
Controlled comparison using the exact same architecture and training setup (5pt, 480 frames) against single-task (`I2M` / `I2T` / `I2O`) and same-architecture cascaded (`I2M + M2T / M2O`) variants:

| Config | HumanML MPJPE ↓ | HumanML CIDEr ↑ | HumanML BERT ↑ | HUMOTO 3D-IoU ↑ | HUMOTO ID-R ↑ | Note |
|--------|-----------------|-----------------|----------------|-----------------|---------------|------|
| I2M / I2T / I2O (Single-task) | 16.76 | 137.20 | 25.79 | 1.76 | 15.15 | No cross-modal constraints |
| I2M + M2T / M2O (Cascaded) | 16.76 | 127.70 | 21.23 | 1.09 | 18.18 | Motion errors propagate downstream |
| **I2MTO (Joint, Ours)** | **14.69** | **197.96** | **35.17** | **10.75** | **36.36** | Full model; largest gain on objects |

Backbone scaling (HumanML, 157k steps), LLM weight initialization, and large-scale motion-text pretraining (PT) ablations:

| Dimension | Config | MPJPE ↓ | MTE ↓ | CIDEr / BERT ↑ | Note |
|-----------|--------|---------|-------|----------------|------|
| Backbone Size | GPT-2 medium (355M) | 36.30 | 115.20 | 169.25 (CIDEr) | Capacity-limited |
| Backbone Size | Qwen3-0.6B (0.6B) | 26.52 | 67.49 | 165.54 (CIDEr) | Clear motion improvement |
| Backbone Size | **Phi-1.5 (1.3B)** | **23.60** | **63.55** | **180.09** (CIDEr) | Scales steadily with capacity |
| LLM Init | From scratch (157k steps) | 25.77 | 71.89 | 175.56 (CIDEr) | Worse on both motion and text |
| LLM Init | **Pretrained LLM init** | **23.60** | **63.55** | **180.09** (CIDEr) | Pretrained weights aid motion too |
| Motion-Text PT | HUMOTO w/o PT | 63.80 | 230.54 | 20.50 (BERT) | Severe drift on small HOI data |
| Motion-Text PT | **HUMOTO w/ PT** | **31.41** | **61.67** | **22.87** (BERT) | Halves MPJPE; cuts MTE by 73% |

### Key Findings
- **Joint reasoning yields its biggest gains on data-scarce object inference**: Splitting joint training into a same-architecture `I2M + M2O` cascade drops HUMOTO 3D-IoU from 10.75 to 1.09 and ID-R from 36.36 to 18.18. On HumanML, `I2M + M2T` (CIDEr 127.70) even trails direct `I2T` (137.20), proving that cascaded motion errors severely hurt downstream semantics, whereas joint training improves all three modalities simultaneously (including motion MPJPE 16.76 -> 14.69).
- **Large-scale motion-text pretraining and LLM weights substantially benefit physical motion**: Adding Stage-1 pretraining on HUMOTO cuts MPJPE from 63.80 to 31.41 and MTE from 230.54 to 61.67, while lifting OMOMO dynamic Moving F1@0.25 from 14.65 to 24.35. Even against an identical architecture trained from scratch, pretrained LLM initialization reduces MPJPE from 25.77 to 23.60.
- **Strong invariance to wear side and body shape, but clear sensitivity to sensor count**: Across all eight left/right 3pt placements, MPJPE varies by only ±0.16 mm; across short, tall, and heavy body shapes, MPJPE stays within 0.3 mm of default. Dropping sensors degrades motion more than captions (2pt retains 91% of 5pt CIDEr); in 1pt setups, a pocketed thigh sensor (MTE 92.70 mm, CIDEr 139.36) is far more informative than a wrist-only sensor (MTE 289.38 mm, CIDEr 124.95) because it anchors global pelvis motion.
- **Sample-efficient real-IMU adaptation and fixed-scene re-localization**: Finetuning on just 50% of real IMUPoser recordings closes 94% of the zero-shot-to-full MPJPE gap (104.46 -> 42.66 vs. 38.71 mm). When finetuned on a single home layout (ParaHome), the model can even infer initial global position and heading purely from relative IMU signals.

## Highlights & Insights
- **Hybrid parallel-query + autoregressive decoding inside one LLM**: Separating equal-length motion (decoded in one parallel pass via bidirectional queries) from variable-length captions and object lists (decoded autoregressively) eliminates long-horizon motion drift while ensuring downstream heads train and test on identical motion representations.
- **Per-window normalized VQ + signed square-root binning for root increments**: Splitting bounded local joint rotations (continuous regression) from integrated global root increments (per-window mean/std normalization + frozen VQ-VAE shape token + non-uniform signed square-root bins) resolves high dynamic range without blowing up codebook size, cutting MTE from ~230–275 mm down to ~48–62 mm.
- **Text-steerable interaction editing and zero-shot cross-dataset transfer**: Because the sequence flows `Motion -> Text -> Objects`, editing an object noun in the caption re-decodes a compatible 3D object for the same body motion, and the HUMOTO-finetuned model transfers qualitatively to object-free HumanML clips (predicting a ball for dribbling, a table for leaning). This hybrid sequence paradigm transfers directly to other low-bandwidth embodied sensing modalities such as EMG, barometers, or wearable audio.

## Limitations & Future Work
- **Interpenetration and low absolute 3D localization accuracy**: Pure attention cannot enforce physical contact or non-penetration constraints, and static 3D-IoU on HUMOTO remains modest (10.75), reflecting the fundamental geometric ambiguity of inferring exact object placement from sparse body motion alone. Explicit contact/penetration penalties or physics-based refinement are clear next steps.
- **Closed-set object categories, no shape reconstruction, and per-dataset finetuning**: The model selects meshes from a closed training library rather than reconstructing open-vocabulary 3D object geometry or background rooms, and still requires separate Stage-2 finetuning per HOI dataset rather than generalizing zero-shot across environments.
- **Long-horizon drift and dataset split caveat**: Long sequences still drift over time without loop closure. Additionally, the appendix notes that MotionMillion's official split places mirrored counterparts of some HumanML test clips in training (affecting all baselines equally), so LINGO, real-IMU, and HOI benchmarks provide cleaner absolute numbers.

## Related Work & Insights
- **vs MobilePoser / IMUPoser**: Both target pure IMU pose estimation from commodity devices (IMUPoser omits global translation; MobilePoser drifts heavily over long sequences) without semantics or objects. IMU4D cuts real-device pose and trajectory errors substantially via LLM initialization and windowed root tokenization while adding captions and 3D objects.
- **vs EgoLM**: EgoLM also uses a multimodal LM to jointly predict egocentric motion and text, but relies on egocentric video alongside sensors. IMU4D removes cameras entirely for privacy-preserving perception and extends decoding to variable-count 3D objects and per-frame dynamic tracks.
- **vs MotionGPT3 / SUMMON / Pose2Room / TriDi**: These methods excel at captioning or object inference from clean mocap inputs but degrade severely when cascaded behind noisy IMU motion estimators. IMU4D's end-to-end joint formulation lets scarce HOI supervision build directly on large-scale motion-text pretraining.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First unified LLM framework to jointly recover 4D human motion, activity captions, and static/dynamic 3D interacted objects purely from sparse everyday IMUs, backed by thoughtful split motion tokenization and hybrid decoding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers synthetic and real commodity IMU benchmarks (including newly collected IMU4D-Real), static and dynamic HOI datasets, and controlled ablations on joint vs. cascaded training, scaling, pretraining, sensor layouts, and body shapes.
- Writing Quality: ⭐⭐⭐⭐ Clear structure, natural motivation, honest reporting of limitations (modest 3D-IoU, interpenetration, and mirrored-split caveat), and thorough implementation details in the appendix.
- Value: ⭐⭐⭐⭐⭐ Establishes a compelling paradigm for privacy-preserving, vision-free embodied perception and personal assistants, with reusable sequence-modeling and root-tokenization designs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICCV 2025\] HUMOTO: A 4D Dataset of Mocap Human Object Interactions](../../ICCV2025/human_understanding/humoto_a_4d_dataset_of_mocap_human_object_interactions.md)
- [\[ICLR 2027\] PACT: End-to-End Learning of Human Pose, Contacts, and Forces from Video](pact_end-to-end_learning_of_human_pose_contacts_and_forces_from_video.md)
- [\[ICCV 2025\] KinMo: Kinematic-Aware Human Motion Understanding and Generation](../../ICCV2025/human_understanding/kinmo_kinematic-aware_human_motion_understanding_and_generation.md)
- [\[CVPR 2026\] HUMAPS-4D: A Multimodal Dataset for HUman Motion Analysis with Physiological and Semantic informations](../../CVPR2026/human_understanding/humaps-4d_a_multimodal_dataset_for_human_motion_analysis_with_physiological_and_.md)
- [\[CVPR 2025\] Ego4o: Egocentric Human Motion Capture and Understanding from Multi-Modal Input](../../CVPR2025/human_understanding/ego4o_egocentric_human_motion_capture_and_understanding_from_multi-modal_input.md)

</div>

<!-- RELATED:END -->
