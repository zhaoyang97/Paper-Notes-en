---
title: >-
  [Paper Note] Vision as Unified Multimodal Generation
description: >-
  [ICLR 2027][Multimodal VLM][Unified Multimodal Generation] Casts structured visual understanding, dense geometry, segmentation, and multi-view 3D geometry into the native text, image, and mixed generation spaces of a single UMM without task-specific heads.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Unified Multimodal Generation
  - Generalist Vision Model
  - Multi-View Visual Geometry
date: 2026-12-19
content_hash: 174933b0ce0b8feb
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/vision_as_unified_multimodal_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/vision_as_unified_multimodal_generation/) for clean math rendering, diagrams, and cross-venue search.

# Vision as Unified Multimodal Generation

**Conference**: ICLR 2027  
**arXiv**: [2607.06560](https://arxiv.org/abs/2607.06560)  
**OpenReview**: [https://openreview.net/forum?id=4lMpdQ0xnO](https://openreview.net/forum?id=4lMpdQ0xnO)  
**Code**: [https://github.com/OpenSenseNova/SenseNova-Vision](https://github.com/OpenSenseNova/SenseNova-Vision)  
**Area**: Multimodal VLM  
**Keywords**: unified multimodal generation, generalist vision model, vision instruction protocol, dense geometric prediction, multi-view visual geometry  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/vision_as_unified_multimodal_generation/](https://en.papernotes.org/ICLR2027/multimodal_vlm/vision_as_unified_multimodal_generation/)  

## TL;DR
This paper formulates heterogeneous computer vision tasks—spanning detection, OCR, segmentation, depth/normal estimation, and multi-view 3D reconstruction and camera pose—as native text, image, and mixed text-image generation within a single unified multimodal model (UMM) without task-specific heads, training SenseNova-Vision on the curated SN-VC corpus (including the 50M-example SN-VC-50M release) to match specialist baselines and unlock zero-shot language-defined vision variants.

## Background & Motivation
Classical computer vision has largely progressed through specialist architectures tailored to individual task families, pairing bounding-box regression heads, mask decoders (SAM, Mask2Former), monocular depth heads (Depth Anything), or multi-view geometry transformers (VGGT) with bespoke losses and decoding rules. While effective within their silos, this fragmented design prevents visual supervision from being shared, reused, or composed across tasks. Earlier unification attempts either force every output into discrete token sequences (Pix2Seq, Unified-IO 2, Florence-2), which feels unnatural and lossy for pixel-dense geometric maps, or rely on representation-centric foundation models (DINOv2, SAM, VGGT) that generalize only within visually coherent families and offer limited language control.

Recent generative foundation models advance two complementary yet incomplete paradigms. Image-generative perception methods (Marigold, Lotus-2, DICEPTION, Vision Banana) leverage diffusion or image-editing priors to synthesize spatially aligned dense maps in native RGB space, but cannot naturally express discrete symbolic outputs such as class labels, OCR transcripts, coordinates, or camera extrinsics. Conversely, MLLM-based perception systems (LISA, X-SAM, G2VLM, VisionLLM v2) bring open-ended language reasoning to vision, yet still attach task-specific mask or geometry decoders for dense predictions, leaving output spaces fragmented. The underlying tension is that computer vision inherently spans sparse symbolic records, pixel-aligned dense fields, and mixed text-image targets, none of which has been unified inside a single native multimodal generation space.

With the rise of unified multimodal models (UMMs) such as Bagel and Chameleon that natively support both text and image generation, this work brings the GPT-style generative unification of NLP to the full spectrum of computer vision. **Core idea: without adding any task-specific prediction heads or architectural changes, convert heterogeneous vision annotations into decodable native text, image, and mixed text-image instruction-response pairs, and jointly fine-tune a single UMM so it masters structured perception, dense 2D/3D geometry, and compositional language-defined tasks.**

## Method

### Overall Architecture
SenseNova-Vision adapts the pretrained `Bagel-7B-MoT` UMM as its sole backbone. Given one or more input images (with optional visual prompts such as points, boxes, scribbles, or masks) and a natural-language instruction specifying the task intent, output schema, and decoding convention, the model routes outputs purely through its native autoregressive text decoder and rectified-flow image decoder. Deterministic parsers and visual decoders then recover benchmark-compatible boxes, masks, depth maps, surface normals, 3D point maps, or relative camera poses.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Single Image / Visual Prompts / Multi-View Set<br/>+ Natural-Language Task Instruction"] --> B["Native Multimodal Data Protocol<br/>SN-VC Corpus & SN-VC-50M Curation"]
    B --> C["High-Res & Multi-View Adaptation<br/>SigLIP2 980px + 2009 Pose Tokens"]
    C --> D["Mixed-Task Joint Fine-Tuning<br/>Native Text CE + Image Rectified Flow"]
    D -->|Structured / Pose| E["Text Output & Deterministic Parsing<br/>Boxes / Points / OCR / Keypoints / Camera Poses"]
    D -->|Dense Geometry / Single-Target Seg| F["Image Output & Deterministic Decoding<br/>Depth / Normals / Binary Masks / 3D Point Maps"]
    D -->|Multi-Region & GCG Seg| G["Mixed Text-Image Output<br/>Text Legend First, Color-Coded Mask Second"]
```

### Key Designs

**1. Native Multimodal Data Protocol: lossless round-trip encoding across four vision families**

Forcing heterogeneous annotations into a single modality either degrades fine spatial precision or breaks symbolic structure. The authors define a unified instruction-response protocol (instantiated as the SenseNova-Vision Corpus, SN-VC) that matches each vision family to its natural generation modality while guaranteeing deterministic benchmark recovery:

- **Structured visual understanding (text output)**: Covers object detection, referring grounding, pointing, keypoints, OCR, layout analysis, and GUI grounding. All spatial coordinates are normalized to $[0.000, 0.999]$ (rounded to three decimals) and delimited alongside semantic strings using lightweight textual markers (`<p>`, `<bbox>`, `<point>`, `<kpt>`, `<polygon>`).
- **Dense geometric prediction (image output)**: Monocular depth and surface normals share the input spatial grid. Valid metric depths in $[0.1\text{m}, 80\text{m}]$ are inverted and rendered as 0–255 grayscale images (brighter for closer surfaces, stored as 3-channel RGB), while valid $X, Y, Z$ normal components map directly to RGB channels for deterministic metric decoding.
- **Segmentation (binary image or mixed text-image output)**: Following X-SAM's taxonomy, single-target tasks (referring, reasoning, and visual-prompt interactive segmentation) output a fixed-color binary mask image. Multi-region tasks (semantic, panoptic, and Grounded Conversation Generation segmentation) use a mixed response: the model first emits text listing region descriptions and exact palette entries via `<color>(R,G,B)</color>`, then renders the color-coded mask image adhering to that legend.
- **Multi-view visual geometry (mixed point-map images and pose sequences)**: Given an ordered multi-view image set, dense scene geometry is predicted as per-view XYZ point maps aligned to the first camera frame and center-normalized in RGB channels (with invalid pixels mapped to a distant sky box), while relative camera extrinsics are generated as structured sequences.

To overcome sparse or missing annotations in public datasets, the authors curate and release the 50M-example `SN-VC-50M` subset (18.9M structured understanding, 17.3M dense geometry, 12.5M multi-view geometry, and 1.3M segmentation frames). They adopt Rex-Omni-style data engines for detection and OCR, use `MoGe-2` to generate dense depth/normal pseudo-labels for sparse LiDAR datasets (Taskonomy, ScanNet++) and unlabeled wild images (SA-1B, Objects365, COCO) with strict validity and sky-coverage filtering (≤10% invalid pixels for pseudo-labels, ≤1% for dense ground truth, ≤10% sky for normals), and apply `LingBot-Depth` to densify sparse multi-view depth while discarding views with over two-thirds invalid pixels.

**2. High-Resolution and Multi-View Adaptation: preserving fine semantic conditioning and quantized pose precision**

In the base Bagel architecture, the image-generation pathway uses a lower resolution cap for SigLIP2 conditioning than the understanding pathway, which blurs fine region boundaries needed for segmentation and dense perception. Because SigLIP2 provides stronger semantic conditioning than the VAE pathway alone, SenseNova-Vision raises the SigLIP2 input resolution up to 980 pixels symmetrically across both understanding and image-conditioned generation whenever generation depends on an input image.

For multi-view scenes, memory constraints cap each training sample at up to 10 randomly sampled views. Rather than serializing fragile floating-point camera extrinsics as plain text—or expanding the vocabulary embedding matrix—the model repurposes the last 2,009 reserved entries of Bagel's existing vocabulary exclusively for camera pose estimation. Of these, 2,001 numerical tokens (`<-1000>` to `<1000>`) encode quantized pose scalars, and 8 structural tokens (`<frame>`, `<quat>`, `<offset>`, `<scale>`, and their closing tags) delimit per-view records. Relative rotations are encoded as quaternions and translations are decoupled into a unit direction vector plus scalar scale: quaternion and unit-direction entries are scaled by 1,000 into integer tokens, while scale is bounded to $[0.01\text{m}, 10\text{m}]$ with token `<1>` representing 1 cm. All other structured tasks remain in ordinary text tokens to avoid disturbing general language modeling.

**3. Mixed-Task Joint Fine-Tuning: interleaved dual-objective optimization with capability preservation**

Fine-tuning a UMM exclusively on benchmark vision data risks catastrophic forgetting of open-ended multimodal reasoning and image synthesis. SenseNova-Vision performs supervised fine-tuning from `Bagel-7B-MoT` using a weighted joint mixture of SN-VC vision samples and general-purpose multimodal data (VQA, text-to-image, and image-to-image tasks), ensuring every mini-batch interleaves diverse tasks and output modalities.

Textual targets (boxes, OCR, keypoints, pose tokens) are optimized with standard autoregressive cross-entropy (CE) loss, while visual targets (masks, depth, normals, point maps) are encoded into the VAE latent space and optimized with Bagel's rectified-flow objective within the same optimization loop. Sharing all backbone parameters across interleaved text and image supervision eliminates task-specific heads and strengthens cross-modal alignment between numerical coordinates, language descriptors, and pixel-space rendering—enabling zero-shot compositional variants at inference time.

### Loss & Training
- **Initialization & trainable modules**: Initialized from `Bagel-7B-MoT`; the VAE visual encoder is frozen while all remaining backbone modules and connectors are updated.
- **Training objectives**: Standard next-token cross-entropy (CE) loss for text responses and rectified-flow loss in VAE latent space for image responses.
- **Optimization & hyperparameters**: AdamW optimizer with learning rate $2.5 \times 10^{-5}$ and zero weight decay; Bagel-style sequence packing with 32K–36K tokens per rank and a 32K maximum per-sample context window; token dropout rates of 0.05 (text), 0.1 (ViT), and 0.1 (VAE); trained for 50K steps with 500 warm-up steps and evaluated using an EMA checkpoint (decay 0.995).

## Key Experimental Results

### Main Results
The table below summarizes SenseNova-Vision across representative benchmarks from all four perception families against leading specialist and unified baselines (from Tables 1–4 of the paper):

| Task Family | Benchmark & Metric | SenseNova-Vision (Ours) | Leading Specialist / Strong Baseline | Comparison |
|---|---|---|---|---|
| Structured Understanding | COCO-Common (F1@mIoU ↑) | **56.6** | Grounding DINO-Swin-T: 56.6 / Rex-Omni: 52.9 | Matches specialist / +3.7 |
| Structured Understanding | LVIS / Dense200 (F1@mIoU ↑) | **54.8 / 66.8** | LocateAnything: 50.7 / 58.7 | +4.1 / +8.1 |
| Structured Understanding | ICDAR15 OCR (F1@mIoU ↑) | **49.5** | Rex-Omni: 28.1 / LocateAnything: 26.4 | +21.4 |
| Structured Understanding | COCO-Kpt. (F1@mOKS ↑) | **34.6** | Rex-Omni: 32.6 | +2.0 |
| Dense Geometry | NYUv2 Depth (abs rel ↓ / $\delta_1$ ↑) | **4.0 / 98.1** | Lotus-2: 4.1 / 97.6 / MoGe-2: 3.5 / 98.0 | Beats generative baselines, near specialist |
| Dense Geometry | DIODE Depth (abs rel ↓ / $\delta_1$ ↑) | **20.6 / 76.4** | Lotus-2: 22.1 / 75.2 / MoGe-2: 23.0 / 82.3 | Best abs rel |
| Dense Geometry | ScanNet / NYUv2 Normal (mean err ↓) | **12.8 / 14.4** | MoGe-2: 12.8 / 14.7 / Lotus-2: 14.2 / 16.9 | Matches or beats specialist SOTA |
| Segmentation | ReasonSeg Val / Test (gIoU ↑) | **63.2 / 60.7** | LENS: 62.1 / 57.2 / X-SAM: 56.6 / 57.8 | +1.1 / +3.5 |
| Segmentation | RefCOCO / + / g (cIoU ↑) | 81.3 / 76.0 / 80.3 | X-SAM: 85.1 / 78.0 / 83.8 | Trails mask-decoder X-SAM |
| Segmentation | Interactive Seg Point / Box (mIoU ↑) | 60.9 / **73.9** | X-SAM: 65.4 / 70.0 | +3.9 on box prompts |
| Multi-View Geometry | 7Scenes / ETH3D Recon (F1 ↑) | **87.9 / 72.2** | MapAnything: 87.8 / 67.0 / VGGT: 88.4 / 80.9 | Leads generalist 3D, approaches VGGT |
| Multi-View Geometry | Re10K / CO3Dv2 Pose (AUC@30 ↑) | 77.3 / 80.1 | G2VLM: 51.8 / 55.2 / VGGT: 79.3 / 89.2 | Far ahead of G2VLM, approaches VGGT |

### Ablation Study & Generalist Comparison
The paper does not report controlled component-level ablations; instead, it validates the unified formulation through head-to-head comparisons against recent generalist vision models (understanding-centered Youtu-VL and image-generation-centered Vision Banana) and capability-preservation checks against the Bagel base checkpoint (from Table 5 and Section 5.5):

| Comparison / Dimension | Key Metrics (SenseNova-Vision vs. Baseline) | Note |
|---|---|---|
| vs. Youtu-VL (VLM generalist) | COCO mAP: **53.7** vs. 47.1; Cityscapes mIoU: **71.2** vs. 70.4; RefCOCOg cIoU: **80.3** vs. 76.5; NYUv2 $\delta_1$: **98.1** vs. 90.4 | Outperforms across detection, segmentation, and depth while also covering multi-view 3D |
| vs. Vision Banana (image-gen generalist) | Cityscapes mIoU: **71.2** vs. 69.9; RefCOCOg cIoU: **80.3** vs. 73.8; NYUv2 Normal err ↓: **14.4** vs. 17.8; ScanNet Normal err ↓: **12.8** vs. 15.1 | Leads on image-space segmentation and normals (Vision Banana depth uses absolute-depth protocol and ReasonSeg uses Gemini assistance, so not directly comparable) |
| vs. Bagel base (general multimodal retention) | MMVP understanding: 79.0 vs. 83.3 (-4.3); GenEval T2I: **0.85** vs. 0.82 (+0.03) | T2I improves slightly after vision SFT, while general VQA sees a modest drop |
| vs. Bagel base (structured perception gain) | COCO-Com.: **56.6** vs. 50.2; Dense200: **66.8** vs. 42.4; ICDAR15: **49.5** vs. 15.8 | Protocol-driven SFT yields major gains on crowded detection and OCR localization |

### Key Findings
- **Staged convergence across task families**: Normalized training curves (Figure 6) show that depth and surface normals converge fastest because pixel-aligned dense outputs closely match pretrained image-to-image priors; multi-view reconstruction converges moderately; camera pose lags due to cross-view alignment and the newly repurposed 2,009 pose tokens; common detection and generic segmentation sit in the middle; referring segmentation is slower; and crowded small-object detection (Dense200) converges slowest, highlighting long-sequence fine-grained visual-linguistic alignment as the primary optimization bottleneck.
- **Emergent zero-shot task recombination**: Although never trained on text-coordinate-guided segmentation, replacing a referring expression with `<p><point>[0.xxx, 0.xxx]</point></p>` lets the model map detection-learned coordinates into accurate binary masks. Similarly, combining OCR localization with mask generation yields word- and letter-level scene text segmentation, and adapting detection instructions with color legends produces instance masks for nearly 100 tiny objects in Dense200 and VisDrone scenes.
- **Remaining gap to specialist priors**: On panoptic segmentation (PQ 48.8 vs. X-SAM's 54.7), standard referring segmentation, and ETH3D multi-view reconstruction (F1 72.2 vs. VGGT's 80.9), the head-free generative approach still trails models equipped with dedicated mask decoders (SAM/Mask2Former) or feed-forward 3D geometric inductive biases.

## Highlights & Insights
- **Text-then-image mixed generation for multi-region segmentation**: Generating a structured text legend with `<color>(R,G,B)</color>` assignments before rendering the corresponding mask decouples open-ended semantic enumeration from dense pixel synthesis. This avoids both the spatial detail loss of text-only mask tokenization and the semantic ambiguity of pure-image outputs, and transfers cleanly to any task requiring symbolic planning followed by spatial rendering (such as controllable layout editing or structured diagram synthesis).
- **Zero-expansion vocabulary repurposing for 3D camera poses**: Reassigning the last 2,009 unused vocabulary entries of a pretrained UMM to represent quantized scalars in `[-1000, 1000]` and structural pose delimiters prevents subword fragmentation of floating-point numbers without resizing the embedding table. The same technique can inject continuous physical states—such as robot end-effector poses or 6DoF object transforms—into existing UMMs.
- **Evidence of cross-modal representation alignment**: Exploratory probes like free-form natural-language color palettes and text-coordinate interactive segmentation demonstrate that joint multimodal training aligns numerical coordinates, color semantics, text transcripts, and pixel masks within shared parameters, making UMMs a compositional substrate rather than a mere collection of disjoint tasks.

## Limitations & Future Work
- **Absence of controlled design ablations**: Despite broad benchmark evaluations, the paper lacks ablation studies isolating key choices such as the 980px SigLIP2 resolution upgrade, auxiliary multimodal data ratios, the 2,009 quantized pose tokens versus plain numeric text, or pseudo-label filtering thresholds from MoGe-2 and LingBot-Depth.
- **Fragility in text-image consistency and ambiguous surfaces**: Appendix exploratory tests (Figures 19–21) reveal that hexadecimal color prompts can yield drifted RGB values, and dense instance or VGD segmentation can miss or merge instances whenever the generated text legend omits or over-predicts color entries (manually repairing the text list substantially fixes the mask). Dense geometry also degrades on transparent, reflective, or optical-illusion surfaces where appearance conflicts with physical shape.
- **Static-image and view-count limits**: Training is restricted to static images and scenes of at most 10 views, leaving video dynamics and 4D geometry unexplored, and general multimodal understanding dips slightly (MMVP 83.3 → 79.0). The authors highlight stronger in-context learning (ICL) for example-defined tasks and scaling to video and world models as key next steps.

## Related Work & Insights
- **vs. Unified-IO 2 / Florence-2**: Both unify vision tasks via shared discrete sequence interfaces, but serializing dense geometric maps or fine masks into tokens introduces awkward encoding rules and spatial detail loss; SenseNova-Vision exploits a UMM's dual native spaces so symbolic outputs stay textual while pixel-aligned maps stay in image space.
- **vs. Vision Banana / DICEPTION / Lotus-2**: These image-generative methods unify dense perception in RGB space but lack a native symbolic output channel for detection lists, OCR transcripts, keypoints, or camera extrinsics; SenseNova-Vision adds native text and mixed text-image generation to span both symbolic and 3D tasks.
- **vs. X-SAM / LISA / G2VLM**: These MLLM systems preserve strong inductive biases by attaching dedicated mask or geometry decoders, retaining an edge on generic/referring segmentation, but their fragmented heads hinder cross-task composition; SenseNova-Vision removes all specialized heads while matching or beating them on ReasonSeg, box-prompted interactive segmentation, and multi-view geometry (vs. G2VLM), with greater language-driven flexibility.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First to unify structured understanding, dense geometry, segmentation, and multi-view 3D geometry inside a single head-free UMM via native text, image, and mixed generation, demonstrating compelling zero-shot cross-task composition.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Extensive evaluation across dozens of benchmarks in four task families against both specialists and generalists, though missing controlled ablations for individual architectural and data choices.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation and unusually thorough appendix documentation of datasets, prompt templates, encoding rules, and failure modes.
- Value: ⭐⭐⭐⭐⭐ Public release of both the model and the 50M-example SN-VC-50M corpus provides a practical foundation for absorbing classical computer vision into general-purpose multimodal models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Self-correction Optimization for Interleaved Multimodal Generation](self-correction_optimization_for_interleaved_multimodal_generation.md)
- [\[ICLR 2026\] VisCodex: Unified Multimodal Code Generation via Merging Vision and Coding Models](../../ICLR2026/multimodal_vlm/viscodex_unified_multimodal_code_generation_via_merging_vision_and_coding_models.md)
- [\[ICCV 2025\] Harmonizing Visual Representations for Unified Multimodal Understanding and Generation](../../ICCV2025/multimodal_vlm/harmonizing_visual_representations_for_unified_multimodal_un.md)
- [\[NeurIPS 2026\] Steering Visual Generation in Unified Multimodal Models with Understanding Supervision](../../NeurIPS2026/multimodal_vlm/steering_visual_generation_in_unified_multimodal_models_with_understanding_super.md)
- [\[CVPR 2026\] DuetSVG: Unified Multimodal SVG Generation with Internal Visual Guidance](../../CVPR2026/multimodal_vlm/duetsvg_unified_multimodal_svg_generation_with_internal_visual_guidance.md)

</div>

<!-- RELATED:END -->
