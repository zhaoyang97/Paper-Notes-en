---
title: >-
  [Paper Note] GTPBD-MM: A Global Terraced Parcel and Boundary Dataset with Multi-Modality
description: >-
  GTPBD-MM pairs terrace imagery with scene descriptions and elevation data; ETTerra reaches 68.73 mIoU and 49.52 ODS on the benchmark.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Agricultural Remote Sensing
  - Terraced Parcels
  - Boundary Delineation
content_hash: a6e17c802cf8a4f0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/remote_sensing/gtpbd-mm_a_global_terraced_parcel_and_boundary_dataset_with_multi-modality/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/remote_sensing/gtpbd-mm_a_global_terraced_parcel_and_boundary_dataset_with_multi-modality/) for clean math rendering, diagrams, and cross-venue search.

# GTPBD-MM: A Global Terraced Parcel and Boundary Dataset with Multi-Modality

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2604.12315](https://arxiv.org/abs/2604.12315)  
**Area**: Remote Sensing  
**Keywords**: agricultural remote sensing, terraced parcels, boundary delineation, digital elevation models, cross-modal fusion  
**Web**: [https://en.papernotes.org/AAAI2027/remote_sensing/gtpbd-mm_a_global_terraced_parcel_and_boundary_dataset_with_multi-modality/](https://en.papernotes.org/AAAI2027/remote_sensing/gtpbd-mm_a_global_terraced_parcel_and_boundary_dataset_with_multi-modality/)  

## TL;DR

GTPBD-MM pairs optical imagery, scene descriptions, digital elevation models (DEMs), and hierarchical annotations for terraces across 25 countries; its three-modality baseline ETTerra reaches 68.73 mIoU and 49.52 ODS on the benchmark.

## Background & Motivation

Color, texture, and visible field ridges can separate conventional parcels. Terraces, however, may occupy an entire hillside with similar appearance, where the boundary between two parcels follows an elevation change between steps. Bare soil, roads, and buildings can also resemble cultivated patches from overhead. Misidentifying background as farmland and merging neighboring terrace steps are therefore different errors: one requires recognizing the roles of elements in the scene, while the other requires information about the terrain around a local edge. Reasonable area overlap does not guarantee that the individual parcels were delineated correctly.

The original GTPBD already provides globally distributed terrace scenes and fine-grained boundaries, but its input is optical imagery alone. FarmSeg-VL adds language for predominantly conventional farmland and does not enable a comparison of descriptions and measured elevations on the same terrace plots. High-resolution imagery can be aligned geographically with coarser elevation data and paired with a separately generated and checked description for every patch. The inputs have distinct roles: imagery supplies detail, text highlights visible morphology and scene relationships, and elevation supplies terrain context not directly read from the text.

**Core idea: align appearance, semantic descriptions, and terrain on the same terrace samples, then use pixel-, edge-, and object-level metrics to identify which errors the model actually improves.**

## Method

### Overall Architecture

Geospatial alignment and annotation produce paired imagery, task-oriented descriptions, DEMs, and hierarchical ground truth. ETTerra uses text-guided semantic enhancement to produce decoder prompts from imagery and text, and elevation-guided boundary reinforcement to obtain terrain-modulated spatial features from imagery and DEM. Joint mask decoding combines both streams into a terrace mask. Provided descriptions are loaded during training and evaluation; the ground-truth mask is not an inference input.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Geospatial alignment<br/>and annotation"] -->|Imagery and description| B["Text-guided<br/>semantic enhancement"]
    A -->|Imagery and DEM| C["Elevation-guided<br/>boundary reinforcement"]
    B -->|Dense and sparse prompts| D["Joint mask decoding"]
    C -->|Modulated spatial features| D
    D --> E["Terrace mask"]
    A -. Ground-truth mask at training time only .-> L["BCE + Dice"]
    E -. Training prediction .-> L
```

### Key Designs

**1. Geospatial alignment and annotation: pair three inputs and three label types on the same patch**

Optical imagery comes primarily from GF-2, and elevations primarily from DEMs derived from GF-7 at a native resolution of 5 m, with 12.5 m ALOS PALSAR DEMs filling gaps for a small number of scenes. The team aligns the coordinate systems and extents and resamples elevations to the optical grid with bilinear interpolation. This establishes spatial correspondence without producing new submeter height measurements. Source scenes are assigned to training, validation, and test sets at roughly 6:2:2 before cropping into $512\times512$ patches, so patches from one source scene cannot span splits. The authors report 24,706 non-augmented patches and 252,583 parcel instances covering about 900 square kilometers across 25 countries, with 0.5–0.7 m optical resolution and a CC BY-NC 4.0 license. Annotators trace parcel polygons, which yield instance labels, a union foreground mask, and rasterized boundaries: connected foreground pixels need not belong to the same parcel. Automated geometry checks and manual overlay review catch overlaps, omissions, and registration offsets.

GPT-5 prepares one description per patch offline using only the optical image, without access to elevation, coordinates, split assignments, or ground truth. A fixed prompt asks for one English sentence of at most 65 words about visible terrace morphology and surrounding features, not a mask. Automated checks cover file correspondence, format, and prohibited content across the dataset. Of the 4,942 descriptions manually inspected in a stratified audit (about 20%), 4,823 passed unchanged, 92 were revised, and 27 were regenerated (Appendix Table 4). Corrections went through automated screening again, and the final audit covered the entire dataset. The resulting description can be reused without live generation. It supplies a different semantic representation, not an independent observation, and plays no role in creating ground truth.

**2. Text-guided semantic enhancement: convert scene descriptions into mask prompts**

ETTerra uses the SigLIP2 vision and text encoders to project imagery and text into a shared space. Visual features query text features, which provide keys and values for multi-head cross-attention, and the result is added back to the visual features through a residual connection. Queries are tied to the image, so the same description can update different locations differently rather than broadcasting a single class label to the entire patch. A prompt generator converts the enhanced features into dense prompts with spatial information and a separate set of sparse prompt embeddings. Text is used to suppress visually similar background, not to generate language or perform open-ended reasoning.

**3. Elevation-guided boundary reinforcement: use coarse terrain to modulate fine image features**

ETTerra encodes the DEM separately with a convolutional network and uses it to produce spatially adaptive scales and offsets for dense visual features. The dense SAM2.1 encoder provides the visual features; the four-stage DEM encoder has a base width of 32 channels and outputs 256 channels. With $F_{\mathrm{img}}$ denoting the visual features, Equation (2) gives the fusion as:

$$
F_{\mathrm{final}} = F_{\mathrm{img}} + \alpha (\gamma \odot F_{\mathrm{img}} + \beta).
$$

Here $\gamma$ and $\beta$ are the scales and offsets produced by convolutions on elevation features, and $\odot$ denotes element-wise multiplication. The learnable scalar $\alpha$ starts at zero, so DEM features do not perturb the dense image features at the beginning of training; the model learns how much context to introduce thereafter. Rather than concatenating RGB and DEM at the input, the branch retains fine optical texture while letting terrain context influence which image structures are preserved.

**4. Joint mask decoding: combine semantics and terrain in the same decoder**

The SAM2.1 mask decoder receives both the dense and sparse prompts from text-guided semantic enhancement and the spatial features from elevation-guided boundary reinforcement. Instead of repairing a completed text-guided mask with DEM or voting between separate masks, it uses both signals during pixel decoding. The output is a terrace mask. The instance and boundary labels support finer-grained evaluation; the three kinds of ground truth should not be read as three independent prediction heads.

### Loss & Training

Appendix B.1 and Table 5 report binary cross-entropy (BCE) plus Dice loss for mask training and LoRA rank 16. The model trains for 300 epochs with AdamW, a learning rate of $10^{-4}$, weight decay of 0.01, linear warm-up, and cosine annealing. Training uses 5 GPUs with batch size 2 per GPU and random horizontal or vertical flipping; evaluation uses the final checkpoint after 300 epochs. Of about 1.448B parameters, about 98.98M (6.83%) are trainable. Parameter-efficient fine-tuning does not make the entire model lightweight.

## Key Experimental Results

### Main Results

Table 2 compares general semantic segmentation, parcel delineation, reasoning segmentation, and multimodal parcel delineation on a shared GTPBD-MM split. Representative rows are shown on the original scale; I, T, and D denote imagery, text, and DEM. Models, training configurations, and inputs differ, so performance gaps cannot be attributed to an individual modality in isolation.

| Model | Input | mIoU ↑ | OIS ↑ | ODS ↑ | GOC ↓ | GUC ↓ | GTC ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| PSPNet | I | 58.29 | 18.93 | 12.71 | 20.00 | 46.47 | 40.63 |
| DeepLabV3 | I | 65.25 | 28.29 | 20.04 | 21.76 | 40.85 | 38.42 |
| HBGNet | I | 54.05 | 57.62 | 42.64 | 81.60 | 31.98 | 66.93 |
| LISA | I+T | 65.23 | 42.06 | 31.10 | 28.27 | 38.77 | 39.94 |
| PixelLM | I+T | 65.45 | 29.62 | 20.33 | 21.52 | 43.92 | 39.56 |
| FSVLM | I+T | 64.88 | 43.34 | 31.87 | 35.20 | 38.59 | 44.02 |
| ETTerra | I+T+D | 68.73 | 63.72 | 49.52 | 22.40 | 35.64 | 36.78 |

mIoU averages intersection over union for foreground and background, while mAcc averages the two class recalls. For boundaries, OIS averages the best F1 achieved by choosing a threshold separately per image. ODS chooses a single threshold for the dataset and takes the best aggregated F1. Neither is a score at a preset production threshold. In Appendix C.3, each predicted parcel is matched to the ground-truth parcel with the largest overlap. Overreach is measured relative to predicted area, and missed coverage relative to the matched ground-truth area. GOC and GUC respectively average these two errors weighted by predicted parcel area; GTC takes their root mean square per match before the same area weighting.

### Ablation Study

Table 3 compares modality combinations within ETTerra. The last three controlled variants start from the three-modality setting and should not be confused with ablations that remove a modality entirely.

| Config | mIoU ↑ | mAcc ↑ | OIS ↑ | GUC ↓ |
|---|---:|---:|---:|---:|
| I | 63.88 | 76.22 | 37.34 | 38.93 |
| I+T | 67.53 | 79.82 | 39.86 | 40.74 |
| I+D | 66.17 | 78.73 | 57.78 | 37.01 |
| I+T+D | 68.73 | 81.76 | 63.72 | 35.64 |
| DEM early fusion | 64.80 | 77.31 | 42.57 | 39.32 |
| Fixed text `farmland` | 65.33 | 77.80 | 45.98 | 37.45 |
| Wrong text `forest` | 57.29 | 72.53 | 32.04 | 57.06 |

### Key Findings

- In the ETTerra ablation, adding DEM to imagery raises OIS from 37.34 to 57.78, while adding text alone raises it from 37.34 to 39.86. Text has a larger effect on region recognition: starting from imagery alone, mIoU rises from 63.88 to 67.53, but GUC worsens from 38.93 to 40.74. Better region recognition is not equivalent to more complete individual parcels.
- The full configuration outperforms early DEM fusion and fixed text. Wrong text reduces mIoU to 57.29 and increases GUC to 57.06: semantic conditioning can help or mislead, but this test does not estimate how often descriptions are wrong in deployment.
- ETTerra has the lowest GTC in the main comparison, but not the lowest GOC or GUC. PSPNet records a GOC of 20.00; HBGNet records a GUC of 31.98 alongside a GOC of 81.60. The two object errors should be examined together with the edge scores.
- In Appendix D.3, training only on Chinese samples gives 71.18 mIoU / 92.48 OIS in Indonesia, 67.54 / 75.18 in North Korea, and 64.04 / 74.71 across the aggregated non-China set. This uses a different training and evaluation protocol, so subtracting these scores from the main table does not measure transfer loss.

## Highlights & Insights

- All three annotation forms come from the same polygons, making it possible to ask whether a model missed a region, broke an edge, or merged two neighbors on the same sample. This is more informative for mapping than pixel overlap alone.
- Elevation provides regional structure, not high-precision edge measurements. The principle transfers to other tasks that pair optical imagery with coarse raster data: establish correspondence first, then test whether the auxiliary signal improves edges rather than treating upsampling as a gain in resolution.

## Limitations & Future Work

- The authors note that text depends on a fixed optical-captioning protocol and is not an independent observation, while native DEM resolution limits its ability to represent fine steps. Deployment in new regions also requires a way to obtain reliable paired descriptions.
- Excluding parcels whose boundaries cannot be identified reliably from optical imagery may understate the error on hard-to-annotate scenes. The China-to-international experiment does not compare other baselines under the same holdout protocol. Results could be stratified by country, parcel size, and DEM source, and remeasured under missing elevations or biased captions.
- Future work could test higher-resolution terrain, slope and curvature features, or topologically consistent vector parcel outputs. Mask performance alone does not guarantee a map of valid cadastral boundaries.

## Related Work & Insights

- **vs GTPBD**: The original already supplies terrace instances and boundaries. GTPBD-MM extends the sampling and pairs images with text and elevation, making modality comparisons possible on the same task.
- **vs FarmSeg-VL**: Both attach text to agricultural imagery, but FarmSeg-VL mainly covers conventional farmland. GTPBD-MM focuses on terrace steps and parcel structure, and adds DEM and object-level error evaluation.
- **vs LISA**: LISA uses language conditioning for reasoning segmentation. ETTerra does not target open-ended reasoning; it uses paired descriptions and terrain constraints for a fixed agricultural delineation task.

## Rating

- Novelty: 4/5. The tri-modal terrace benchmark is the main contribution; the baseline adapts existing mechanisms to a specific problem.
- Experimental Thoroughness: 4/5. The benchmark, modality ablations, and controlled replacements complement one another, but transfer comparisons are limited.
- Writing Quality: 4/5. The main text separates semantic and boundary errors, while the appendices give implementation details.
- Value: 4/5. The benchmark gives agricultural remote sensing a more detailed evaluation starting point than pixel overlap alone.
