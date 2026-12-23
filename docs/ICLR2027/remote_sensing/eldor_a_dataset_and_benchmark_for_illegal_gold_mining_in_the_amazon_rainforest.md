---
title: >-
  [Paper Note] ELDOR: A Dataset and Benchmark for Illegal Gold Mining in the Amazon Rainforest
description: >-
  [ICLR 2027][Remote Sensing][UAV Remote Sensing] Introduces ELDOR, a 2,500+ hectare centimeter-resolution UAV benchmark with 14 fine-grained semantic classes across four tasks and an interactive geospatial explorer for illegal gold mining monitoring.
tags:
  - ICLR 2027
  - Remote Sensing
  - UAV Remote Sensing
  - Semantic Segmentation
  - Multi-label Classification
date: 2026-12-19
content_hash: 7b3091b8c994091d
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/remote_sensing/eldor_a_dataset_and_benchmark_for_illegal_gold_mining_in_the_amazon_rainforest/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/remote_sensing/eldor_a_dataset_and_benchmark_for_illegal_gold_mining_in_the_amazon_rainforest/) for clean math rendering, diagrams, and cross-venue search.

# ELDOR: A Dataset and Benchmark for Illegal Gold Mining in the Amazon Rainforest

**Conference**: ICLR 2027  
**arXiv**: [2605.15397](https://arxiv.org/abs/2605.15397)  
**OpenReview**: [https://openreview.net/forum?id=5PY8CijJHO](https://openreview.net/forum?id=5PY8CijJHO)  
**Code**: [https://github.com/ckn3/GoldMiningMDD](https://github.com/ckn3/GoldMiningMDD)  
**Area**: Remote Sensing  
**Keywords**: UAV remote sensing, illegal gold mining monitoring, semantic segmentation, multi-label classification, remote sensing benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/remote_sensing/eldor_a_dataset_and_benchmark_for_illegal_gold_mining_in_the_amazon_rainforest/](https://en.papernotes.org/ICLR2027/remote_sensing/eldor_a_dataset_and_benchmark_for_illegal_gold_mining_in_the_amazon_rainforest/)  

## TL;DR
This paper introduces ELDOR, the first large-scale centimeter-resolution UAV benchmark for monitoring illegal gold mining disturbance in the Amazon rainforest (over 2,500 hectares, 14 fine-grained semantic classes, and 8.1+ billion labeled pixels), defines four complementary tasks from a unified annotation source alongside an interactive geospatial explorer, and demonstrates that current segmentation models, multi-label classifiers, and zero-shot VLMs still struggle on rare small-scale mining structures and fine-grained ecological recovery classes.

## Background & Motivation
The Madre de Dios (MDD) region of the Peruvian Amazon is a major global hotspot for illegal alluvial gold mining, driving severe deforestation, mercury contamination, and long-term ecosystem disruption. Effective ecological restoration and post-mining land-use planning require far more than binary mined-versus-unmined mapping: practitioners need to identify specific extraction structures such as heavy machinery, sluices, mining rafts, and processed tailings mounds alongside distinct stages of vegetation regeneration to characterize the modality and intensity of land-use change. Existing mining remote sensing benchmarks (such as MineSegSAT, MineNetCD, and SmallMinesDS) rely almost exclusively on 10 m-scale satellite imagery from Sentinel-1/2 or Landsat, which cannot resolve small anthropogenic structures or subtle early-stage forest recovery—particularly under persistent tropical cloud cover.

Unmanned aerial vehicle (UAV) photogrammetry overcomes both cloud occlusion and spatial resolution limits by delivering centimeter-level imagery, yet prior UAV studies remain small-scale and rarely release large-area orthomosaics with fine-grained pixel-level masks spanning both mining equipment and surrounding ecological succession. Even when accurate vision models are trained, multi-gigapixel geospatial rasters and complex preprocessing or inference pipelines create a steep technical barrier that prevents ecologists and conservationists from using them in practice.

To bridge these data, benchmarking, and usability gaps simultaneously, the authors collaborated with the Centro de Innovación Científica Amazónica (CINCIA) to collect and manually annotate high-resolution UAV orthomosaics across 12 spatially disjoint mining sites in MDD, bringing dense segmentation, image-level recognition, and zero-shot language-conditioned inference into a single closed-set evaluation framework. **Core idea: establish a unified pixel-level ground truth spanning 2,500+ hectares and 14 fine-grained mining and ecological classes, build a four-task benchmark (ELDOR) comparing dense supervision, weak supervision, and zero-shot VLMs on identical splits, and couple it with a cloud-native interactive explorer so domain experts can inspect orthomosaics and run model inference directly.**

## Method

### Overall Architecture
ELDOR forms an end-to-end benchmark and geospatial analysis pipeline from field data acquisition to interactive model deployment. First, field teams capture high-resolution UAV RGB imagery across 12 sites, reconstruct georeferenced centimeter-scale orthomosaics via photogrammetry, and produce 14-class expert polygon annotations. Second, the dataset is partitioned at the site level to prevent spatial leakage and tiled into uniform image patches with unified pixel-level and image-level labels. Third, four complementary tasks—semantic segmentation, segmentation-derived recognition, direct multi-label classification, and zero-shot VLM recognition—are evaluated under controlled protocols. Finally, a cloud-native web explorer integrates COG/STAC tile streaming with asynchronous ROI inference so ecologists can browse gigapixel imagery and compare predictions interactively.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["12 MDD Mining Sites<br/>Raw UAV RGB Imagery"] --> B["High-Resolution Orthomosaics & Fine-Grained Labels<br/>SfM/MVS Reconstruction + 14-Class Expert Polygons"]
    B --> C["Site-Level Disjoint Split & Patch Construction<br/>4/3/5 Site Split + 512×512 Sliding-Window Filtering"]
    C --> D["Four-Task Unified Evaluation Protocol<br/>Segmentation / Derived / Multi-Label / Zero-Shot VLM"]
    D --> E["Cloud-Native Interactive Explorer<br/>COG/STAC Tile Streaming + Async ROI Inference"]
```

### Key Designs

**1. High-Resolution Orthomosaics & Fine-Grained Labels: Capturing extraction modalities and ecological recovery at centimeter scale**

Because satellite imagery obscures small mining assets and subtle canopy transitions, field teams surveyed 12 nearby but spatially non-overlapping sites in Peru's MDD region using an Autel EVO II Pro 6K UAV equipped with a Sony IMX383 sensor ($5472 \times 3648$ pixels). The raw frames were reconstructed into orthomosaics via structure-from-motion (SfM) and multi-view stereo (MVS) in Agisoft Metashape and georeferenced to a satellite basemap in ArcGIS Pro, yielding ground sampling distances of 0.03–0.08 m (~0.05 m) across 2,500.6 hectares and more than 8.1 billion labeled pixels.

Domain experts at CINCIA annotated the orthomosaics through a polygon-based GIS workflow with cross-annotator verification, iteratively refining a 14-class taxonomy tailored to Amazonian alluvial mining. Beyond dominant land covers such as primary forests (PF, 38.45%), water bodies (WB, 12.84%), bare ground (BG, 12.91%), and agricultural crops (AC, 1.34%), the taxonomy distinguishes early-stage Type 1 regeneration (T1R, 9.14%) from later-stage shrub/young-tree Type 2 regeneration (T2R, 20.91%), separates large machine-processed compact mounds (CM, 2.65%) from smaller washing-residue gravel mounds (GM, 0.53%), and labels sparse operational indicators including buildings (BU, 0.09%), mining rafts (MR, 0.01%), sluices (SL, <0.01%), heavy machinery (HM, <0.01%), and vehicles (VE, <0.01%). This natural long-tail distribution and continuous ecological transition spectrum mirror real-world monitoring difficulty.

**2. Site-Level Disjoint Split & Patch Construction: Eliminating spatial leakage while preserving natural site variability**

Random patch-level splitting across contiguous orthomosaics leaks spatial context between training and evaluation sets and inflates generalization scores. ELDOR instead partitions the 12 sites strictly at the site level: 4 training sites (65,798 patches, containing all 14 classes), 3 validation sites (15,988 patches, 13 classes with vehicles absent), and 5 test sites (40,095 patches, 10 classes with vehicles, heavy machinery, compact mounds, and grass absent). The absence of mobile or site-specific categories in the test split reflects natural field variability rather than annotation omissions.

Orthomosaics are sliced using a $512 \times 512$ sliding window with a stride of 256 pixels, discarding patches with more than 80% no-image background to obtain 121,881 valid patches. Each patch retains its dense pixel mask for segmentation while directly deriving a 14-dimensional binary presence vector for multi-label recognition, ensuring that dense, weak, and zero-shot paradigms are compared on the exact same spatial distribution.

**3. Four-Task Unified Evaluation Protocol: Benchmarking dense supervision, weak supervision, and zero-shot VLMs in a closed label space**

Prior remote sensing evaluations isolate segmentation, classification, and VLM benchmarks on disparate datasets, leaving open how much dense supervision actually helps image-level recognition or how close zero-shot foundation models are to supervised specialists. ELDOR defines four tasks from one annotation source: Task 1 (semantic segmentation) benchmarks generic models (e.g., SegFormer, EfficientViT), remote-sensing-specific models (e.g., UNetFormer, MANet, PyramidMamba), and VFM-related methods (e.g., RSAM-Seg, SESSRS); Task 2 (segmentation-derived recognition) converts predicted masks into image-level class-presence predictions; Task 3 (direct multi-label classification) trains 20 general and remote sensing classifiers using only image-level binary labels; and Task 4 (VLM-based recognition) evaluates 8 zero-shot VLMs over the same 14 closed-set classes without task-specific training.

In Task 2, averaging probabilities across a patch would systematically favor expansive classes like forest and water while suppressing tiny targets like rafts and sluices. ELDOR therefore defines the image-level confidence score $s_{i,c}$ for foreground class $c$ in image $i$ as the maximum softmax probability over valid pixels whose final hard prediction is class $c$:

$$s_{i,c} = \begin{cases} \max_{p \in \Omega_i:\,\hat{z}_i(p)=c} P_{i,c}(p), & \text{if class } c \text{ is predicted in image } i, \\ 0, & \text{otherwise.} \end{cases}$$

where $\Omega_i$ is the set of valid pixels, $\hat{z}_i(p)$ is the predicted class at pixel $p$, and $P_{i,c}(p)$ is the softmax probability for class $c$. For Task 4, the benchmark standardizes five image-level zero-shot protocols under Protocol A—binary QA for generative VLMs (A1), paired positive-negative contrastive scoring for CLIP models (A2), positive-only thresholding (A3), RemoteSAM's native multi-label head (A4), and mask-derived recognition for RemoteSAM and SAM3 (A5)—alongside prompted segmentation under Protocol B to isolate the impact of prompting and scoring design.

**4. Cloud-Native Interactive Explorer: Making gigapixel orthomosaics and benchmark models accessible to ecologists**

Single-site orthomosaics such as Kotsimba ($57,331 \times 53,961$ pixels) exceed typical local memory limits, and deploying trained segmentation pipelines poses a major barrier for non-technical domain experts. The authors build a lightweight three-tier web platform pairing a Next.js and Leaflet frontend with a FastAPI backend, PostgreSQL/PostGIS for vector geometries and catalog metadata, MinIO object storage for Cloud-Optimized GeoTIFFs (COGs), and pgSTAC with TiTiler-pgSTAC for dynamic viewport-based web map tile streaming. Users can inspect native-resolution imagery alongside contextual satellite layers, draw single or multiple regions of interest (ROIs), and trigger registered models asynchronously via Celery workers. Only intersecting COG tiles are fetched for inference, and resulting prediction mosaics are persisted as new COG/STAC layers for direct overlay comparison against ground truth.

### Loss & Training
Both semantic segmentation and direct multi-label classification use $512 \times 512$ patches, AdamW (base learning rate $2 \times 10^{-4}$, weight decay $0.05$, batch size 8, 80 epochs with automatic mixed precision), and warmup plus cosine decay on NVIDIA L40S GPUs. Background pixels are excluded via `ignore_index=255`, and test scores are reported from the checkpoint with the best validation mIoU (segmentation) or validation mAP (classification). To examine severe class imbalance, compatible segmentation models are systematically evaluated under three loss settings: `CE+Dice`, `Focal+Dice` ($\gamma=2$), and power-law frequency-weighted `WCE+Dice`, while direct multi-label classifiers retain their native objectives (such as BCE, ASL, Resample Loss, CPCL triplet-BCE, and SNDL-BCE). Because only 10 of the 14 classes appear in the test split, segmentation reports both all-class `mIoU` and present-class `mIoUp`.

## Key Experimental Results

### Main Results

**Table 1: Representative semantic segmentation (Task 1) and segmentation-derived recognition (Task 2) results on the test split (from Figure 3 in the paper)**

| Family | Model | Loss | mIoUp | mIoU | Macro-F1 | OA | Derived CF1 | Derived OF1 | Derived mAP |
|--------|-------|------|-------|------|----------|----|-------------|-------------|-------------|
| General | SegFormer | WCE+Dice | 0.401 | 0.308 | 0.530 | 0.716 | 0.618 | 0.754 | 0.658 |
| General | EfficientViT | WCE+Dice | 0.379 | 0.271 | 0.518 | 0.715 | 0.632 | 0.749 | 0.623 |
| Remote Sensing | UNetFormer | CE+Dice* | 0.394 | 0.328 | 0.515 | 0.728 | 0.575 | **0.763** | 0.591 |
| Remote Sensing | MANet | Focal+Dice | 0.400 | 0.286 | 0.543 | 0.685 | 0.577 | 0.701 | 0.617 |
| Remote Sensing | **PyramidMamba** | **WCE+Dice** | **0.441** | 0.315 | **0.586** | 0.697 | **0.651** | 0.720 | **0.702** |
| VFM-Related | RSAM-Seg | WCE+Dice | 0.370 | 0.264 | 0.509 | 0.698 | 0.592 | 0.726 | 0.621 |
| VFM-Related | SESSRS† (MANet) | Focal+Dice | 0.403 | 0.288 | 0.547 | 0.685 | 0.577 | 0.701 | 0.617 |
| VFM-Related | SESSRS† (UNetFormer) | CE+Dice* | 0.396 | **0.330** | 0.517 | 0.728 | 0.575 | **0.763** | 0.591 |

*Note: `*` indicates an auxiliary loss; `†` indicates post-processing refinement applied to pretrained segmenter outputs.*

**Table 2: Representative direct multi-label classification (Task 3) and zero-shot VLM recognition (Task 4) results on the test split (from Figure 6 and Table 3)**

| Paradigm | Model | Protocol / Family | mAP | CF1 | OF1 | Macro-F1 | Sample-F1 |
|----------|-------|-------------------|-----|-----|-----|----------|-----------|
| Direct Multi-Label | **TDRG** | General | **0.6983** | **0.6737** | **0.7640** | 0.6161 | **0.7712** |
| Direct Multi-Label | C-Tran | General | 0.6947 | 0.5672 | 0.7412 | **0.7019** | 0.7408 |
| Direct Multi-Label | SpliceMix | General | 0.6602 | 0.6246 | 0.7470 | 0.6003 | 0.7504 |
| Direct Multi-Label | RelationNet | Remote Sensing | 0.6142 | 0.6029 | 0.7188 | 0.5961 | 0.7216 |
| Direct Multi-Label | SIGNA | Remote Sensing | 0.6112 | 0.6062 | 0.7301 | 0.6006 | 0.7339 |
| Zero-Shot VLM | **VHM** | Generative A1 | **0.5159** | 0.4272 | 0.4426 | **0.4630** | 0.4343 |
| Zero-Shot VLM | RS-LLaVA | Generative A1 | 0.4848 | **0.5362** | 0.5362 | 0.4368 | 0.4861 |
| Zero-Shot VLM | SAM3† (detailed prompts) | Derived A5 | 0.3786 | 0.3845 | **0.5636** | 0.3536 | **0.5461** |
| Zero-Shot VLM | GeoRSCLIP | Contrastive A2 | 0.3544 | 0.5030 | 0.4151 | 0.2893 | 0.3704 |
| Zero-Shot VLM | RemoteCLIP | Contrastive A2 | 0.3064 | 0.3632 | 0.4183 | 0.3354 | 0.3751 |
| Zero-Shot VLM | RemoteSAM | Native Head A4 | 0.2580 | 0.3616 | 0.3168 | 0.3119 | 0.3052 |

### Ablation Study

**Table 3: Segmentation loss ablations and zero-shot VLM prompt/protocol comparisons (from Figure 3, Table 22, and Table 23)**

| Analysis Axis | Config | Key Metrics | Note |
|---------------|--------|-------------|------|
| Loss (SegFormer) | CE+Dice | mIoUp 0.322 / mIoU 0.230 / Derived mAP 0.538 | Standard CE underfits rare mining targets |
| Loss (SegFormer) | Focal+Dice | mIoUp 0.333 / mIoU 0.238 / Derived mAP 0.586 | Hard-example focusing yields modest gains |
| Loss (SegFormer) | WCE+Dice | mIoUp 0.401 / mIoU 0.308 / Derived mAP 0.658 | Frequency reweighting boosts mIoUp by +7.9 pts |
| Loss (PyramidMamba) | CE+Dice → WCE+Dice | mIoUp 0.399 → 0.441 / Derived mAP 0.630 → 0.702 | Imbalance weighting also strongly aids RS backbones |
| Loss (UNetFormer) | CE+Dice* → WCE+Dice* | mIoUp 0.394 → 0.357 / mIoU 0.328 → 0.274 | Loss impact is architecture-dependent; WCE can hurt |
| VLM Prompt (SAM3, Task 4 A5) | Class Name → Description (SAM3†) | Test mAP 0.3608 → 0.3786 / OF1 0.3922 → 0.5636 | Rich class descriptions substantially improve alignment |
| Zero-Shot Seg (Protocol B) | RemoteSAM / SAM3 / SAM3† | Test mIoUp 0.0767 / 0.1502 / 0.1742 | Descriptions raise SAM3 OA from 0.4353 to 0.5094, yet far below supervised models |

### Key Findings
- **Remote-sensing-specific segmenters outperform generic baselines, while direct SAM adaptation underwhelms**: PyramidMamba with `WCE+Dice` leads dense segmentation at 0.441 mIoUp, 0.586 Macro-F1, and 0.702 derived mAP, while SESSRS† (UNetFormer) achieves the highest all-class mIoU (0.330). Direct SAM-style adaptation (RSAM-Seg) lags strong remote sensing architectures, with VFM gains appearing mainly through post-processing refinement of downstream segmenters.
- **Benchmark difficulty stems from both long-tail rarity and ecological transition ambiguity**: Confusion matrices across all eight representative models reveal shared error structures. Rare mining structures (mining rafts and sluices) are frequently misclassified as bare ground, water, or buildings (with several models scoring 0 IoU on sluices), yet abundant regeneration classes (T1R at 9.14% and T2R at 20.91%) also struggle due to gradual visual overlap with primary forest and bare ground, and roughly one-third of gravel-mound pixels are absorbed into bare ground.
- **Weak and dense supervision show complementary strengths**: Direct multi-label classifiers (TDRG at 0.6983 mAP, 0.6737 CF1, and 0.7640 OF1) match or surpass the strongest segmentation-derived models (PyramidMamba at 0.702 mAP and 0.651 CF1) on image-level presence detection, and Grad-CAM confirms they localize semantically meaningful cues. However, dense pixel supervision remains more effective for balanced class coverage and complete label recovery in mixed, ambiguous patches.
- **Zero-shot VLMs are sensitive to evaluation protocol and trail supervised models**: Generative VLMs (VHM at 0.5159 mAP, RS-LLaVA at 0.5362 CF1) outperform contrastive CLIP baselines. For RemoteCLIP and GeoRSCLIP, positive-only thresholding (A3) collapses into all-positive predictions (`CR = 1`, `OR = 1`), making paired positive-negative contrast (A2) essential. Even with detailed class descriptions, zero-shot SAM3† reaches only 0.1742 mIoUp under Protocol B.

## Highlights & Insights
- **Unified multi-paradigm benchmarking from a single ground-truth source**: Evaluating pixel-level segmentation, mask-derived recognition, direct multi-label classification, and zero-shot VLMs on identical site-disjoint splits directly quantifies the cost-benefit trade-off between dense annotation, weak image labels, and zero-shot foundation models in ecological monitoring.
- **Small-object-aware confidence aggregation for segmentation-derived recognition**: Defining image-level class scores as the maximum softmax probability within predicted class pixels prevents vast forest and water regions from drowning out tiny rafts and sluices in ranking metrics, offering a clean bridging protocol for other long-tail aerial benchmarks.
- **Production-grade geospatial explorer embedded alongside the benchmark**: Combining COG storage, pgSTAC indexing, TiTiler streaming, and Celery asynchronous ROI inference removes the practical bottleneck of opening multi-gigapixel UAV orthomosaics and running models, enabling ecologists to inspect sites and compare predictions without writing code.
- **Actionable multi-scale monitoring blueprint**: Beyond standalone UAV evaluation, the paper outlines a hierarchical workflow—using public Sentinel-1/2 imagery for broad regional screening and deploying centimeter-scale UAVs over flagged hotspots to diagnose extraction modalities and tailings scale—that transfers directly to illegal logging, wetland degradation, and disaster assessment.

## Limitations & Future Work
- **Single geographic region and RGB-only modality**: All 12 sites come from Peru's Madre de Dios region using single-date RGB orthomosaics, leaving generalization across other basins, forest types, seasons, and complementary modalities (multispectral, SAR, LiDAR elevation for tailings volume estimation, or multi-temporal change) untested.
- **Incomplete test-split class coverage and brittle pixel-level scoring on ultra-rare targets**: Four categories (vehicles, heavy machinery, compact mounds, and grass) do not occur in the 5 test sites, leaving only 10 classes evaluated at test time. Moreover, strict pixel-level IoU penalizes partial detections of tiny objects heavily, motivating future object-level or rapid-screening localization metrics.
- **Limited global ecological context in $512 \times 512$ patches**: Distinguishing mature Type 2 regeneration from intact primary forest or crops from early regrowth often depends on broader surrounding disturbance history beyond a single patch, pointing toward multi-scale global-local fusion and memory-efficient streaming or compressed onboard UAV inference.
- **Responsible-use and privacy safeguards**: Centimeter-resolution coordinates and fine-grained facility detections could expose sensitive locations or be misused for standalone enforcement attribution; outputs must remain decision-support artifacts subject to expert review and local governance.

## Related Work & Insights
- **vs MineSegSAT / MineNetCD / SmallMinesDS**: These widely used mining datasets rely on ~10 m Sentinel-1/2 imagery for binary mining detection or coarse change mapping. ELDOR increases spatial resolution by two orders of magnitude to ~0.05 m and expands the taxonomy to 14 fine-grained mining and ecological recovery classes, shifting monitoring from whether mining occurred to how extraction and recovery unfold.
- **vs Saputra et al. (2025) / Cheng et al. (2026)**: Although these recent satellite datasets introduce 7–9 classes covering waste deposits and infrastructure, 10–15 m imagery still cannot separate regeneration stages or tiny objects like rafts and sluices. ELDOR surpasses them in both spatial precision and ecological granularity while complementing satellite datasets in a coarse-to-fine monitoring pipeline.
- **vs Remote Sensing VLM Benchmarks (GeoChat / RS-LLaVA / RemoteSAM)**: Prior remote sensing VLM evaluations emphasize open-ended VQA or general urban scenes. ELDOR provides a controlled closed-set multi-label and prompted-segmentation testbed showing that current zero-shot remote sensing VLMs remain heavily prompt-sensitive and trail fine-tuned specialists by a wide margin.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First large-scale centimeter-resolution UAV benchmark for fine-grained illegal gold mining monitoring, combining a unified four-task design with a cloud-native geospatial explorer; contribution is primarily benchmark and infrastructure rather than a new algorithm.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 38 segmentation methods/variants, 20 multi-label classifiers, and 8 zero-shot VLMs, backed by loss ablations, confusion matrices, Grad-CAM analyses, and prompt/protocol studies.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, disciplined structure, and unusually transparent appendices, with only minor cross-reference typos in the main text (e.g., referring to Figures 3 and 6 as Tables 4 and 7).
- Value: ⭐⭐⭐⭐⭐ Addresses a high-impact environmental monitoring problem with open data, checkpoints, and an interactive explorer, offering lasting value to remote sensing vision, long-tail segmentation, and AI for Earth Science.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] YieldSAT: A Multimodal Benchmark Dataset for High-Resolution Crop Yield Prediction](../../CVPR2026/remote_sensing/yieldsat_a_multimodal_benchmark_dataset_for_high-resolution_crop_yield_predictio.md)
- [\[ECCV 2024\] Cross-Platform Video Person ReID: A New Benchmark Dataset and Adaptation Approach](../../ECCV2024/remote_sensing/cross-platform_video_person_reid_a_new_benchmark_dataset_and_adaptation_approach.md)
- [\[ICLR 2026\] SelvaBox: A high-resolution dataset for tropical tree crown detection](../../ICLR2026/remote_sensing/selvabox_a_highresolution_dataset_for_tropical_tree_crown_detection.md)
- [\[CVPR 2026\] Cross-Scale Pansharpening via ScaleFormer and the PanScale Benchmark](../../CVPR2026/remote_sensing/cross-scale_pansharpening_via_scaleformer_and_the_panscale_benchmark.md)
- [\[CVPR 2026\] UniGeoRS: A Unified Benchmark for Tri-view Geo-Localization](../../CVPR2026/remote_sensing/unigeors_a_unified_benchmark_for_tri-view_geo-localization.md)

</div>

<!-- RELATED:END -->
