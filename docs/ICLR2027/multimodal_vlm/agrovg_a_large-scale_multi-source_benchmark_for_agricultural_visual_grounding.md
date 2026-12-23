---
title: >-
  [Paper Note] AgroVG: A Large-Scale Multi-Source Benchmark for Agricultural Visual Grounding
description: >-
  [ICLR 2027][Multimodal VLM][Visual Grounding] Introduces AgroVG, a 10,071-pair multi-source benchmark for generalized agricultural visual grounding across bounding boxes and instance masks, revealing large zero-shot gaps across 26 model configurations.
tags:
  - ICLR 2027
  - Multimodal VLM
  - Visual Grounding
  - Agricultural AI
  - Instance Segmentation
date: 2026-12-19
content_hash: 86c90c23bb91b911
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/multimodal_vlm/agrovg_a_large-scale_multi-source_benchmark_for_agricultural_visual_grounding/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/multimodal_vlm/agrovg_a_large-scale_multi-source_benchmark_for_agricultural_visual_grounding/) for clean math rendering, diagrams, and cross-venue search.

# AgroVG: A Large-Scale Multi-Source Benchmark for Agricultural Visual Grounding

**Conference**: ICLR 2027  
**arXiv**: [2605.22034](https://arxiv.org/abs/2605.22034)  
**OpenReview**: [https://openreview.net/forum?id=rwXDHw7vxW](https://openreview.net/forum?id=rwXDHw7vxW)  
**Code**: [https://anonymous.4open.science/r/AgroVG-5172/](https://anonymous.4open.science/r/AgroVG-5172/)  
**Area**: Multimodal VLM  
**Keywords**: agricultural visual grounding, generalized referring expression comprehension, instance mask grounding, multimodal benchmark, set prediction  
**Web**: [https://en.papernotes.org/ICLR2027/multimodal_vlm/agrovg_a_large-scale_multi-source_benchmark_for_agricultural_visual_grounding/](https://en.papernotes.org/ICLR2027/multimodal_vlm/agrovg_a_large-scale_multi-source_benchmark_for_agricultural_visual_grounding/)  

## TL;DR
This paper introduces AgroVG, a large-scale multi-source agricultural visual grounding benchmark (10,071 image-query pairs across 10 datasets and 6 target families) that formulates grounding as generalized set prediction over both bounding boxes (T1) and instance masks (T2) across single-target, multi-target, and target-absent regimes, exposing severe zero-shot gaps in set completeness, abstention calibration, and fine-grained mask quality across 26 evaluated model configurations.

## Background & Motivation
As agriculture shifts toward automated intervention and precision monitoring, field robots and scouting tools increasingly need to ground natural-language instructions in cluttered crop scenes, such as removing all mature weeds among soybean plants or localizing every yellowing leaf in the upper canopy. Executing such commands demands more than image-level recognition: a model must determine which instances match the description, where each target lies, and whether any matching target exists at all. Existing visual grounding benchmarks, however, focus either on everyday natural scenes (RefCOCO, gRefCOCO) or top-down aerial remote sensing (DIOR-RSVG, RRSIS-D, VRSBench), whose viewpoints, object scales, and occlusion patterns diverge sharply from close-range fields, orchards, and canopies. Meanwhile, recent agricultural multimodal benchmarks (AgriBench, AgroBench, AgroMind, AgMMU) evaluate classification, VQA, captioning, and domain reasoning rather than instance-level localization; the closest prior grounding benchmark, gRef-CW, is confined to a single CropAndWeed source and bounding-box outputs without instance-mask evaluation.

Building a unified agricultural grounding benchmark is non-trivial because agricultural imagery departs from general-domain assumptions in three ways: dense, repetitive instances (dozens of visually similar wheat heads, clustered fruits, or interleaved crops and weeds invalidate the single-target assumption); small, occluded, and irregular non-convex targets (pests, disease lesions, and leaves make axis-aligned boxes insufficient for pixel-level evaluation); and realistic target-absent queries where models must abstain rather than hallucinate. With mature public agricultural detection and segmentation datasets now available alongside the generalized grounding paradigm established by gRefCOCO/GREC/GRES, it becomes feasible to unify heterogeneous agricultural sources into a rigorous instance-level grounding testbed.

AgroVG therefore formulates agricultural visual grounding as generalized set prediction, converting heterogeneous sources through normalization, audit-driven sampling, and expert visual review before generating annotation-grounded queries on locked splits, paired with separate box-set and mask-coverage protocols. **Core idea: build a multi-source, multi-family, annotation-grounded benchmark (AgroVG) that jointly diagnoses bounding-box (T1) and instance-mask (T2) localization, multi-target set completeness, and existence-aware abstention across single-target, multi-target, and target-absent regimes.**

## Method

### Overall Architecture
AgroVG follows a split-aware, multi-stage construction and evaluation pipeline. Raw images and heterogeneous annotations from ten public agricultural datasets first pass through unified instance-level normalization and pixel-evidence mask derivation. Next, an audit-driven stratified sampler and ten domain experts visually screen candidate overlays before locking leakage-free per-source dev/test splits. Deterministic, annotation-grounded query templates then emit single-target, multi-target, and target-absent queries strictly within approved splits, and two task-specific protocols—T1 box-set bipartite matching and T2 query-level mask coverage—evaluate models across six task-by-regime diagnostic cells.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["10 Public Agricultural Datasets<br/>Images & Heterogeneous Annotations"] --> B["Multi-Source Normalization & Pixel-Evidence Mask Derivation<br/>Unified 3-Layer Schema / No Box-Filled Masks"]
    B --> C["Audit-Driven Sampling & Expert Visual Review<br/>3-Axis Balanced Sampling + 10-Expert Screening"]
    C --> D["Per-Source & Group-ID Split Assignment (80% Dev / 20% Test)"]
    D --> E["Split-Aware Programmatic Query Generation<br/>Annotation-Grounded Templates (18 T1 / 12 T2)"]
    E --> F["T1 Box-Set Matching & T2 Query-Level Mask Evaluation<br/>6 Task-by-Regime Diagnostic Cells"]
```

### Key Designs

**1. Multi-Source Normalization & Pixel-Evidence Mask Derivation: Unifying heterogeneous sources without synthetic box-filled masks**

Public agricultural datasets differ widely in class taxonomies, coordinate formats, and annotation granularity, so naive aggregation causes schema conflicts and introduces noisy pixel supervision. AgroVG normalizes ten sources spanning six target families (crop/weed, fruit, wheat head, pest, plant disease, and tree canopy) into a unified three-layer JSONL schema (`Image`, `Instance`, `Query`), converting all bounding boxes to absolute-pixel `xyxy` coordinates and T2 masks to grid-aligned `uint16` instance maps, followed by automated validity checks for dimensions, coordinate bounds, non-empty masks, and box-mask consistency.

For T2 instance-mask grounding, AgroVG strictly enforces pixel-level evidence and never synthesizes masks by filling bounding boxes. Consequently, T1 spans nine sources (all except MegaFruits) across all six families, while T2 uses five mask-capable sources (PhenoBench, CropAndWeed, PlantSeg, MegaFruits, ACFR) covering three families (crop/weed, fruit, plant disease). PhenoBench and MegaFruits supply native instance masks directly; ACFR (binary fruit foreground plus circle-center seeds) and CropAndWeed (semantic foreground plus stem-point or box-center seeds) partition foregrounds via marker-based watershed on the distance transform, with CropAndWeed candidates further trimmed by their boxes and reduced to the seed-containing connected component to suppress leakage between adjacent plants; PlantSeg rasterizes disease polygons into instance maps, falling back to binary connected components only when polygons are absent. All masks pass source-specific minimum-area ($A_{\min}$) and minimum-side ($S_{\min}$) filters and retain `mask_provenance` metadata.

**2. Audit-Driven Sampling & Expert Visual Review: Preventing source dominance and removing defective annotations**

Uniform sampling across merged datasets would be dominated by the largest sources or extreme densities, skewing the balance across single-target, multi-target, and target-absent regimes. AgroVG builds an image-level audit table recording source identity, target family, queryable instance counts, density buckets, and regime eligibility, then samples along three axes: source-aware quotas, family-level balancing, and instance-density stratification (preferring multi-ready scenes with 2–50 instances). For T2, this draws a balanced review pool of $N_{\text{review}}=5{,}000$ candidate images across the three mask-capable families.

To keep downstream queries grounded in clean targets, each candidate is rendered as an RGB overlay panel with normalized boxes or masks and screened by ten graduate-student reviewers with backgrounds in remote sensing, land science, and computer science. Reviewers reject corrupted imagery, visibly incomplete annotations, severe box/mask misalignment, and merged or over-split instances; T2 retains 3,545 of 5,000 candidates (70.9% overall pass rate, ranging from 28.0% on ACFR-apples to 83.6% on MegaFruits-peach). Approved images are split 80%/20% into `dev` and `test` per source, keeping all images sharing a `group_id` (such as repeated captures of the same plant) in the same split to prevent data leakage.

**3. Split-Aware Programmatic Query Generation: Ensuring exact target traceability across all three cardinality regimes**

Generating queries before visual screening and split assignment risks cross-split leakage and drifting ground-truth sets. AgroVG runs query generation strictly after expert review and split locking, binding every query record to a verified image and immutable target set (object IDs and boxes for T1, instance-map IDs for T2, and an explicit empty set for target-absent queries). With target budgets of roughly 50% single-target, 35% multi-target, and 15% target-absent, the benchmark releases 10,071 image-query pairs: 6,526 for T1 (5,238 dev / 1,288 test) and 3,545 for T2 (2,836 dev / 709 test, one query per retained T2 image).

Queries are emitted by a deterministic, program-typed template library comprising 18 program types for T1 and 12 for T2. Templates cover unique targets (`single_family_unique`, `single_fine_unique`), spatial rank (leftmost, rightmost, topmost, bottommost), size rank (largest, plus T2-only smallest), cross-family spatial relations (crop vs. weed anchors), multi-target set-all (`multi_family_all`, `multi_fine_all`), multi-target top-$K$, left/right side subsets, and target-absent negatives verified against the global family space. Rank candidates failing separation margins are discarded to avoid ambiguity, family quotas use largest-remainder allocation, and automated consistency checks are paired with stratified manual inspection across `⟨source, regime⟩` cells.

**4. T1 Box-Set Matching & T2 Query-Level Mask Evaluation: Decoupling localization, set completeness, and abstention**

Because the 26 evaluated configurations span closed-source MLLMs, open-source VLMs, open-vocabulary detectors, reasoning-segmentation models, and two-stage pipelines—many of which emit uncalibrated or no confidence scores—AP-style metrics and single aggregate scores obscure critical trade-offs. AgroVG evaluates T1 and T2 with separate protocols across six task-by-regime cells, supplemented by per-source, per-family, and per-program-type breakdowns.

For T1, at each IoU threshold $\tau \in \{0.50, 0.75\}$, the evaluator builds a thresholded bipartite graph between ground-truth and predicted boxes and computes a maximum-cardinality matching $M_\tau(q)$ (maximizing the count of valid matched instances rather than the sum of IoUs). Matched pairs form $\mathrm{TP}_\tau(q)=|M_\tau(q)|$, unmatched predictions $\mathrm{FP}_\tau(q)$, and unmatched ground-truth boxes $\mathrm{FN}_\tau(q)$, yielding query-level Set-$F_1$ averaged macro-wise across queries:

$$F_{1,\tau}(q) = \frac{2\,\mathrm{TP}_\tau(q)}{2\,\mathrm{TP}_\tau(q) + \mathrm{FP}_\tau(q) + \mathrm{FN}_\tau(q)}$$

Empty-empty predictions receive $F_{1,\tau}(q)=1$, whereas non-empty predictions on empty targets receive 0. Single-target queries additionally report strict accuracy ($\text{S-Acc}_\tau$), requiring exactly one predicted box with IoU $\ge \tau$ to penalize both cardinality and localization errors, while target-absent queries separately report Empty Accuracy ($\text{E-Acc}$).

For T2, to compare instance-level, promptable text-to-mask, and box-to-SAM predictors uniformly, ground-truth masks are formed as the union of all target instance masks in a query ($M_q^*$) and compared pixel-wise against the binarized predicted mask ($\hat{M}_q$). Primary mask metrics—query-averaged $\mathrm{mIoU}^+$, cumulative $\mathrm{cIoU}^+$, and thresholded success rates $\mathrm{IoU@0.50}^+$ and $\mathrm{IoU@0.75}^+$—are computed strictly on positive queries ($\mathcal{Q}^+$), while target-absent queries ($\mathcal{Q}^0$) are scored independently by $\text{E-Acc}$ (fraction with zero predicted foreground area $\hat{A}_q = 0$). Both tasks also report family-macro averages (Fam-Macro) so large families cannot mask weak performance on smaller ones.

## Key Experimental Results

All 26 model configurations are evaluated strictly zero-shot on the AgroVG test splits (1,288 T1 queries and 709 T2 queries), using the dev split only for prompt formatting and detector threshold selection. Local open-source and specialized models run on NVIDIA A100 80GB GPUs (~320 GPU-hours total), while closed-source MLLMs are queried via official APIs.

### Main Results

**Table 1: Main results on AgroVG-T1 bounding-box grounding (all 13 T1 configurations, decimal scores)**

| Category | Model | All@.5 | Fam@.5 | All@.75 | S-Acc | M-F1 | E-Acc |
|----------|-------|--------|--------|---------|-------|------|-------|
| Closed-source MLLM | GPT-4o | 0.1505 | 0.1512 | 0.1234 | 0.0451 | 0.0146 | 0.7990 |
| Closed-source MLLM | GPT-5.4 | 0.2736 | 0.2612 | 0.1421 | 0.2287 | 0.1653 | 0.6683 |
| Closed-source MLLM | Gemini 2.5 Pro | 0.1849 | 0.1744 | 0.0793 | 0.1401 | 0.1583 | 0.3769 |
| Closed-source MLLM | Claude Sonnet 4.6 | 0.1995 | 0.1900 | 0.0997 | 0.1691 | 0.1132 | 0.4975 |
| Open-source VLM | DeepSeek-VL2-tiny | 0.2227 | 0.2153 | 0.1817 | 0.1031 | 0.0616 | **0.9749** |
| Open-source VLM | DeepSeek-VL2-small | 0.3191 | 0.3057 | 0.2179 | 0.2995 | 0.2344 | 0.5528 |
| Open-source VLM | InternVL3.5-8B | 0.3963 | 0.3816 | 0.2387 | 0.3430 | **0.3540** | 0.5829 |
| Open-source VLM | InternVL3.5-38B | **0.3978** | **0.3920** | **0.2569** | **0.3527** | 0.2980 | 0.7588 |
| Open-source VLM | Qwen3-VL-8B | 0.3271 | 0.3174 | 0.2186 | 0.2415 | 0.1737 | 0.8894 |
| Open-source VLM | Qwen3-VL-32B | 0.3748 | 0.3673 | 0.2393 | 0.3188 | 0.2626 | 0.8090 |
| Specialized Detector | OWLv2-Large | 0.2951 | 0.2819 | 0.2361 | 0.0805 | 0.1576 | 0.9246 |
| Specialized Detector | Florence-2-Large | 0.2019 | 0.1871 | 0.1326 | 0.2576 | 0.2034 | 0.0000 |
| Specialized Detector | Grounding DINO 1.5 | 0.2471 | 0.2286 | 0.1659 | 0.1417 | 0.2910 | 0.0151 |

**Table 2: Main results on AgroVG-T2 instance-mask grounding (positive-query mask quality and empty-query abstention reported separately)**

| Interface | Model | All-mIoU | Fam-mIoU | cIoU | IoU@.50 | IoU@.75 | E-Acc |
|-----------|-------|----------|----------|------|---------|---------|-------|
| Segmentation MLLM | LISA-7B | 0.3088 | 0.3020 | 0.3869 | **0.3085** | 0.1542 | 0.0283 |
| Segmentation MLLM | LISA-13B | **0.3177** | **0.3131** | 0.3879 | **0.3085** | 0.1575 | 0.0755 |
| Segmentation MLLM | GLaMM | 0.2628 | 0.2540 | 0.2905 | 0.2206 | 0.1161 | 0.0377 |
| Segmentation MLLM | PixelLM-7B | 0.3080 | 0.2870 | 0.3829 | 0.2886 | 0.1111 | 0.0000 |
| Segmentation MLLM | PixelLM-13B | 0.2903 | 0.2706 | 0.3890 | 0.2687 | 0.1078 | 0.0189 |
| Segmentation MLLM | GSVA (force-seg) | 0.2159 | 0.2037 | 0.2252 | 0.1808 | 0.0896 | 0.0000 |
| Segmentation MLLM | PSALM | 0.2980 | 0.2759 | **0.4151** | 0.2935 | **0.1675** | 0.0000 |
| Promptable Text-to-Mask | X-Decoder | 0.1470 | 0.1337 | 0.2313 | 0.1376 | 0.0796 | 0.3868 |
| Promptable Text-to-Mask | SEEM | 0.1868 | 0.1739 | 0.2290 | 0.1857 | 0.1012 | 0.2925 |
| Promptable Text-to-Mask | Florence-2-Large | 0.1875 | 0.1603 | 0.1866 | 0.1360 | 0.1078 | 0.1981 |
| Promptable Text-to-Mask | SAM 3 | 0.1161 | 0.0941 | 0.3112 | 0.0995 | 0.0680 | **0.9340** |
| Two-Stage Pipeline | Grounded-SAM | 0.2450 | 0.2430 | 0.2843 | 0.2322 | 0.1360 | 0.0094 |
| Two-Stage Pipeline | OWLv2-Large+SAM | 0.1042 | 0.1149 | 0.0825 | 0.0912 | 0.0498 | 0.6792 |

### Ablation Study

As a benchmark paper, AgroVG does not include architectural ablations; instead, its core diagnostic decomposition breaks T1 performance down by referring program bucket (Table 3, excerpted from Appendix Table A12, macro Set-$F_1$ at IoU@0.50 in %).

| Representative Model | Single-Unique (S-uniq.) | Spatial Rank (S-rank-sp.) | Size Rank (S-rank-size) | Relation (S-rel.) | Multi-All (M-all) | Multi Top-K (M-topk) | Side Subset (M-side) | Empty |
|----------------------|-------------------------|---------------------------|-------------------------|-------------------|-------------------|----------------------|----------------------|-------|
| GPT-5.4 | 67.7 | 15.4 | 13.8 | 0.0 | 32.7 | 10.8 | 17.6 | 66.8 |
| InternVL3.5-8B | 77.6 | **36.2** | 17.9 | 40.0 | **55.7** | **28.7** | 30.6 | 58.3 |
| InternVL3.5-38B | **79.1** | 32.4 | 20.1 | 33.3 | 47.0 | 23.5 | **33.1** | 75.9 |
| Qwen3-VL-32B | 70.7 | 29.6 | 17.3 | 20.0 | 42.7 | 19.9 | 32.2 | 80.9 |
| OWLv2-Large | 62.4 | 13.5 | 9.1 | 17.4 | 24.3 | 13.3 | 10.5 | **92.5** |
| Grounding DINO 1.5 | 77.2 | 20.2 | 19.3 | 33.3 | 54.6 | 21.2 | 17.9 | 1.5 |

### Key Findings
- **Far from saturated, with localization decoupled from set completeness**: On T1, open-source VLMs lead overall, with InternVL3.5-38B topping All@.5 (0.3978), All@.75 (0.2569), and S-Acc (0.3527), yet the smaller InternVL3.5-8B leads multi-target M-F1 (0.3540). Even the strongest closed-source MLLM, GPT-5.4 (0.2736), trails top open-source VLMs, and models routinely detect only the most salient objects while missing smaller or occluded instances in dense fields.
- **Sharp trade-off between positive localization and existence-aware abstention**: On T1, DeepSeek-VL2-tiny (E-Acc 0.9749) and OWLv2-Large (0.9246) abstain reliably but localize weakly, whereas Florence-2-Large (0.0000) and Grounding DINO 1.5 (0.0151) almost never abstain. On T2, the tension is even starker: SAM 3 reaches 0.9340 E-Acc with only 0.1161 All-mIoU, while the best positive-mask models—LISA-13B (0.3177 mIoU) and PSALM (0.4151 cIoU, 0.1675 IoU@.75)—achieve just 0.0755 and 0.0000 E-Acc, hallucinating foreground masks whenever the referred family is absent.
- **Fine-grained mask grounding and rank-based referring reasoning remain major bottlenecks**: Best T2 All-mIoU stays below 0.32 and IoU@.75 below 0.17 due to mask leakage and fragmentation on lesions, young weeds, and clustered fruits. Program-bucket diagnostics show that models score 60%–79% on single-unique targets but collapse to 10%–36% on spatial/size rank and top-$K$ subset queries; per-source breakdowns further reveal far stronger performance on pests (IP102, up to 73.8%) and fruits (ACFR, up to 62.3%) than on dense wheat heads (GWHD, up to 24.5%) and plant diseases (PlantSeg, up to 22.1%).

## Highlights & Insights
- **Strict pixel-evidence standard for mask construction**: AgroVG refuses to synthesize masks by filling bounding boxes, instead designing source-specific marker-based watershed, box-trimmed connected-component, and polygon-rasterization rules with tracked `mask_provenance`. This restraint prevents inflated pixel-level scores on irregular lesions and foliage and keeps T2 evaluation trustworthy.
- **Quality-control-first, split-aware construction order**: Performing 10-expert visual screening and `group_id`-aware 80%/20% splitting prior to query generation prevents downstream quota drift and leakage while guaranteeing that every target-absent query is verified absent against the global family space rather than cobbled together synthetically.
- **Transferable decoupled diagnostic protocol**: Combining maximum-cardinality bipartite box matching, strict single-target accuracy, separated positive-mask vs. empty-query scoring, and program-bucket decomposition cleanly isolates recognition, spatial reasoning, set completeness, and abstention. This protocol transfers directly to dense small-object grounding benchmarks in medical imaging, industrial inspection, and ecological monitoring.

## Limitations & Future Work
- **Author-acknowledged limitations**: T2 currently covers only three of the six target families (crop/weed, fruit, plant disease) because wheat-head, pest, and tree-canopy sources lack audited instance-level pixel annotations; deterministic templates ensure exact traceability at the cost of linguistic diversity; visual review uses a single reviewer per image (no inter-reviewer agreement reported); evaluation is single-pass zero-shot; and geographic/sensor coverage inherits source-dataset biases.
- **Additional observations**: Evaluating T2 via query-level union masks accommodates heterogeneous predictors cleanly, but in dense multi-target scenes it cannot distinguish whether a model properly separates adjacent instances or merges them into one blob. In addition, reporting only zero-shot baselines leaves open how much lightweight fine-tuning or dev-set calibration on AgroVG can close the gap.
- **Concrete next steps**: Future iterations can pair LLM paraphrasing with human verification to enrich agronomic expression diversity (growth stage, symptom severity, and visual attributes), add pixel-level instance annotations for wheat heads, pests, and tree canopies to complete T2 coverage, and explore existence-aware grounding heads or cardinality-regularized training to resolve the localization-vs-abstention trade-off.

## Related Work & Insights
- **vs gRefCOCO / GREC / GRES**: Both formulations extend visual grounding to single-target, multi-target, and target-absent set prediction, but gRefCOCO targets everyday natural objects that are mostly salient and well-separated; AgroVG adapts generalized grounding to dense, repetitive, small, and irregular close-range agricultural targets while adding source-, family-, and program-level diagnostics.
- **vs gRef-CW**: gRef-CW is the closest prior agricultural generalized grounding benchmark, yet it relies solely on CropAndWeed, covers only the crop/weed subdomain, and evaluates bounding boxes only; AgroVG scales to 10 sources and 6 target families and introduces joint bounding-box (T1) and instance-mask (T2) evaluation.
- **vs AgriBench / AgroBench / AgroMind / AgMMU**: Prior agricultural multimodal benchmarks focus on recognition, VQA, captioning, and agronomic reasoning without testing whether models can localize every matching instance or abstain when none exists; AgroVG fills this instance-level spatial grounding gap.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First multi-source, multi-family generalized visual grounding benchmark for agriculture uniting bounding-box and instance-mask evaluation across all three cardinality regimes.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive zero-shot evaluation of 26 model configurations spanning closed-source MLLMs, open-source VLMs, detectors, and segmentation models with four-axis diagnostics.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem formulation, transparent construction pipeline, well-documented mask derivation and metrics, and insightful failure taxonomy.
- Value: ⭐⭐⭐⭐⭐ Provides a non-saturated, reproducible diagnostic testbed for agricultural VLMs and robotics that pinpoints set completeness and abstention calibration as core bottlenecks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Visual Information-Guided Parallel Decoding for Diffusion Multimodal Large Language Models](visual_information-guided_parallel_decoding_for_diffusion_multimodal_large_langu.md)
- [\[ACL 2025\] AGRI-CM3: A Chinese Massive Multi-Modal Multi-Level Benchmark for Agricultural Understanding](../../ACL2025/multimodal_vlm/agri-cm3_a_chinese_massive_multi-modal_multi-level_benchmark_for_agricultural_un.md)
- [\[ICLR 2027\] VisExMEM: Visual Evidence-Based Explainable Multimodal Evaluation Metric](visexmem_visual_evidence-based_explainable_multimodal_evaluation_metric.md)
- [\[ICCV 2025\] MC-Bench: A Benchmark for Multi-Context Visual Grounding in the Era of MLLMs](../../ICCV2025/multimodal_vlm/mc-bench_a_benchmark_for_multi-context_visual_grounding_in_the_era_of_mllms.md)
- [\[CVPR 2026\] Small Object, Great Challenge: A Benchmark for Small Object Visual Grounding](../../CVPR2026/multimodal_vlm/small_object_great_challenge_a_benchmark_for_small_object_visual_grounding.md)

</div>

<!-- RELATED:END -->
