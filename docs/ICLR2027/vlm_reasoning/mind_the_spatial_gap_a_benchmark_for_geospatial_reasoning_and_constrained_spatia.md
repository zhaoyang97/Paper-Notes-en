---
title: >-
  [Paper Note] Mind the Spatial Gap: A Benchmark for Geospatial Reasoning and Constrained Spatial Editing
description: >-
  [ICLR 2027][VLM Reasoning][GeoSpatialBench] An 8,400-instance six-city benchmark pairing geospatial QA with constrained spatial editing across 28 GIS relations and three input modalities.
tags:
  - ICLR 2027
  - VLM Reasoning
  - GeoSpatialBench
  - Spatial Reasoning
  - Constrained Spatial Editing
date: 2026-12-19
content_hash: 82f4bfc4867117b3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/vlm_reasoning/mind_the_spatial_gap_a_benchmark_for_geospatial_reasoning_and_constrained_spatia/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/vlm_reasoning/mind_the_spatial_gap_a_benchmark_for_geospatial_reasoning_and_constrained_spatia/) for clean math rendering, diagrams, and cross-venue search.

# Mind the Spatial Gap: A Benchmark for Geospatial Reasoning and Constrained Spatial Editing

**Conference**: ICLR 2027  
**arXiv**: [2610.12881](https://arxiv.org/abs/2610.12881)  
**OpenReview**: [https://openreview.net/forum?id=U3XQbRi1eq](https://openreview.net/forum?id=U3XQbRi1eq)  
**Area**: VLM Reasoning  
**Keywords**: Geospatial Reasoning, Constrained Spatial Editing, Multimodal Large Language Models, GeoJSON, Spatial Benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/vlm_reasoning/mind_the_spatial_gap_a_benchmark_for_geospatial_reasoning_and_constrained_spatia/](https://en.papernotes.org/ICLR2027/vlm_reasoning/mind_the_spatial_gap_a_benchmark_for_geospatial_reasoning_and_constrained_spatia/)  

## TL;DR
This paper introduces GeoSpatialBench, an 8,400-instance city-scale benchmark that pairs spatial question answering with constrained geometric editing across 28 formal GIS relations and three input modalities, exposing large gaps between vector and map-image reasoning, quantitative metric computation, and passive recognition versus active spatial manipulation.

## Background & Motivation
Reasoning over spatial relations and manipulating geometric configurations are foundational to world models, embodied AI, and spatial planning. Yet most multimodal spatial reasoning benchmarks—such as SpatialRGPT, VSI-Bench, and ESI-Bench—focus on confined indoor scenes or short local trajectories rather than heterogeneous city-scale geographic features spanning multiple spatial extents. Even recent geospatial benchmarks including MapEval, CartoMapQA, FRIEDA, EarthSpatialBench, and UrbanGeoEval diverge widely in data representations (cartographic maps, Earth imagery, vector geometry), relation taxonomies, and task setups, making it difficult to isolate how input modality and relation type affect model capability.

A deeper blind spot lies in relying almost exclusively on static question answering (QA). Answering a spatial question correctly does not guarantee that a model genuinely grasps the underlying geometric relation or can apply it to modify a scene—a failure mode recently characterized as Potemkin understanding. Although several studies explore constrained spatial editing in 3D object placement, programmatic CAD, or urban GeoJSON modification, editing is almost always evaluated independently of QA, leaving untested whether models can operationalize the exact spatial relations they appear to recognize.

With mature formal predicates from Geographic Information Science (GIS) and rich real-world OpenStreetMap vector data, it is now feasible to build an automatically verifiable testbed that unifies both tasks across matched visual and structured representations. **Core idea: evaluate spatial QA and constrained geometric editing against the same 28 formal GIS relations over six real cities across GeoJSON, rendered map images, and combined inputs, using deterministic GIS checks to measure whether spatial recognition transfers to valid spatial manipulation.**

## Method

### Overall Architecture
GeoSpatialBench is structured as an end-to-end deterministic benchmark pipeline spanning real urban vector extraction, canonical scene construction, tri-modal serialization, and GIS-verified evaluation. Built from OpenStreetMap roads, buildings, land-use polygons, and city-level points of interest (POIs) across six geographically diverse cities—Stockholm, Paris, Hong Kong, Wuhan, Detroit, and Nairobi—the benchmark comprises 700 QA and 700 editing instances per city, totaling 8,400 canonical instances drawn from disjoint feature pools for QA and editing.

For every canonical scene, a geometric oracle operating in a city-specific metric projection computes the ground-truth answer or verifies the existence of a feasible edit. Each scene is then exposed in three matched modalities: structured GeoJSON, a 1,536×1,536 annotated map image, and their combination (Together). Evaluation avoids learned judges entirely, pairing tolerance-aware deterministic parsing for QA with strict Constraint Satisfaction Rate (CSR) for structured editing and a separate raster-tolerant success criterion for map-image editing.

### Key Designs

**1. Formal 28-Relation GIS Taxonomy and Six-City Canonical Scene Construction**

To replace ad-hoc spatial question collections with a rigorous diagnostic taxonomy, GeoSpatialBench adopts 28 formally defined relations over points, lines, and polygons grounded in OGC Simple Feature Access and GIS spatial databases. The relations span four families: topology (9 relations, including equality T01, disjointness T02, intersection T03, touching T04, and boundary coverage T09), direction (5 relations: four-way D01, eight-way D02, bearing D04, relative D05, and axial D06), metric (8 relations: minimum distance M01, boundary distance M02, Manhattan distance M04, Hausdorff distance M08, total perimeter M12, buffer distance M14, nearest neighbour M15, and POI density M18), and ordering (6 relations: along-line O01, before/after O02, same/opposite side O03, strict betweenness O04, layer hierarchy O06, and endpoint connectivity O08). Each predicate obeys an explicit geometric or attribute rule, such as requiring shared endpoints for road connectivity and road-layer attributes for vertical order.

Raw OpenStreetMap features are projected into city-specific metric coordinate systems before distance and area computations and filtered by geometry type and city-specific thresholds, supplemented by controlled constructions when observed cases are scarce; source identities and provenance are retained for auditing but stripped from model inputs. Every QA scene is instantiated in both open-ended and four-option multiple-choice (MCQ-4) formats with relation-specific distractors (nearby bearings, alternative orderings, adjacent numerical intervals, or competing labels/IDs). Editing instances are constructed independently, discarding candidates whose target constraints already hold in the initial scene and keeping only those verified as feasible by a reference edit, while accepting any valid geometry satisfying the instruction at test time.

**2. Aligned Tri-Modal Representations and Task-Specific Editing Interfaces**

To isolate how spatial representation affects reasoning, each canonical scene is rendered into three aligned input conditions. GeoJSON preserves exact metric task coordinates with anonymous feature IDs and minimal required properties; Map image reprojects the same scene to WGS84 and renders it on a 1,536×1,536 Web Mercator canvas with highlighted and labeled features plus legends, detail insets, and attribute cards where needed; Together pairs the annotated map with the identical GeoJSON. In QA, all three modalities share the exact same scene, question, and reference answer format, enabling a controlled modality comparison.

In spatial editing, the model must modify only a designated target feature $F_0$ while leaving all other features intact. GeoJSON and Together share a structured editing interface in which the model outputs a transformation and its parameters (translation, rotation, scaling, or attribute editing) that a deterministic executor applies to $F_0$ before GIS verification, directly testing whether visual context improves structured editing. By contrast, map-image editing requires predicting edited geometry in pixel coordinates (plus required attributes), which the evaluator maps back to task coordinates; because this alters both the input representation and output interface, differences from GeoJSON editing are interpreted cautiously rather than as a pure input ablation.

**3. Deterministic GIS Evaluation Protocol and Strict Constraint Satisfaction Rate**

All scoring is deterministic rather than judge-based. Open-ended QA applies answer-specific normalization with explicit tolerances—1 m for distance and perimeter, 1° circular tolerance for bearing, and 0.001 for density—counting unparseable outputs as incorrect. For geometry-only GeoJSON QA, the protocol also tracks an information-sufficient score excluding the 25 vertical-order questions per city whose road-layer attributes are intentionally omitted from geometry-only inputs.

For structured editing (GeoJSON and Together), let $S_i$ and $S'_i$ denote the initial and edited scenes, $\mathcal{C}_i$ the set of required spatial constraints, $V_i$ the indicator for a parseable, nonempty, valid prediction, and $U_i$ the indicator that a geometric edit modifies $F_0$ (with $U_i=1$ for attribute edits). Instance success $E_i$ and overall Constraint Satisfaction Rate (CSR) are defined as:

$$E_i = V_i U_i \prod_{c \in \mathcal{C}_i} \mathbf{1}\!\left[c(S_i, S'_i)\right], \qquad \mathrm{CSR} = \frac{1}{N} \sum_{i=1}^{N} E_i$$

An undecodable or unchanged edit triggers one corrective retry requesting a valid, nonzero edit without revealing constraint satisfaction, and only the final attempt is scored. For map-image editing, after mapping predicted pixel geometry back to task coordinates, the evaluator accepts either metric-space constraint satisfaction or pixel geometry within 4 pixels of the reference under Hausdorff distance (provided attributes match), reporting this raster-tolerant success rate separately from strict CSR.

## Key Experimental Results

### Main Results
Nine frontier models—five API-accessed and four open-weight—are evaluated across all six cities (4,200 QA instances and 4,200 editing instances per model). The table below reports overall accuracy and editing success (%) across GeoJSON, Map image, and Together inputs (GeoJSON and Together editing use strict CSR; Map image editing uses raster-tolerant success):

| Model | GeoJSON Open | GeoJSON MCQ-4 | GeoJSON Edit | Map image Open | Map image MCQ-4 | Map image Edit | Together Open | Together MCQ-4 | Together Edit |
|-------|--------------|---------------|--------------|----------------|-----------------|----------------|---------------|----------------|---------------|
| GPT-6 Astra | **96.36** | **96.64** | **97.60** | **60.57** | **73.12** | **44.81** | **94.86** | **95.86** | **98.71** |
| KIMI K3 | 89.52 | 91.88 | 85.10 | 51.43 | 59.29 | 39.29 | 92.86 | 93.43 | 85.29 |
| GPT-5.6 Sol | 78.12 | 85.43 | 72.90 | 47.40 | 56.02 | 30.12 | 77.14 | 84.29 | 70.86 |
| MiMo-V2.6-Pro | 62.98 | 71.71 | 42.98 | 39.19 | 51.14 | 16.50 | 59.55 | 70.93 | 51.38 |
| Qwen3.8-27B | 52.45 | 58.64 | 54.38 | 38.43 | 42.00 | 18.29 | 53.52 | 55.93 | 52.19 |
| DeepSeek-V4.1-Flash | 49.50 | 63.17 | 54.02 | 33.69 | 43.10 | 16.74 | 52.79 | 59.48 | 52.60 |
| Qwen3.5-9B | 46.50 | 45.95 | 39.79 | 35.52 | 43.55 | 6.14 | 42.62 | 47.21 | 29.71 |
| Qwen3-VL-8B-Instruct | 37.19 | 46.69 | 25.62 | 34.86 | 40.90 | 9.55 | 42.48 | 47.57 | 21.55 |
| InternVL3-8B | 29.33 | 36.07 | 19.50 | 27.55 | 34.14 | 11.67 | 28.98 | 34.36 | 9.93 |

### Ablation Study
To dissect how input modality and relation family govern failure modes, the table below summarizes pooled error rates (%; lower is better) across all nine models by spatial relation family under GeoJSON and Map image inputs:

| Relation Family | GeoJSON Open QA Err | GeoJSON MCQ-4 Err | GeoJSON Edit Err | Map image Open QA Err | Map image MCQ-4 Err | Map image Edit Err |
|-----------------|---------------------|-------------------|------------------|-----------------------|---------------------|--------------------|
| Topology | 25.61 | 22.09 | 34.86 | 50.30 | 46.27 | 83.32 |
| Direction | 44.68 | 38.04 | 36.64 | 55.76 | 44.21 | 81.37 |
| Metric | 61.40 | 46.57 | 57.09 | 84.87 | 63.69 | 86.53 |
| Ordering | 28.14 | 30.59 | 52.67 | 45.43 | 50.44 | 66.87 |

### Key Findings
- **Structured GeoJSON consistently outperforms map images, and combining modalities offers no reliable gain**: Every model drops sharply when moving from GeoJSON to rendered map images—for instance, GPT-6 Astra falls from 96.36% to 60.57% on open-ended QA, and MiMo-V2.6-Pro drops from 67.3% to 45.2% mean QA. Pairing both modalities (Together) stays close to GeoJSON in QA and yields mixed results in editing, helping MiMo-V2.6-Pro (42.98% → 51.38%) and GPT-6 Astra (97.60% → 98.71%) while hurting smaller models such as InternVL3-8B (19.50% → 9.93%) and Qwen3.5-9B (39.79% → 29.71%).
- **Relation recognition saturates well before constrained spatial intervention**: Under GeoJSON MCQ-4, Equality (T01), Touching (T04), and Disjointness (T02) reach low error rates of 1.63%, 7.33%, and 8.37%, yet Touching and Disjointness jump to 71.19% and 47.26% error in editing; similarly, Endpoint connectivity (O08) has only 3.85% open-ended QA error but 71.41% editing error. Model rankings also invert between tasks: MiMo-V2.6-Pro outperforms Qwen3.8-27B on GeoJSON mean QA (67.3% vs. 55.5%) but trails on editing CSR (42.98% vs. 54.38%).
- **Quantitative metric reasoning is the most persistent bottleneck**: Metric relations yield the highest error across both modalities. Even with explicit GeoJSON coordinates, open-ended metric QA error reaches 61.40%, with POI density (M18, 89.85%), Hausdorff distance (M08, 75.78%), total perimeter (M12, 72.44%), and minimum distance (M01, 72.15%) all exceeding 70%; under map images, open-ended errors on minimum distance, Manhattan distance, and POI density hit 100%.
- **Model differences dwarf cross-city variance**: On open-ended GeoJSON QA, within-model score ranges across the six cities stay within 1.00–5.71 percentage points, whereas the spread between the best and worst models (GPT-6 Astra at 96.36% vs. InternVL3-8B at 29.33%) is 67.03 percentage points, showing that performance is governed primarily by model capability rather than city layout.

## Highlights & Insights
- **Pairing QA and constrained editing on the same relation taxonomy exposes shallow understanding**: Testing whether models can both recognize and geometrically enforce the exact same 28 GIS predicates cleanly separates surface pattern matching from genuine spatial competence, revealing striking failures where near-perfect QA coexists with >70% editing error.
- **Disciplined cross-modal experimental design and transparent scoring**: Generating matched GeoJSON, annotated map, and combined inputs from identical urban geometry while separating strict CSR from raster-tolerant image editing prevents unfair cross-interface comparisons and keeps error attribution honest.
- **Actionable signal for explicit spatial representations**: Showing that adding visual map context to GeoJSON does not reliably improve geometric editing points away from scaling vision encoders alone and toward explicit relation-preserving representations (such as spatial tokenization like SPOK), a lesson directly transferable to CAD editing, layout synthesis, and robotic motion planning.

## Limitations & Future Work
- **Confounded input and output interfaces in map-image editing**: As the authors acknowledge, map-image editing changes both the input modality and the output space (pixel-coordinate geometry rather than structured transforms), so an intermediate "map image input + structured transform output" setting is needed to fully decouple visual perception from output precision.
- **Static 2D scenes and single-feature edits**: Restricting edits to a single target feature $F_0$ in static 2D vector scenes omits multi-feature cascading dependencies (e.g., road realignments triggering parcel or building setback updates) and 3D elevation constraints common in real urban governance and design.
- **Unseen-city generalization and code availability**: Low variance across the six benchmark cities does not establish zero-shot generalization to unseen urban morphologies, and benchmark code/materials are currently available only upon request rather than via a public repository.

## Related Work & Insights
- **vs MapEval / CartoMapQA / FRIEDA**: Prior cartographic benchmarks focus on visual map reading, route queries, or multi-step QA over map images alone; GeoSpatialBench broadens coverage to 28 formal GIS relations and adds matched GeoJSON and constrained editing to test active geometric execution.
- **vs EarthSpatialBench / UrbanGeoEval**: Both evaluate city- or Earth-scale spatial relations from real geographic data, but each ties evaluation to a single modality (imagery with coordinates or raw vector geometry) and static QA; GeoSpatialBench bridges structured and visual modalities on identical scenes and introduces deterministic edit verification.
- **vs PlaceIt3D / BenchCAD / City Editing**: These benchmarks study language-guided 3D placement, executable CAD editing, or agentic urban modification in isolation from relation-level QA; by aligning editing and QA on the same formal taxonomy, GeoSpatialBench pinpoints exactly which spatial relations fail to transfer from recognition to manipulation.

## Rating
- Novelty: ⭐⭐⭐⭐ Unifying 28 formal GIS relations, matched tri-modal inputs, and deterministic constrained spatial editing into one diagnostic benchmark directly addresses a major evaluation gap.
- Experimental Thoroughness: ⭐⭐⭐⭐ Evaluates nine frontier closed- and open-weight models across six cities and 8,400 instances with fine-grained relation-level error analysis, though an image-to-structured-transform ablation would further clarify the modality gap.
- Writing Quality: ⭐⭐⭐⭐ Crisp, well-structured, and candid about methodological caveats such as output-interface differences and omitted road-layer attributes on O06.
- Value: ⭐⭐⭐⭐⭐ Provides a rigorous empirical foundation for world models, GeoAI, and multimodal spatial reasoning, with clear diagnostic evidence guiding future spatial representations.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] From Indoor to Open World: Revealing the Spatial Reasoning Gap in MLLMs](../../CVPR2026/vlm_reasoning/from_indoor_to_open_world_revealing_the_spatial_reasoning_gap_in_mllms.md)
- [\[ICLR 2026\] Spatial-DISE: A Unified Benchmark for Evaluating Spatial Reasoning in Vision-Language Models](../../ICLR2026/vlm_reasoning/spatial-dise_a_unified_benchmark_for_evaluating_spatial_reasoning_in_vision-lang.md)
- [\[ICLR 2026\] OmniSpatial: Towards Comprehensive Spatial Reasoning Benchmark for Vision Language Models](../../ICLR2026/vlm_reasoning/omnispatial_towards_comprehensive_spatial_reasoning_benchmark_for_vision_languag.md)
- [\[CVPR 2025\] ESPIRE: A Diagnostic Benchmark for Embodied Spatial Reasoning of Vision-Language Models](../../CVPR2025/vlm_reasoning/espire_a_diagnostic_benchmark_for_embodied_spatial_reasoning_of_vision-language_.md)
- [\[AAAI 2027\] Think, Then Look: Active Spatial Reasoning for House-Scale 3D Scene Understanding](../../AAAI2027/vlm_reasoning/think_then_look_active_spatial_reasoning_for_house-scale_3d_scene_understanding.md)

</div>

<!-- RELATED:END -->
