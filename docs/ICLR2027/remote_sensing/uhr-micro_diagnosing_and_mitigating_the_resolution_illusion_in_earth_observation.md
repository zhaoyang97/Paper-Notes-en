---
title: >-
  [Paper Note] UHR-Micro: Diagnosing and Mitigating the Resolution Illusion in Earth Observation VLMs
description: >-
  [ICLR 2027][Remote Sensing][Active Perception] Introduces UHR-Micro (11,072 deterministic instructions across 1,212 UHR remote sensing images) to diagnose the resolution illusion in Earth observation VLMs and proposes training-free MAP, improving two 8B backbones by 8.65 points on average.
tags:
  - ICLR 2027
  - Remote Sensing
  - Ultra-High-Resolution Imagery
  - Micro-Target Perception
  - Active Perception
date: 2026-12-19
content_hash: ab078695a89d5602
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/remote_sensing/uhr-micro_diagnosing_and_mitigating_the_resolution_illusion_in_earth_observation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/remote_sensing/uhr-micro_diagnosing_and_mitigating_the_resolution_illusion_in_earth_observation/) for clean math rendering, diagrams, and cross-venue search.

# UHR-Micro: Diagnosing and Mitigating the Resolution Illusion in Earth Observation VLMs

**Conference**: ICLR 2027  
**arXiv**: [2605.12237](https://arxiv.org/abs/2605.12237)  
**OpenReview**: [https://openreview.net/forum?id=f7PFD39fL5](https://openreview.net/forum?id=f7PFD39fL5)  
**Area**: Remote Sensing  
**Keywords**: Ultra-High-Resolution Remote Sensing, Micro-Target Perception, Vision-Language Models, Active Perception, Diagnostic Benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/remote_sensing/uhr-micro_diagnosing_and_mitigating_the_resolution_illusion_in_earth_observation/](https://en.papernotes.org/ICLR2027/remote_sensing/uhr-micro_diagnosing_and_mitigating_the_resolution_illusion_in_earth_observation/)  

## TL;DR
This paper introduces UHR-Micro, a diagnostic benchmark of 1,212 native 4K+ Earth observation images and 11,072 deterministic instructions whose targets occupy under 0.01% of the image area, reveals a pervasive "resolution illusion" across modern VLMs, and proposes Micro-evidence Active Perception (MAP), a training-free framework that boosts two 8B backbones by 8.65 percentage points on average and surpasses 235B open-source and closed-source frontier models.

## Background & Motivation
Vision-language models (VLMs) are increasingly deployed for ultra-high-resolution (UHR) Earth observation, where vast geographic scenes meet minute task-relevant targets. In a $4800 \times 3200$ or larger satellite or aerial image, vehicles, vessels, small facilities, or aircraft components often occupy less than $0.01\%$ of all pixels. Although modern high-resolution VLMs—such as InternVL3.5 with adaptive tiling, Qwen3-VL with dynamic resolution encoding, and remote-sensing specialists like GeoChat and GeoLLaVA-8K—nominally accept high-resolution inputs, bounded visual-token budgets still force resizing, patching, or token compression that drowns weak micro-target signals in background clutter. Models consequently miss targets, misplace coordinates, or fall back on coarse scene context and language priors, a gap the authors term the **resolution illusion**: higher nominal input resolution does not automatically yield reliable perception of task-relevant micro-evidence.

Existing remote sensing VLM benchmarks (such as RSVQA-HR, RSVG, VRSBench, GEOBench-VLM, and XLRS-Bench) do not cleanly isolate this failure mode because they emphasize image-level semantics, salient objects, or pre-cropped patches, and lack fine diagnostic control over target scale, spatial distribution, and task family. Meanwhile, the authors' pilot study on the validation split uncovers a sharper diagnosis: downsampling to 1024 pixels degrades accuracy relative to native input (showing that raw image dimensions alone are not the sole obstacle), whereas supplying localized native-resolution crops around ground-truth targets (Oracle GT-Crop-640) dramatically lifts 8B VLM accuracy. Exhaustive sliding-window scanning preserves native pixels, yet demands 13.88 model calls per query on average while barely improving overall scores.

These findings show that UHR failure stems primarily from **evidence access** rather than an inability to recognize small objects once localized. **Core idea: construct UHR-Micro to diagnose micro-evidence grounding under extreme scale disparity, and introduce MAP, a training-free active perception framework that shifts UHR VLM inference from image-centered encoding to spatially grounded local evidence acquisition, coordinate registration, and targeted completion.**

## Method

### Overall Architecture
The work comprises two coupled parts: the **UHR-Micro** diagnostic benchmark and **MAP (Micro-evidence Active Perception)**, a training-free inference framework. UHR-Micro curates 1,212 native 4K-scale images from SODA-A, DOTAv2, xView, and FAIR1Mv2 (averaging $4800 \times 3200$ pixels with average target size $50 \times 30$ pixels) and uses a three-tier hybrid data engine—programmatic derivation from dense annotations, frontier VLM-assisted semantic generation with human cross-validation, and expert-led annotation for multi-step reasoning—to create 11,072 deterministic instructions across 16 tasks spanning Grounding (GD, RD, BG, CG, MCR), Fine-grained Understanding (OC, FGR, RS, CS), Counting (GC, RC, CC, CRC), and Spatial Reasoning (DrR, DsR, PDR). Every task maps to one of four verifiable output formats: bounding boxes, COCO-style RLE masks, exact integers, or discrete options.

Built to overcome the evidence-access bottleneck exposed by UHR-Micro, MAP takes a UHR image $I$ and query $Q$, retains one complete-scene observation $g$ for global context, and runs four coordinated stages: acquiring structured local observations from question-conditioned native-resolution windows, registering them into a unified source-image evidence state, selectively completing missing visual support with finer local views when needed, and producing the final prediction through schema-aware deterministic aggregation or a single global composition step.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["UHR Image I + Query Q<br/>Retain global observation g"] --> A["Evidence-centered Acquisition<br/>Propose points → 1024×1024 native crops & structured observations"]
    A --> B["Spatially Grounded Evidence State<br/>Register local outputs to source-image frame Et"]
    B -->|Insufficient evidence & within budget| C["Targeted Evidence Completion<br/>Select missing region → ≤640×640 refined views"]
    C --> B
    B -->|Sufficient evidence or budget reached| D["Schema-aware Evidence Aggregation<br/>Deterministic rules / final composition with g"]
    D --> OUT["Task-formatted Output<br/>BBox / RLE Mask / Integer / Option"]
```

### Key Designs

**1. Evidence-centered Acquisition: replacing blind sliding windows with question-conditioned native crops**

Feeding a 4K+ image directly into a VLM loses micro-scale cues, whereas exhaustive sliding windows require nearly 14 model calls per query with heavy background redundancy. MAP instead invokes a support proposer $\Pi(I, Q)$ that predicts normalized support points in $[0, 1000]$ (preserving any region already specified by the query) and maps them to absolute pixel centers for $1024 \times 1024$ native-resolution crops—shifted inward at image borders without resizing. Redundant initial windows are suppressed at an IoU threshold of 0.2, keeping the initial budget compact (1–2 views for localized queries, 4–8 views for distributed queries).

Each native-resolution view is then inspected by a schema-constrained local observation call that restricts the VLM to visible evidence and enforces structured outputs (a non-negative integer, a discrete option, a single horizontal/oriented box, or all visible boxes, returning `null` if unsupported). This unlocks the VLM's latent fine-grained recognition capability while avoiding wasted computation on irrelevant background tiles.

$$\mathcal{S}=\Pi(I,Q),\qquad E_{0}=\left\{\Gamma\!\left(O(C(I,s),Q),s\right)\mid s\in\mathcal{S}\right\}$$

**2. Spatially Grounded Evidence State: accumulating multi-crop observations in a unified source-image frame**

A recurring pitfall of multi-crop VLM pipelines is losing spatial correspondence between local views, which breaks cross-region comparisons, global counting, and relational grounding. MAP explicitly stores every registered observation as a tuple $e_i = (z_i, r_i)$, pairing the parsed structured content $z_i$ with its exact source-image support region $r_i = [x_1, y_1, x_2, y_2]$.

Any geometric prediction made inside a local crop is transformed back into the common source-image coordinate frame by the registration operator $\Gamma$ before entering the cumulative state $E_t = \{e_i\}_{i=1}^{N_t}$. Maintaining all observations in a single spatially grounded representation enables clean cross-window accumulation, geometric deduplication, and downstream gap detection across iterations.

**3. Targeted Evidence Completion: zooming selectively into under-resolved or missing support**

The initial $1024 \times 1024$ windows may still miss relevant instances or lack resolution for dense clusters, multi-condition retrieval, and conditional counting. MAP applies a completion operator $\Phi(Q, E_t)$ over the query and current evidence state to identify at most one additional source-image region $b_t$ requiring closer inspection. When further support is identified within budget, $b_t$ is covered by finer native-resolution views of at most $640 \times 640$ pixels (capped at 4 additional views per query), processed through the same observation and registration operators to update the state:

$$b_{t}=\Phi(Q,E_{t}),\qquad E_{t+1}=E_{t}\cup\left\{\Gamma\!\left(O(C(I,b_{t}),Q),b_{t}\right)\right\}$$

Because refinement is triggered only when current evidence is insufficient, MAP concentrates extra compute on ambiguous or missed sub-regions rather than uniformly expanding spatial coverage.

**4. Schema-aware Evidence Aggregation: deterministic rules first, VLM synthesis only when needed**

Passing every local observation back to a VLM for free-form summarization adds latency and invites arithmetic or coordinate hallucinations. MAP therefore aggregates $E_T$ deterministically whenever the output schema permits: scalar tasks compute numerical relations directly from registered counts; complete supported observations are returned directly; and multi-target geometry sets (GD, RD, MCR) merge source-registered candidates using non-maximum suppression at IoU 0.5.

Only when deterministic aggregation does not determine the answer does MAP run a single final composition step that combines the query $Q$, global context $g$, and accumulated evidence state $E_T$ into the required answer format. For segmentation tasks (RS and CS), predicted bounding boxes are converted to absolute source-image pixels and passed as box prompts to a fixed SAM2 postprocessor to produce binary masks.

### Loss & Training
MAP is completely **training-free**: no backbone weights are updated, and all inference uses deterministic decoding (temperature $0.0$, top-$p = 1.0$). Initial observation windows are $1024 \times 1024$ (1–2 views for localized queries, 4–8 for distributed queries, initial deduplication IoU $0.2$), targeted completion adds at most 4 views up to $640 \times 640$, and final geometry merging uses NMS IoU $0.5$. The validation split is used solely to freeze inference settings and undocumented coordinate conventions, while all headline numbers are reported on the image-disjoint test split.

To avoid the brittleness of hard IoU thresholds on tiny targets, UHR-Micro scores all tasks in $[0, 1]$ (reported as percentages, macro-averaged across all 16 tasks). Single-target localization combines polygon IoU with normalized center proximity $C(g, p)$ and scale consistency $\Lambda(g, p)$:

$$S_{\mathrm{box}}(g,p)=\mathrm{IoU}(g,p)+0.5(1-\mathrm{IoU}(g,p))C(g,p)\Lambda(g,p)$$

Multi-target localization performs one-to-one Hungarian matching over pairs with $Q_{ij} \ge 0.3$ and computes soft F1 ($F_{\mathrm{soft}} = \frac{2T}{|P|+|G|}$), counting uses a bounded relative-error score $M_{\mathrm{cnt}}(c, \hat{c}) = \max(0, 1 - \frac{|c-\hat{c}|}{c})$, and option tasks use exact accuracy. Appendix sensitivity tests verify that all model rankings and MAP's gains remain intact even under strict overlap-only evaluation (polygon IoU $\ge 0.25$ and $\ge 0.50$).

## Key Experimental Results

### Main Results
Selected results on the UHR-Micro test split (4,749 instructions, 16-task macro average in %, from Table 3):

| Model Group | Model | Grounding | Fine-grained Und. | Counting | Spatial Reasoning | Overall Avg. |
|-------------|-------|-----------|-------------------|----------|-------------------|--------------|
| Open-source General VLMs | Qwen3-VL-8B | 8.04 | 31.49 | 16.66 | 71.19 | 26.55 |
| Open-source General VLMs | Qwen3-VL-32B | 7.64 | 31.42 | 15.70 | 78.51 | 28.77 |
| Open-source General VLMs | Qwen3-VL-235B-A22B | 14.06 | 35.57 | 18.72 | 82.62 | 33.30 |
| Open-source General VLMs | InternVL3.5-8B | 4.23 | 28.00 | 26.80 | 43.47 | 22.51 |
| Open-source General VLMs | InternVL3.5-38B | 10.10 | 34.45 | 30.24 | 47.24 | 28.69 |
| Closed-source Frontier VLMs | GPT-5.5 | 1.14 | 19.33 | 24.77 | 81.87 | 26.19 |
| Closed-source Frontier VLMs | Gemini-3.1-Pro | 4.09 | 23.46 | 28.86 | 92.15 | 30.67 |
| Closed-source Frontier VLMs | Claude Sonnet 5 | 0.48 | 17.98 | 15.30 | 61.91 | 16.67 |
| General Zoom Methods | DeepEyes / HiDe | 0.71 / 0.78 | 24.06 / 23.14 | 29.10 / 31.27 | 58.36 / 64.66 | 25.27 / 25.97 |
| Remote Sensing VLMs/Agents | GeoChat / GeoLLaVA-8K | 0.12 / 0.00 | 18.87 / 15.44 | 27.74 / 0.00 | 23.48 / 28.01 | 16.09 / 9.11 |
| Remote Sensing VLMs/Agents | GeoEyes / ZoomSearch | 0.76 / 4.18 | 22.31 / 27.40 | 24.02 / 17.39 | 54.30 / 54.69 | 22.00 / 22.76 |
| Ours | **MAP (InternVL3.5-8B)** | 13.65 | 33.47 | **40.54** | 45.41 | 30.68 (+8.17) |
| Ours | **MAP (Qwen3-VL-8B)** | **14.93** | **35.18** | 32.25 | 74.68 | **35.68 (+9.13)** |

### Ablation Study
Component ablation and call-efficiency comparison on the UHR-Micro validation split (1,585 instructions, combining Table 4 and Table 17):

| Backbone | Config | Grounding | Und. | Counting | Rel. | Overall Avg. | Calls/QA |
|----------|--------|-----------|------|----------|------|--------------|----------|
| Qwen3-VL-8B | Baseline (Native) | 5.74 | 31.40 | 15.91 | 75.00 | 27.68 | 1.00 |
| Qwen3-VL-8B | + Acquisition | 10.87 | 32.88 | 31.23 | 79.00 | 34.24 | 4.73 |
| Qwen3-VL-8B | + Completion (Full MAP) | 13.25 | 32.88 | 35.06 | 79.67 | **36.06** | 6.03 |
| Qwen3-VL-8B | Sliding Window | - | - | - | - | 27.66 | 13.88 |
| Qwen3-VL-8B | ZoomSearch (same backbone) | - | - | - | - | 18.95 | 10.50 |
| InternVL3.5-8B | Baseline (Native) | 3.02 | 24.24 | 33.43 | 41.00 | 23.05 | 1.00 |
| InternVL3.5-8B | + Acquisition | 7.20 | 32.93 | 34.42 | 45.33 | 27.59 | 4.74 |
| InternVL3.5-8B | + Completion (Full MAP) | 10.09 | 32.93 | 38.51 | 45.33 | **29.51** | 5.88 |
| InternVL3.5-8B | Sliding Window | - | - | - | - | 24.45 | 13.88 |

### Key Findings
- **Grounding is the universal bottleneck, and scaling or domain tuning alone falls short**: Gemini-3.1-Pro reaches 92.15% on Spatial Reasoning yet only 4.09% on Grounding; scaling Qwen3-VL from 8B to 235B-A22B adds 6.75 points overall; and remote-sensing specialists such as GeoChat and GeoLLaVA-8K nearly collapse on micro-target grounding (0.00–0.12%). By contrast, MAP lifts Qwen3-VL-8B to 35.68%—ahead of every non-MAP model—and yields an average +8.65-point gain across the two 8B backbones.
- **Acquisition drives the bulk of the gain while Completion sharpens Grounding and Counting**: On validation, Evidence-centered Acquisition alone adds +6.56 points on Qwen3-VL-8B and +4.54 on InternVL3.5-8B. Targeted Evidence Completion contributes another +1.82 and +1.92 points, concentrated in Grounding (e.g., MCR rises from 4.71 to 11.38) and Counting (CC rises from 21.89 to 31.92), all at ~5.9–6.0 calls/QA versus 13.88 for Sliding Window and 10.50 for ZoomSearch on the same backbone.
- **Errors shift from empty background misses to candidate disambiguation**: Rule-based error diagnosis on Complex Grounding (CG) shows that background predictions dominate direct-inference failures (especially for GPT-5.5). MAP sharply curtails background errors on both backbones, shifting residual errors toward selecting the wrong instance or category among annotated objects. Scale-sensitivity analysis further shows MAP reduces InternVL3.5-8B's area–score Pearson correlation on BG from $r = 0.348$ to $r = 0.122$, while Component Segmentation (CS) remains difficult across all models (peaking at 12.36%).

## Highlights & Insights
- **Empirically isolating the "resolution illusion"**: Rather than broadly asserting that UHR images are hard, the five-way pilot study (Native, Resize-1024, Query Crop, Oracle GT-Crop, Sliding Window) cleanly separates recognition capacity from evidence access, establishing why native-resolution local acquisition matters.
- **Elevating active perception into a spatially grounded state machine**: Unlike ad-hoc cropping agents, MAP binds every structured local observation to source-image coordinates and applies deterministic schema-level aggregation (direct scalar arithmetic and source-frame NMS), curbing synthesis hallucinations while making missing evidence explicitly queryable.
- **Rigorous, shortcut-resistant evaluation protocol**: Combining sub-0.01% target proportions, image-disjoint splits, and sensitivity checks across auxiliary weight $w$, matching threshold $\tau$, and strict overlap-only IoU ($\ge 0.25 / 0.50$) confirms that MAP's improvements reflect genuine geometric grounding rather than metric leniency.

## Limitations & Future Work
- **Component-level perception and fine-grained disambiguation remain open bottlenecks**: Even with MAP, Component Segmentation (max 12.36%), Multi-Condition Retrieval (~10%), and same-category instance confusion on Complex Grounding remain challenging, showing that better local reasoning is needed once evidence is acquired.
- **Multi-call latency and reliance on global initial proposals**: Averaging ~6 VLM calls per query is still expensive for real-time Earth observation workflows, and if an ultra-tiny target leaves no visible cue at the global overview scale, the initial support proposer $\Pi(I, Q)$ can miss the right region altogether.
- **Training-based extensions**: MAP's evidence-acquisition and completion trajectories could serve as supervision or reinforcement-learning signals to train lightweight region proposers or end-to-end active perception VLMs that achieve higher recall in fewer calls.

## Related Work & Insights
- **vs XLRS-Bench / VRSBench / GEOBench-VLM**: Prior remote sensing benchmarks feature lower resolutions or substantially larger targets (XLRS-Bench averages $200 \times 200$ targets at $0.06\%$ area proportion), allowing coarse scene cues to mask localization weaknesses. UHR-Micro pushes target area proportion below $0.01\%$ with deterministic outputs to expose micro-evidence failures directly.
- **vs DeepEyes / HiDe / ZoomEye / GeoEyes / ZoomSearch**: Existing zoom-based and geospatial visual search methods struggle on UHR-Micro (18.94–25.97% overall), with some requiring over 100 calls/QA (ZoomEye at 129.06). MAP's structured observation contracts, source-frame registration, and deterministic aggregation outperform them at ~6 calls/QA.
- **vs GeoChat / GeoLLaVA-8K**: Domain-specific fine-tuning or scaling nominal context to 8K resolution does not prevent micro-target grounding collapse, underscoring that shifting inference from passive full-image encoding to evidence-centered active perception is more consequential than resolution scaling alone.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Crisp diagnosis of the resolution illusion paired with a clean, training-free spatially grounded active perception framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 17 models across five families, backed by pilot diagnostics, call-efficiency ablations, CG error attribution, and strict IoU robustness checks.
- Writing Quality: ⭐⭐⭐⭐☆ Clear narrative and well-documented appendices covering prompt contracts, coordinate protocols, and dataset datasheets.
- Value: ⭐⭐⭐⭐⭐ Provides both a rigorous micro-target diagnostic benchmark and a strong, directly reusable training-free baseline for UHR Earth observation VLMs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] RAMEN: Resolution-Adjustable Multimodal Encoder for Earth Observation](../../CVPR2026/remote_sensing/ramen_resolution-adjustable_multimodal_encoder_for_earth_observation.md)
- [\[ICLR 2027\] Towards Active Cross-View Object Geo-Localization](towards_active_cross-view_object_geo-localization.md)
- [\[ICLR 2026\] Earth-Agent: Unlocking the Full Landscape of Earth Observation with Agents](../../ICLR2026/remote_sensing/earth-agent_unlocking_the_full_landscape_of_earth_observation_with_agents.md)
- [\[ICML 2025\] High-Resolution Live Fuel Moisture Content (LFMC) Maps for Wildfire Risk from Multimodal Earth Observation Data](../../ICML2025/remote_sensing/high-resolution_live_fuel_moisture_content_lfmc_maps_for_wildfire_risk_from_mult.md)
- [\[CVPR 2026\] OlmoEarth: Stable Latent Image Modeling for Multimodal Earth Observation](../../CVPR2026/remote_sensing/olmoearth_stable_latent_image_modeling_for_multimodal_earth_observation.md)

</div>

<!-- RELATED:END -->
