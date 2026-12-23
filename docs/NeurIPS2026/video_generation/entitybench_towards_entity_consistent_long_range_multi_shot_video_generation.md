---
title: >-
  [Paper Note] EntityBench: Towards Entity-Consistent Long-Range Multi-Shot Video Generation
description: >-
  [NeurIPS 2026][Video Generation][multi-shot video generation] To tackle identity drift across characters, objects, and locations in long-range multi-shot video generation, this paper constructs EntityBench—a benchmark of 140 narrative episodes (2,491 shots) with explicit per-shot entity schedules—introduces a three-pillar evaluation framework with 51 metrics and a fidelity gate, and presents EntityMem, a training-free baseline powered by persistent pre-generated entity memory…
tags:
  - "NeurIPS 2026"
  - "Video Generation"
  - "multi-shot video generation"
  - "long-range entity consistency"
  - "benchmark evaluation"
  - "memory-augmented generation"
  - "multi-agent context management"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/entitybench_towards_entity_consistent_long_range_multi_shot_video_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/entitybench_towards_entity_consistent_long_range_multi_shot_video_generation/) for clean math rendering, diagrams, and cross-venue search.

# EntityBench: Towards Entity-Consistent Long-Range Multi-Shot Video Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15199](https://arxiv.org/abs/2605.15199)  
**Code**: [https://github.com/catherinehe99/EntityBench](https://github.com/catherinehe99/EntityBench)  
**Area**: Video Generation  
**Keywords**: multi-shot video generation, long-range entity consistency, benchmark evaluation, memory-augmented generation, multi-agent context management  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/entitybench_towards_entity_consistent_long_range_multi_shot_video_generation/](https://en.papernotes.org/NeurIPS2026/video_generation/entitybench_towards_entity_consistent_long_range_multi_shot_video_generation/)  

## TL;DR
To tackle identity drift across characters, objects, and locations in long-range multi-shot video generation, this paper constructs EntityBench—a benchmark of 140 narrative episodes (2,491 shots) with explicit per-shot entity schedules—introduces a three-pillar evaluation framework with 51 metrics and a fidelity gate, and presents EntityMem, a training-free baseline powered by persistent pre-generated entity memory.

## Background & Motivation
Recent advances in text-to-video diffusion and autoregressive models have achieved remarkable single-shot synthesis quality, producing visually appealing clips with smooth motion and faithful adherence to textual prompts. Moving beyond isolated single-shot generation, the field is rapidly progressing toward multi-shot video generation, where sequential shots are linked into coherent visual narratives. This evolution is vital for automated script-to-video previsualization, episodic content creation, and cinematic long-form storytelling. However, while single-shot models only optimize for intra-shot motion and scene layout, multi-shot generation introduces the strict requirement of cross-shot entity consistency: visual identities of characters, props, and environments must persist across shot cuts and long narrative gaps without accumulating drift.

Current evaluation protocols fall short of addressing this challenge. Most existing benchmarks evaluate multi-shot capabilities on ad-hoc, LLM-synthesized prompt suites of small scale (often limited to 4–12 shots), isolate individual entity types (such as character faces only) while holding other factors artificial, and omit explicit per-shot entity schedules or transition annotations (e.g., cut vs. continuation). Furthermore, standard evaluations rely naively on unweighted embedding similarity, which risks rewarding static or degraded generations that look consistently poor across shots. Consequently, researchers lack a rigorous and standardized diagnostic tool to determine where, why, and how entity consistency degrades across long narratives.

This paper's core premise is that benchmarking entity consistency requires realistic narrative media featuring dense multi-entity co-occurrence and explicit schedule tracking, paired with an evaluation suite that strictly disentangles visual quality from identity preservation. At the same time, generation models should maintain isolated, quality-verified entity memory banks before generation begins rather than autoregressively conditioning on error-prone past video frames. **The core idea is to introduce EntityBench—a real-media-derived multi-shot benchmark of 2,491 shots across 140 episodes with explicit entity schedules—coupled with a fidelity-gated three-pillar evaluation suite, and propose EntityMem, an agent-managed persistent memory framework that establishes pre-verified visual entity references.**

## Method

### Overall Architecture
The methodology of this work comprises two core systems: the standardized benchmark and evaluation suite **EntityBench**, and the exploratory memory-augmented baseline **EntityMem**. The overall workflow spans narrative data curation, explicit entity scheduling, three-pillar progressive quality auditing, and multi-agent memory-managed video synthesis.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Real Narrative Media Clips<br/>100K raw clips filtered"] --> B["1. Real-Media Data Construction<br/>visual clustering + LLM deduplication + scheduling"]
    B --> C["EntityBench Benchmark<br/>140 episodes / 2,491 shots / 3 tiers"]
    C --> D["2. Three-Pillar Evaluation Framework<br/>P1 Quality + P2 Alignment + P3 Cross-Shot"]
    D --> E["3. Cross-Shot Fidelity Gate<br/>filter low-fidelity/static artifacts via intra-shot gate"]
    C --> F["4. EntityMem Context Management<br/>Classification, Portrait, Verification & Layout agents"]
    F --> G["Video Backbone Generation<br/>retrieval from persistent bank + composition"]
    G --> D
```

### Key Designs

**1. Real-Media-Driven Data Construction & Multi-Type Entity Scheduling**

Generating natural multi-shot scripts solely via LLM prompting struggles to reproduce authentic cast interactions, realistic object handoffs, and cinematic pacing. EntityBench instead seeds its scripts from 100K high-production video clips, filtering for visual clarity and aesthetic quality. For character tracking, YOLOv10 and ArcFace extract per-frame boxes and facial embeddings to build within-shot tracklets; hierarchical agglomerative clustering with strict co-occurrence mutual exclusion merges tracklets into identities, followed by an MLLM-based deduplication stage to link identities across distant shots where visual embeddings fragment. Objects and locations are registered within temporal chunks and validated against global scripts to resolve scene-prop relationships. The final benchmark consists of 140 episodes, 2,491 shots, and 1,136 scenes across Easy (8–12 shots), Medium (10–22 shots), and Hard (strictly 50 shots with maximum recurrence gaps up to 48 shots) tiers. Crucially, 68.6% of entity-slot appearances are recurrence-only memory tests without prompt-level appearance descriptions.

**2. Three-Pillar Disentangled Evaluation Framework**

To decouple visual appeal from identity fidelity, EntityBench introduces a 51-metric suite structured into three progressive pillars:
- **Pillar 1 (Intra-shot quality)**: Evaluates single-shot technical execution across 6 VBench dimensions (imaging quality via MUSIQ, aesthetic quality via LAION predictor, subject consistency, motion smoothness via RAFT optical flow, dynamic degree, and temporal flickering), explicitly discarding background consistency to avoid penalizing intentional camera pans.
- **Pillar 2 (Prompt-following alignment & intra-shot fidelity)**: Employs GroundingDINO on 5 sampled frames per shot to locate scheduled entities using text descriptions, scoring candidate boxes by a product of CLIP similarity $\alpha_{\text{clip}}$, Laplacian sharpness $\alpha_{\text{sharp}}$, and area ratio $\alpha_{\text{area}}$ to extract a canonical crop $c^*(k,e)$ and determine presence status (`present`, `weak`, `absent`). A multimodal LLM then rates crops on 1–10 type-specific criteria (face, hair, clothing, build for characters; shape, color/texture, proportions, details for objects; layout, color mood, landmarks, perspective for locations). Action execution is evaluated on a $2 \times 3$ multi-frame labeled grid across 6 criteria.
- **Pillar 3 (Cross-shot consistency)**: For recurring entities with two or more appearances, computes DINOv2 cosine similarity against the entity appearance centroid $\mathbf{c}_e$ (preventing single-anchor outlier bias), alongside MLLM pairwise judgments comparing non-anchor appearances against the centroid-representative anchor. Location consistency utilizes full frames with camera-invariant reasoning prompts to decouple camera angles from background drift.

**3. Cross-Shot Fidelity Gate & Corrected Aggregation**

Naive cross-shot metrics inherently favor degenerate models that output frozen, identical, yet incorrect character representations across frames. To resolve this, EntityBench imposes an admissibility fidelity gate: only appearance instances with status `present` and Pillar 2 intra-shot fidelity $\phi(k, e) \geq \tau_{\text{fid}} = 0.5$ are admitted into the cross-shot evaluation pool $\mathcal{C}(e)$. All per-entity metrics are reported as fidelity-gate-corrected means:
$$
\overline{m} = \frac{\sum_{E: v_E^m \neq \text{None}} v_E^m \cdot n_E^{\text{eval}, m}}{\sum_{E} (n_E^{\text{eval}, m} + n_E^{\text{skip}, m} + n_E^{\text{fail}, m})} = \text{rawmean}(m) \times \text{coverage}(m)
$$
Here, instances skipped by the gate or failing the pipeline count as zero contributions in the denominator. This formulation forces models to succeed at both correct generation (high coverage) and consistent appearance across recurring scenes, completely eliminating the loophole of artificially inflating consistency by collapsing on hard prompts.

**4. EntityMem Multi-Agent Memory Management**

To demonstrate how explicit entity memory enhances multi-shot generation without retraining base diffusion weights, the authors propose EntityMem. Unlike autoregressive methods that extract references from noisy, previously generated video frames (compounding visual drift), EntityMem establishes an offline, curated memory bank managed by four specialized LLM agents:
- **Classification Agent**: Evaluates the screenplay to determine which entities require standalone references (characters and mobile props such as vehicles receive dedicated portraits, whereas wearable clothes and static fixtures are routed into character or background prompts).
- **Portrait Agent**: Formulates style-consistent text-to-image prompts to generate $N=5$ candidates on chroma-key backgrounds, applies SAM2 for foreground extraction, and uses MLLM grid evaluation on checkered backgrounds to select the best portrait. For locations, it generates an ultra-wide $3:1$ panorama cropped into left, center, and right variants.
- **Verification Agent**: Audits the selected portrait for missing limbs, translucent clothing, or green-spill segmentation artifacts; failures trigger automatic retries with alternative keying colors (magenta, blue, orange).
- **Layout Agent**: Translates the per-shot entity schedule and prior camera direction into keyframe layouts on a discrete 7-cell horizontal grid, positioning height-normalized character portraits with text name labels. The video backbone (StoryMem architecture) retrieves these verified references, while continuation shots feed the previous shot's last frame strictly for motion continuity without polluting the entity memory bank.

## Key Experimental Results

### Main Results
The full 2,491-shot EntityBench was evaluated on two nodes with 8 NVIDIA L20 GPUs across holistic multi-shot models (CineTrans, HoloCine) and persistent-memory methods (StoryMem, EntityMem). All metrics use fidelity-gate-corrected means (full 51-metric suite in Tables 4, 12, 13, and 14).

| Evaluation Metric | Ours (EntityMem) | StoryMem | HoloCine | CineTrans | Comparison & Gain |
|---|---|---|---|---|---|
| **P1: Imaging Quality** (imaging_quality, 0–100) | 66.00 | 56.41 | 49.97 | **68.57** | Competitive visual polish; outperforms StoryMem (+9.59) |
| **P1: Aesthetic Quality** (aesthetic_quality) | 0.593 | 0.475 | 0.518 | **0.596** | High aesthetics; substantial gain over StoryMem (+0.118) |
| **P1: Motion Smoothness** (motion_smoothness) | 0.988 | 0.849 | 0.964 | **0.990** | Smooth inter-frame transitions |
| **P2: Character Presence** (intra_character_presence) | **0.967** | 0.849 | 0.882 | 0.796 | Characters consistently rendered (+13.9% vs StoryMem) |
| **P2: Face Fidelity** (intra_face_fidelity) | **0.740** | 0.452 | 0.349 | 0.327 | Massive gain (+63.7% vs next best, Cohen's $d=+2.33$) |
| **P2: Action Correctness** (intra_action_overall) | **0.618** | 0.547 | 0.569 | 0.273 | Superior prompt alignment across action sub-criteria |
| **P3: DINOv2 Face Sim.** (cs_face) | 0.737 | **0.792** | 0.751 | 0.772 | Baseline slightly higher due to low-variance static frames |
| **P3: Transition Boundary** (cs_transition_boundary) | **0.738** | 0.663 | 0.498 | 0.508 | Highest continuity across continuation cuts (+0.075) |
| **P3: LLM Face Accuracy** (llm_face_accuracy) | **0.406** | 0.226 | 0.228 | 0.091 | $1.8\times$ improvement over StoryMem in recognized identity |
| **P3: LLM Face Mean Score** (llm_face_mean_score) | **0.426** | 0.234 | 0.242 | 0.145 | Substantial lead in multi-criteria identity consistency |

### Ablation & Paired Effect Sizes
Table 5 details paired effect sizes (Cohen's $d$, positive favoring EntityMem) against the primary baseline StoryMem across metric categories:

| Metric Category | # Metrics | Average $d$ | Paired Episodes $n_{\text{paired}}$ | Mechanism & Analysis |
|---|---|---|---|---|
| **Character Fidelity (Intra-shot)** | 5 | **+1.71** | 139 | Dedicated memory prevents feature blending; face sub-criterion reaches $d=+2.33$ |
| **Character Presence** | 1 | **+1.23** | 139 | Labeled portrait references ensure scheduled characters appear in 96.7% of shots |
| **Action Overall & Sub-criteria** | 6 | **+0.25** | 138 | Correct visual identity enables more recognizable actor-action execution |
| **Location Fidelity (Intra-shot)** | 5 | **+0.17** | 140 | 3:1 panoramic crops maintain geometric and atmospheric consistency |
| **LLM Character (Cross-shot)** | 6 | -0.07 | 129 | Gate-passed pairs tie on raw score, but EntityMem achieves double the coverage (0.60 vs 0.31) |
| **Object Fidelity & Presence** | 6 | -0.33 | 138 | Isolated object conditions clash slightly with keyframe-tuned video weights |
| **DINOv2 Cross-Shot Embeddings** | 3 | -0.50 | 124 | DINOv2 favors invariant static crops; dynamic, active characters register lower cosine sim |

### Key Findings
- **Embedding similarity diverges from human/LLM identity perception**: While StoryMem achieves higher raw DINOv2 similarity on faces (0.792 vs. 0.737), EntityMem leads by nearly $2\times$ on LLM-judged identity accuracy (0.406 vs. 0.226). In-depth audit shows that autoregressive conditioning creates static, repetitive representations with minimal motion, yielding high cosine similarity despite losing the prompt's specified facial identity.
- **Entity consistency decays sharply over narrative distance**: On the Hard tier, where recurrence gaps reach up to 48 shots and 62.7% of shots contain no first-appearance entity descriptions, holistic and unmanaged baselines experience severe identity amnesia.
- **Heterogeneity between character and prop memory**: Pre-generating isolated portraits works exceptionally well for human characters, but mobile props and small objects are intrinsically tied to specific scene interactions. Feeding isolated object references without fine-tuning can lead to subtle context rejection by the video backbone.

## Highlights & Insights
- **Fidelity Gate Design**: By gating cross-shot consistency on intra-shot fidelity ($\tau_{\text{fid}} \geq 0.5$), EntityBench prevents models from "gaming" consistency metrics by repeatedly rendering frozen or distorted placeholders, establishing a principled standard for future benchmarks.
- **Deterministic Panoramic Angle Splitting**: For location consistency, generating a single ultra-wide $3:1$ panorama and programmatically slicing it into left, center, and right viewpoints elegantly circumvents the spatial discrepancies caused by generating separate camera perspectives independently.
- **Name-Labeled Visual Compositing**: Rendering character names directly onto normalized portrait references prior to keyframe injection allows the multimodal video backbone to anchor textual entity mentions to visual identities, virtually eliminating identity swaps in multi-character scenes.

## Limitations & Future Work
- **Author-Acknowledged Limitations**: EntityMem is a modular, training-free system that relies on upstream T2I and segmentation tools (Flux, SAM2); any upstream segmentation failure that bypasses verification cannot be dynamically corrected during diffusion denoising. Furthermore, evaluating 2,491 shots across 51 dimensions incurs significant inference overhead.
- **Potential Extensions**: The memory management strategy for interacting props needs deeper integration with actor manipulation physics; additionally, future work should explore transitioning from proprietary judges (Gemini 2.5 Pro) to lightweight, open-weight MLLM judges tuned specifically on multi-shot consistency pairs.

## Related Work & Insights
- **vs. VBench / LongVGenBench**: VBench established the standard for single-shot generative quality, and LongVGenBench evaluated minute-long single-scene continuous camera motion. EntityBench is the first benchmark to evaluate multi-shot narrative structures with simultaneous multi-entity scheduling and cut/continuation transitions.
- **vs. MovieBench / VideoMemory**: MovieBench evaluates movie-level generation but lacks explicit per-shot scheduling and fidelity gating; VideoMemory isolates a single entity type per test case under an ablation protocol, whereas EntityBench evaluates concurrent characters, props, and locations across up to 50 shots.
- **vs. StoryMem / HoloCine**: HoloCine processes all shots jointly in a single denoising pass (excelling at per-frame polish but losing entity persistence over distance), while StoryMem retrieves whole-frame historical keyframes. EntityMem demonstrates that decoupling entities into persistent, verified memory banks yields superior character identity retention across extended sequences.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering multi-entity scheduling benchmark paired with a rigorous fidelity-gated three-pillar evaluation framework.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Exhaustive 2,491-shot evaluation across 51 metrics, complete with paired effect-size analyses and human-judge correlation validation ($\kappa = 0.94$).
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear formalization, thorough linguistic and structural profiling, and detailed architectural documentation.
- Value: ⭐⭐⭐⭐⭐ Provides a vital diagnostic benchmark and roadmap for transforming multi-shot video generation from short-clip synthesis into coherent, long-form narrative media.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] OctWorld: Long-Range World-Consistent Video Generation with Octree-based 3D Mapping](https://en.papernotes.org/ECCV2026/video_generation/octworld_long-range_world-consistent_video_generation_with_octree-based_3d_mappi/)
- [\[CVPR 2026\] HoloCine: Holistic Generation of Cinematic Multi-Shot Long Video Narratives](../../CVPR2026/video_generation/holocine_holistic_generation_of_cinematic_multi-shot_long_video_narratives.md)
- [\[ECCV 2026\] MSEditor: Toward Consistent Multi-Shot Video Editing](https://en.papernotes.org/ECCV2026/video_generation/mseditor_toward_consistent_multi-shot_video_editing/)
- [\[NeurIPS 2026\] MEV: A Multi-Event Video Dataset for Long-Take Generation](https://en.papernotes.org/NeurIPS2026/video_generation/mev_a_multi_event_video_dataset_for_long_take_generation/)
- [\[NeurIPS 2026\] CausalCine: Real-Time Autoregressive Generation for Multi-Shot Video Narratives](causalcine_real_time_autoregressive_generation_for_multi_shot_video_narratives.md)

</div>

<!-- RELATED:END -->
