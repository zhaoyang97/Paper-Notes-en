---
title: >-
  [Paper Note] AssemblyWorld: Rethinking 3D Assembly with General-Purpose Agents
description: >-
  [ICLR 2027][LLM Agent][3D Assembly] Introduces AssemblyWorld, an MCP-based interactive 3D assembly environment, and AssemblyWorldBench (100 tasks across 80 objects), evaluating eight general-purpose agents without assembly-specific fine-tuning.
tags:
  - ICLR 2027
  - LLM Agent
  - 3D Part Assembly
  - General-Purpose Agents
  - Model Context Protocol
date: 2026-12-19
content_hash: 58c047452cef22d9
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/assemblyworld_rethinking_3d_assembly_with_general-purpose_agents/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/assemblyworld_rethinking_3d_assembly_with_general-purpose_agents/) for clean math rendering, diagrams, and cross-venue search.

# AssemblyWorld: Rethinking 3D Assembly with General-Purpose Agents

**Conference**: ICLR 2027  
**arXiv**: [2609.40353](https://arxiv.org/abs/2609.40353)  
**OpenReview**: [https://openreview.net/forum?id=UbWa5tcebQ](https://openreview.net/forum?id=UbWa5tcebQ)  
**Paper**: [Project Page](https://assemblyworld.github.io)  
**Area**: LLM Agent  
**Keywords**: 3D Part Assembly, General-Purpose Agents, Model Context Protocol, Interactive 3D Environment, Cross-Domain Benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/assemblyworld_rethinking_3d_assembly_with_general-purpose_agents/](https://en.papernotes.org/ICLR2027/llm_agent/assemblyworld_rethinking_3d_assembly_with_general-purpose_agents/)  

## TL;DR
This paper introduces AssemblyWorld, an MCP-based interactive 3D assembly environment, and AssemblyWorldBench (100 tasks across 80 objects), showing that the strongest pretrained general-purpose agent reaches 80.9% part accuracy but only 59.4% complete-assembly success without assembly-specific fine-tuning, while demonstrating how visual agents and specialized geometric models complement each other.

## Background & Motivation
Assembling a 3D object demands far more than recognizing part semantics or imagining what the finished product looks like: spatial understanding must be translated into exact 3D rigid transformations, because even minor alignment or orientation errors leave a chair or mechanism incomplete. Prior research has overwhelmingly relied on domain-specialized models—category-specific or instruction-guided pose predictors such as DGL, Manual-PA, Imagine, SPAFormer, and Assembler for furniture, geometry-mating models such as AssemblyDyno for industrial components, and point-cloud or mesh-correspondence models such as Jigsaw, GARF, RPF, TORA-CKA, and SARe-Gen for fracture reassembly. Each line of work is tightly bound to a narrow domain, fixed supervision regime, or direct access to raw 3D geometry.

General-purpose agents built on foundation models such as GPT and Qwen offer a complementary paradigm: through tool calls executed by a harness, an agent can inspect an environment, edit part poses, and iteratively revise mistakes from visual feedback. Yet the field lacked a unified interactive platform linking rendered 2D observations to executable 3D rigid-body edits across domains and reference regimes, leaving a central question unanswered: can pretrained general-purpose agents assemble 3D objects through visual interaction alone without assembly-specific fine-tuning? Moreover, fluent verbal descriptions often mask detached or interpenetrating parts, making strict geometric evaluation indispensable.

Drawing inspiration from execution-based benchmarks such as OSWorld, the authors unify furniture assembly, industrial component assembly, and real-world fracture reassembly under a single observation-action interface that hides mesh vertices and faces, compelling agents to infer 3D contact geometry purely from rendered views and iterative pose edits. **Core idea: build AssemblyWorld, an interactive 3D environment exposed via Model Context Protocol (MCP), and AssemblyWorldBench to benchmark pretrained general-purpose agents across domains and reference conditions under unified geometric metrics, characterizing both their iterative visual reasoning and their synergy with specialized geometric models.**

## Method

### Overall Architecture
AssemblyWorld formulates interactive 3D assembly as a closed-loop visual-tool interaction task: given a fixed set of separated rigid part meshes $\mathcal{M}=\{M_i\}_{i=1}^n$ and optional reference information $r$ (no reference, an assembled-object image, or stepwise assembly manuals), the agent determines final rigid poses $\widehat{T}_i \in \mathrm{SE}(3)$ while part geometry and relative scale remain fixed. Direct access to mesh vertices, faces, or point clouds is withheld; instead, the agent interacts via MCP tools to query anonymized part records and local bounding dimensions, move a virtual camera to capture 2D renderings, and apply single-part or group translations and rotations. Every intermediate state and final exported configuration is logged and scored by a unified geometric evaluator using global rigid registration and equivalent-part matching.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Separated Rigid Parts + Optional Reference<br/>None / Target Image / Manual"] --> B["Standardized Scene Initialization<br/>PCA Frame + Shared Scale + Random Yaw"]
    B --> C["MCP Interactive 3D Environment<br/>2D View Rendering + State Query + Pose Edits"]
    C -->|Iterative observe-edit-revise loop| C
    C --> D["Unified Geometric Evaluation<br/>Global ICP Alignment + Hungarian Matching"]
    D --> E["SCD / PA / SR Metrics &<br/>Trajectory / Failure Diagnostics"]
```

### Key Designs

**1. Standardized Scene Initialization: removing cross-dataset scale and pose priors**

Objects drawn from PartNet, IKEA-Manual, AssemblyBench, and Fantastic Breaks differ drastically in native coordinate conventions, scales, and initial layouts, which could leak assembly priors or compromise cross-system comparability. AssemblyWorld normalizes all parts of an object using a single shared scale—twice the largest vertex radius about any part's centroid—computed strictly from individual part geometry without touching ground-truth assembled poses, thereby preserving true relative part sizes.

Each part is expressed in a right-handed vertex-PCA local frame with its smallest principal axis aligned to local $+Z$, assigned an independent yaw angle sampled uniformly from $[-\pi, \pi)$, and scattered on the $XY$ plane with non-overlapping bounding boxes separated by at least $0.02$ normalized units. Crucially, these initial placements are baked directly into the mesh vertices so every initial body transform starts as the identity, part identifiers are anonymized, and seed zero fixes the exact initial scene across all evaluated agents.

**2. MCP Interactive 3D Environment: view-only geometric perception and structured rigid manipulation**

To test whether general-purpose agents can ground visual-spatial reasoning in exact numerical 3D transformations, the environment exposes 10 shared tools over Model Context Protocol (MCP) while hiding all mesh vertices and faces. On the observation side, `capture_scene` renders $1024\times 768$ views with a $38^\circ$ vertical field of view, `move_camera` orbits, zooms, and pans the camera via yaw, pitch, zoom, and lateral/vertical offsets, and structured query tools (`list_objects`, `get_object`, `get_scene`, `get_state`) return anonymized part IDs, body poses, mesh-local bounding extents, groups, and camera state.

On the manipulation side, agents call `translate_objects`, `rotate_objects` (intrinsic $X\text{-}Y\text{-}Z$ Euler angles in degrees in world or camera coordinates about a chosen pivot), `set_object_pose` (direct position and quaternion assignment), and `group_objects` / `ungroup_objects` (maintaining relative transforms across a subassembly without automatic snapping). Pose edits return only execution status, requiring the agent to actively capture new views to inspect changes and decide autonomously when to terminate.

**3. Cross-Domain AssemblyWorldBench: unifying three assembly domains and paired reference regimes**

Evaluating on a single dataset conflates domain-specific cues with general assembly competence. AssemblyWorldBench samples 20 objects from each of four sources using part-count stratification where part counts vary (Fantastic Breaks contains only two-fragment objects and is stratified by category), yielding 80 distinct objects: PartNet and IKEA-Manual cover semantic furniture assembly, AssemblyBench covers industrial assemblies with stark intra-object scale disparities (median largest-to-smallest part diagonal ratio of 4.39 vs. 1.79 on PartNet), and Fantastic Breaks covers reference-free real-world fracture reassembly.

Reference conditions match each domain while enabling controlled ablation: IKEA-Manual supplies original published IKEA manual pages, AssemblyBench supplies consistent-viewpoint stepwise rendered diagrams, Fantastic Breaks supplies no reference, and all 20 PartNet objects are evaluated twice—once without reference (NR) and once with an assembled-object image (IR)—forming 100 benchmark tasks under a shared 60-minute execution cap.

**4. Unified Geometric Evaluation and Bidirectional Refinement: measuring full-assembly precision and probing hybrid synergy**

Because agents assemble parts in free space and symmetric components (e.g., identical chair legs) are interchangeable, evaluation must be invariant to global rigid transforms and equivalent-part permutations. Each part contributes 1,000 farthest-point samples drawn from 4,096 area-weighted surface candidates, normalized so the largest part's vertex-PCA bounding-box diagonal equals one. A single global rigid registration aligns the complete prediction to the target by choosing the lowest shape Chamfer distance (SCD) across 24 proper PCA initializations and same-ID part-pose initializations, each refined by up to 100 symmetric ICP iterations without moving parts independently. Geometrically equivalent parts (pairwise rigid CD $\le 10^{-4}$) are grouped and matched via Hungarian assignment.

Given squared bidirectional Chamfer distance $d_{\mathrm{CD}}(X,Y)$ and matched part errors $e_i$, part accuracy (PA) and shape success rate (SR) are defined as:

$$\mathrm{PA}=\frac{1}{n}\sum_{i=1}^{n}\mathbf{1}[e_i\le 0.01],\qquad \mathrm{SR}=\mathbf{1}\left[\max_i e_i\le 0.01\right]$$

Overall PA and SR average the four sources equally, with the two PartNet reference conditions averaged first. Motivated by the observation that strong agents recover global structure yet leave residual translation errors, the authors further evaluate both composition orders (`Agent -> GARF` and `GARF -> Agent`) on 150 Fantastic Breaks objects under a matched anchor-aligned protocol to probe how interactive visual reasoning and specialized geometric models interact.

### A Worked Example
In an industrial AssemblyBench trajectory (perforated plate, retaining ring, and internal blade), GPT-6 Astra begins by concentrating `list_objects` and `get_object` calls to gather part dimensions and initial poses, then interleaves `move_camera`, `capture_scene`, and rigid-body edits to construct a provisional assembly. When inspecting an occluded internal fit, Astra deliberately lifts the perforated plate and retaining ring temporarily away from their target positions to inspect and realign the blade beneath them, then restores both upper parts. Across all Astra runs, this coarse-to-fine pattern appears quantitatively: median normalized translation drops from 0.573 in the first third of interaction to 0.051 in the last third, median rotation drops from $81.7^\circ$ to $44.0^\circ$, and 81.7% of edits revisit previously manipulated parts.

## Key Experimental Results

### Main Results
The paper evaluates eight general-purpose agent systems on AssemblyWorldBench (GPT-series Astra, Sol, and Terra via Codex; Claude-series Fable, Opus, and Sonnet via Claude Code; Qwen and DeepSeek via Codex with provider adapters) and compares the strongest system, GPT-6 Astra, against domain-specialized SOTA methods on larger source-level evaluation sets. (Note: Tables 1–3 in the cached arXiv text contain `nicematrix` placeholders; the tables below report only exact figures explicitly stated in the paper text and rendered tables.)

**Table 1: AssemblyWorldBench performance and resource summary across evaluated agents (compiled from §§4.2, 4.4, and Appendix C)**

| Agent System | Harness | Overall PA (%) | Overall SR (%) | PartNet IR SR (%) | Fantastic Breaks SR (%) | Mean Time (min) | Mean Calls | Note |
|--------------|---------|---------------|---------------|------------------|------------------------|----------------|------------|------|
| **GPT-6 Astra** | Codex | **80.9** | **59.4** | **40.0** | **90.0** | **5.8** | **94** | 100/100 normal exits; +25 SR from IR over NR |
| Fable | Claude Code | — | 50.0 | 25.0 | **90.0** | >5.8 | — | 100/100 normal exits; +20 SR from IR over NR |
| Opus | Claude Code | — | 44.4 | — | — | >5.8 | — | +15 SR from IR over NR |
| Sol | Codex | — | — | — | — | 8.7 | 208 | More time and calls than Astra, much lower SR |
| Qwen | Codex + adapter | — | 11.9 | — | 35.0 | — | — | 65 timeouts + 14 execution failures |
| Terra | Codex | — | 7.5 | — | — | <5.8 | — | Low resource usage but very low SR |
| DeepSeek | Codex + adapter | — | 0.0 | 0.0 | 0.0 | — | — | 17 timeouts + 34 failures; all 49 normal runs fail geometrically |

> ⚠️ Cells marked `—` correspond to `nicematrix` tables not expanded in the plain-text arXiv cache; refer to Table 1 in the original PDF.

**Table 2: GPT-6 Astra vs. specialized assembly methods on larger source-level evaluation sets**

| Dataset (Size) | Method | SCD / CD ↓ (×1000) | PA (%) ↑ | SR (%) ↑ | Note |
|----------------|--------|-------------------|----------|----------|------|
| **AssemblyBench** (280 / 279) | Manual-PA (ICCV'25) | 4.24 | 70.04 | 33.57 | Specialized manual-guided baseline |
| AssemblyBench (280) | AssemblyDyno (CVPR'26) | **3.91** | 71.21 | 34.64 | Specialized industrial assembly model |
| AssemblyBench (279) | **Astra (General Agent)** | 8.54 | **78.32** | **55.91** | Zero fine-tuning; 1 dangerous-item refusal excluded |
| **PartNet Table** (533) | **Astra (IR Image)** | 20.95 (median 0.49) | **85.35** | **63.60** | Exceeds all compared specialized methods in PA and SR |
| **PartNet Storage** (148) | **Astra (IR Image)** | 184.80 (median 0.53) | **63.87** | **20.27** | 8 failed objects contribute 99.3% of summed SCD |
| **IKEA-Manual** (Chair/Table) | **Astra (Real Manual)** | 0.9 (Full) | **93.27** | **75.44** | $\mathrm{SR}^a=100\%$ on Full and Bench/Chair/Desk |
| **Fantastic Breaks** (150) | GARF (ICCV'25) | 2.12 | 91.00 | — | Specialized fracture model; RE $10.62^\circ$ / TE 2.10 |
| Fantastic Breaks (150) | TORA-CKA (ECCV'26) | 0.26 | 97.28 | — | Specialized fracture model; RE $3.03^\circ$ / TE 0.80 |
| Fantastic Breaks (150) | SARe-Gen (arXiv'26) | **0.23** | **98.53** | — | Specialized fracture model; RE $7.78^\circ$ / TE 0.35 |
| Fantastic Breaks (150) | **Astra (No Ref, 2D Views)** | 6.98 | 91.67 | — | RE $11.45^\circ$ / TE 2.54 from 2D renders alone |

### Ablation Study
The paper analyzes hybrid composition order with a specialized geometric model (matched point samples and anchor-aligned evaluation on 150 Fantastic Breaks objects) as well as paired visual-reference gains across part-count strata on PartNet.

**Table 3: Bidirectional refinement between Astra and GARF-mini on 150 Fantastic Breaks objects (matched protocol)**

| Config | Rotation Error RE (°) ↓ | Translation Error TE (×100) ↓ | Part Accuracy PA (%) ↑ | Shape CD (×1000) ↓ | Note |
|--------|------------------------|------------------------------|-----------------------|--------------------|------|
| Agent (Astra only) | 11.45 | 2.54 | 91.67 | 6.98 | Pure 2D rendered interaction |
| GARF (rerun) | 14.78 | 5.16 | 83.67 | 8.82 | Random init + 1 init step + 20 refinement steps |
| `Agent -> GARF` | **9.34** | 4.24 | 87.00 | 6.94 | Lowers RE but raises TE; degrades PA on 29 objects |
| `GARF -> Agent` | 10.35 | **1.84** | **93.00** | **4.35** | Beats both standalone baselines on all four mean metrics |

**Table 4: Effect of reference images and part-count complexity for Astra on PartNet**

| Category / Condition | 2–5 Parts (N: PA/SR) | 6–10 Parts (N: PA/SR) | 11–20 Parts (N: PA/SR) | Overall SR Gain from IR |
|----------------------|---------------------|-----------------------|------------------------|-------------------------|
| Table / No Ref (NR) | 136: 85.80 / 79.40 | 237: 73.50 / 49.40 | 160: 55.90 / 22.50 | Baseline |
| Table / Image (IR) | 136: 93.70 / 86.80 | 237: 85.30 / 66.70 | 160: 78.30 / 39.40 | **+14.6 pp** |
| Storage / No Ref (NR) | 1: 60.00 / 0.00 | 42: 58.50 / 28.60 | 105: 46.60 / 6.70 | Baseline |
| Storage / Image (IR) | 1: 100.0 / 100.0 | 42: 69.70 / 33.30 | 105: 61.20 / 14.30 | **+7.4 pp** |

### Key Findings
- **A wide gap separates partial progress from complete assembly**: Astra achieves 80.9% overall PA but only 59.4% SR on AssemblyWorldBench (and 63.87% PA vs. 20.27% SR on image-conditioned PartNet Storage). Error categorization reveals that translation-dominated errors account for 67.4% of Astra's and 75.1% of Fable's incorrect parts—their orientations are already accurate enough to pass the threshold after centroid alignment, pinpointing fine positional seating as the core bottleneck of 2D-view interaction.
- **Strong closed-source systems far outpace evaluated open-source peers, and efficiency does not trade off against accuracy**: Astra, Fable, and Opus lead at 59.4%, 50.0%, and 44.4% SR, whereas Qwen (11.9%) and DeepSeek (0.0%) suffer heavily from execution failures, timeouts, unsupported-tool errors, and geometric failure even on normally terminated runs. Meanwhile, Astra averages 5.8 minutes and 94 tool calls, outperforming Sol (8.7 minutes, 208 calls) with fewer resources.
- **Composition order matters sharply in hybrid pipelines**: Appending an unmodified GARF refiner after the agent (`Agent -> GARF`) degrades PA from 91.67% to 87.00% due to distribution mismatch and increased translation error, whereas letting Astra visually inspect and adjust GARF predictions (`GARF -> Agent`) boosts PA to 93.00% and halves CD from 8.82 to 4.35 (improving CD on 125 of 150 objects).
- **Free-space mean SCD is dominated by rare catastrophic failures, and self-reported completion is unreliable**: On PartNet Storage (IR), just 8 of 148 objects (5.4%) account for 99.32% of summed SCD (mean 184.80 vs. median 0.53) because six retain all initial separated poses. Likewise, Astra succeeds on only 43 of 74 declared completions and Fable on 39 of 88, underscoring the need for geometry-based scoring.

## Highlights & Insights
- **View-only MCP interaction isolates genuine 3D spatial reasoning**: By withholding mesh vertices and faces, AssemblyWorld forces agents to actively select informative viewpoints, temporarily move occluding parts (such as lifting a plate and retaining ring to inspect an internal blade), and map 2D observations to numerical $\mathrm{SE}(3)$ edits—cleanly separating plausible verbal reasoning from accurate 3D execution.
- **Controlled cross-domain and paired-reference benchmarking**: Hosting furniture, industrial mechanisms, and real fractures under one interface with paired NR/IR PartNet tasks exposes stark capability stratification—only the top three systems gain +15 to +25 SR points from reference images, while weaker systems show zero or negative gains.
- **Actionable blueprint for combining general reasoning with specialized geometry**: General-purpose agents already outperform specialized baselines zero-shot on real IKEA manuals and complex industrial assemblies, while specialized point-cloud models still dominate precision fracture alignment. The strong `GARF -> Agent` result points directly toward hybrid architectures where geometric models propose precise local fits and visual agents perform global verification and correction.

## Limitations & Future Work
- **Free-space geometry only, without physical simulation**: Evaluation measures final static Chamfer distance and does not verify collision-free assembly paths, physical interpenetration, gravity stability, or mechanical fasteners.
- **Limited benchmark sample size, single-run variance, and potential pretraining exposure**: AssemblyWorldBench samples 20 objects per source, robustness tests use five objects with single runs, and hybrid refinement is validated only on two-fragment objects with a single seed; furthermore, unknown pretraining exposure to public manuals or 3D datasets precludes claims of contamination-free generalization.
- **Concrete next steps**: Incorporating physics-based collision and stability checks, training dedicated local geometric refiners explicitly adapted to agent-generated initializations for multi-part industrial objects, and enriching the MCP toolset with lightweight contact or surface-alignment primitives could substantially close the PA-to-SR precision gap.

## Related Work & Insights
- **vs Manual-PA / AssemblyDyno / Manual2Skill**: Prior instruction-guided methods rely on synthetic stepwise diagrams, graph extraction, or domain-trained pose predictors; AssemblyWorld shows that an unmodified general-purpose agent can interpret raw published IKEA manual pages and outperform these baselines on IKEA-Manual and AssemblyBench, trading millisecond forward passes for multi-minute interactive sessions.
- **vs GARF / TORA-CKA / SARe-Gen**: Specialized fracture reassembly models operate directly on 3D point clouds and achieve 97%–98.5% PA with sub-percent translation error on Fantastic Breaks; Astra reaches 91.67% PA from 2D views alone without fine-tuning, and the bidirectional study shows visual interaction can effectively correct discrete geometric mismatches in GARF outputs.
- **vs OSWorld / Thinking in Blender / VIGA**: OSWorld pioneered execution-based evaluation for computer-use agents, while Thinking in Blender and VIGA use rendered feedback for iterative 3D scene synthesis; AssemblyWorld brings execution-based geometric verification to fixed-part 3D assembly, shifting from open-ended generation to strict spatial constraint satisfaction.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First unified MCP-based visual interaction environment and cross-domain benchmark systematically evaluating pretrained general-purpose agents on 3D rigid assembly alongside bidirectional geometric refinement.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across eight closed/open agent systems, four datasets, large-scale source-level comparisons, statistical tests, trajectory/failure diagnostics, and perturbation studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined, and refreshingly candid about SCD tail dominance, single-run scope limits, and unknown pretraining exposure.
- Value: ⭐⭐⭐⭐⭐ Establishes a high-signal benchmark for 3D spatial tool-use agents and provides concrete empirical grounding for hybrid general-reasoning plus specialized-geometry systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] General Agent Evaluation](../../NeurIPS2026/llm_agent/general_agent_evaluation.md)
- [\[ACL 2025\] OS Agents: A Survey on MLLM-based Agents for General Computing Devices Use](../../ACL2025/llm_agent/os_agents_a_survey_on_mllm-based_agents_for_general_computing_devices_use.md)
- [\[NeurIPS 2025\] ShapeCraft: LLM Agents for Structured, Textured and Interactive 3D Modeling](../../NeurIPS2025/llm_agent/shapecraft_llm_agents_for_structured_textured_and_interactive_3d_modeling.md)
- [\[ICLR 2026\] SciNav: A General Agent Framework for Scientific Coding Tasks](../../ICLR2026/llm_agent/scinav_a_general_agent_framework_for_scientific_coding_tasks.md)
- [\[CVPR 2026\] VULCAN: Tool-Augmented Multi Agents for Iterative 3D Object Arrangement](../../CVPR2026/llm_agent/vulcan_tool-augmented_multi_agents_for_iterative_3d_object_arrangement.md)

</div>

<!-- RELATED:END -->
