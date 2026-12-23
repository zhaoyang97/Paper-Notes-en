---
title: >-
  [Paper Note] USDCraft: Geometrically Grounded Programmatic Modeling of Articulated 3D Assets for Simulation
description: >-
  [ICLR 2027][3D Reconstruction & Rendering][Articulated 3D Asset Reconstruction] USDCraft formulates articulated 3D asset reconstruction as geometrically grounded programmatic modeling with pretrained LLMs, achieving leading part and joint recovery and strong real-to-sim-to-real manipulation transfer.
tags:
  - ICLR 2027
  - 3D Reconstruction & Rendering
  - Articulated 3D Asset Reconstruction
  - Programmatic Modeling
  - Physics Simulation
  - Real-to-Sim-to-Real
date: 2026-12-19
content_hash: c8c19fa8ec863251
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_reconstruction/usdcraft_geometrically_grounded_programmatic_modeling_of_articulated_3d_assets_f/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_reconstruction/usdcraft_geometrically_grounded_programmatic_modeling_of_articulated_3d_assets_f/) for clean math rendering, diagrams, and cross-venue search.

# USDCraft: Geometrically Grounded Programmatic Modeling of Articulated 3D Assets for Simulation

**Conference**: ICLR 2027  
**arXiv**: [2610.11322](https://arxiv.org/abs/2610.11322)  
**OpenReview**: [https://openreview.net/forum?id=Pul541M80q](https://openreview.net/forum?id=Pul541M80q)  
**Area**: 3D Reconstruction & Rendering  
**Keywords**: articulated 3D asset reconstruction, programmatic modeling, geometric grounding, physics simulation, real-to-sim-to-real  
**Web**: [https://en.papernotes.org/ICLR2027/3d_reconstruction/usdcraft_geometrically_grounded_programmatic_modeling_of_articulated_3d_assets_f/](https://en.papernotes.org/ICLR2027/3d_reconstruction/usdcraft_geometrically_grounded_programmatic_modeling_of_articulated_3d_assets_f/)  

## TL;DR
USDCraft formulates articulated 3D asset reconstruction as programmatic modeling grounded in partial geometric evidence, enabling an off-the-shelf LLM to write and iteratively revise executable Isaac Sim USD asset programs through axial geometric text encoding, iterative geometric rechecking, and visual feedback, achieving leading part and joint recovery on USDCraft-bench and Lightwheel while sharply reducing real-to-sim-to-real manipulation transfer drops.

## Background & Motivation
Robot manipulation learning increasingly depends on collecting demonstrations and training policies in physics simulators, which requires interactive everyday objects with accurate geometry, functional articulation, and explicit physical parameters. Existing articulated asset pipelines fall into two main families. Mesh-based discriminative or 3D feature methods (such as Particulate, Instruct-Particulate, SIMART, and ArtLLM) partition an input static mesh into rigid parts and regress joint axes and connectivity. Agentic programmatic methods (such as Articraft and Procedura) instead leverage the broad object knowledge of LLMs to write asset programs from scratch across diverse categories.

Both families hit clear bottlenecks in real-to-sim deployment. Mesh segmentation methods can only split existing surfaces: when mobile scans or AI-generated meshes suffer from holes, missing interiors, or fused components, partitioning neither separates merged parts nor reconstructs unobserved cavities and handles, and task-specific training limits generalization to out-of-distribution categories or mechanisms. Programmatic agents can freely synthesize missing parts across categories, but without metric measurements of the target physical object, their generated dimensions, opening locations, and joint anchors drift from the real instance; even when the asset animates cleanly in simulation, policies trained on it fail to transfer to the physical object.

USDCraft bridges these two lines by pairing the structural flexibility of programmatic rebuilding with metric geometric constraints from the source mesh, without training any 3D-specific model. **Core idea: formulate articulated 3D asset reconstruction as programmatic modeling grounded in partial geometric evidence, where a single pretrained LLM authors, compiles, and revises PhysX-ready USD programs using source geometry analysis that separates observed surfaces from unknown space, iterative geometric rechecking in the same metric grid, and multi-pose visual feedback.**

## Method

### Overall Architecture
In reconstruction mode, USDCraft takes a single static source mesh (stripped of part labels and joint metadata), a reference image, and an optional text prompt, and outputs an editable Python program (`model.py`) that compiles into simulation-ready USD assets (supporting PhysX and Newton) and URDF descriptions with rigid parts, joints, collision geometry, and physical parameters. Generation mode is the special case without a source mesh: it skips the mesh-analysis tools and conditions the same program representation on text or image inputs. A single pretrained LLM serves as the modeling agent within one session, deciding tool order autonomously: it forms a part plan from the reference image, extracts metric anchors via source geometry analysis, writes and compiles an initial program, and iteratively repairs errors using iterative geometric rechecking and visual feedback until the compiled USD asset loads directly into Isaac Sim without manual adjustment.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Source Mesh + Reference Image<br/>(no mesh in generation mode)"] --> B["Source Geometry Analysis<br/>Axial slice encoding + on-demand inspection"]
    B --> C["Programmatic Asset Representation<br/>CadQuery / SDF + native PhysX parameters"]
    C --> D["Compile & Export<br/>USD / URDF candidate asset"]
    D --> E["Iterative Geometric Rechecking<br/>Coverage/discrepancy sets + shift/profile split"]
    D --> F["Visual Feedback<br/>Material/part-color multi-view & posed renders"]
    E -->|locate missing or shifted parts| C
    F -->|catch missing parts & clearances| C
    D -->|checks passed| G["Simulation-Ready Articulated USD Asset<br/>(direct load in Isaac Sim)"]
```

### Key Designs

**1. Source Geometry Analysis: Making metric 3D meshes readable to LLMs while distinguishing observed surfaces from unknown space**

Pretrained LLMs cannot directly ingest raw meshes, rendered images discard metric scale and occlude interiors, and raw vertex lists exceed context limits. USDCraft addresses this with a two-tier representation combining global axial geometry encoding and on-demand local mesh inspection. In a shared metric Z-up coordinate frame, the system samples source surface support via three-axis ray intersections plus mesh vertices and triangle centroids on a fine grid of 192 cells along the longest extent. It extracts local metric summaries of bounds, protrusions, openings, and interior fittings, and serializes the support as an ordered stack of XY slices along Z (at the finest of 32, 24, or 16 cells that fits the text budget, deduplicating repeated slices).

Crucially, every grid cell outside the sampled surface set is marked as `unknown` rather than empty or solid. For incomplete scans, a hole does not prove free space and a closed shell does not imply a solid interior; preserving unobserved cells as unknown leaves the agent free to complete inner walls, cavities, and image-supported parts. Whenever the coarse slice stack is ambiguous, the agent invokes targeted inspection tools to render custom source views and query local bounds, point distributions, and surface orientations, obtaining millimeter-level anchors for handles, rails, and hinges without 3D fine-tuning.

**2. Programmatic Asset Representation: Unifying geometry, appearance, and native PhysX physics in locally editable code**

Representing an asset as an executable Python script (`model.py`) exposes every part dimension, joint origin, axis, limit, and physical parameter directly in code, allowing later diagnostics to trigger targeted local edits instead of full regeneration, while also enabling creation of parts absent from the scan. The authoring toolkit combines parametric solid modeling via CadQuery for dimension-critical mechanical components with analytic-primitive signed distance field (SDF) modeling (supporting Boolean and smooth-blend operations meshed at compile time) for organic forms and smooth transitions.

Appearance and physics live in the same script. Appearance uses PBR materials, UV-mapped textures, procedural textures (such as wood grain and fabric), and surface decals. Physical properties are authored directly as native NVIDIA PhysX parameters—masses, contact friction, joint limits, static/dynamic dry friction, viscous damping, and drives—eliminating lossy conversion from generic predictions. Guided by authoring rules distilled from Isaac Sim failure tests (such as keeping hand-operated mechanisms passive and verifying motion clearances across normal-use poses), compilation automatically derives collision geometry and exports USD assets ready for Isaac Sim.

**3. Iterative Geometric Rechecking: Same-grid discrepancy attribution and shift-versus-profile decomposition**

Initial programs inevitably introduce sizing, placement, or omission errors. At revision step $t$, USDCraft re-encodes the compiled candidate in its reference pose onto the exact source voxel grid. With $S_M$ denoting sampled source surface cells and $S_t$ denoting candidate surface cells, the system computes source coverage and two asymmetric discrepancy sets:

$$r_t = \frac{|S_M \cap S_t|}{|S_M|}, \qquad \mathcal{D}_t^- = S_M \setminus S_t, \qquad \mathcal{D}_t^+ = S_t \setminus S_M$$

These two sets play distinct roles. Cells in $\mathcal{D}_t^-$ represent observed source surface missed by the candidate and act as direct error signals requiring repair. Cells in $\mathcal{D}_t^+$ fall inside unknown source space: they may be spurious geometry, or they may be justified completions such as inner walls or unobserved parts supported by the reference image. Rather than penalizing both uniformly, the agent resolves $\mathcal{D}_t^+$ using visual evidence and object function.

Voxel coverage alone cannot distinguish a misplaced part from a misshaped part, yet the two require different code edits. USDCraft therefore adds six axis-aligned first-surface maps and local depth residual decomposition along any chosen viewing direction. Over the shared 2D projection domain $\Omega$ observed in both source and candidate, the depth residual $\delta(u) = d_t(u) - d_M(u)$ is split into a median front-back shift $b$ and a 90th-percentile residual profile error $e_{\text{profile}}$:

$$b = \operatorname{median}_{u \in \Omega} \delta(u), \qquad e_{\text{profile}} = Q_{0.9}\!\left(\{|\delta(u) - b| : u \in \Omega\}\right)$$

When $b$ is small while $e_{\text{profile}}$ is large (as in the paper's handle example with $b = 0.64\text{ mm}$ and $e_{\text{profile}} = 3.41\text{ mm}$), the agent edits the part's cross-sectional profile rather than its placement; conversely, a large $b$ with small $e_{\text{profile}}$ points directly to a coordinate translation.

**4. Visual Feedback: Multi-pose inspection of completeness, appearance, and motion clearance**

Geometric rechecking only compares static reference surfaces and cannot assess whether an asset looks coherent or articulates without collision. Visual feedback renders the compiled candidate from agent-chosen viewpoints at default or specified joint configurations, producing both PBR material renders and per-part color-coded renders. Comparing these views against the reference image or text request reveals missing components, implausible assemblies, appearance mismatches, and clearance collisions that only emerge during motion. In mesh-free generation mode, visual feedback serves as the primary corrective loop.

### A Worked Example
Consider the iPhone LiDAR-scanned toaster from Appendix G.6 used in the real-to-sim-to-real experiments, whose metric bounding box measures $0.1435 \times 0.2527 \times 0.1682\text{ m}$. Source geometry analysis samples the scan on a $112 \times 192 \times 128$ fine grid ($1.3\text{ mm}$ pitch) and serializes a $20 \times 32 \times 24$ axial slice stack along Z: lower slices outline the outer shell, upper slices expose the two toast-slot rims, and all unobserved interiors are marked `.` (unknown). Guided by the reference image, the agent plans the shell, sliding lever, and rotary switch, writes `model.py` using CadQuery/SDF primitives, and compiles a candidate. Iterative geometric rechecking then inspects the lever and body: a large depth shift $b$ triggers a placement fix while a large $e_{\text{profile}}$ triggers a profile edit. Finally, visual feedback renders the pressed lever and rotated switch across views to confirm collision-free motion before exporting the PhysX-configured USD asset for Isaac Sim demonstration collection.

## Key Experimental Results

### Main Results
Experiments evaluate geometric reconstruction and articulation recovery on **USDCraft-bench** (60 agent-generated assets plus 40 Hunyuan3D 2.1 and real-scan objects across 48 categories) and **Lightwheel** (243 human-modeled articulated objects across 14 categories). Metrics include matched-part F1, static and fully articulated gIoU, mIoU, part Chamfer distance (PC), whole-object Chamfer distance (OC), joint-axis angular error (AE in degrees), and revolute axis location error (LE).

Table 1: Reconstruction results on USDCraft-bench (USDCraft–Astra reports 3-run means; ArtLLM† evaluates only the 72/100 cases without P3-SAM failure):

| Method | F1(%) ↑ | Static gIoU ↑ | Static PC ↓ | Static mIoU ↑ | Artic. gIoU ↑ | Artic. PC ↓ | OC ↓ | AE(°) ↓ | LE ↓ |
|---|---|---|---|---|---|---|---|---|---|
| ArtLLM† | 19.337 | 0.194 | 0.136 | 0.390 | 0.189 | 0.373 | 0.043 | 61.156 | 0.366 |
| SIMART | 35.957 | 0.282 | 0.124 | 0.483 | 0.273 | 0.216 | 0.020 | 46.656 | 0.262 |
| Particulate | 33.366 | 0.300 | 0.127 | 0.499 | 0.289 | 0.212 | 0.021 | 48.280 | 0.244 |
| Articraft–Astra | 64.041 | 0.204 | 0.098 | 0.422 | 0.196 | 0.173 | 0.019 | 15.106 | 0.092 |
| USDCraft–Sol | 79.835 | 0.586 | 0.062 | 0.699 | 0.568 | 0.118 | 0.014 | 9.155 | 0.068 |
| **USDCraft–Astra** | **84.830** | **0.694** | **0.052** | **0.784** | **0.670** | **0.093** | **0.010** | **6.833** | **0.044** |

Table 2: Cross-paradigm reconstruction results on Lightwheel (+G appends shared plain-text articulation conventions for all 14 categories without category labels or instance annotations):

| Method | Input | F1(%) ↑ | Static gIoU ↑ | Static PC ↓ | Static mIoU ↑ | Artic. gIoU ↑ | Artic. PC ↓ | OC ↓ | AE(°) ↓ | LE ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| PhysX-Anything | Image | 19.700 | -0.458 | 0.247 | 0.093 | -0.459 | 0.334 | 0.064 | 38.800 | 0.123 |
| URDF-Anything+ | Image | 35.700 | -0.133 | 0.259 | 0.260 | -0.138 | 0.305 | 0.033 | 50.400 | 0.128 |
| Particulate | Mesh | 65.500 | 0.332 | 0.168 | 0.576 | 0.305 | 0.208 | 0.009 | 20.900 | 0.040 |
| Instruct-Particulate (Dataset) | Mesh | 83.400 | 0.583 | 0.091 | **0.724** | 0.542 | 0.108 | **0.004** | 13.900 | 0.018 |
| Articraft–Astra‡ | Image | 67.037 | -0.091 | 0.109 | 0.264 | -0.097 | 0.141 | 0.012 | 7.657 | 0.042 |
| USDCraft–Astra | Image+Mesh | 86.983 | 0.590 | 0.050 | 0.683 | 0.555 | 0.088 | 0.011 | 10.151 | **0.009** |
| **USDCraft–Astra +G** | Image+Mesh | **89.765** | **0.631** | **0.047** | 0.708 | **0.595** | **0.088** | 0.010 | **4.463** | 0.010 |

Table 3: Real-to-sim-to-real manipulation success rates (%, UR7e robot with Diffusion Policy, 20 simulation and 20 real trials per task):

| Asset Method | Input | Open Drawer (Sim / Real) | Press Toast Lever (Sim / Real) | Turn On Toaster (Sim / Real) |
|---|---|---|---|---|
| Articraft–Sol | Image | 90% / 20% (↓70) | 90% / 10% (↓80) | 80% / 20% (↓60) |
| Particulate | Mesh | 0% / 0% | 50% / 10% (↓40) | 0% / 0% |
| Mini Workflow–Astra | Image+Mesh | 100% / 0% (↓100) | 90% / 60% (↓30) | 85% / 70% (↓15) |
| USDCraft–Sol | Image+Mesh | 95% / 85% (↓10) | 80% / 75% (↓5) | 85% / 80% (↓5) |
| **USDCraft–Astra** | Image+Mesh | **100% / 90% (↓10)** | **90% / 85% (↓5)** | **85% / 85% (↓0)** |

### Ablation Study
Independent component removals (Table 7) and cumulative additions from Mini Workflow (Table 6) on USDCraft-bench using Astra/low:

| Config | F1(%) ↑ | Static gIoU ↑ | Static mIoU ↑ | Artic. gIoU ↑ | AE(°) ↓ | LE ↓ | Note |
|---|---|---|---|---|---|---|---|
| **USDCraft (full model)** | **84.830** | **0.694** | 0.784 | 0.670 | **6.833** | **0.044** | full model |
| w/o Source geometry analysis | 81.975 | 0.616 | 0.717 | 0.596 | 10.226 | 0.064 | largest drop; lacks initial metric planning anchors |
| w/o Iterative rechecking | 82.936 | 0.676 | 0.769 | 0.652 | 7.748 | 0.054 | degrades geometric overlap and joint placement |
| w/o Visual feedback | 83.589 | 0.694 | **0.785** | **0.673** | 7.565 | 0.046 | static geometry unchanged, but part/joint accuracy drops |
| + Independent observation agent | 82.556 | 0.664 | 0.765 | 0.640 | 7.849 | 0.055 | image-only part inventory misleads the modeling loop |
| Mini Workflow (general baseline) | 74.480 | 0.512 | 0.646 | 0.495 | 21.141 | 0.117 | lacks dedicated harness and geometric tools |

### Key Findings
- **The modeling harness matters more than the LLM backbone**: With identical image and mesh inputs, USDCraft–Sol (F1 79.835%, AE 9.155°) outperforms Mini Workflow–Astra (F1 74.480%, AE 21.141°) on all nine metrics. The harness also transfers without modification to Claude Opus 5 (F1 82.014%, LE 0.035) and Gemini 3.8 Flash (F1 80.940%).
- **Clear division of labor across modules**: Adding the authoring harness to Mini Workflow yields the largest single cumulative gain (cutting AE from 21.141° to 9.201°). In the full system, removing source geometry analysis causes the steepest degradation because later rechecking cannot supply the measurements needed for initial planning, whereas visual feedback specifically catches missing parts and implausible motion rather than static surface deviations.
- **Metric grounding governs sim-to-real policy transfer**: Image-only Articraft achieves 80%–90% simulation success yet drops 60–80 points on real hardware; Mini Workflow–Astra hits 0% real success on drawer opening due to unsafe contact from a misplaced handle. USDCraft limits the sim-to-real drop to at most 10 points across all three tasks at an average cost of ~$0.85 and 4.2 minutes per asset (Astra).
- **Strong performance in mesh-free generation**: Across 50 text-conditioned and 50 image-conditioned requests, USDCraft–Astra ranks highest on all five rubric dimensions while running fastest (5.6 min mean vs. 12.0 min for Articraft–Sol and 58.8 min for Procedura–Sol), enabling the creation of the 10,000-asset USDCraft-10k library spanning 500+ categories.

## Highlights & Insights
- **Explicitly separating observed surface from unknown space in 3D text encoding**: Instead of forcing watertight mesh completion, marking unsampled voxels as `unknown` and assigning asymmetric roles to $\mathcal{D}_t^-$ and $\mathcal{D}_t^+$ prevents scan holes from misleading the model while preserving freedom to complete unobserved interiors from visual priors.
- **Decomposing depth residuals into translation $b$ and profile error $e_{\text{profile}}$**: Aggregate metrics like IoU or Chamfer distance report error magnitude without indicating how to edit code; separating median depth shift from 90th-percentile shape residual maps directly onto "move part" versus "reshape part" program revisions.
- **Single-agent loop outperforms decoupling an observation agent**: Adding a separate image-only observation agent degrades all nine metrics, demonstrating that semantic part planning must stay tightly coupled with 3D metric inspection inside one context to prevent early misinterpretations from locking in bad geometry.
- **Authoring directly in physics-engine native parameters**: Writing PhysX static/dynamic friction, viscous damping, and passive drives directly in the asset script—backed by Isaac Sim failure-derived guidelines—eliminates fragile post-hoc parameter conversion.

## Limitations & Future Work
- **Fine lattice and wireframe structures remain difficult**: As illustrated in Appendix F (e.g., shopping-cart wire frames and racket strings), densely packed thin members exceed the local resolution of axial slices and standard parametric scripts, yielding accurate overall silhouettes but imperfect local wire spacing and connectivity.
- **Deformable dynamics are not yet validated**: Flexible members such as power cords and umbrella canopies are currently supported only through annotated attachments and rest geometry; flexible-body deformation and rigid-flexible coupling have not been validated in Isaac Sim.
- **Test-time iterative latency and cost**: Even with the fastest Astra backbone, reconstructing one asset takes ~4.2 minutes, 16.7 turns, and ~560K input tokens (and up to 27.5 minutes / $4.51 with Claude), making the pipeline unsuitable for real-time online reconstruction. On clean human-modeled meshes (Lightwheel), whole-object Chamfer distance (OC) also trails direct mesh-segmentation methods like Instruct-Particulate.
- **Future directions**: Encapsulating fine repetitive structures as higher-level parametric primitives (e.g., lattice or woven array APIs) and pairing LLM program synthesis with lightweight differentiable geometric refinement after compilation could cut iteration turns while tightening sub-millimeter surface fit.

## Related Work & Insights
- **vs Particulate / Instruct-Particulate**: Feed-forward mesh segmentation methods directly reuse input mesh triangles, yielding very low whole-object Chamfer distance on clean assets (0.004 on Lightwheel), but cannot split fused parts or synthesize missing interiors. USDCraft trades a small amount of surface exactness for structural completeness, editability, and zero-shot category generalization, proving decisive on real scans and robot transfer.
- **vs Articraft / Procedura**: Both are agentic programmatic modeling frameworks, but without source-mesh grounding their reconstructed dimensions and joint positions drift severely (60–80% real-world transfer drops). Procedura also invokes separate agent calls per part, causing runtime to balloon to 58.8 minutes, whereas USDCraft maintains a single whole-object program with geometric rechecking.
- **vs Real2Code / ArtLLM / SIMART**: These methods rely on task-specifically trained 3D or multimodal models to predict code or sparse 3D tokens, requiring new training data for novel mechanisms. USDCraft shows that a well-designed metric text interface and diagnostic feedback loop allow an off-the-shelf LLM to surpass specialized models without articulation-specific training.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Formulating imperfect-mesh reconstruction as programmatic modeling with observed/unknown encoding and shift-versus-profile rechecking is clean and well targeted to real-to-sim needs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers two benchmarks (including source-exclusion and reference-frame checks), cross-model transfer, bidirectional ablations, generation scoring, and real-robot transfer.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression, restrained and purposeful equations, and thorough appendices with slice encodings, prompts, and failure analyses.
- Value: ⭐⭐⭐⭐⭐ Bridges mobile scanning to simulation-ready Isaac Sim USD assets with minimal manual effort, offering high practical value for embodied AI and real-to-sim-to-real robotics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] RegimeVGGT: Layer-Wise Spatially Preserving Redundancy Removal for Visual Geometry Grounded Transformer](../../NeurIPS2026/3d_reconstruction/regimevggt_layer-wise_spatially_preserving_redundancy_removal_for_visual_geometr.md)
- [\[ICLR 2027\] LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)
- [\[ICLR 2027\] ReVar3R: Gauge-Aware Perturbation Uncertainty for Feed-Forward 3D Reconstruction](revar3r_gauge-aware_perturbation_uncertainty_for_feed-forward_3d_reconstruction.md)
- [\[ICLR 2027\] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting](rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting.md)
- [\[ICLR 2027\] Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction](gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s.md)

</div>

<!-- RELATED:END -->
