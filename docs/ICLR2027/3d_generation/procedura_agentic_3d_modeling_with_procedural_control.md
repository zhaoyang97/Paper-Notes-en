---
title: >-
  [Paper Note] Procedura: Agentic 3D Modeling with Procedural Control
description: >-
  [ICLR 2027][3D Generation & Editing][Procedural 3D Modeling] Procedura guides a frozen LLM to author 3D objects as parametric CSG assembly programs joined by typed mates with solved placement, deterministic checks, and a decoupled vision critic, surpassing native 3D generators and prior 3D-code agents on MechBench-36 and P3D-Bench.
tags:
  - ICLR 2027
  - 3D Generation & Editing
  - Procedural 3D Modeling
  - Agentic 3D Generation
  - Constructive Solid Geometry
date: 2026-12-19
content_hash: 3a515cad06f8af45
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_generation/procedura_agentic_3d_modeling_with_procedural_control/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_generation/procedura_agentic_3d_modeling_with_procedural_control/) for clean math rendering, diagrams, and cross-venue search.

# Procedura: Agentic 3D Modeling with Procedural Control

**Conference**: ICLR 2027  
**arXiv**: [2608.26238](https://arxiv.org/abs/2608.26238)  
**OpenReview**: [https://openreview.net/forum?id=vYtczQfbP9](https://openreview.net/forum?id=vYtczQfbP9)  
**Area**: 3D Generation & Editing  
**Keywords**: Procedural 3D Modeling, Agentic 3D Generation, Constructive Solid Geometry (CSG), Typed Mates, Editable Assemblies  
**Web**: [https://en.papernotes.org/ICLR2027/3d_generation/procedura_agentic_3d_modeling_with_procedural_control/](https://en.papernotes.org/ICLR2027/3d_generation/procedura_agentic_3d_modeling_with_procedural_control/)  

## TL;DR
Procedura enables a frozen large language model (LLM) to author 3D objects as parametric constructive solid geometry (CSG) assembly programs joined by typed, machine-checkable mates—combining solved part placement, deterministic verification, and a decoupled vision critic—outperforming native 3D generators and prior 3D-code agents on MechBench-36 and P3D-Bench without any 3D training while directly outputting editable, per-part textured, and Isaac Sim–validated articulated assets.

## Background & Motivation
Machined objects such as vehicles, robots, and industrial tools populate games, physics simulators, and factory floors. Native 3D generators have made rapid progress in recovering plausible meshes from a single image, either by decoding continuous surfaces from signed distance fields or voxel grids (such as Direct3D, TRELLIS, Hunyuan3D, and UltraShape) or by emitting triangle meshes autoregressively vertex by vertex (such as PolyGen, MeshGPT, and MeshAnything). Both paradigms, however, depend on costly 3D datasets and output unstructured triangle soups. Grid-decoded surfaces remain soft and scan-like where hard-surface engineering demands crisp creases and exact planar or cylindrical faces, while autoregressive meshes hit detail ceilings imposed by token budgets. Because raw meshes carry no semantic part boundaries, decomposition must be tacked on post-hoc via segmentation models (SAMPart3D, PartField, HoloPart) that cut along surface geometry rather than functional meaning, leaving no named parameters for editing.

Representing a 3D shape as code offers a natural path to precision, part structure, and editability because a program is parametric and modular by construction. Yet when LLMs write OpenSCAD, Blender, or Three.js scripts directly, complex multi-part objects still come out toy-like and low-detail. Even recent agentic draft-execute-revise pipelines (CADDesigner, Adam CAD, ArtiCraft) frequently suffer from wrong part counts, misplaced sub-assemblies, and floating geometry. The core tension is that single-shot generation forces a model to commit every part dimension and coordinate blindly in one pass, while existing agents still ask the LLM to guess raw rigid transforms from rendered images and fit kinematic joints only after static geometry is finalized, allowing placement errors to compound as part counts grow.

Procedura approaches this problem by importing the CAD notion of a structured assembly directly into agentic code generation, decomposing blind whole-shape coding into small, topologically ordered, machine-checkable steps. **Core idea: represent a 3D object as a parametric CSG assembly program whose named parts are joined by typed mates, authored by a single frozen LLM through assembly-graph planning, mate-driven part-by-part building with closed-form placement and deterministic gates, and decoupled-critic refinement—then reuse the exact same graph for per-part PBR materials and simulator-validated articulation.**

## Method

### Overall Architecture
Given a text prompt, Procedura first synthesizes a reference image to anchor all downstream stages, then runs a single frozen deep-reasoning LLM (Gemini 3.7 Flash by default, also evaluated with GPT-5.6-sol) through three modeling stages to author an OpenSCAD CSG assembly program, followed by material assignment and kinematic articulation over the same graph. No 3D-specific training is used; compilation, transform solving, mesh inspection, and physical simulation are all deterministic.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Text Prompt → Synthesized Reference View"] --> A["Typed-Mate Assembly & One-Direction Planning<br/>Topological part list + static & kinematic mates"]
    A --> B["Mate-Driven Part-by-Part Building<br/>Dynamic context + solved placement + 3-gate stack"]
    B -->|All parts committed| C["Decoupled-Critic Gated Refinement<br/>Independent critic + 1:1 edit latch + span gate"]
    C -->|Refinement passed| D["Unified-Graph Materials & Articulation<br/>Per-part PBR library + Isaac Sim validation"]
    D --> OUT["Editable CSG Program + OBJ/MTL + OpenUSD/URDF"]
```

### Key Designs

**1. Typed-Mate Assembly & One-Direction Planning: turning blind whole-shape coding into a contract-driven topological sequence**

Single-pass 3D code generation fails on complex assemblies because nothing in the emitted script specifies how parts attach to one another. Procedura formalizes an object as a procedural assembly $A = (P, C)$, where each part $p_k$ is a named parametric OpenSCAD module and each mate $c = (i, j, \text{type}, F_i, F_j, d, \phi)$ binds a local coordinate frame $F_j$ published by the new part $p_j$ to a frame $F_i$ published by an earlier part $p_i$. The mate type comes from a closed vocabulary of 9 static mating features (`bolt-pattern`, `peg-socket`, `seat-face`, `flange`, `tab-slot`, `press-fit`, `lip-rabbet`, `snap-tab`, `key`) and 3 kinematic types (`revolute`, `prismatic`, `spherical`). Both halves of a mate derive from one shared nominal parameter $d$ plus a signed millimeter offset determined by the fit class $\phi \in \{\text{clearance}, \text{location}, \text{press}, \text{snap}\}$, ensuring that editing a dimension updates both male and female features together without breaking the joint.

During planning, a vision call decomposes the reference view into a topologically ordered list of `snake_case` modules—each annotated with a detail tier (`silhouette`, `major feature`, or `sub-feature`), relative size/pose description, and mate declarations to already-placed parts. Mirror pairs (such as left and right arms) are deliberately kept as separate modules so later edits can address each side independently. A second vision call then performs a one-direction plan review enforced in code: it may add missing parts or sharpen descriptions and mates, but is strictly forbidden from merging, deleting, renaming, or reordering existing parts. Because each planned part maps to one build call, forbidding merges prevents the reviewer from collapsing geometric detail.

**2. Mate-Driven Part-by-Part Building: closed-form placement and a three-gate deterministic verification stack**

Even with a sound plan, asking an LLM to estimate absolute 6-DoF transforms from rendered images introduces severe cumulative drift. Procedura builds the program one module per LLM call in topological order, packing three grounded sources into a dynamic context: the assembly reference (reference view, prompt, current part and mates, remaining parts), the full already-compiling accumulated program (so the model reads exact parameters and published frames rather than guessing scale), and 3D feedback rendered with distinct per-part colors from up to 12 views (6 orthographic faces and 6 isometric corners). The LLM outputs only the new part in a strict five-block format—new parameters, helper modules, part body, published frames, and placement intent—which deterministic code splices at fixed marker comments without letting the model rewrite or corrupt prior code.

Crucially, the LLM never emits assembly transforms. For a static mate aligning frame $F_j$ of the new part to frame $F_i$ of its placed partner, the rigid placement transform is solved in closed form in code:

$$T_j = F_i \cdot \Delta(\phi) \cdot F_j^{-1}$$

where $\Delta(\phi)$ is the signed fit offset along the mate axis (multi-mate parts are placed by the first mate and checked against the rest). Every spliced part must pass three deterministic gates before commit: a compile gate (feeding compiler errors back on failure), a mate gate measuring registration contact area $a(c)$ and penetration depth $\delta(c)$ on the compiled mesh, and a delta-aware connectivity gate that rejects a part only if it increases the number of visible floaters above the running baseline (so legitimate late-connecting parts are not blocked). The mate gate enforces:

$$a(c) \ge \tau_a d^2 \quad \text{and} \quad \delta(c) \le \delta_{\max}(\phi)$$

Each part receives up to three quality attempts; if exhausted, it is committed with a warning rather than dropped so the refine stage can still repair it, while uncompilable parts are skipped.

**3. Decoupled-Critic Gated Refinement: breaking self-review blind spots and eliminating floating parts**

The draft assembly is complete but may retain proportion mismatches or subtle gaps. Prior code agents typically rely on self-refinement within the same conversation, where the model inherits the exact assumptions that caused the error and often issues repeated blind edits without fresh renders. Procedura decouples the critic from the fixer: the critic is an independent, single-turn vision call (using the same frozen backbone with a separate system prompt and context) that inspects the reference view, newly rendered views, per-part color legend, current code, and a history trail of prior issues, returning a one-line summary and a `[HIGH|MED|LOW]`-prioritized issue list naming specific modules and fix directions.

Control flow is governed by a code-enforced 1:1 diagnosis-to-edit gate: each valid diagnosis sets a one-shot latch consumed by exactly one single-module edit, and diagnosis refuses to run if renders are stale relative to the program. Without this latch, an ungated variant issued 15 edits against only 2 diagnoses, whereas gating holds the ratio near 1:1. The fixer also chooses its own camera context—between 1 and 20 views from a fixed catalog—surveying broadly at first and zooming in once an issue is localized.

Finally, to catch parts that visually abut yet compile into disconnected solids, the terminal `finish(ok)` action is guarded by a span-based connectivity gate. Coincident vertices of the compiled mesh $M$ are welded and partitioned into connected components via union-find over shared edges; taking the largest-volume component as the main body $b$, any other component $c_i$ whose axis-aligned bounding-box span ratio $\rho_i = \operatorname{span}(c_i)/\operatorname{span}(M)$ meets $\tau = 0.01$ counts as a visible floater:

$$N_{\mathrm{vis}} = \bigl|\{\,i \neq b : \rho_i \ge \tau\,\}\bigr|, \qquad \textsc{gate}(M) = [N_{\mathrm{vis}} = 0]$$

Unlike volume thresholds—which miss thin detached panels with near-zero enclosed volume (in the authors' audit, a worst-case panel spanned 70% of the model while occupying only 1.9% of its volume)—the span gate directly matches visual detachment and blocks completion until $N_{\mathrm{vis}} = 0$ (while `give_up` remains ungated for intentionally separate assemblies).

**4. Unified-Graph Materials & Articulation: extending static geometry into sim-ready production assets**

Because the assembly graph already indexes every physical part and mate, Procedura completes materials and kinematics without introducing a separate representation. Material assignment runs after geometry is frozen via four one-shot vision calls with no agent loop: extracting a compact PBR material library (typically 10–25 entries with albedo, class, roughness, metalness, and wear) from the reference view, assigning one entry per named module, correcting assignments with a decoupled material critic, and splitting multi-material modules (e.g., a wheel with rubber tread, painted rim, and cast hub) into sibling color blocks while verifying that recompilation keeps triangle count within tolerance so appearance never alters geometry.

Articulation reuses the same mate network directly: static mates cluster parts into rigid links while kinematic mates define joints. Deterministic geometry analysis first extracts rotational-symmetry axes (from area-weighted covariance of surface triangles) and inter-part contact regions as concrete axis and anchor candidates. A vision call then plans the link hierarchy, joint axes, limits, and drives, exports OpenUSD and URDF files, and validates them headless in Isaac Sim across five checks: dynamic settle, per-joint actuation sweeps, rest-contact scan, wheeled mobility test, and URDF re-import. If a fault occurs, up to 8 rendered simulation frames are fed back to the planner for one refinement pass.

### A Worked Example
Consider the armed assault buggy from MechBench-36, one of the benchmark's hardest multi-part objects:
1. **Planning & Mate-Driven Build**: The planner decomposes the vehicle into named modules (roll cage, roof turret, seats, wheels, drivetrain, body panels, etc.), and the builder grows the program incrementally across 2, 10, 18, 24, and 28 core parts (reaching 41 named parts in the full textured asset), re-rendering multi-view color-coded feedback after every verified commit.
2. **Gated Refinement**: On the draft build, the decoupled critic delivers quantitative structural diagnoses—flagging that the front winch sits $1.25\times$ a tire diameter ahead of the front axle versus $0.6\text{–}0.7\times$ in the reference, and the gun receiver measures $0.19\times$ the tire diameter versus $0.30\text{–}0.35\times$. Strictly alternating one diagnosis and one module edit (including a cycle-2 `snap_floaters` call that closes sub-millimeter gaps without changing the silhouette), `[HIGH]` issues drop monotonically from $4 \to 3 \to 2$ over three cycles while the history-aware critic tracks unresolved defects such as the low rear equipment stack.
3. **Materials & Simulation**: The material stage extracts 25 PBR entries from the reference view and splits wheel modules into tire/rim sub-blocks; on the Mars rover case, the same assembly graph exports a 17-link, 16-joint OpenUSD/URDF asset that passes dynamic settling, per-joint sweeps, and nine-wheel driving in Isaac Sim.

## Key Experimental Results

### Main Results
Evaluation covers two benchmarks: **MechBench-36**, a new hard-surface benchmark of 36 complex multi-part mechanical objects (rovers, mechs, cranes, excavators, engines, landing gear), and the 203-case assembly task of **P3D-Bench**. Every method receives the exact same locked prompt and reference view, is re-rendered under one shared grey-clay rig, and is blind-scored via opaque hashes by Gemini 3.7 Flash (high-reasoning mode) along Geometry (Geo), Aesthetics (Aes, engineered-part quality), and Semantics (Sem) normalized to 0–1, alongside CLIP alignment and two mesh crease metrics: total sharp-edge length above a $60^\circ$ dihedral ($\text{Shrp}_{60}$) and the 95th-percentile dihedral angle ($\text{Dih}_{95}$).

**Table 1: Main results on MechBench-36**

| Method | Geo $\uparrow$ | Aes $\uparrow$ | Sem $\uparrow$ | Overall $\uparrow$ | CLIP $\uparrow$ | $\text{Shrp}_{60} \uparrow$ | $\text{Dih}_{95} \uparrow$ |
|--------|------|------|------|------|------|------|------|
| **Procedura (Gemini 3.7 Flash)** | **0.799** | **0.827** | 0.858 | **0.828** | **82.67** | 158.08 | 97.97 |
| Procedura (GPT-5.6-sol) | 0.756 | 0.793 | 0.843 | 0.797 | 81.76 | **185.18** | **105.28** |
| Adam CAD (GPT-5.6-sol) | 0.778 | 0.759 | **0.861** | 0.799 | 81.26 | 57.35 | 90.41 |
| ArtiCraft (GPT-5.6-sol) | 0.682 | 0.596 | 0.827 | 0.702 | 79.12 | 41.31 | 94.74 |
| CAD-Coder | 0.099 | 0.210 | 0.096 | 0.135 | 60.62 | 7.63 | 92.91 |
| cadrille | 0.086 | 0.105 | 0.083 | 0.092 | 50.65 | 19.58 | 97.18 |
| GPT-5.6-sol (Single-shot) | 0.790 | 0.735 | 0.852 | 0.792 | 80.91 | 60.39 | 89.76 |
| Gemini 3.7 Flash (Single-shot) | 0.719 | 0.722 | 0.849 | 0.763 | 80.86 | 63.54 | 91.35 |
| TRELLIS.2 (Native 3D) | 0.781 | 0.787 | **0.861** | 0.810 | 77.51 | 134.02 | 73.11 |
| UltraShape (Native 3D) | 0.731 | 0.694 | 0.818 | 0.748 | 75.04 | 8.58 | 33.06 |
| Hunyuan3D (Native 3D) | 0.685 | 0.590 | 0.815 | 0.697 | 74.62 | 6.41 | 35.12 |
| Direct3D-S2 (Native 3D) | 0.583 | 0.559 | 0.775 | 0.639 | 74.90 | 35.17 | 52.78 |

**Table 2: Assembly results on P3D-Bench (203 cases, 95% confidence intervals)**

| Method | Semantic $\uparrow$ | Geometry $\uparrow$ | Aesthetics $\uparrow$ | Judge (Overall) $\uparrow$ |
|--------|------|------|------|------|
| **Procedura (Gemini 3.7 Flash)** | **0.666** | **0.490** | **0.616** | **0.590 $\pm$ 0.009** |
| Procedura (GPT-5.6-sol) | 0.661 | 0.460 | 0.604 | 0.575 $\pm$ 0.010 |
| Gemini 3.7 Flash (Single-shot) | 0.662 | 0.458 | 0.577 | 0.566 $\pm$ 0.016 |
| GPT-5.6-sol (Single-shot) | 0.662 | 0.444 | 0.584 | 0.563 $\pm$ 0.015 |
| GPT-5.5 | 0.643 | 0.392 | 0.537 | 0.524 $\pm$ 0.012 |
| Gemini 3.1 Pro | 0.639 | 0.390 | 0.508 | 0.513 $\pm$ 0.012 |
| Opus 4.6 | 0.572 | 0.327 | 0.446 | 0.448 $\pm$ 0.016 |

### Ablation Study
Table 3 ablates the refine loop, assembly planning, and per-part 3D feedback on MechBench-36 ($n = 36$, judged in the same session as Table 1). Note that `w/o planning` and `w/o 3D feedback` are evaluated at the draft stage prior to refinement, so their deltas also include the absence of the refine loop.

| Config | Geo $\uparrow$ | Aes $\uparrow$ | Sem $\uparrow$ | Judge $\uparrow$ | CLIP $\uparrow$ | Note |
|--------|------|------|------|------|------|------|
| Procedura (full) | **0.799** | **0.827** | **0.858** | **0.828** | **82.67** | full three-stage pipeline |
| w/o refine | 0.762 | 0.793 | 0.846 | 0.800 | 81.84 | removes decoupled critic refinement (-0.028 Overall) |
| w/o planning | 0.756 | 0.775 | 0.843 | 0.791 | 82.36 | removes assembly-graph planning; largest Aes drop (-0.052) |
| w/o 3D feedback | 0.790 | 0.815 | 0.852 | 0.819 | 81.96 | removes per-part multi-view renders; drops across all metrics |

For physical articulation, **14 out of 18** articulated objects pass every Isaac Sim dynamics phase—dynamic settle, per-joint actuation sweeps ($\ge 97\%$ commanded range on position-driven joints), rest-contact scan, and URDF re-import—with **9 of those 14** also clearing all advisory asset rules; the 4 failures consist of 1 load failure and 3 non-traversing actuators.

### Key Findings
- **Assembly planning is load-bearing and decoupled refinement adds clear net gain**: Removing planning produces the largest overall drop (0.828 $\to$ 0.791) and steepest aesthetics loss (-0.052), confirming that the topological mate graph drives multi-part structural quality. Removing only the refine stage lowers Overall by 0.028 (0.828 $\to$ 0.800), isolating the clean contribution of decoupled critic diagnoses and 1:1 gated edits.
- **Sharp edge structure follows directly from CSG representation**: Procedura achieves $\text{Shrp}_{60}$ of 158.08 (Gemini) and 185.18 (GPT-5.6-sol)—2.6$\times$ to 3.1$\times$ higher than the next code-generating method—with $\text{Dih}_{95}$ at $98.0^\circ\text{–}105.3^\circ$. Native 3D generators sit at $33^\circ\text{–}73^\circ$ because regressed continuous surfaces round off bolts, vents, and panel seams into one smooth skin.
- **Paired gains over single-shot backbones depend on base model behavior**: Paired per object on MechBench-36, Procedura significantly improves Gemini 3.7 Flash on aesthetics ($+0.105$, 20 wins vs. 7 losses, sign test $p = 0.019$) and CLIP ($+1.80$, $p = 0.011$), whereas GPT-5.6-sol shows a non-significant aesthetics gain ($+0.059$, 15 wins vs. 11 losses, $p = 0.56$). On P3D-Bench, frontier single-shot calls (0.566 / 0.563) already beat the best published entry (0.524), while Procedura solves all 203 cases and achieves its largest lead on Geometry (0.490 vs. 0.458 / 0.392).
- **Domain-tuned single-body CAD coders collapse on assemblies**: CAD-Coder (0.135) and cadrille (0.092) fail to compile meshes on 11 and 5 MechBench-36 cases respectively, illustrating that models trained on single sketch-extrude sequences cannot express multi-part mechanical assemblies.

## Highlights & Insights
- **Closed-form coordinate solving instead of LLM transform guessing**: Separating semantic part/interface authoring (LLM) from rigid placement solving ($T_j = F_i \cdot \Delta(\phi) \cdot F_j^{-1}$ in deterministic code) eliminates the single biggest source of spatial drift in multi-part 3D code generation. This division of labor—declarative interfaces from the LLM, exact geometric satisfaction from a solver—transfers directly to robotic scene layout, architectural BIM generation, and PCB/mechanical packaging.
- **Code-enforced workflow invariants over prompt-only discipline**: One-direction plan review forbidding merges, a 1:1 diagnosis-to-edit latch preventing blind edits off stale renders, and a span-based connectivity gate catching thin floating panels all enforce correctness through lightweight deterministic state machines rather than hoping prompts are obeyed.
- **One assembly graph unifying geometry, appearance, and physics**: Rather than stitching together disjoint modeling, segmentation, texturing, and rigging pipelines, Procedura makes a single typed-mate CSG program serve simultaneously as the part tree, PBR material map, and kinematic graph, sharply reducing friction toward simulation-ready assets.

## Limitations & Future Work
- **Vision-only feedback leaves occluded interiors invisible**: Because the agent inspects progress solely through rendered RGB views, occluded cavities and fine internal contacts can hide from every camera; adding depth maps, cross-sections, or direct mesh-query tools would close this blind spot.
- **CSG favors hard-surface geometry over organic forms**: Analytic planes, cylinders, and Boolean operations excel on vehicles, robots, and machinery, but express organic or freeform sculpted surfaces less naturally than neural fields; hybrid CSG–implicit representations are a promising next step.
- **Rigid-only mate vocabulary and evaluation caveats**: The 9+3 mate vocabulary covers rigid connections only and cannot verify a mate the planner failed to declare. In addition, linear 1:1 refinement can hit cycle budgets before full convergence (as in Figure 11), and primary quality scores rely on a single VLM judge family (Gemini 3.7 Flash, albeit hash-blinded); adding cross-family judges or human engineering evaluation would further strengthen external validity.

## Related Work & Insights
- **vs Native 3D Generators (TRELLIS.2 / Hunyuan3D / Direct3D-S2 / UltraShape)**: Native models leverage large-scale 3D diffusion or structured latents to reconstruct smooth silhouettes directly from images, excelling on organic shapes but producing soft edges with no part boundaries or editable parameters. Procedura requires zero 3D training, wins on hard-surface geometry and sharp-edge fidelity, and outputs editable programs, though it is less suited to freeform organic assets.
- **vs Prior 3D-Code Agents (Adam CAD / ArtiCraft / CADDesigner)**: Prior agents wrap LLMs in draft-execute-revise loops that estimate raw transforms visually, self-critique within the same session, and fit joints after geometry is finished. Procedura prevents drift via closed-form mate solving, avoids self-review bias via a decoupled 1:1 gated critic, and enforces mesh connectivity and Isaac Sim physics validation end to end.
- **vs Domain-Tuned CAD Sequence Models (CAD-Coder / cadrille / DeepCAD)**: Fine-tuned CAD generators emit sequential sketch-extrude commands for single solid parts, which breaks down on complex multi-part assemblies. Procedura shows that pairing a frozen general-purpose reasoning LLM with an assembly graph and deterministic geometric verification scales far better to intricate mechanical objects.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Cleanly imports CAD typed mates, closed-form placement solving, and decoupled 1:1 gated visual critique into a frozen-LLM 3D modeling agent.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Evaluates across both a new hard-surface benchmark and P3D-Bench with blind judging, crease metrics, ablations, and Isaac Sim validation, though two ablations bundle draft-stage and missing-refine effects and evaluation relies on one VLM judge family.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, coherent method exposition, concrete refinement traces, and candid discussion of limitations.
- Value: ⭐⭐⭐⭐⭐ Establishes a high-leverage, zero-3D-training blueprint for editable, simulation-ready 3D asset generation with strong engineering reusability.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2027\] TraceCAD: Trace-Guided Repair for Agentic CAD Generation](../../AAAI2027/3d_generation/tracecad_trace-guided_repair_for_agentic_cad_generation.md)
- [\[ICLR 2027\] GAE: Learning a Geometry-Native Latent Space for 3D-Consistent World Generation](gae_learning_a_geometry-native_latent_space_for_3d-consistent_world_generation.md)
- [\[NeurIPS 2026\] MoCA: Mixture-of-Components Attention for Scalable Compositional 3D Generation](../../NeurIPS2026/3d_generation/moca_mixture-of-components_attention_for_scalable_compositional_3d_generation.md)
- [\[ICLR 2027\] CADBench: A Multimodal Benchmark for AI-Assisted CAD Program Generation](cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation.md)
- [\[ICLR 2027\] WorldSculpt: Generating Compositional Worlds from Grounded Videos](worldsculpt_generating_compositional_worlds_from_grounded_videos.md)

</div>

<!-- RELATED:END -->
