---
title: >-
  [Paper Note] Agent2Figure: Evidence-Grounded Scientific Figure Generation via Geometry Compilation to Editable Vectors
description: >-
  [AAAI 2027][Multimodal VLM][Scientific Method Figures] Agent2Figure compiles evidence-grounded specifications into editable vectors, scoring 63.9 overall versus 57.4 for PaperBanana under the same judging protocol.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Scientific method figures
  - Evidence grounding
  - Geometry compilation
content_hash: 8ab352992b6378ae
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/image_generation/agent2figure_evidence-grounded_scientific_figure_generation_via_geometry_compila/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/image_generation/agent2figure_evidence-grounded_scientific_figure_generation_via_geometry_compila/) for clean math rendering, diagrams, and cross-venue search.

# Agent2Figure: Evidence-Grounded Scientific Figure Generation via Geometry Compilation to Editable Vectors

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.02439](https://arxiv.org/abs/2612.02439)  
**Paper**: [Project page](https://enderfga.cn/Agent2Figure)  
**Code**: [https://github.com/Enderfga/Agent2Figure](https://github.com/Enderfga/Agent2Figure)  
**Area**: Image Generation  
**Keywords**: scientific method figures, evidence grounding, geometry compilation, editable vector graphics  
**Web**: [https://en.papernotes.org/AAAI2027/image_generation/agent2figure_evidence-grounded_scientific_figure_generation_via_geometry_compila/](https://en.papernotes.org/AAAI2027/image_generation/agent2figure_evidence-grounded_scientific_figure_generation_via_geometry_compila/)  

## TL;DR

Agent2Figure uses a language model to write a coordinate-free figure specification grounded in paper evidence, then compiles and repairs the specification to produce editable vector method figures; on PaperBananaBench it scores 63.9 overall versus 57.4 for PaperBanana under the same judging protocol.

## Background & Motivation

A scientific method figure must show not only what the modules are but also how they are nested, where information flows, and what happens in what order. Systems such as PaperBanana leave final layout to an image generation model, which may produce an attractive figure but makes misconnected arrows or distorted labels hard to fix in the raster output. Methods such as AutomaTikZ generate editable graphics programs but generally still ask the model to specify absolute positions, sizes, and connector endpoints. Editability does not mean that layout constraints are satisfied.

The two kinds of errors call for different checks. A box's position cannot tell us whether its label accurately summarizes the paper; a model's visual impression is likewise a poor basis for deciding whether two modules are aligned or whether an arrow actually meets a boundary. When both decisions are encoded directly in coordinate-heavy code, changing a single label may entail updates to box width, inter-group spacing, and routing. A semantic error can also be hard to trace back to its source.

**Core Idea**: Let the model choose what to draw and retain the supporting paper evidence; let a deterministic compiler handle placement and routing, and fix problems by updating and recompiling the specification.

## Method

### Overall Architecture

The system takes the paper body, a target caption, and optional tables and reusable assets. Evidence-Grounded Planning produces FigureSpec with source pointers, Deterministic Geometry Compilation turns it into structured SVG, and Dual-Channel Verification and Refinement uses the candidate figure or constraint conflicts to revise FigureSpec rather than editing the rendered artifact. The system delivers an element-wise editable SVG and a PDF for typesetting. This is an inference pipeline, not model training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Paper text and caption<br/>optional tables and assets"] --> B["Evidence-Grounded Planning"]
    B -->|FigureSpec| C["Deterministic Geometry Compilation"]
    C -->|candidate or constraint conflict| D["Dual-Channel Verification<br/>and Refinement"]
    D -->|validate patch and recompile| C
    D -->|pass or budget exhausted| E["SVG and PDF<br/>or failure report"]
```

### Key Designs

**1. Evidence-Grounded Planning: decide what the figure should say**

The system first indexes body sentences, captions, equations, and table entries as citable evidence units. The planner retrieves evidence relevant to the target caption, distills the main claim, organizes an element–relation graph, and instantiates FigureSpec. The figure therefore need not cover the entire paper. The specification separately records panels, typed visual elements, semantic relations, spatial groups, semantic style roles, design constraints, and verification requirements. Design rules provide composition templates and visual encoding priors. The specification can request that modules share a row without deciding where that row goes.

Non-decorative objects carry source pointers or a missing-evidence marker: explicit support comes from one evidence unit; derived support draws on several; missing support means no valid source is available. Provenance does not ensure semantic correctness, but a reviewer can check whether a box restates the paper, brings together material from several places, or lacks a clear basis, without inferring the planner's intent from the rendering.

**2. Deterministic Geometry Compilation: solve rather than predict coordinates**

The compiler instantiates primitives by type, measures text deterministically to inform object sizes, and recursively processes panels and their children along the container tree. Row, column, grid, and nesting declarations become constraints. Hard constraints govern canvas containment, minimum padding, legal nesting, readable size, and unintended overlap. Soft objectives favor compactness, balanced whitespace, and reasonable aspect ratios within the feasible region. Declared sibling order turns non-overlap into linear separation along the appropriate axis; horizontal rows allow a 0.5 px difference in center height and require spacing close to the target. Kiwisolver implements the Cassowary solver. If hard constraints are infeasible, no figure is rendered in that round; a deletion filter extracts a minimal conflict set that explains the failure.

After placement, the compiler chooses boundary ports using information-flow direction and relative position. Dijkstra routes along an orthogonal grid around non-target objects: obstacle boxes are inflated by 10 px, and the cost is path length plus 60 units per bend. This way, arrows do not have to rely on the model guessing an endpoint on a box boundary. The renderer writes a semantically layered SVG DOM with stable identifiers and retains specification identifiers and source pointers on non-decorative nodes. The same specification yields the same geometry when fonts, assets, and compiler settings are fixed. Annotations and imported assets can be anchored, but they lie outside the overlap and routing constraints, so the guarantees do not apply to the entire figure.

**3. Dual-Channel Verification and Refinement: turn diagnostics into recompilable edits**

The geometry checker reads the layout and SVG to locate overflow, overlap, and alignment deviations. A vision-language model (VLM) sees the candidate, specification, and original input together to assess coverage of the caption's intent, relation correctness, hierarchy, and readability. Visual review starts a fresh session each round to avoid carrying over earlier judgments. If compilation fails, only constraint conflict diagnostics are available; the reviewer has no rendered figure to inspect.

The patch generator uses diagnostics to add or remove elements, correct labels, adjust grouping or connector preferences, or change the composition template. The patch is validated against the specification and evidence before the compiler solves placement again. A longer label need not force manual edits to all nearby modules and connectors in the SVG. The system returns immediately when there are no hard violations and visual review passes. If the round budget is exhausted without meeting both conditions, it returns the highest-reviewed candidate that passed hard checks, with unresolved diagnostics, or reports compilation failure if no such candidate exists.

### A Worked Example

In Figure 1's two-stream multimodal Transformer, the reader sees vision and text encoding paths and their fusion. The compiler sees row groups, bounding boxes, anchors, and source pointers. The same specification produces the reader-facing figure and exposes the information needed to verify constraints, without recovering each box from pixels.

To illustrate a possible repair, suppose the fusion label is wrong even though the paper supports that element. The visual reviewer could request a FigureSpec label correction. Recompilation would use the remeasured bounding box and compute connectors from its boundary ports. This is a hypothetical illustration of the repair mechanism using Figure 1, not a run trace reported in the paper.

## Key Experimental Results

### Main Results

The PaperBananaBench method-figure test split contains 292 public samples; the author figures are used only for evaluation. An external Gemini-2.5-Pro judge scores the same-protocol block of Table 2, whereas the generation system uses Claude Opus 4.8. Each pair is judged in both left–right orders; agreements are retained and disagreements count as ties. Wins, ties, and losses score 100, 50, and 0, averaged over samples. The author figure's 50.0 is a property of the scale. Overall is a fifth, independent judgment, not the mean of the other four.

| Metric (higher is better) | Author reference | PaperBanana | Agent2Figure | Difference (points) |
|---|---:|---:|---:|---:|
| Faithfulness | 50.0 | 42.3 | 47.6 | +5.3 |
| Conciseness | 50.0 | 72.3 | 61.5 | −10.8 |
| Readability | 50.0 | 52.9 | 54.3 | +1.4 |
| Aesthetics | 50.0 | 66.8 | 75.2 | +8.4 |
| Overall | 50.0 | 57.4 | 63.9 | +6.5 |

Across 292 PaperBananaBench samples under the same judging protocol, Agent2Figure scores 63.9 overall versus 57.4 for PaperBanana, but its faithfulness score of 47.6 remains below the author reference's conventional 50.0.

Table 2 also includes the original benchmark block judged with Gemini-3-Pro; differences should not be interpreted across blocks. In direct head-to-head comparisons between automated systems, the full system wins 212, ties 44, and loses 36 against PaperBanana on layout correctness. Against the no-refinement configuration it wins 132, ties 74, and loses 86 on publishability, with corrected $p=0.0022$ (Table 5; the test concerns publishability, not every dimension in the table).

### Ablation Study

The independent audit in Table 4 reads the delivered SVG for unintended shape overlap, dangling endpoints, deviations from a group baseline, segments that are neither horizontal nor vertical, and connector intersections away from shared endpoints. It computes a rate within each figure over applicable shapes, endpoints, or connectors and then averages across samples; the final row weights the five rates equally. The table below includes only vector configurations to avoid equating manually traced raster output with native SVG.

| Error rate (lower is better) | M3: direct-coordinate SVG | M4: specification and compiler, no refinement | M5: full model |
|---|---:|---:|---:|
| Shape overlap | 0.161 | 0.123 | 0.075 |
| Dangling endpoints | 0.158 | 0.140 | 0.123 |
| Alignment errors | 0.147 | 0.082 | 0.034 |
| Non-orthogonal connectors | 0.188 | 0.120 | 0.072 |
| Connector crossings | 0.106 | 0.089 | 0.017 |
| Mean | 0.152 | 0.111 | 0.064 |

### Key Findings

- M3 to M4 introduces FigureSpec and the compiler together; alignment and orthogonality improve markedly, but the contributions of those two changes cannot be isolated. Adding refinement from M4 to M5 moves the crossing rate from 0.089 to 0.017; recompiling an unchanged specification would not explain that difference.
- In Table 6, compiler constraints cover 86.1% of shapes and 91.9% of connectors. Within that scope, non-orthogonality and crossings both score 0.000, while overlap scores 0.018. The authors note that the audit can count arrowheads retracted by about 7 px at shared ports as dangling. After coordinate rounding, its stricter alignment threshold may also flag deviations within the compiler's tolerance. The whole-figure audit and the solver constraints measure different things.
- Removing evidence extraction and source pointers lowers faithfulness from 47.6 to 42.1 and overall from 63.9 to 59.8, while raising conciseness from 61.5 to 70.7. The authors' audit of 9,684 non-decorative elements finds 99.2% consistent with their papers, while 2.1% lack an explicit source. Traceability and content consistency are separate judgments.

## Highlights & Insights

- Source pointers travel with SVG nodes rather than remaining in the model's planning text. A reviewer can go from a particular box in the delivered figure to the paper material that needs checking, rather than reconstructing the evidence for the entire figure.
- An explicit scope for layout constraints keeps “compilation passed” from becoming a blanket quality label. Other automated drawing systems could separately track constrained shapes, external assets, and audit failures instead of hiding local defects in one overall score.
- Returning conflicts instead of rendering an infeasible layout gives the patch generator a structured signal about the cause. That is more direct than trying to infer which constraints conflict from a badly laid out figure.

## Limitations & Future Work

- The test split covers a variety of AI method figures, but all come from one conference. The paper does not directly test other disciplines' visual conventions. An external judge and order swapping mitigate some evaluation biases but do not replace blinded assessment by publication staff. Manually tracing raster baselines also limits geometrical comparability with native SVG.
- M4 versus M5 does not separate specification-level repair from extra inference. The paper reports a median of 19.9 minutes and about US$5.3 per figure, and 2 samples were resampled after a first failure. A matched-budget comparison and first-attempt success without resampling could better characterize deployment cost.
- Evidence for the objects does not guarantee evidence for the arrows between them. The authors propose relation-level entailment checks, cross-section evidence aggregation, and selecting supported elements by caption intent so that faithfulness need not come from simply showing more detail. The cached appendix supports checking metric definitions and gallery selection rules, but the text cache does not support independent inspection of the gallery layouts.

## Related Work & Insights

- **vs PaperBanana**: Both generate illustrations from paper content and use iterative review, but PaperBanana delivers raster output. Agent2Figure makes source-linked vector elements the unit of editing and uses structural checks; PaperBanana remains more concise under the shared protocol.
- **vs Paper2SysArch**: Both rely on explicit structure rather than only pixels. According to the paper, Paper2SysArch uses GraphJSON and ELK rectangular packing for placement; Agent2Figure also includes rows, columns, nesting, ports, and orthogonal routes in the compilation contract.
- **vs GeoSVG-RL**: GeoSVG-RL uses a geometry verifier as a reinforcement learning reward. Agent2Figure handles geometry through an independent constraint compiler and inference-time specification repair, rather than training a model to anticipate common layout errors.

## Rating

- Novelty: 4/5. The contribution combines an evidence-grounded intermediate representation, geometry compilation, and program-level refinement rather than proposing a new constraint solver.
- Experimental Thoroughness: 4/5. External judging and layout audits complement each other; cross-domain, human, and matched-budget refinement comparisons are missing.
- Writing Quality: 4/5. The algorithm states the fallbacks for infeasibility and budget exhaustion clearly, while the scope of guarantees is best understood alongside the ablations and appendix.
- Value: 4/5. Element-level editing and diagnostic traceability fit scientific illustration workflows, but inference cost per figure remains material.
