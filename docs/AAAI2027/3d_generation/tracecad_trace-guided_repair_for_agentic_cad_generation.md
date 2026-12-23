---
title: >-
  [Paper Note] TraceCAD: Trace-Guided Repair for Agentic CAD Generation
description: >-
  [AAAI 2027][LLM Agent][Parametric CAD] TraceCAD uses persistent execution traces to localize repairs and preserve geometry, reaching 0.3837 IoU on a 1K-model text-conditioned CAD benchmark.
tags:
  - AAAI 2027
  - LLM Agent
  - Parametric CAD
  - Execution Traces
  - Local Repair
content_hash: c11ee44508480ffc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/3d_generation/tracecad_trace-guided_repair_for_agentic_cad_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/3d_generation/tracecad_trace-guided_repair_for_agentic_cad_generation/) for clean math rendering, diagrams, and cross-venue search.

# TraceCAD: Trace-Guided Repair for Agentic CAD Generation

**Conference**: AAAI 2027 (acceptance author-reported only)  
**arXiv**: [2608.03062](https://arxiv.org/abs/2608.03062)  
**Area**: 3D Generation & Editing  
**Keywords**: parametric CAD, execution traces, local repair, geometry preservation, repair skills  
**Web**: [https://en.papernotes.org/AAAI2027/3d_generation/tracecad_trace-guided_repair_for_agentic_cad_generation/](https://en.papernotes.org/AAAI2027/3d_generation/tracecad_trace-guided_repair_for_agentic_cad_generation/)  

## TL;DR

TraceCAD uses persistent execution traces to diagnose defects in executable CAD programs, tests patches in a dependency region, and checks geometry preservation, raising IoU from 0.3610 for the strongest compared baseline to 0.3837 on a 1K-model text-conditioned test set derived from DeepCAD.

## Background & Motivation

CAD generation is not just about producing a mesh that looks right. The value of a parametric model lies in its construction history: profiles, dimensions, and features can still be changed. Methods such as Text2CAD generate construction sequences directly, while CADCodeVerify and CADDesigner execute programs, inspect the results, and attempt revisions. But evidence about which features were already correct, which operation caused the current failure, and which patch has already failed often remains scattered across tool responses rather than constraining the next edit.

This is especially costly when a program is nearly correct. An isolated Boolean operation can prevent the entire model from exporting. Asking the model to rewrite the program might remove the error but also change a surface or assembly relation that was already right. A successful process exit does not distinguish these outcomes, and a final image alone may not reveal which modeling step caused a visible defect.

**Core Idea**: Link requirements, modeling steps, and failure evidence in a state that survives across attempts; test local patches, check for unintended geometric changes, and retain transferable repair experience.

## Method

### Overall Architecture

Given text, an image, or both, the main agent refines the request, and the code agent uses API documentation to generate a Python CAD program with instrumented modeling steps. Execution and visual feedback enter the persistent recovery state. If a failure remains, local repair search bounds candidate edits, and execution and preservation checks decide whether to promote a patch. Repair-skill memory supplies leads for later searches. The system returns an editable program and valid STEP and STL files, or a failure report if the budget runs out.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Request and initial program"] --> B["Persistent recovery<br/>state"]
    B -->|Failure remains| C["Local repair search"]
    B -->|Completion criteria met| O["Program and exports"]
    C --> D["Execution and<br/>preservation checks"]
    D -->|Update state on promotion| B
    D -->|Rejected, budget remains| C
    D -->|Repair and reuse outcomes| E["Repair-skill memory"]
    E -->|Retrieve on later searches| C
    D -->|Rejected, budget exhausted| F["Failure report"]
```

### Key Designs

**1. Persistent recovery state: trace features back to their code and vice versa**

Feature records turn requested bodies, patterns, edge treatments, and deliverables into items to verify. Each stores its status, evidence, associated steps, and open questions. The code agent marks program scopes by modeling intent. A lightweight abstract syntax tree (AST) preflight catches interface errors such as unsupported arguments, after which the executor emits an ordered StepTrace with each step's identity, intent, status, timing, and exceptions. An exception can now identify not just a source line but also an unfinished feature; conversely, a feature missing in a rendered view can point back to its associated steps.

The main agent keeps requirement coverage and visual intent, while the code agent keeps API signatures, edits, traces, and candidate outcomes. The runtime keeps the four most recent interaction blocks, compacts older tool output, and supplies the latest state before decisions. Even after the conversation is compacted, the model does not have to infer verified features and unresolved defects from old messages again.

**2. Local repair search: bound edits along upstream dependencies**

An execution failure usually points directly to a failed step. If the program runs but the shape looks wrong, the vision model uses feature names, locations, and recorded intents to attribute the mismatch to likely steps. The system records the failure family and evidence. TraceCAD builds a dependency graph from variable definitions and uses. It limits the initial edit region to the suspected step and upstream producers within a small hop budget, then checks downstream consumers after patching. Otherwise, editing near a common base could make almost every downstream operation editable.

The experiments start at one hop and allow expansion to two. Each bounded region evaluates up to three candidates across at most two target steps. Lightweight checks handle interface problems, while a large language model (LLM) proposes semantic changes such as adding a missing feature or reordering operations. It can consult detailed signatures from the local SimpleCADAPI skill as needed instead of loading the whole manual at every turn. Exact text edits and single-step replacements are preferred; full-program repair remains a fallback when a change cannot be expressed locally.

**3. Execution and preservation checks: distinguish runnable code from preserved geometry**

Each candidate that passes preflight is applied independently and run as a complete program. Successful execution is mandatory for promotion; export status and edit locality inform ranking. When visual checking is enabled and artifacts are renderable, shape-delta inspection separates intended geometric changes from unintended ones. The experimental configuration allows either a passing shape-delta judgment with no reported unintended change or a visual-score improvement of at least five points. The latter is a scoring threshold, not proof that all unrelated geometry stayed unchanged.

Promoting a patch updates the current program; it does not by itself complete the task. Completion still requires valid exports and final visual acceptance when enabled. Rejected candidates retain their change scopes and rejection reasons without overwriting the program. The runtime shape-delta check is a vision-model judgment, not the reference-based voxel regression metric used in evaluation.

**4. Repair-skill memory: use successes and failures to calibrate reuse**

Not every promoted trajectory becomes a skill. For an eligible trajectory, TraceCAD extracts a failure signature, transferable diagnosis, repair policy, minimal patch template, validation evidence, and reuse statistics. The signature describes error terms, the step type, the failure family, and local context. The policy describes what to change and which constraints to preserve. This turns a repair for one shape into a candidate for another task without copying the old program wholesale.

Search retrieves up to five skills relevant to the current failure and step context and adjusts their ranking using prior outcomes. Retrieval does not itself count as successful reuse: the associated patch must be promoted. Execution failure, wrong-region edits, and damage to previously correct geometry are negative evidence that lowers later rankings. Cold-start begins with an empty store but can accumulate skills during evaluation. Warm-up seeds the store on 1K training models disjoint from the test set. Neither setting changes the initial generator's decoding procedure.

### A Worked Example

Appendix C illustrates a local failure using a geared electric motor. The initial program attempts to merge two disconnected service-plug groups into one solid before assembly. The trace pinpoints the failing Boolean operation, and no usable initial STL is exported. Diagnosis therefore rests on the failing step and the API's single-solid contract, not on a hypothetical before-and-after rendering.

Bounded search proposes two candidates. The first lacks a valid step scope and is rejected before execution. The second defers the merge until assembly with the intersecting common housing. Its unified diff spans 19 lines, and the program runs and exports valid STEP and STL files. The final program executes 12 modeling scopes and earns a visual acceptance confidence of 0.94. That number is a model judgment, not a geometric error or a guarantee of correctness.

## Key Experimental Results

### Main Results

The study constructs a stratified 200-model subset and a random 1K-model subset from a deduplicated DeepCAD test pool. GPT-5.5 generates descriptions from fixed-view reference renders. The main comparison uses text input, with both agentic baselines sharing TraceCAD's backend model configuration. Geometry metrics use normalized, rigidly aligned models: IoU measures solid-volume overlap, CD is a symmetric mean squared nearest-neighbor distance, and HD takes the largest nearest-neighbor distance in either direction. CD and HD use 2048 surface samples per shape; displayed CD is multiplied by $10^3$. SUC requires successful execution and valid STEP and STL exports within budget, not fulfillment of every requested feature.

| Method (1K text, Table 4) | IoU ↑ | CD ↓ | HD ↓ | SUC ↑ |
|---|---:|---:|---:|---:|
| Text2CAD | 0.1141 | 51.46 | 0.3414 | 99.4% |
| CADCodeVerify | 0.3136 | 23.74 | 0.2341 | 95.3% |
| CADDesigner | 0.3610 | 19.55 | 0.1966 | 100.0% |
| TraceCAD (cold-start) | 0.3837 | 14.43 | 0.1872 | 100.0% |

On the 1K text test, TraceCAD and CADDesigner both reach 100.0% valid exports, but TraceCAD improves all three geometry metrics: 0.3837 IoU, 14.43 CD, and 0.1872 HD. Appendix B.6 applies Holm correction across nine paired comparisons. Against CADDesigner, the paired effect is stronger for CD than for IoU or HD.

### Ablation Study

Recovery Score (Rec.) averages over cases whose initial generation fails. A case that ultimately exports valid artifacts contributes the reciprocal of its subsequent code-agent invocations; an unrecovered case contributes zero. Geometric Regression (Reg.) adds the fraction of previously reference-consistent voxels lost and the number of newly erroneous voxels divided by reference occupancy. It requires comparable pre- and post-repair geometry. Scope divides the AST statement-sequence edit distance between the initial and promoted programs by the longer sequence length, excluding formatting, docstrings, and instrumentation. Reuse is the fraction of unique retrieved skill uses associated with promoted patches. AVG Re counts the initial generation as well as later calls.

| Config (200 models, text only, Table 2) | IoU ↑ | Rec. ↑ | Reg. ↓ | Scope ↓ | Reuse ↑ | AVG Re ↓ | Tokens (K) ↓ | Latency (s) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Without persistent recovery state | 0.3328 | 0.4872 | 0.5299 | 0.6725 | 20.6% | 2.3 | 137.9 | 384.6 |
| Without local repair search | 0.3452 | 0.4865 | 0.7296 | — | — | 3.0 | 137.1 | 393.7 |
| Without visual feedback | 0.3170 | 0.7843 | — | 0.4824 | 9.8% | 1.4 | 78.2 | 209.2 |
| Without skill store | 0.3533 | 0.4583 | 0.4795 | 0.4776 | — | 1.9 | 104.6 | 278.9 |
| TraceCAD (cold-start) | 0.3639 | 0.9167 | 0.3456 | 0.3027 | 31.7% | 1.5 | 103.6 | 240.8 |
| TraceCAD (warm-up) | 0.3627 | 0.8438 | 0.3460 | 0.2707 | 42.9% | 1.2 | 70.3 | 177.7 |

A dash marks unavailable evidence, not zero. The local-search ablation removes both bounded candidate search and execute-and-promote selection, so its entire effect cannot be assigned to the dependency graph. Appendix B.7 adds narrower controls: removing dependency-region localization alone yields 0.3419 IoU, and removing the preservation check alone yields 0.3378, both below the complete cold-start system's 0.3639.

### Key Findings

- Removing local search raises Reg. from 0.3456 to 0.7296 and mean calls from 1.5 to 3.0. Removing persistent state or the skill store also produces a marked drop in the reported Recovery Score, although those ablations remove different sources of information.
- Warm-up improves reuse precision and reduces cost, but does not improve IoU or Rec. Because each configuration's Rec. uses its own initial-failure subset, this does not establish that warm-up makes the same defects harder to repair.
- On the 200-model subset, text plus image reaches 0.4020 IoU, 10.02 CD, and 0.1838 HD, but mean calls rise from 1.5 with text only to 2.2 (Table 3). Image-only input improves IoU over text only, yet worsens CD and HD: better global shape does not necessarily mean better local detail.

## Highlights & Insights

- Checking that a patch preserves correct geometry is more faithful to editable modeling than rewarding export alone. For a nearly correct model, tracking verified features distinguishes a repair from a replacement program that merely happens to run.
- Retrieval offers a starting point, not permission to skip execution and validation on the current task. This separation is useful in other workflows with inspectable intermediates, such as rerunning only a faulty data transformation and rechecking downstream constraints.

## Limitations & Future Work

- Diagnosis assumes meaningful step boundaries. If several features are mixed into one block or the relevant shared dependency lies beyond two hops, local search may miss the solution. A next step is to infer boundaries and test when the edit region should expand.
- Multi-view semantic verification is not formal proof. Cold-start skill accumulation also depends on test order and parallel scheduling. Appendix B.2 notes that each configuration runs once per case and hosted endpoints do not support consistently fixed sampling seeds, leaving run-to-run variation unmeasured.
- DeepCAD-derived descriptions come from a single view and may omit hidden structure or precise constraints. Geometry scores after reference alignment do not establish that dimensions or editable construction history are correct. Future evaluations could directly verify dimensions, topology, and feature dependencies.

## Related Work & Insights

- **vs Text2CAD**: Text2CAD predicts construction sequences from text, while TraceCAD repairs an existing program. In Appendix B.6, Text2CAD achieves 0.1560 IoU with the original annotations and 0.1141 with the shared descriptions. Giving methods the same inputs does not eliminate training-distribution differences.
- **vs CADCodeVerify and CADDesigner**: Both already iterate with visual or tool feedback. TraceCAD links feedback to affected steps, promotion evidence, and reusable experience. Appendix B.4 indicates that reducing context size need not reduce wall-clock time proportionally, since candidate execution and validation also take time.

## Rating

- Novelty: 4/5. Connects local program repair, geometry preservation, and auditable skill reuse in one loop.
- Experimental Thoroughness: 4/5. The main comparison, ablations, and appendix controls complement one another, but there are no repeated-run estimates.
- Writing Quality: 4/5. The algorithm and example are easy to trace; counts of eligible samples alongside each main metric would improve clarity.
- Value: 4/5. Shows why repair cost and retention of already-correct geometry deserve measurement alongside export success.
