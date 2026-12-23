---
title: >-
  [Paper Note] SceneFabric: Compiling Language into Executable Dynamic Scenes
description: >-
  [AAAI 2027][Robotics & Embodied AI][Dynamic Scene Generation] SceneFabric compiles text into executable virtual scenes and satisfies the complete specification in 110/120 benchmark cases.
tags:
  - AAAI 2027
  - Robotics & Embodied AI
  - Dynamic Scene Generation
  - Scene Evolution Programs
  - Execution Traces
content_hash: 58274a4ddd1914f6
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/3d_generation/scenefabric_compiling_language_into_executable_dynamic_scenes/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/3d_generation/scenefabric_compiling_language_into_executable_dynamic_scenes/) for clean math rendering, diagrams, and cross-venue search.

# SceneFabric: Compiling Language into Executable Dynamic Scenes

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.11115](https://arxiv.org/abs/2612.11115)  
**Area**: 3D Generation & Editing  
**Keywords**: dynamic scene generation, scene evolution programs, rigid-body simulation, execution traces, counterfactual editing  
**Web**: [https://en.papernotes.org/AAAI2027/3d_generation/scenefabric_compiling_language_into_executable_dynamic_scenes/](https://en.papernotes.org/AAAI2027/3d_generation/scenefabric_compiling_language_into_executable_dynamic_scenes/)  

## TL;DR

Without additional model training, SceneFabric compiles text into executable virtual scene evolution programs, drives them with logic and physics, and raises complete execution success on SceneFabric-Bench from the strongest baseline's 63/120 to 110/120.

## Background & Motivation

An animation that looks right does not necessarily behave as specified. A virtual cabinet door might close just as a ball passes, but the rendered frames alone cannot establish that ball–door contact triggered the closure. Visual generators such as Free4D model motion in a spatiotemporal representation. Systems such as Code2Worlds can generate runnable simulation scripts, but the required contact event, door state, and dependency between them still have to be inferred from the script or its output.

The harder problem is specifying conditions that span time. Contact may be momentary, whereas closing takes multiple simulation steps; a shut door is still the wrong result if the required trigger never happened. An editor must also distinguish the consequences of a change from behavior that should stay intact. When these criteria are buried in an animation or backend script, generation, verification, and editing cannot easily share the same scene semantics.

**Core idea**: Put events, persistent states, and terminal conditions in the executable scene representation itself, then verify the realized evolution against simulation observations.

## Method

### Overall Architecture

The input is a natural-language description of a virtual scene. Scene Evolution Modeling constructs the program, Logic–Physics Execution advances it, and Trace-Guided Refinement checks the resulting behavior and reruns the program if it changes. Inference produces a replayable, editable virtual dynamic scene and a structured execution trace, not a rendered video or a robot policy; the workflow does not train a model.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Natural-language description"] --> B["Scene Evolution Modeling"]
    B --> C["Logic–Physics Execution"]
    C -->|Execution trace| D["Trace-Guided Refinement"]
    D -->|Rerun if program changes| C
    D -->|Checks and any rerun complete| E["Executable scene<br/>and final trace"]
```

### Key Designs

**1. Scene Evolution Modeling: separate object composition from behavior rules**

A Scene Evolution Program (SEP) is written as $P=(S,E)$; $S$ specifies what exists, and $E$ specifies how it changes during execution. $S$ organizes the scene into geometric primitives, reusable parts, object templates, and object instances. Multiple instances can share a template; each instance has its own identifier, pose, physical properties, and backend runtime attributes. A rule can therefore refer to a particular instance or named part without embedding the geometry in the trigger condition.

In $E$, the event graph and the state machines serve different purposes. The event graph specifies which observations start a behavior and which outcomes depend on it. The state machines specify how the behavior progresses across simulation steps once triggered. When a brief contact ends, an already-started state transition does not have to be undone. Separating triggers, sustained behavior, and terminal conditions also gives an editor a way to modify a particular rule without rebuilding the scene.

**2. Logic–Physics Execution: turn transient observations into sustained behavior**

The system constructs a MuJoCo model from the SEP and initializes the continuous physical state, persistent semantic state, controller memory, pending events, and execution ownership. Ownership assigns control of an object or degree of freedom: for example, the physics engine advances a rolling ball while the logic layer maintains the door's semantic state and kinematic controller. The runtime can thus avoid scripting every movement as a trajectory without asking the solver to interpret high-level state.

Each step first consumes pending events from the preceding step. The rules, state machines, and controllers update discrete state and issue semantic actions. Action lowering turns those actions into simulator commands according to execution ownership. After the simulation advances, event lifting extracts semantic events such as contact from the physical states before and after the step, queuing them for the next logic update. The runtime records each configuration until a terminal condition is met or the step budget is exhausted. Events are inputs to subsequent behavior, not just labels for the final report.

**3. Trace-Guided Refinement: locate discrepancies in observed behavior**

If the output is just a video, spotting a wrong closing sequence does not reveal whether the geometry, trigger, or controller should change. The execution trace puts physical state, persistent semantic state, events, and controller memory on the same timeline. The critic can compare the observed and intended evolution and localize the discrepancy to a rule, transition, or controller. The main experiments use 1 refinement pass by default. If the program changes, the system reruns it and exports the artifacts with the updated trace rather than reusing the old trace.

The same feedback can help repair generation errors or check a deliberate counterfactual edit. The criteria differ: a repair should bring execution into line with the original specification, whereas an edit should change the requested behavior and preserve unrelated behavior. A structured trace makes a local change testable but does not guarantee that it has no side effects.

### A Worked Example

Figure 2 and appendix Listing 1 use a virtual cabinet door. The door starts in `OPEN`, and MuJoCo rigid-body dynamics govern the ball. Proximity does not trigger closure. Once the backend reports contact, the logic switches to `CLOSING` and a controller gradually rotates the named door part; reaching the closing target puts the door in `CLOSED`.

Two videos might both end with the door shut, but their traces can distinguish contact-triggered closure from closure without the required trigger. That is why the evaluation checks the sequence rather than only the last frame.

## Key Experimental Results

### Main Results

SceneFabric-Bench contains 120 manually reannotated virtual scenes in six categories: physical interaction, temporal motion composition, state transitions, event-driven execution, multi-object coordination, and compositional dynamics, with 20 scenes per category. A separate counterfactual editing subset contains 36 scenes. Each specification identifies an initial scene, trigger, evolution, execution goal, and terminal condition. The paper reports using Claude Opus 4.8 and the same output token budget for all generation methods. The two Direct Code baselines also reuse the corresponding primitive library and target backends but omit the SEP.

- Compilation Rate (CR) requires the artifact to compile, execute, render, and produce a valid trace. Object Alignment (OA) measures coverage of required objects after synonym and identifier normalization, without penalizing extra objects.
- Rule Alignment (RA) is the fraction of reference rules satisfied by a scene's trace; compilation or execution failure gives 0. OA and RA are computed per scene and then macro-averaged. The GPT-5.5 verifier judges normalized execution evidence without inspecting the generated program or treating SceneFabric's native semantic declarations as privileged evidence in comparisons.
- Execution Success (ES) counts scenes for which CR passes and both scene-level OA and RA equal 1. High average rule coverage does not mean every rule passes together.

| Method (paper Table 2) | CR | OA | RA | ES |
|---|---:|---:|---:|---:|
| GPT4Motion | 104/120 | 0.532 | 0.116 | 1/120 |
| Code2Worlds | 119/120 | 0.555 | 0.672 | 41/120 |
| Direct Code (MuJoCo) | 116/120 | 0.968 | 0.774 | 59/120 |
| Direct Code (Blender) | 115/120 | 0.957 | 0.821 | 62/120 |
| Scene Language | 118/120 | 0.980 | 0.823 | 63/120 |
| SceneFabric | 120/120 | 1.000 | 0.958 | 110/120 |

SceneFabric passes the compilation check in all 120 scenes, but only 110 meet the complete specification. Its execution success rate is 39.2 percentage points higher than Scene Language's.

### Ablation Study

| Config (paper Table 3) | CR | OA | RA | ES |
|---|---:|---:|---:|---:|
| Full model | 120/120 | 1.000 | 0.958 | 110/120 |
| Without state machines | 119/120 | 0.968 | 0.675 | 35/120 |
| Without persistent state | 117/120 | 0.950 | 0.628 | 29/120 |
| Without physics rules | 119/120 | 0.968 | 0.667 | 37/120 |
| Without trace-guided refinement | 120/120 | 1.000 | 0.911 | 82/120 |

### Key Findings

- Removing persistent state produces the lowest ES, 29/120, even though 117/120 pass the compilation check. Neither object presence nor a runnable script substitutes for checking behavior across steps.
- With no refinement, 1 pass, and 2 passes, ES reaches 82/120, 110/120, and 112/120, respectively. The second pass handles only the 10 scenes still failing after the first (appendix Figure 5); this does not establish the benefit of further passes.
- Counterfactual Edit Success (Edit) requires all requested outcomes to hold, while Preservation requires all unrelated execution requirements to remain satisfied. SceneFabric reaches 36/36 on both, versus 30/36 and 34/36 for Scene Language (paper Table 4). These results describe the designated subset, not a guarantee of edit isolation in arbitrary scenes.

## Highlights & Insights

- Distinguishing a contact event from the `CLOSING` state explains how transient evidence leads to sustained behavior. A verifier can ask when the behavior began and under what condition it ended rather than guessing causality from one frame.
- One trace can support both local refinement and regression checks: an editor can verify the event that should change and the conditions that should stay intact. Interactive virtual learning environments could reuse this separation of specifications and traces.

## Limitations & Future Work

- The implementation focuses on object-centric rigid-body interactions in MuJoCo. The results do not establish whether the same correspondence between semantics and physics holds for deformable objects, complex materials, or other physics backends.
- The appendix audits the verifier on a stratified sample of 30 scenes: requirement-level agreement is 90.8%, scene-level agreement is 86.1%, and scene-level recall is 71.6% (Table 7). The strict ES criterion amplifies errors on individual rules. Deterministic checks for common contact and timing constraints, with manual audits on hard cases, could strengthen the evaluation.
- Equal output token budgets do not imply equal end-to-end inference latency or call costs. A follow-up could compare direct-code feedback and SEP refinement under the same end-to-end budget and measure the cost of longer execution chains.

## Related Work & Insights

- **vs Free4D**: Free4D prioritizes spatiotemporal appearance and motion, while SceneFabric prioritizes checkable event and state evolution. The experiments do not establish better visual quality than Free4D.
- **vs Code2Worlds**: Both generate executable artifacts. Code2Worlds generates Blender programs directly, whereas SceneFabric puts behavior logic in an SEP so observed discrepancies can be traced to individual rules.
- **vs Scene Language**: Scene Language also provides structured scene programs, and the evaluation uses an extended dynamic interface. SceneFabric differs by connecting events, persistent states, and physical execution in a closed loop rather than only structuring scene objects.

## Rating

- Novelty: 4/5. The main contribution is an explicit scene evolution representation connected to a verifiable simulation loop.
- Experimental Thoroughness: 4/5. Direct-code baselines, ablations, an editing subset, and a manual verifier audit are included; cross-backend and budget comparisons remain limited.
- Writing Quality: 4/5. The algorithm, runtime configuration, and cabinet door example reinforce one another.
- Value: 4/5. The paper offers a representation and checks for regression-testable virtual dynamic scenes.
