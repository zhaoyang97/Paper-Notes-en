---
title: >-
  [Paper Note] Can It Actually Work? Synthesizing Functional CAD Mechanisms
description: >-
  [ICLR 2027][LLM Agent][Functional CAD Design] Proposes FunCADBench (46 mechanism families) and FunCAD-Harness, which binds abstract physical test templates to candidate CAD mechanisms and uses structured simulation diagnostics to substantially improve end-to-end functional design success.
tags:
  - ICLR 2027
  - LLM Agent
  - Functional CAD Design
  - Physical Simulation
  - Test Binding
date: 2026-12-19
content_hash: 8cfb2c06fd16f980
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_agent/can_it_actually_work_synthesizing_functional_cad_mechanisms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_agent/can_it_actually_work_synthesizing_functional_cad_mechanisms/) for clean math rendering, diagrams, and cross-venue search.

# Can It Actually Work? Synthesizing Functional CAD Mechanisms

**Conference**: ICLR 2027  
**arXiv**: [2610.26861](https://arxiv.org/abs/2610.26861)  
**OpenReview**: [https://openreview.net/forum?id=zHRDZOCIpD](https://openreview.net/forum?id=zHRDZOCIpD)  
**Paper**: [https://thegenlab.ai/funcad/](https://thegenlab.ai/funcad/)  
**Area**: LLM Agent  
**Keywords**: Functional CAD Design, Physical Simulation Verification, LLM Agent Harness, Candidate-Specific Test Binding, Mechanical Synthesis  
**Web**: [https://en.papernotes.org/ICLR2027/llm_agent/can_it_actually_work_synthesizing_functional_cad_mechanisms/](https://en.papernotes.org/ICLR2027/llm_agent/can_it_actually_work_synthesizing_functional_cad_mechanisms/)  

## TL;DR
This paper formulates functional CAD design, introduces FunCADBench spanning 46 mechanism families, and proposes FunCAD-Harness—an agentic loop that dynamically binds fixed abstract physical test templates to candidate CAD assemblies and feeds structured simulation diagnostics back for revision, lifting whole-task completion from 8/46 to 22/46 for GPT-6 Astra and from 10/46 to 19/46 for Grok 4.6 (reaching 36/46 with multi-attempt history).

## Background & Motivation
Recent LLM agents can write programmatic modeling scripts and operate CAD software to produce visually convincing 3D mechanical assemblies. Visual plausibility, however, does not guarantee physical functionality: whether a mechanism works depends on how its parts interact under loads, friction, and changing contact states during operation. Even an assembly with valid part geometry and plausible joints can slip under torque, fail to re-lock after closure, or—like a parallel gripper—tip the workpiece upon release and leave the next grasp closing on empty space. Because 3D printing and assembling every candidate is costly, physical simulation offers a practical way to inspect these interactions and guide design revisions.

Integrating physical simulation into open-ended CAD synthesis faces a structural tension. User requests are typically underspecified, describing what a machine should accomplish without prescribing its internal mechanics. Even once functional requirements are explicit, the same function can be realized by fundamentally different architectures—a gravity-powered alarm clock requires raising a weight, whereas a mainspring-powered one requires winding—so a single hardcoded test script cannot apply across candidates. Conversely, simply handing a simulator to the agent lets it leave subsystem interactions untested, weaken checks during debugging, or stall when raw pass/fail outcomes fail to pinpoint the mechanical defect.

To close this gap, the authors formalize functional CAD design, build FunCADBench with 46 mechanism families and an efficient physics environment, and decouple CAD construction from independent test binding. **Core idea: fix user requirements as implementation-agnostic abstract test templates, use an independent test-binding agent to map each template onto a candidate mechanism's actual parts and operating interfaces, and return structured simulation and source-geometry diagnostics to drive iterative CAD revision.**

## Method

### Overall Architecture
FunCAD-Harness organizes functional CAD synthesis into a closed loop pairing a **constructor** (responsible for mechanism design and CAD authoring) with an independent **test-binding agent** (responsible for configuring physical verification). Starting from a natural-language functional request and fixed constraints, the pipeline progresses through four stages: aligning requirements with abstract test templates, constructing the CAD assembly and binding candidate-specific physical tests, executing layered physical simulation alongside source-geometry auditing, and revising the design from structured diagnostic feedback. After any revision, the test-binding agent updates bindings for all required functions and reruns the full suite so local fixes cannot silently break previously verified behaviors.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Natural-Language Request<br/>& Fixed Constraints"] --> B["Requirement & Abstract Test<br/>Template Alignment"]
    B --> C["Constructor Builds CAD Assembly<br/>Geometry + Joints + Assumptions"]
    C --> D["Candidate-Specific Test Binding<br/>Map Inputs, Loads & Observations"]
    D --> E["Layered Simulation & Geometry Audit<br/>Chrono/Bullet + Equivalent Models + 10Hz Audit"]
    E -->|All Functional & Geometry Checks Pass| F["Verified Functional<br/>CAD Mechanism"]
    E -->|Failed Checks or Interference| G["Structured Diagnostic Feedback<br/>& Iterative Revision"]
    G --> C
```

### Key Designs

**1. Requirement and Abstract Test Template Alignment: fixing acceptance criteria while leaving mechanical realization open**

A recurring pitfall in open-ended mechanical benchmarking is conflating what a device must do with how a particular design does it. Borrowing the separation between test logic and implementation parameters from software evaluation, FunCAD-Harness freezes an abstract test template for each functional task. The template specifies the required operating sequences (including multi-step state continuity, such as preserving workpiece pose across repeated grasp cycles), physical observations, and acceptance bounds, while leaving geometry, transmission topology, and actuation mechanisms open to the constructor.

For the 46 registered mechanism families in FunCADBench, both the task prompts and abstract templates stay fixed across all candidates to ensure fair comparison. For open-ended requests outside the benchmark (such as a cup-access mechanism for retrieving a blocked cup), the constructor first extracts required functions, fixed constraints, and open operating parameters to draft a template, which the test-binding agent independently reviews for coverage and executability before formal testing begins.

**2. Candidate-Specific Test Binding: dynamically mapping fixed templates onto arbitrary candidate assemblies**

Because candidate mechanisms place handles, linkages, loads, and contact surfaces differently, a fixed test template cannot execute directly without instantiation. Allowing the constructor to write its own final tests invites incomplete coverage—testing components in isolation or shrinking tests to recover from numerical errors. FunCAD-Harness therefore assigns an independent test-binding agent to connect each template's abstract controls, external loads, and observables to the candidate's actual parts and kinematics without modifying its geometry or declared mechanics, verifying the constructor's operating instructions against the delivered CAD rather than trusting part names alone.

The binding protocol also enforces a strict boundary between fixed requirements/constraints and permitted operating or performance adjustments (such as tuning an input-force cap or cycle duration within task-authorized bounds while keeping external loads and full operating sequences intact). Every bound parameter records its provenance—task spec, source geometry, documentation, or authorized adjustment—along with original values, revised values, and rationale, and the execution program determines pass/fail strictly from recorded physical evidence.

**3. Layered Physical Simulation and Source-Geometry Auditing: balancing iteration speed with unsimplified collision checks**

Full native contact resolution is often too slow for iterative agentic revision: on the three-stage gear reducer (Task 25), native tooth-contact simulation takes 0.894 s per 1 ms step (5,364 s wall time for 6.0 s of simulated motion), far exceeding the 300 s formal test budget. The environment builds on Project Chrono (NSC rigid-body dynamics) and Bullet collision detection, while allowing explicitly declared equivalent models for costly fine-grained interactions such as gear meshing, springs, elastic response, friction clutches, and detents. Equivalent models apply force or torque laws to the corresponding source bodies and let the native solver integrate rigid-body motion—never prescribing output trajectories—while revolute, prismatic, spherical, and fixed connections remain tied to finite regions of the source geometry and release permanently if those regions separate.

To prevent equivalent models from hiding geometric defects, physical execution is paired with an independent source-geometry audit. Measurement signals are recorded at every native integration step for functional assertions, and body poses are saved at nominal 20 ms intervals plus phase boundaries. A separate audit then inspects the **original unsimplified CAD geometry** at 10 Hz (including initial and final poses) for interference or geometric violations. On Task 25, equivalent spur-gear couplings cut wall time to 0.113–0.117 s/step (136–141 s total), enabling practical multi-round revision while still catching real geometric clashes.

**4. Structured Diagnostic Feedback and Iterative Revision: turning failures into targeted mechanical repairs**

Binary pass/fail signals cannot distinguish an inverted drive torque from a jamming contact, a misplaced workpiece, or a broken setup. After each formal run, FunCAD-Harness returns per-function structured diagnostics containing measured statistics versus comparison bounds, recorded physical traces, failed checks, source-geometry violations, and execution errors. The constructor uses this evidence to attribute defects to specific parts or operating phases, revise geometry, connections, permitted operating parameters, or interaction models, and submit the updated assembly for full re-binding and re-evaluation across all required functions.

### A Worked Example
In Fable 5.1's trajectory on the synchronized parallel gripper (Task 41), the task requires a single input to drive symmetric parallel jaws that hold a workpiece under a 5 N tangential load, release it, and repeat the grasp without resetting the block. The first submission passes a short development grasp test, but the formal 8 s continuous two-cycle trial exposes a failure in repeated use: the second grasp measures 0 N against a 10 N minimum because the workpiece tips off its rest during the first release. Fable widens the contact pads and support footprint and lowers the permitted plunger force limit from 50 N to 35 N while keeping the 5 N external load and two-cycle requirements unchanged. During revision, the source-geometry audit also flags an overlap at a flat open-stop contact, which Fable replaces with three small support buttons. The final revision achieves 14.40 N grip force on the second cycle and passes all 16 functional checks plus the source-geometry audit.

## Key Experimental Results

### Main Results
All models are evaluated across the 46 mechanism families in FunCADBench under a 3-hour active-time budget per attempt. Final batch evaluation uses GPT-6 Astra (1M context, medium reasoning) uniformly across all generation models and comparison settings.

| Model / Setting | Attempts per Task | Low (11) | Medium (20) | High (15) | Total Passed (46) | Pass Rate |
|-----------------|-------------------|----------|-------------|-----------|-------------------|-----------|
| Kimi K3 (Full harness) | 1 | 8/11 | 6/20 | 0/15 | 14/46 | 30.4% |
| Grok 4.6 (Full harness) | 1 | 9/11 | 10/20 | 0/15 | 19/46 | 41.3% |
| GPT-6 Astra (Full harness) | 1 | 9/11 | 12/20 | 1/15 | 22/46 | 47.8% |
| Fable 5.1 (Full harness) | 1 | 9/11 | 18/20 | 5/15 | 32/46 | 69.6% |
| Four-model union (Single-attempt) | 1 each | — | — | — | 34/46 | 73.9% |
| Grok 4.6 (pass@8, no shared records) | 8 (independent) | — | — | — | 24/46 | 52.2% |
| Grok 4.6 + history (shared records) | up to 8 | — | — | — | 36/46 | 78.3% |

### Ablation Study
Comparison of verification support and visual access on GPT-6 Astra and Grok 4.6 under the same independent final evaluation protocol:

| Config | Provided Support & Feedback | GPT-6 Astra | Grok 4.6 | Note |
|--------|-----------------------------|-------------|----------|------|
| Requirements only | Requirements and ordinary tools; agent-chosen verification | 1/46 | 3/46 | Almost no functional assemblies without structured physics checks |
| Simulation tools | Requirements + simulator, starter code, and API guidance | 8/46 | 10/46 | Misses subsystem coupling or narrows tests during repair |
| Binary feedback | Full workflow with pass/fail simulation feedback only | 0/46 | 8/46 | Missing diagnostics; Astra stops early with partial delivery in 43/46 runs (median 137.8 min left) |
| No constructor vision | Full harness with all image rendering/viewing blocked for constructor | 20/46 | 18/46 | Only -2 / -1 tasks vs. full harness; relies mainly on code and numerical feedback |
| Full harness | Independent requirement-level test binding + diagnostic feedback | 22/46 | 19/46 | +14 and +9 net tasks over Simulation tools |

### Key Findings
- **Requirement-level test binding and diagnostic feedback drive the largest gains**: Supplying simulation tools raises completion from 1–3 to 8–10 tasks, and adding FunCAD-Harness doubles performance again to 22/46 (Astra) and 19/46 (Grok). Stripping diagnostic details down to binary pass/fail collapses Astra to 0/46 (due to early partial delivery lacking actionable evidence) and drops Grok to 8/46.
- **Contact coordination is the universal bottleneck**: Across five demand-weighted taxonomy axes (motion, structure, function, contact, geometry), all four frontier models score lowest on the contact axis (engagement, release, friction, and contact-state transitions). Even the strongest single-attempt model (Fable 5.1) solves only 5/15 high-complexity tasks.
- **Shared history across attempts outperforms pure sampling**: Running 8 independent full-harness attempts with Grok (pass@8 without shared records) raises completion modestly from 19/46 to 24/46, whereas sharing prior designs, tests, and feedback across up to 8 attempts (`Grok + history`) reaches 36/46—including 6 tasks unsolved by any single-attempt model—at a lower median cumulative constructor API cost than Astra's single-attempt runs.
- **Visual inspection plays a surprisingly minor role for the constructor**: Across 41 matched tasks, agents rarely inspect rendered previews, while simulation and cost probes consume 75–85% of recorded standard-tool execution time. Removing visual access entirely from the constructor still yields 20/46 for Astra and 18/46 for Grok, and strong visual 3D modeling (Astra) does not automatically translate into top functional mechanism synthesis (Fable 5.1).
- **Real-world 3D-printed prototypes validate physical realizability**: The authors 3D-print and assemble generated mechanisms—including the two-digit mechanical counter (Task 19), gravity timer (Task 21), piston linkage (Task 17), combination lock (Task 18), three-ball dispenser (Task 20), and the open-ended cup-access machine—providing qualitative evidence of physical operation.

## Highlights & Insights
- **Decoupling abstract test templates from candidate-specific binding solves open-ended physical verification**: Hardcoded simulation scripts fail when alternative mechanisms realize the same function differently, while self-authored tests invite silent requirement drift. Extending ProjectEval-style test binding to 3D mechanisms keeps acceptance criteria strict without restricting architectural creativity.
- **Equivalent interaction models paired with 10 Hz source-geometry audits strike a clean speed–fidelity balance**: Because simulation accounts for 75–85% of tool runtime, force/torque-law equivalent models unlock nearly 8x faster per-step execution on geared mechanisms while the unsimplified CAD pose audit still catches geometric interference that surrogate models could mask.
- **The no-vision ablation exposes a gap between multimodal visual fluency and physical reasoning**: Losing only 1–2 solved tasks when the constructor is completely blind to rendered images indicates that current agents reason about functional mechanics primarily through programmatic CAD queries and numerical simulation traces rather than visual inspection.
- **Transferable engineering pattern**: The combination of independent test binding, provenance-tracked parameter adjustments, and cross-attempt trajectory reuse transfers cleanly to robotic tool co-design, electromechanical layout, and other underspecified engineering synthesis tasks with executable simulators.

## Limitations & Future Work
- **Sim-to-real fabrication gap**: Evaluation relies on rigid-body dynamics and idealized contact/friction parameters without systematically modeling 3D-printing tolerances, assembly misalignment, or material compliance; acoustic or material-cutting behaviors (alarm bell, scissors/nail clipper cutting, music-box melody) require separate physical tests.
- **High-complexity and multi-contact mechanisms remain largely unsolved**: On the 15 high-complexity families (such as the bicycle, mechanical alarm clock, coin sorter, and music box), the best single-attempt model solves only 5/15, highlighting persistent difficulty in coordinating multi-subsystem state machines and intermittent contacts.
- **Post-hoc evaluation adaptation and single-evaluator reliance**: For the requirements-only and simulation-tools baselines, a separate agent must adapt delivered assemblies into executable physical scenes post hoc, so incomplete adaptation counts as non-completion alongside true mechanical defects; final evaluation also relies on a single model (GPT-6 Astra) for test binding.
- **Concrete next steps**: Calibrate simulator friction and contact parameters from printed prototypes and test across randomized tolerance ranges; add automated failure-case search to broaden test coverage; and post-train CAD agents on FunCAD-Harness design–test–repair trajectories to strengthen physical reasoning.

## Related Work & Insights
- **vs BesiegeField (Zhang et al., 2026)**: BesiegeField synthesizes functional machines by assembling standardized blocks in a game simulator; this paper expands the design space to free-form programmatic CAD geometry, assembly structure, and operating inputs suitable for real-world fabrication.
- **vs Articraft (Zhou et al., 2026) / Muse (Dong et al., 2026)**: Prior CAD and articulated-asset benchmarks evaluate specified object usability, local clearance, or drawing-based VLM checks; FunCADBench evaluates open-ended mechanism architectures across complete operating sequences, load transmission, and stateful repeated cycles.
- **vs Physics-in-the-Loop CAD (Berger et al., 2026)**: Structural CAD loops use finite-element stress and safety-factor feedback under prescribed load cases; FunCAD-Harness verifies dynamic multi-body mechanism operation via candidate-specific test binding rather than static structural response.
- **vs ProjectEval (Liu et al., 2025)**: Both separate fixed functional test templates from implementation-specific bindings, with FunCAD-Harness extending this principle from project-level code to continuous rigid-body contact, actuation bounds, and cross-phase physical state continuity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates functional CAD mechanism synthesis cleanly and introduces independent candidate-specific test binding with layered simulation and source-geometry auditing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 46 diverse mechanism families across four frontier models with well-designed ablations (binary feedback, no-vision, pass@8 vs. shared history) and 3D-printed physical prototypes.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, concrete diagnostic repair trajectories, and thorough appendices documenting the catalog, binding protocols, and evaluation caveats.
- Value: ⭐⭐⭐⭐⭐ Provides a high-signal benchmark and reusable agentic harness paradigm for moving LLM agents from visually plausible 3D geometry to genuinely working physical machines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] EviScene: Beyond “Is It AI?” for Agentic Image Factuality Assessment](eviscene_beyond_is_it_ai_for_agentic_image_factuality_assessment.md)
- [\[ICLR 2027\] EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?](evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness.md)
- [\[ICLR 2027\] AgentTime: Can Agents Estimate and Control Their Own Runtime?](agenttime_can_agents_estimate_and_control_their_own_runtime.md)
- [\[ICLR 2027\] ServeLearnBench: How Well Can Agents Self-Improve from Serving Experience?](servelearnbench_how_well_can_agents_self-improve_from_serving_experience.md)
- [\[ACL 2026\] From Storage to Experience: A Survey on the Evolution of LLM Agent Memory Mechanisms](../../ACL2026/llm_agent/from_storage_to_experience_a_survey_on_the_evolution_of_llm_agent_memory_mechani.md)

</div>

<!-- RELATED:END -->
