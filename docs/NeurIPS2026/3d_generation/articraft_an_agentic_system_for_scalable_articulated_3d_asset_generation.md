---
date: 2026-10-29
content_hash: ce90f7520661f17b
description: '[NeurIPS 2026][3D Generation & Editing][Articulated 3D Generation] Articraft reframes
  articulated 3D asset generation into an agentic code-authoring and test-driven repair
  loop over a dedicated domain-specific SDK, bypassing heavy rendering-based visual
  inspection to scalably synthesize physics-ready articulated assets, producing Articraft-10K
  across 245 categories.'
tags:
- NeurIPS 2026
- "3D Generation & Editing"
- Articulated 3D Generation
- Agentic System
- Code as Geometry
- Domain-Specific SDK
- Physics Simulation Data
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/3d_generation/articraft_an_agentic_system_for_scalable_articulated_3d_asset_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/3d_generation/articraft_an_agentic_system_for_scalable_articulated_3d_asset_generation/) for clean math rendering, diagrams, and cross-venue search.

# Articraft: An Agentic System for Scalable Articulated 3D Asset Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15187](https://arxiv.org/abs/2605.15187)  
**OpenReview**: [https://openreview.net/forum?id=5ygNle8IdK](https://openreview.net/forum?id=5ygNle8IdK)  
**Code**: [https://articraft3d.github.io](https://articraft3d.github.io)  
**Area**: 3D Generation & Editing  
**Keywords**: Articulated 3D Generation, Agentic System, Code as Geometry, Domain-Specific SDK, Physics Simulation Data  
**Web**: [https://en.papernotes.org/NeurIPS2026/3d_generation/articraft_an_agentic_system_for_scalable_articulated_3d_asset_generation/](https://en.papernotes.org/NeurIPS2026/3d_generation/articraft_an_agentic_system_for_scalable_articulated_3d_asset_generation/)  

## TL;DR
Articraft reframes articulated 3D asset generation into an agentic code-authoring and test-driven repair loop over a dedicated domain-specific SDK, bypassing heavy rendering-based visual inspection to scalably synthesize physics-ready articulated assets, producing Articraft-10K across 245 categories.

## Background & Motivation
Articulated 3D objects, ranging from cabinets and folding chairs to desk lamps, drones, and workshop tools, are fundamental across robotics simulation, computer graphics, and virtual environments. Modeling articulated assets requires more than static surface geometry: functional utility depends critically on semantic part decomposition, joint topologies, explicit motion axes, and mechanical travel limits. However, data scarcity remains the bottleneck holding back the field. Existing datasets such as PartNet-Mobility, AKB-48, and GAPartNet remain narrow in scope (covering only tens of categories), aggregate merely a few thousand assets, and contain uneven kinematic annotations. Consequently, feed-forward models trained on these benchmarks overfit and fail catastrophically when tested on unseen real-world object types.

Synthetic generation is a promising avenue to scale articulated asset creation, yet existing paradigms suffer from severe trade-offs. Feed-forward diffusion and autoregressive token models struggle to disentangle multi-part kinematic graphs with strict physical validity. Meanwhile, recent LLM/VLM-guided methods either restrict generation diversity by retrieving parts from pre-existing 3D libraries, or depend heavily on external graphics suites (such as Blender) to render multi-view images and motion keyframes for VLM-based visual critique. Such image-based loops are computationally expensive, slow, and fragile, precluding large-scale synthesis of tens of thousands of varied objects.

Designing an articulated mechanism naturally mirrors the hierarchical, recursive structure of software programs: breaking down an object into components, placing parts relative to parent frames, assigning joint degrees of freedom, enforcing contact constraints, and iteratively debugging mechanical interferences. This insight indicates that articulated generation can be structured as an agentic programming task. By equipping an LLM with a tailored geometric and kinematic SDK alongside a strictly bounded execution harness, the agent can synthesize and refine functional assets using deterministic structural and geometric feedback rather than noisy, expensive visual re-rendering. **Core idea: reframe articulated 3D asset generation into a code-authoring and test-driven edit-execute-repair loop against a domain-specific SDK and minimal sandboxed harness, enabling lightweight, scalable synthesis of physics-ready articulated objects without visual inspection.**

## Method

### Overall Architecture
Articraft operates as an agentic closed-loop system that takes a natural language description $x$ (optionally conditioned on a reference image) and outputs a program $y$ (`model.py`), which compiles into a fully articulated 3D asset $a$ comprising meshes, semantic part definitions, and URDF kinematics. The workflow proceeds through three stages: first, the LLM ingests the prompt alongside bounded SDK documentation to generate structured object code and automated test routines; second, the lightweight harness compiles the asset and runs structural quality-control checks, surfacing structured diagnostics; third, when validation detects floating parts or unintended intersections, the agent invokes read-only geometric probes to measure spatial relationships and applies targeted patches until all validation criteria pass.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Natural Language Description + Optional Image"] --> B["Domain-Specific Declarative Modeling<br/>Define semantic parts/geometry/kinematic joints"]
    B --> C["Sandboxed Minimal Workspace & Probing<br/>Restricted to single model.py and read-only tools"]
    C --> D["Test-Driven Geometric & Assembly Verification<br/>Baseline QC checks + dynamic pose assertions"]
    D -->|Failures or unintended overlaps| E["Multi-Turn Patch-Based Repair<br/>Lightweight feedback edit-execute-repair loop"]
    E --> C
    D -->|All validation criteria met| F["Simulation-Ready Articulated Asset<br/>URDF + clean collision meshes + inertial tensors"]
```

### Key Designs

**1. Domain-Specific Declarative Modeling: Decoupling complex mechanisms into parts and kinematics**
Directly prompting language models to write low-level CAD scripts (e.g., raw CadQuery) results in overly verbose programs that suffer from geometric drift, while outputting raw URDF XML divorces kinematics from geometry authoring. Articraft introduces a focused Python SDK providing both fundamental primitives (boxes, cylinders, spheres, cones) and parameterized high-level mechanical abstractions (barrel hinges, piano hinges, perforated vent grilles, wheel assemblies with spokes and tires, trunnion yokes, and swept profiles). Objects are authored around an `ArticulatedObject` tree containing named `Part` instances. Each part encapsulates visual meshes, materials, and automated inertial calculation based on geometry:
$$\text{Part} = \{V_i, M_i, T_i, \text{Inertial}(m, I)\}$$
Kinematic joints are first-class constructs explicitly declaring parent and child links, articulation type (revolute, prismatic, continuous, or fixed), spatial anchor origin $p \in \mathbb{R}^3$, motion axis vector $v \in \mathbb{R}^3$, and explicit motion bounds $[\theta_{\min}, \theta_{\max}]$. By providing rich procedural abstractions, programs remain compact (typically under 100 lines), maximizing LLM token efficiency while drastically reducing geometric syntax failures.

**2. Sandboxed Minimal Workspace & Probing: Eliminating irrelevant degrees of freedom**
General software engineering agents (such as SWE-agent or Claude Code) navigate entire file trees, invoke bash terminals, and refactor multi-file dependencies—behaviors that induce hallucinations and infinite loops when applied to 3D asset authoring. Articraft strictly bounds the agent workspace: only a single writable file (`model.py`) exists, while SDK documentation and example libraries are mounted read-only. The agent cannot run shell commands and is restricted to five atomic tools: reading documentation/code (`read_file`), pattern retrieval (`find_examples`), patching program text (`apply_patch` / `replace`), compilation and QC verification (`compile_model`), and running read-only inspection scripts (`probe_model`). The `probe_model` tool executes isolated Python snippets against the in-memory object model to return exact bounding boxes, inter-part clearance gaps, and coordinate transformations. This converts ambiguous visual reasoning into deterministic geometric measurements.

**3. Test-Driven Geometric & Assembly Verification: Unifying default QC with authored assertions**
Relying entirely on external vision models to critique 3D meshes is slow and computationally prohibitive, whereas pure compilation checks cannot detect whether a physical mechanism operates plausibly. Articraft mandates an explicit `run_tests()` function in `model.py` executed by the harness via a `TestContext`. The validation framework enforces a two-tier verification strategy. At the baseline tier, the harness automatically flags syntax crashes, topological disconnections (floating parts), ungrounded root nodes, and collision overlaps. At the domain tier, the agent authors customized assertions to verify kinematic viability, such as calling `expect_contact` to ensure hinge leaves touch door frames or `expect_within` to confirm drawers remain engaged in guide rails throughout their stroke. When intentional intersections occur—such as an axle shaft seated inside a wheel hub or guide rods sliding through bushings—the agent must explicitly declare scoped allowances (`ctx.allow_overlap(...)`). This dual system enforces strict mechanical validity across moving configurations without requiring full-pose sweep rendering.

### A Worked Example
Consider generating a rolling heavy-duty toolbox featuring recessed wheels, a hinged front door, and a telescoping pull handle:
1. **Workspace Grounding**: The agent invokes `read_file` on `docs/sdk/references/core-types.md` and `geometry/hinges.md`, and retrieves wheel/axle implementation snippets using `find_examples`.
2. **Initial Authoring & Compilation**: The agent uses `apply_patch` to draft `model.py`, instantiating the main chassis `body`, side wheels `wheel_0` / `wheel_1`, front hinged flap `front_door`, and telescoping `pull_handle`. Executing `compile_model` triggers a blocking failure: `status=failure failures=1`, indicating that `pull_handle` has a disconnected gap of $0.006\,\text{m}$ (`approx_gap=0.006m`) relative to the chassis, while the wheels exhibit unexempted mesh intersections with the housing.
3. **Geometric Probing & Scoped Correction**: The agent invokes `probe_model` to inspect the exact top-surface coordinate offset of the toolbox body. It then patches in rear guide bushings to bridge the pull handle mechanically. In `run_tests()`, it registers scoped exemptions: `ctx.allow_overlap('body', 'wheel_0', elem_a='axle_stub_0', elem_b='rim')` for axle capture, and wraps the handle in a pose test context `with ctx.pose({handle_joint: HANDLE_TRAVEL})` asserting that extended handle elevation exceeds its rest state by at least $0.25\,\text{m}$.
4. **Acceptance**: Re-running `compile_model` yields `status=success failures=0 warnings=0 notes=7`. The harness outputs a validated URDF equipped with collision hulls and realistic motion limits.

## Key Experimental Results

### Main Results
A large-scale double-blind perceptual study evaluated Articraft against four representative baselines across 46 PartNet-Mobility categories (230 benchmark prompts, 125 human evaluators, 5,000 comparative rankings). In addition, the utility of synthesized data was evaluated by augmenting the training set of Particulate (a transformer-based feed-forward articulation estimator) and testing on the real-world Lightwheel benchmark.

| Method / Evaluated Pipeline | Base Engine / Architecture | User Study Top-3 Rank ↑ | Rest-Pose Seg. mIoU ↑ | Articulated Geom. gIoU ↑ | Collision Pen. PC ↓ |
|---|---|---|---|---|---|
| Codex (Zero-shot) | GPT-5.3-Codex | 11.2% | - | - | - |
| URDF-Anything+ | Autoregressive Regression | 18.6% | - | - | - |
| PhysX-Anything | Single-Image Diffusion | 27.4% | - | - | - |
| Articulate-Anything | Retrieval + VLM Multi-Agent | 34.5% | - | - | - |
| **Articraft (Ours)** | GPT-5.4 | 48.2% | - | - | - |
| **Articraft (Ours)** | GPT-5.5 | **60.1%** | - | - | - |
| Particulate (Baseline) | Pretrained Checkpoint | - | 0.576 | 0.305 | 0.208 |
| **Particulate-Articraft** | **+ Articraft-10K Augmented** | - | **0.607** | **0.361** | **0.179** |

*Note: Particulate-Articraft augments training data with Articraft-10K, yielding consistent performance improvements on physical Lightwheel benchmarks.*

### Ablation Study
Using a standardized prompt for an articulated folding quadcopter drone, we evaluated how base model choices and reasoning effort tiers affect generated asset complexity, code validity, and compute cost.

| Base Model / Provider | Reasoning Effort Level | Turns | Cost (USD) | Visual Elements Count | Prompt / Output Tokens |
|---|---|---|---|---|---|
| OpenAI GPT-5.5 | Low | 17 | $0.60 | 39 | 362K / 4.8K |
| OpenAI GPT-5.5 | Medium | 15 | $1.08 | 51 | 398K / 11.1K |
| **OpenAI GPT-5.5** | **High** | 22 | $1.37 | **78** | 961K / 19.2K |
| Google Gemini 3.1 Pro | High | 26 | $3.14 | 13 | 1.54M / 5.3K |
| Anthropic Claude Opus 4.7 | High | 26 | $1.97 | 43 | 1.61M / 27.6K |

### Key Findings
1. **Task-specific harness beats unconstrained models**: Prompting an unassisted frontier model (Codex) to produce URDF XML directly achieved only an 11.2% user preference rate due to missing linkages and invalid axes. Articraft with the same model class scored 60.1%, proving that domain-specific SDK boundaries are decisive.
2. **Substantial out-of-distribution gains**: In per-category breakdowns on the Lightwheel benchmark, base Particulate failed on unseen kitchen appliances (yielding negative gIoU on Range Hoods and Stand Mixers). Adding Articraft-10K boosted articulated gIoU on Range Hoods from -0.088 to +0.214, and Stand Mixers from -0.083 to +0.146, confirming that diverse synthetic data successfully bridges domain distribution gaps.
3. **Reasoning effort controls geometric fidelity**: Increasing reasoning effort from Low to High maintained clean kinematic topology while expanding structural detail (visual components scaled from 39 to 78), directly translating inference tokens into finer-grained functional geometries.

## Highlights & Insights
- **Rendering-free lightweight agent loop**: Prior 3D generation agents depend on multi-view rendering and VLM inspection, incurring prohibitive latency and GPU compute. Articraft demonstrates that symbolic compiler diagnostics, bounding-box collision tests, and deterministic Python probes suffice to produce structurally sound articulated assets, driving average synthesis cost down to ~$1.14 per asset.
- **Unifying programmatic testing with physical verification**: Embedding `run_tests()` into `model.py` mirrors modern software test-driven development. Coupling strict assertions (`expect_within`, `expect_contact`) with explicit white-listing (`allow_overlap`) prevents false-positive interference errors during mechanical nesting while forbidding ungrounded parts.
- **Direct physics engine ingestibility**: Assets generated by Articraft compile natively into URDF with valid inertial matrices and clean collision hulls. They can be deployed immediately in NVIDIA Isaac Sim and VR manipulation pipelines, enabling Franka robotic arms to grasp handles and turn knobs without manual asset cleanup.

## Limitations & Future Work
- **Irregular organic surface synthesis**: The SDK focuses on geometric solids, sweeps, and CSG Boolean operations. Modeling highly irregular, non-parametric ergonomic shapes (such as stylized handles or organic fluid contours) remains challenging and occasionally exhibits polygonal distortion.
- **Absence of global aesthetic evaluation**: While automated geometric checks prevent topological and kinematic defects, they do not assess higher-level aesthetic proportion. In rare failure cases, assets compile cleanly and satisfy all tests yet appear visually awkward.
- **Kinematic constraints restricted to open chains**: Current kinematic bindings prioritize serial, branching tree linkages (revolute, prismatic, continuous). Complex closed-loop linkages (e.g., planar four-bar/six-bar mechanisms) and flexible elements (cables, springs) are not yet natively supported in the abstraction layer.

## Related Work & Insights
- **vs Articulate-Anything (ICLR 2025)**: Articulate-Anything relies on retrieving pre-made part meshes from static 3D libraries, bounding its category diversity. Articraft constructs geometries programmatically from scratch, generalizing across 245 object categories without costly visual re-rendering.
- **vs SWE-agent / Codex**: General-purpose coding agents become lost when navigating arbitrary shell environments and multi-file codebases for 3D tasks. Articraft restricts the agent to a single writable file and supplies domain-specific geometric inspection tools, ensuring robust task completion.
- **vs Infinigen-Sim**: Infinigen-Sim requires human graphics engineers to manually program procedural generators per object class. Articraft leverages LLM code generation priors to interpret free-form natural language prompts, reducing the human authoring barrier for novel articulated classes to near zero.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneeringly frames articulated 3D generation as an edit-execute-repair coding loop over a domain SDK, eliminating external rendering dependencies]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive validation comprising 5,000 blind user rankings, per-category articulation metrics, Isaac Sim robot simulations, and VR deployment]
- Writing Quality: ⭐⭐⭐⭐⭐ [Extremely lucid system architecture breakdown with detailed tool contracts and auditable agent traces]
- Value: ⭐⭐⭐⭐⭐ [Releases Articraft-10K spanning 245 categories and 10K+ assets, filling a critical data gap for embodied AI and physical simulation]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] UnfoldArt: Zero-Shot Recovery of Full Articulated 3D Objects from Text or Image](https://en.papernotes.org/NeurIPS2026/3d_vision/unfoldart_zero-shot_recovery_of_full_articulated_3d_objects_from_text_or_image/)
- [\[NeurIPS 2026\] BrickAnything: Geometry-Conditioned Buildable Brick Generation with Structure-Aware Tokenization](https://en.papernotes.org/NeurIPS2026/3d_vision/brickanything_geometry_conditioned_buildable_brick_generation_with_structure_awa/)
- [\[NeurIPS 2026\] RayTun3R: Online Camera Adaptation in 3D Foundation Models](https://en.papernotes.org/NeurIPS2026/3d_vision/raytun3r_online_camera_adaptation_in_3d_foundation_models/)
- [\[NeurIPS 2026\] TrackFish3D: Self-Supervised 3D Tracking of Schooling Fish from Multi-view Videos](https://en.papernotes.org/NeurIPS2026/3d_vision/trackfish3d_self_supervised_3d_tracking_of_schooling_fish_from_multi_v/)
- [\[NeurIPS 2026\] GReFEM: Multimodal LLMs as Zero-Shot Semantic Assistants for Physics-Guided 3D Mesh Refinement](https://en.papernotes.org/NeurIPS2026/3d_vision/grefem_multimodal_llms_as_zero_shot_semantic_assistants_for_physics_gui/)

</div>

<!-- RELATED:END -->
