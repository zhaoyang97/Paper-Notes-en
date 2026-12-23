---
title: >-
  [Paper Note] 4DCodeBench: Benchmarking Agents on Inverse Graphics of Dynamic Scenes
description: >-
  [ICLR 2027][Code Intelligence][4D Inverse Graphics] 4DCodeBench evaluates multimodal coding agents on reconstructing 100 real and 100 synthetic dynamic videos as executable 4D graphics programs, showing that dynamics reconstruction still lags far behind appearance and static geometry.
tags:
  - ICLR 2027
  - Code Intelligence
  - 4D Inverse Graphics
  - Coding Agents
  - Dynamic Scene Reconstruction
date: 2026-12-19
content_hash: e6665e9aa9314ff1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/code_intelligence/4dcodebench_benchmarking_agents_on_inverse_graphics_of_dynamic_scenes/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/code_intelligence/4dcodebench_benchmarking_agents_on_inverse_graphics_of_dynamic_scenes/) for clean math rendering, diagrams, and cross-venue search.

# 4DCodeBench: Benchmarking Agents on Inverse Graphics of Dynamic Scenes

**Conference**: ICLR 2027  
**arXiv**: [2610.03715](https://arxiv.org/abs/2610.03715)  
**Code**: [https://github.com/4DCodeBench/4DCodeBench](https://github.com/4DCodeBench/4DCodeBench)  
**Area**: Code Intelligence  
**Keywords**: 4D inverse graphics, coding agents, dynamic scene reconstruction, physical simulation, benchmark evaluation  
**Web**: [https://en.papernotes.org/ICLR2027/code_intelligence/4dcodebench_benchmarking_agents_on_inverse_graphics_of_dynamic_scenes/](https://en.papernotes.org/ICLR2027/code_intelligence/4dcodebench_benchmarking_agents_on_inverse_graphics_of_dynamic_scenes/)  

## TL;DR
4DCodeBench introduces a 200-scene benchmark (100 real-world videos and 100 simulator-backed synthetic scenes with 4D ground truth) requiring multimodal coding agents to reconstruct dynamic videos as executable 4D graphics programs; evaluating 18 frontier models reveals that dynamics reconstruction consistently lags behind appearance and static geometry (even the top model, GPT-6 Astra [Max], scores 0.91 on static families vs. 0.67 on dynamic families).

## Background & Motivation
Classical inverse graphics typically fits parameters of a prescribed geometric or physical model to visual observations. Reformulating inverse graphics as executable program synthesis shifts model specification itself into the inference loop: the agent must decide both what 3D geometry to build and what physical abstraction best captures how objects move and interact. Dynamic scenes sharpen this challenge considerably, because fluid flow, elastic or plastic deformation, cloth folding, and material fracture involve large shape changes, topology changes, and multi-material coupling that go well beyond static object placement or camera recovery.

Existing benchmarks leave a clear gap in testing this capability. Physical reasoning suites such as PhysBench, IntPhys 2, and QuantiPhy probe dynamics indirectly through VQA, outcome prediction, or video plausibility without forcing models to commit to an inspectable, executable 4D state. Meanwhile, recent code-based world benchmarks either address forward text-to-simulation generation (PhysCodeBench, Code2Worlds), focus on static 3D assets or moving-camera indoor layouts (3DCodeBench, BVB), or restrict inverse reconstruction to synthetic rigid bodies or 2D physics (VisPhyWorld, MPMWorlds, SceneActBench). Building a unified 4D inverse graphics benchmark has been difficult because real videos lack 3D/4D ground truth, no single physics engine spans all continuum phenomena, and pixel-space comparison alone cannot verify whether an agent recovered genuine underlying geometry and motion.

With multimodal coding agents now capable of iterative write-run-render-compare loops inside isolated GPU containers, it has become feasible to evaluate dynamic world understanding directly through executable graphics code. Rather than mandating a single simulation engine, the authors leave dynamics implementation unconstrained so that each agent's modeling choice—analytic formulas, keyframing, Blender physics, or custom GPU solvers—becomes part of the scientific investigation. **Core idea: formulate 4D inverse graphics as simulator-agnostic executable code generation over 200 real and synthetic dynamic scenes spanning four matter families, paired with a five-family geometric/dynamic evaluation suite and human-aligned VLM judging to diagnose where coding agents succeed and fail in modeling physical dynamics.**

## Method

### Overall Architecture
4DCodeBench structures evaluation around a video-in, 4D-program-out pipeline. Given only a reference RGB video—stripped of scene names, object lists, or textual hints—a coding agent operates inside a sandboxed GPU container to write standalone code that deterministically reconstructs per-frame 3D geometry, persistent dynamic matter states, and a matching Blender render without reading the reference video at regeneration time. Submitted worlds then pass through automated executability checks, a five-family reconstruction suite tailored to real and synthetic ground truth, dual-gated VLM visual question answering, and pairwise Elo ranking calibrated against large-scale human preferences.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Dual-Source 4D Scene Curation<br/>100 real videos + 100 synthetic scenes"] --> B["Simulator-Agnostic 4D Code Task<br/>Sandboxed execution + explicit world/ export"]
    B -->|Video & 4D world validation| C["Five-Family Automated Evaluation<br/>Perceptual / 2D·3D Dynamics / 2.5D·3D Geom."]
    B -->|16-frame render + paired videos| D["Dual-Gated VQA & Human-Aligned Elo<br/>1,251 questions + Bradley-Terry Elo"]
    C --> E["Leaderboard & Failure Mode Diagnostics"]
    D --> E
```

### Key Designs

**1. Dual-Source 4D Scene Curation: Pairing real-world complexity with exact 4D ground truth**

Real videos capture rich lighting, textures, and unmodeled real-world physics but lack 3D ground truth, whereas synthetic scenes rely on simulator approximations while providing exact per-frame geometry and particle trajectories. 4DCodeBench balances both by curating 100 real-world clips and constructing 100 synthetic scenes. The real split draws from physics video benchmarks (51 clips, e.g., WISA-80K and Physics-IQ), robotic manipulation datasets (21 clips, e.g., ABC-130K, T-Rex, and Robo360), and web footage (28 clips), prioritizing stationary cameras, minimal occlusion, continuous unedited motion, and excluding humans and animals to isolate material dynamics. All videos are capped at 60 fps, with real clips capped at 300 frames. The synthetic split uses 13 physics simulators rendered uniformly in Blender, with over two-thirds generated by specialized solvers beyond Blender's built-in physics—including libuipc, PPF, SPlisHSPlasH, Genesis, and specialized MPM variants (MLS-MPM, CK-MPM, AnisoMPM, CD-MPM, HOT, IQ-MPM, Silly Rubber)—alongside three new MPM constitutive models added to Genesis for viscoplastic fluids, Stomakhin snow, and Drucker-Prager sand.

Across both splits, scenes are organized hierarchically into four primary matter families: rigid and articulated bodies, deformable solids (hyperelastic, viscoelastic, elastoplastic), co-dimensional structures (cloth, shells, rods), and flowing materials (granular media, Newtonian fluids, viscoplastic fluids). Overall, 83% of scenes involve multiple dynamic objects and 66% feature multi-material coupling (such as rigid-fluid, rigid-deformable, and deformable-co-dimensional interactions), while also distinguishing passive physical evolution from externally driven motion such as robotic manipulation.

**2. Simulator-Agnostic 4D Code Task: Enforcing explicit world states over pixel-level shortcuts**

To ensure agents genuinely reconstruct 3D structure and physical evolution rather than copying pixels or bypassing geometry, the task formalizes 4D inverse graphics as generating an executable program set $\Gamma = \mathcal{A}(x_{\mathrm{ref}})$ that exposes an explicit geometric state $s_\Gamma(t)$ at every evaluated timestep and renders it in Blender via $\mathcal{R}_\Gamma$ at matching resolution, frame count, and frame rate, without accessing $x_{\mathrm{ref}}$ during regeneration. Inside each Ubuntu/CUDA container, agents receive Blender 5.2, offline Blender API docs, NumPy, SciPy, PyTorch, Taichi, Warp, and Trimesh, with full freedom to implement motion via analytic expressions, keyframing, Blender physics, or custom GPU solvers.

Each submission must deliver two directories: `solution/` (including a deterministic `build.sh`) and `world/` containing `camera.json` (fixed pinhole intrinsics and camera-to-world extrinsics), `render.mp4`, per-frame topology-flexible meshes (`meshes/<id>.npz`), persistent 3D point trajectories (`dynamics/<name>.npz`), and optional Eulerian fluid bakes (`solver/` with `manifest.json` for identity-less liquids such as Mantaflow). A public offline checker (`python -m checker`) catches syntax and schema mistakes early; empirically, only 5.4% of video-valid runs fail 4D world validation ($\le 2.5\%$ for proprietary models), confirming that benchmark scores reflect 4D reasoning and physics modeling rather than formatting friction.

**3. Five-Family Automated Evaluation: Probing appearance, geometry, and dual-view 3D dynamics**

Because ground-truth supervision is asymmetric across splits, the automated suite spans five metric families normalized to $[0, 1]$ (with non-executable submissions penalized with worst-case values, and the Overall score averaging all five families). On all 200 scenes, Perceptual computes mean frame-wise DINOv3 class-token cosine similarity, while Dynamic IoU measures foreground overlap of moving objects while ignoring a thin boundary band. On real videos, reference depth, optical flow, and 2D tracks are extracted from the source video via Video Depth Anything, RAFT, and CoTracker3, whereas the reconstruction's depth, flow, and 2D tracks are computed analytically by rasterizing and projecting the submitted 4D world—preventing visually plausible renders with broken geometry from gaming the metrics. Flow compares unordered velocity distributions per moving frame via normalized sliced Wasserstein distance, and Track2D compares long-range trajectories via capped Dynamic Time Warping (DTW).

On synthetic scenes, camera convention bugs in Blender can otherwise cause catastrophic misalignment despite valid geometry. The evaluator therefore fits two trimmed ICP similarity transforms—one on frame-0 visible surfaces and one on dynamic object trajectories—retains the better registration, and evaluates static accuracy via capped symmetric Chamfer distance (Scene 3D). For 3D Dynamics, the benchmark pairs complementary Lagrangian and Eulerian views: Trajectory DTW solves a Hungarian one-to-one assignment between uniformly sampled 3D matter paths to test whether the right matter follows the right trajectory over time:

$$\mathrm{TrajDTW} = 1 - \frac{1}{n}\sum_{i}\frac{\min\big(\mathrm{DTW}(\tau_i, \hat{\tau}_{\pi(i)}), \kappa\big)}{\kappa}$$

Meanwhile, EMD step evaluates instantaneous 3D displacement distributions per frame using sliced Wasserstein distance normalized by total motion, capturing global speed and direction without requiring persistent particle identity. Structural mesh checks (watertightness, manifoldness, non-degeneracy, self-intersection, and interpenetration) are tracked separately as diagnostics outside the Overall score.

**4. Dual-Gated VQA and Human-Aligned Pairwise Elo: Anchoring semantic judgment to human perception**

Low-level geometric metrics cannot directly verify semantic physical outcomes such as whether two bodies collided or a material fractured. The authors therefore author 1,251 binary scene-specific VQA questions across four categories—initial state (371), final state (354), key events (308), and contact (218)—evaluated by Gemini 3.8 Flash on 16 frames of the reconstructed render without seeing the reference video. To prevent blank or irrelevant renders from scoring near chance, a two-stage gate first flags flat or edgeless frames and then verifies whether the scene's primary dynamic object is present; failing either gate (or failing to produce a video) marks all questions for that scene incorrect so every model is graded on the full 1,251-question set.

For holistic ranking, the benchmark pairs VLM pairwise judging (Gemini 3.8 Flash comparing two anonymous 3 fps renders against the reference video) with a large-scale human preference study covering 17 models and 3,587 judgments from 76 participants. Model pairs are sampled adaptively by expected confidence-interval shrinkage and aggregated into Elo ratings using a weighted Bradley-Terry model.

## Key Experimental Results

### Main Results
The benchmark evaluates 18 multimodal coding models (10 proprietary configurations and 8 open-weight models) across all 200 scenes—totaling 3,600 runs, 5,983 compute hours, and $16,495 in API/compute cost. Overall executability reaches 90.1% ($\ge 96.5\%$ across every proprietary model and 29.0%–95.5% across open-weight models). The table below summarizes the headline quantitative findings reported in the paper:

| Evaluation Dimension / Model | Key Metric & Value | Note |
|---|---|---|
| Top-5 Overall Ranking | GPT-6 Astra [Max] (0.791) > Opus 5.5 [High] > Astra [High] (0.77) > Fable 5.1 [High] > Astra [Low] (0.726) | Proprietary models consistently outperform open-weight models |
| Static vs. Dynamic Gap (Astra [Max]) | Static families 0.91 vs. Dynamic families 0.67 | All 18 models score substantially higher on appearance/3D geometry than on 2D/3D dynamics |
| Mean Per-Scene VQA Accuracy | Astra [Max] 87.6% / Astra [High] 85.0% / Fable [High] 78.8% / Astra [Low] 78.2% / GLM [Max] 29.5% | Astra [Max] solves every question on 59% of scenes; Mistral solves none on 94% |
| Synthetic vs. Real Generalization (VQA) | Astra [Max]: 0.90 synth → 0.85 real; Opus 5.5 [High]: 0.88 synth → 0.78 real | Most models drop sharply on real videos; Astra [Max] generalizes best |
| Human Alignment | VLM Elo vs. Human Elo $\rho = 0.980$; Overall vs. Human Elo $\rho = 0.96$ | 89.3% human-VLM agreement ($\kappa = 0.761$) on 916 shared pairs, close to 92.1% inter-human agreement ($\kappa = 0.816$) |

### Ablation Study
The paper analyzes test-time reasoning scaling within GPT-6 Astra (Low / High / Max) alongside how different models implement motion (Table A4) and spend tokens (Table A5):

| Config (GPT-6 Astra) | Overall | 2D Dynamics | 3D Dynamics | VQA Accuracy | Output Tokens / Task | Cost / Task |
|---|---|---|---|---|---|---|
| Low | 0.726 | 0.48 | 0.63 | 78.2% | 13K (0.01M) | $3.5 |
| High | 0.77 | 0.55 | 0.69 | 85.0% | 29K (0.03M) | — |
| Max | 0.791 | 0.60 | 0.73 | 87.6% | 67K (0.07M) | $11.3 |

| Representative Model | Blender Physics | Custom Sim. | Analytic | Keyframed | Cache Read (M) | Output (M) |
|---|---|---|---|---|---|---|
| Claude Opus 5.5 [High] | 15% | 61% | 22% | 2% | 12.05 | 0.11 |
| Claude Fable 5.1 [High] | 22% | 44% | 27% | 7% | 11.58 | 0.14 |
| GPT-6 Astra [Max] | 8% | 24% | 63% | 5% | 5.96 | 0.07 |
| Qwen3.8 Flash [XHigh] | 6% | 45% | 45% | 4% | 65.70 | 1.51 |
| DeepSeek v4.1 Flash [High] | 10% | 25% | 56% | 7% | 31.69 | 0.13 |
| GPT-5.6 Terra [High] | 0% | 0% | 100% | 0% | 1.36 | 0.02 |
| Pooled (all 18 models) | 10% | 19% | 67% | 3% | — | — |

### Key Findings
- **Dynamics is the universal bottleneck across all 18 models**: Perceptual and 3D Geometry scores consistently exceed 2D and 3D Dynamics, and VQA accuracy is reliably higher on initial-frame questions than on final-frame or key-event questions, showing that agents infer static layout far better than physical evolution.
- **Within-model reasoning scales monotonically, but cross-model token volume does not**: Raising Astra's reasoning effort from Low to Max boosts 2D Dynamics by +0.12 and 3D Dynamics by +0.10. Across different models, however, raw agent steps and total tokens have negligible correlation with Overall score ($|\rho| \le 0.10$)—for instance, Qwen3.8 Flash [XHigh] averages 752 steps and 1.51M output tokens yet ranks 11th. Because render-and-compare loops repeatedly resend context, 97% of all tokens are cache reads.
- **Top models diverge sharply in dynamics abstractions**: Pooled across all runs, 67% of solutions rely on analytic motion (splines, prescribed vertex maps, ballistic equations) and 19% on custom simulations (318 using explicit schemes such as PBD/XPBD or MPM/MLS-MPM; 155 on Taichi and 102 on Warp). Leading models sit at opposite ends: Opus 5.5 [High] writes custom simulations in 61% of tasks, whereas first-place Astra [Max] uses analytic motion in 63%—for example, advancing an analytic cohesive fracture front on a tearing bread loaf rather than building an MPM solver.
- **Scene ontology exposes distinct failure regimes**: Compared to synthetic scenes, real videos reduce standardized VQA and Perceptual scores by $-0.73$ and $-0.88$, yet agents paradoxically spend 17% fewer tokens on real footage. Multi-material coupling similarly hurts VQA ($-0.57$) and Perceptual ($-0.39$); co-dimensional scenes degrade 2D Dynamics ($-0.35$) and 2.5D Geometry ($-0.76$); and driven scenes yield higher 3D Geometry ($+0.46$) but lower VQA ($-0.30$).
- **Mesh validity inversely tracks reconstruction fidelity**: Weaker models such as Muse Glimmer [High] top watertightness and manifoldness checks by emitting simple geometric primitives, whereas Astra [Max] scores only 0.830 on watertightness precisely because it attempts intricate fractured fragments, thin shells, and fluid surfaces.

## Highlights & Insights
- **Analytic rasterization of 4D worlds for real-video evaluation**: Rather than running vision estimators on rendered pixels—which could reward surface-level texture matching—the evaluator derives depth, optical flow, and 2D tracks directly from the submitted 4D geometry and camera. This closes appearance-only shortcuts and verifies that the underlying 3D scene actually moves as rendered.
- **Lagrangian plus Eulerian 3D dynamics metrics**: Combining Hungarian-matched Trajectory DTW with frame-wise sliced Wasserstein displacement distributions (EMD step) captures both persistent matter transport and instantaneous velocity fields, accommodating both deformable solids and identity-less fluids. Concordance analysis confirms Trajectory DTW is the most independent metric ($\rho = 0.39\text{--}0.50$ with other metrics).
- **Dual-gated VQA and decoupled mesh diagnostics**: Gating blank renders and missing primary objects prevents broken submissions from inflating binary VQA averages, while keeping mesh-integrity metrics outside the Overall score avoids penalizing complex fracture and fluid meshes. Both practices transfer cleanly to any 3D/4D generative or world-modeling benchmark.
- **Exposing the analytic-vs-simulation strategic divide**: Discovering that the top-ranked model relies predominantly on analytic motion while its closest rival writes custom physical solvers reframes the research question from "can agents write graphics code?" to "when does true physics simulation actually beat clever kinematic abstraction?"

## Limitations & Future Work
- **Reconstruction fidelity does not test physical generalization**: As the authors note, matching a single observed video allows prescribed or analytic trajectories to score highly without capturing true physical laws. Future benchmarks should introduce counterfactual interventions—altering initial conditions, external forces, or prediction horizons—to test whether synthesized programs generalize like real world models.
- **Final-submission evaluation hides iterative dynamics**: Scoring only the final artifact leaves open how reconstruction quality evolves across render-and-compare rounds, where gains plateau, and how effectively different agents leverage visual feedback to debug physics code.
- **Real-video scope and monocular estimator noise**: The real split excludes humans, animals, strong camera motion, and six scenes with transparent main objects (where surface rasterization misses background geometry). Reference 2D/2.5D signals on real clips also depend on off-the-shelf RAFT, CoTracker3, and Video Depth Anything predictions, which can be noisy under rapid motion or occlusion.
- **Single-run variance and pairwise judge resolution**: Each model is evaluated once per scene without multi-seed variance estimates, and individual VLM pairwise judgments approach chance for models separated by fewer than 50 Elo points (reaching 75% agreement at 132 points and 90% at 343 points).

## Related Work & Insights
- **vs 3DCodeBench & BVB**: 3DCodeBench evaluates programmatic 3D object modeling from text or images, and BVB reconstructs primarily static indoor scenes under moving cameras. 4DCodeBench minimizes camera motion to isolate physical scene dynamics—deformation, collision, flow, and fracture—and adds direct 3D/4D ground-truth evaluation on synthetic scenes.
- **vs PhysCodeBench & Code2Worlds**: Both target forward physics simulation from text descriptions, where generated programs only need to satisfy open-ended prompts rather than match a concrete visual observation. 4DCodeBench tackles the far tighter inverse graphics problem conditioned purely on raw video.
- **vs VisPhyWorld, MPMWorlds & $\Delta$ynamics**: VisPhyWorld and MPMWorlds are restricted to synthetic simulations (with MPMWorlds limited to 2D), while $\Delta$ynamics and SceneActBench focus mainly on rigid and articulated systems. 4DCodeBench unifies real-world footage and multi-solver synthetic 4D ground truth across rigid, deformable, co-dimensional, and flowing matter.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates dynamic 4D inverse graphics as simulator-agnostic executable code generation with paired real and multi-solver synthetic scenes, establishing a fresh evaluation paradigm.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Benchmarks 18 proprietary and open-weight models across 3,600 sandboxed runs, 3,587 human judgments, and deep analyses of motion-modeling strategies and compute efficiency.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear structure, transparent mathematical definitions, well-documented container/export specs, and high-signal diagnostic figures.
- Value: ⭐⭐⭐⭐⭐ Pinpoints the core gap between static reconstruction and physical dynamics in frontier multimodal coding agents, offering a durable testbed for world modeling and embodied AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Knowing When to Stop: The Evidence–Action Gap in Coding Agents](knowing_when_to_stop_the_evidenceaction_gap_in_coding_agents.md)
- [\[NeurIPS 2026\] SWE Atlas: Benchmarking Coding Agents Beyond Issue Resolution](../../NeurIPS2026/code_intelligence/swe_atlas_benchmarking_coding_agents_beyond_issue_resolution.md)
- [\[NeurIPS 2026\] SlopCodeBench: Benchmarking How Coding Agents Degrade Over Long-Horizon Iterative Tasks](../../NeurIPS2026/code_intelligence/slopcodebench_benchmarking_how_coding_agents_degrade_over_long-horizon_iterative.md)
- [\[NeurIPS 2026\] SWE-Chain: Benchmarking Coding Agents on Chained Release-Level Package Upgrades](../../NeurIPS2026/code_intelligence/swe-chain_benchmarking_coding_agents_on_chained_release-level_package_upgrades.md)
- [\[ICLR 2026\] InnoGym: Benchmarking the Innovation Potential of AI Agents](../../ICLR2026/code_intelligence/innogym_benchmarking_the_innovation_potential_of_ai_agents.md)

</div>

<!-- RELATED:END -->
