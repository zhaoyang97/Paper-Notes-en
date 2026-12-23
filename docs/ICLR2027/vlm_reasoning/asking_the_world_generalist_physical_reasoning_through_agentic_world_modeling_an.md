---
title: >-
  [Paper Note] Asking the World: Generalist Physical Reasoning through Agentic World Modeling and Probing
description: >-
  [ICLR 2027][VLM Reasoning][Physical Reasoning] Asking the World (ATW) introduces a training-free two-stage agent that calibrates and probes executable multiphysics worlds in Warp-based PolyWorld Engine, achieving 80.82% on CLEVRER, 70.56% on ContPhy, and 71.67% on real-world scenarios.
tags:
  - ICLR 2027
  - VLM Reasoning
  - Physical Reasoning
  - Agentic World Modeling
  - Multiphysics Simulation
  - System Identification
date: 2026-12-19
content_hash: 54197e02eab94f63
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/vlm_reasoning/asking_the_world_generalist_physical_reasoning_through_agentic_world_modeling_an/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/vlm_reasoning/asking_the_world_generalist_physical_reasoning_through_agentic_world_modeling_an/) for clean math rendering, diagrams, and cross-venue search.

# Asking the World: Generalist Physical Reasoning through Agentic World Modeling and Probing

**Conference**: ICLR 2027  
**arXiv**: [2609.39135](https://arxiv.org/abs/2609.39135)  
**OpenReview**: [https://openreview.net/forum?id=68GxE5Vrso](https://openreview.net/forum?id=68GxE5Vrso)  
**Paper**: [Project Page](https://asking-the-world.github.io/)  
**Area**: VLM Reasoning  
**Keywords**: physical reasoning, agentic world modeling, multiphysics simulation, system identification, counterfactual reasoning  
**Web**: [https://en.papernotes.org/ICLR2027/vlm_reasoning/asking_the_world_generalist_physical_reasoning_through_agentic_world_modeling_an/](https://en.papernotes.org/ICLR2027/vlm_reasoning/asking_the_world_generalist_physical_reasoning_through_agentic_world_modeling_an/)  

## TL;DR
Asking the World (ATW) is a training-free generalist physical reasoning agent that decouples World Modeling and World Probing over a Warp-based multiphysics simulator (PolyWorld Engine) with CEM system identification, reaching 80.82% on CLEVRER, 70.56% on ContPhy, and 71.67% across three real-world video scenarios.

## Background & Motivation
Answering physical questions from video—about latent material properties, future trajectories, or counterfactual interventions—demands reasoning well beyond visible pixels. Current approaches split into two paradigms with complementary failure modes. Direct or post-trained vision-language models (such as GPT-5.5, Video-R1, and Chain-of-Frames) bring broad visual and semantic priors, yet they lack explicit physical modeling and validation, frequently breaking physical consistency under multi-body collisions, continuum deformation, or hypothetical edits. Conversely, physics-grounded pipelines (such as PAC-NeRF, PhysGaussian, PhysMind, and LLMPhy) recover explicit physical evidence, but they typically hard-code a single material family, fixed geometric representation, or rigid inference workflow, preventing generalization across rigid bodies, soft bodies, cloth, ropes, fluids, and diverse question types.

The underlying tension is that generalist physical question answering has no fully observed target 3D scene against which every reconstruction step can be mechanically verified: the agent itself must decide which entities, physical abstractions, and hypothetical experiments matter for the question at hand. Committing to a fixed reconstruction-and-simulation pipeline either wastes computation on irrelevant scene details or fails silently when perception misses an object or assumes the wrong material law; relying on a VLM alone cannot reliably roll out coupled contact and continuum dynamics.

To resolve this, the paper reframes physics simulation from a passive downstream tool into an interactive workspace that an agent can build, revise, and interrogate on demand. **Core idea: decompose generalist physical reasoning into two consecutive, stage-adaptive agent phases—World Modeling calibrates a task-sufficient executable world in PolyWorld Engine via on-demand perception and CEM system identification, and World Probing conducts non-destructive queries, rollouts, and counterfactual branches on that committed world to answer from execution evidence.**

## Method

### Overall Architecture
Given an input video and its associated set of physical questions, ATW avoids reconstructing every visible detail and instead builds a task-sufficient executable world before running question-directed physical experiments. Control transitions strictly one-way from World Modeling to World Probing, while each stage retains its own observe-execute-feedback loop so the agent can recover from missing masks, mismatched material hypotheses, or misdirected intervention targets.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    A["Input Video + Physical Questions"] --> B["Two-Stage One-Way Agent Architecture<br/>Start World Modeling"]
    subgraph M["On-Demand Grounding & CEM System Identification"]
        direction TB
        B --> C["Visual Grounding & Representation Routing<br/>SAM 3 / Track4World / SAM 3D"]
        C --> D["PolyWorld Engine Semantic Multiphysics Interface<br/>Rigid / Soft / Cloth / Rope / Fluid"]
        D --> E["CEM System Identification<br/>Progressive-Horizon Dynamics Fitting"]
        E -->|High Discrepancy or Wrong Model| C
    end
    E -->|Commit Read-Only Base World| F["Question-Conditioned Probing & Evidence-Based Answering<br/>Property Readout / Rollout / Counterfactual Branching"]
    F -->|Missing Evidence or Wrong Target| F
    F --> G["Evidence-Grounded Final Answer"]
```

### Key Designs

**1. Two-Stage One-Way Agent Architecture: Decoupling world calibration from question experimentation with stage-local correction**

Mixing scene calibration and question-answering trials inside a single unconstrained loop risks letting the agent tweak physical parameters post hoc to fit a preferred answer option. ATW prevents this by separating the modeling policy and probing policy across a one-way commit boundary:

$$\mathcal{W}^{\star} = \mathcal{A}_{\mathrm{M}}(\mathcal{V}, \mathcal{Q}), \qquad \mathcal{E}_{i} = \mathcal{A}_{\mathrm{P}}(\mathcal{W}^{\star}, q_{i}), \qquad \hat{a}_{i} = \operatorname{Answer}(q_{i}, \mathcal{E}_{i})$$

During World Modeling, the agent inspects the video and all associated questions to route between 3D and planar representations (for instance, choosing 3D when occlusion separates visible mask boundaries from physical contact surfaces or when out-of-plane folding occurs), selects task-relevant entities, assigns material models, and fits latent parameters. Whenever intermediate inspections expose a missing object mask, wrong identity binding, or persistent trajectory mismatch (such as treating a deforming soft ball as rigid), feedback stays internal to World Modeling and triggers re-segmentation, model replacement, or re-fitting before committing $\mathcal{W}^{\star}$. Once committed, $\mathcal{W}^{\star}$ becomes a fixed read-only base world for World Probing: execution feedback can redirect the next probe or fix a mistargeted intervention, but it never reopens World Modeling, ensuring physical consistency and amortizing calibration across all questions on the same video.

**2. PolyWorld Engine Semantic Multiphysics Interface: Exposing unified Warp simulation through provenance-tracked primitives**

Prior physics-grounded reasoners are typically locked into a single solver or brittle hand-crafted scripts, making it impractical to handle heterogeneous materials and coupled interactions within one agent loop. The authors build PolyWorld Engine on NVIDIA Warp to unify rigid bodies, soft bodies, cloth, ropes, fluids, and their coupled interactions in a shared GPU-accelerated scene with reusable simulation buffers.

Rather than asking the VLM to synthesize fragile low-level simulator code, PolyWorld exposes four families of high-level semantic operations conditioned on the active physical systems: world construction (binding entities, assigning models, initializing states, and fitting parameters), world inspection (viewing rendered frames, reading properties, and querying trajectories or events), world experimentation (continuing dynamics, applying interventions, branching rollouts, and comparing worlds), and execution control (inspecting tool constraints, revisiting stored evidence, and recovering from errors). Every returned artifact records its source world, participating objects, temporal scope, and execution status, while interventions branch non-destructively from the calibrated base world so candidate counterfactuals never corrupt one another.

**3. On-Demand Grounding & CEM System Identification: Driving heterogeneous parameter calibration and hypothesis revision from visual discrepancy**

To avoid forcing every video through an expensive full-scene 3D reconstruction pipeline, ATW requests only the visual evidence required by the chosen physical representation. A VLM-guided SAM 3 agent enumerates foreground entities and static constraints, picks clear seed frames, verifies candidate masks, and propagates stable object-level tracks across the video. Depending on the representation route, ATW invokes Track4World (backed by Depth Anything 3) for dense world-centric 3D tracking, camera calibration, and scene point clouds, alongside SAM 3D Objects and FoundationPose when canonical rigid geometry and reference-frame 6D pose alignment are needed.

Given visual observations, PolyWorld maps forward-simulated trajectories through a representation-specific readout (positions and rotations for rigid bodies, center motion plus directional deformation for soft bodies, surface point trajectories for cloth, centerlines and attached bodies for ropes, and spatial distributions with source conditions for fluids) and minimizes observation discrepancy plus an optional prior:

$$\theta^{\star} = \arg\min_{\theta \in \Theta_h} \Big( D_h\!\left(\widehat{Y}_{1:T}(\theta), Y_{1:T}\right) + \lambda_h R_h(\theta) \Big)$$

Parameters are fitted using the cross-entropy method (CEM) with bounded sampling and progressively extended observation horizons so late-video collisions and contacts tighten the dynamics estimate. At each iteration, the lowest-loss elite subset updates a diagonal Gaussian proposal with smoothing factor $\alpha$ and variance floor $\bm{\sigma}_{\min}$:

$$\bm{\mu}_{k+1} = \alpha \bm{\mu}_k + (1-\alpha)\widehat{\bm{\mu}}_k, \qquad \bm{\sigma}_{k+1} = \max\!\left(\bm{\sigma}_{\min},\, \alpha \bm{\sigma}_k + (1-\alpha)\widehat{\bm{\sigma}}_k\right)$$

Crucially, calibration doubles as a model-adequacy check: if trajectory or shape discrepancy remains high after fitting, the residual signals that the error stems from the physical representation or object binding rather than numerical search, prompting the modeling agent to revise its world hypothesis.

**4. Question-Conditioned Probing & Evidence-Based Answering: Unifying four physical reasoning types into traceable experiments**

With $\mathcal{W}^{\star}$ committed, the probing agent orchestrates 1 to 6 independent tool calls per round tailored to each question category. Property questions read fitted physical parameters directly via `ReadProperty` without extra rollouts; predictive questions extend the unmodified base world past the video cutoff via `Rollout`; counterfactual and goal-driven questions spawn intervened branches (such as removing an object or modifying a boundary condition) and align outcomes using `CompareWorlds`, `ReadTimeline`, and `QueryWorld`.

The agent can also cross-check simulated outputs against raw video masks via `InspectObservedMotion` (image-space centroids, visible areas, and boundary contacts) or visually inspect deformations via `InspectRollout`. In the terminal answering step, the VLM operates under a strict evidence contract: it evaluates each option independently from retained evidence only, distinguishes missing evidence (unknown) from verified non-occurrence over the queried interval, cites supporting evidence IDs, and returns an explicit unresolved status rather than fabricating an answer when coverage is insufficient.

### A Worked Example
Consider a real-world billiards counterfactual question (Figure 2 in the paper) asking how subsequent collisions would change if the brown ball were removed. In World Modeling, the agent invokes the SAM 3 agent to segment the balls on the table, inspects the returned masks, catches a missing ball mask, and triggers a corrective segmentation pass to complete object bindings. It then recovers 3D poses and motion tracks, fits rigid-body velocities and contact parameters with CEM inside PolyWorld Engine, and commits the calibrated base world $\mathcal{W}^{\star}$ once simulated trajectories align with the video. Control then transfers one-way to World Probing: the probing agent creates an intervened branch with the brown ball removed from the start of replay, runs `Rollout`, queries `ReadTimeline` and `CompareWorlds` to contrast collision event sequences between the base and edited worlds, and answers directly from the resulting event differences. Similarly, in a continuum example (Figure 3), visible impact deformation causes the modeling agent to replace an initial rigid-body assumption with a soft-body model, while execution feedback during probing corrects a mistargeted wall intervention to the intended cyan wall.

## Key Experimental Results

### Main Results
ATW (training-free, with Gemini-3-Flash as default backbone) is evaluated on CLEVRER (1,000 validation videos, 4,280 questions, 14,228 options), ContPhy (600 videos, 1,950 questions across cloth, rope, soft-ball, and fluid scenes), and 60 author-recorded real-world videos covering billiards counterfactuals, bouncing-ball prediction, and toy-car prediction.

**Table 1: CLEVRER validation accuracy (%, per-question / per-option)**

| Method | Explanatory (Q / O) | Predictive (Q / O) | Counterfactual (Q / O) | Overall (Q / O) |
|--------|---------------------|--------------------|------------------------|-----------------|
| Random | 7.19 / 49.33 | 25.40 / 49.71 | 9.75 / 50.02 | 11.26 / 49.69 |
| Gemini-3-Flash (direct) | 50.32 / 74.66 | 42.71 / 53.46 | 16.63 / 58.38 | 34.32 / 64.97 |
| Qwen3-VL-235B-A22B | 53.19 / 75.84 | 40.40 / 62.12 | 22.17 / 61.79 | 37.52 / 67.92 |
| Gemini-3.1-Pro | 60.90 / 79.17 | 61.76 / 71.28 | 25.37 / 63.50 | 45.47 / 71.06 |
| Chain-of-Frames (trained) | 44.71 / 77.26 | 84.42 / 87.88 | 33.48 / 70.84 | 46.21 / 75.29 |
| GPT-5.5 | 77.21 / 89.55 | 85.71 / 90.69 | 51.33 / 76.74 | 67.24 / 83.66 |
| PhysMind (training-free) | 76.97 / 87.38 | 66.96 / 82.32 | 70.58 / 88.08 | 72.55 / 87.22 |
| **ATW (Ours)** | **83.87 / 92.31** | **88.60 / 91.41** | **75.16 / 90.29** | **80.82 / 91.28** |

**Table 2: ContPhy continuum physical reasoning accuracy (%)**

| Method | Property | Predictive | Counterfactual | Goal-driven | Overall |
|--------|----------|------------|----------------|-------------|---------|
| Random | 40.53 | 31.50 | 12.92 | 13.90 | 28.36 |
| Video-R1-7B (trained) | 43.47 | 34.15 | 11.14 | 15.44 | 29.95 |
| Chain-of-Frames-8B (trained) | 50.27 | 48.17 | 10.24 | 20.85 | 36.62 |
| Gemini-3-Flash (direct) | 60.00 | 43.90 | 23.16 | 22.39 | 42.46 |
| Qwen3-VL-235B-A22B | 58.80 | 46.54 | 30.51 | 27.41 | 45.03 |
| GPT-5.5 | 75.47 | 50.81 | **69.49** | **69.11** | 67.03 |
| **ATW (Ours)** | **81.73** | **62.20** | 63.03 | 67.18 | **70.56** |

**Table 3: Real-world benchmark accuracy (%, 60 questions / 160 judgments)**

| Model | Billiards CF (Q / O) | Bouncing Ball Pred (Q) | Toy Car Pred (Q / O) | Overall (Q / J) |
|-------|----------------------|------------------------|----------------------|-----------------|
| Gemini-3-Flash | 20.00 / 60.00 | 60.00 | 20.00 / 26.67 | 33.33 / 47.50 |
| GPT-5.5 | 35.00 / 61.25 | 45.00 | 50.00 / 65.00 | 43.33 / 60.63 |
| **ATW (Ours)** | **85.00 / 91.25** | **70.00** | **60.00 / 71.67** | **71.67 / 81.25** |

### Ablation Study
Ablations are conducted on 100-scene subsets of CLEVRER (435 questions) and ContPhy (325 questions), isolating agentic world reasoning, system identification, physics backends, identity binding, and VLM backbone portability.

**Table 4: Agentic world reasoning ablation (Gemini-3-Flash, per-question accuracy %)**

| Config | CLEVRER Overall | ContPhy Overall | Note |
|--------|-----------------|-----------------|------|
| Video-only VLM | 35.40 | 47.08 | Raw video and question only |
| Perception-only (w/o Executable World) | 42.07 | 51.38 | Adds structured detections, masks, tracks, and geometry |
| Single-pass World Model | 75.40 | 59.08 | One-shot world build and rollout without feedback revision |
| **Full ATW (full model)** | **82.30** | **68.00** | Adds feedback-guided modeling revision and adaptive probing |

**Table 5: System identification and physics backend ablations (CLEVRER 100-scene subset, standalone run)**

| Config | Overall Q (%) | Overall O (%) | Median Trajectory RMSE (m) | Note |
|--------|---------------|---------------|----------------------------|------|
| Default parameters (Warp) | 26.67 | 55.11 | 0.292053 | No fitting; counterfactual Q accuracy is 1.08% |
| Random Search (Warp) | 43.45 | 69.49 | 0.034992 | Equal simulation budget as CEM |
| PhysMind model + CEM | 53.56 | 76.58 | 0.059138 | Fixed CEM with simplified physics model |
| MuJoCo + CEM | 73.79 | 86.31 | 0.016017 | Fixed CEM with MuJoCo backend |
| **Warp + CEM (Ours)** | **82.76** | **93.19** | **0.007655** | Lowest trajectory error and highest accuracy |

### Key Findings
- **Executable simulation drives the primary leap, and feedback loops add substantial further gains**: On CLEVRER, supplying structured perception alone raises accuracy by 6.67 points (35.40% → 42.07%), whereas adding a single-pass executable world jumps overall accuracy to 75.40% and lifts counterfactual accuracy by 61.08 points (9.73% → 70.81%). Feedback-guided revision in Full ATW adds another +6.90 points on CLEVRER and +8.92 points on ContPhy.
- **Trajectory fitting precision and backend fidelity jointly govern reasoning accuracy**: Under equal simulation budgets on CLEVRER, CEM cuts median trajectory RMSE nearly 5x relative to Random Search (0.035 m → 0.0077 m) and doubles per-question accuracy (43.45% → 82.76%), while also improving ContPhy overall accuracy from 60.62% to 67.69%. Holding CEM fixed, Warp outperforms both MuJoCo and the PhysMind physical model on trajectory error and downstream accuracy.
- **Strong backbone portability and critical reliance on identity binding**: Swapping Gemini-3-Flash for Qwen3-VL-235B-A22B still yields +37.47 points on CLEVRER (38.85% → 76.32%) and +17.23 points on ContPhy (45.23% → 62.46%). Removing appearance cards and identity bindings drops overall accuracy by 12.19 points on CLEVRER (82.30% → 70.11%) and 5.54 points on ContPhy (68.00% → 62.46%), underscoring the importance of consistent visual-to-simulator entity grounding.
- **Dominant on rigid-body, property, and real-world counterfactual tasks, with remaining gap on continuum counterfactuals**: ATW surpasses GPT-5.5 by +13.58 points on CLEVRER and +50.00 points on real-world billiards counterfactuals (85.00% vs. 35.00%), yet trails GPT-5.5 by 6.46 points on ContPhy counterfactuals (63.03% vs. 69.49%), showing that intervened continuum dynamics remain harder to calibrate precisely.

## Highlights & Insights
- **One-way commit boundary between modeling and probing**: Allowing iterative hypothesis revision inside World Modeling while freezing the committed base world for World Probing is an elegant design. It preserves adaptive self-correction without letting the agent retroactively distort physical parameters to rationalize a candidate answer, and amortizes calibration across multiple questions per video.
- **Semantic multiphysics workspace with explicit provenance**: Wrapping Warp inside material-conditioned semantic primitives that tag every output with world ID, object bindings, and temporal scope avoids brittle code generation. This interface pattern transfers directly to embodied manipulation planning, scientific simulation agents, and 3D spatial reasoning systems where multi-branch tool calls easily lose track of state.
- **Using system-identification residuals to trigger high-level model revision**: Treating persistent fitting error as diagnostic evidence of a wrong physical representation (e.g., rigid vs. soft body) rather than mere optimization noise bridges numerical optimization and symbolic agent decisions cleanly.

## Limitations & Future Work
- **Irreversible stage boundary**: Because World Probing cannot reopen World Modeling, any overlooked static constraint, occlusion-induced initial state error, or subtle material mismatch discovered only during probing cannot be repaired; introducing an audited, bounded re-modeling fallback is a natural extension.
- **Continuum counterfactuals and real-world long-horizon forecasting**: Trailing GPT-5.5 on ContPhy counterfactuals (63.03% vs. 69.49%) and achieving 60.00%–70.00% on real-world toy-car and bouncing-ball prediction indicate sensitivity to monocular 3D estimation noise and high-dimensional continuum contact parameters. Combining differentiable Warp gradients with CEM or stronger multi-view geometric priors could improve complex continuum calibration.
- **Unreported runtime and compute overhead**: ATW orchestrates SAM 3, Track4World, Depth Anything 3, SAM 3D Objects, FoundationPose, GPU-based Warp rollouts, and multi-turn VLM calls, yet the paper omits wall-clock latency, token consumption, and simulation budget numbers per video, leaving practical deployment cost unquantified.

## Related Work & Insights
- **vs PhysMind (Yang et al., 2026)**: Both pursue training-free video-to-executable-world physical reasoning, but PhysMind relies on a more fixed, simplified physics formulation; ATW generalizes the backend to five coupled material families in PolyWorld Engine and adds feedback-driven modeling and branching probes, gaining +8.27 points on CLEVRER (80.82% vs. 72.55%) while extending directly to ContPhy.
- **vs LLMPhy (Cherian et al., 2026) & VDAWorld (O'Mahony et al., 2025)**: LLMPhy pairs black-box parameter search with a fixed physics engine and VDAWorld abstracts static image-text scenes; ATW builds video-calibrated, heterogeneous multiphysics worlds on demand and supports multi-branch counterfactual experimentation.
- **vs Video-R1 / Chain-of-Frames (trained video reasoners)**: Post-trained video MLLMs attempt to internalize physical dynamics via reinforcement fine-tuning or frame-level chains of thought, yet collapse on continuum counterfactuals (Chain-of-Frames scores 10.24% on ContPhy counterfactuals); ATW grounds causal rollout in an external simulator without benchmark-specific training and boosts both Gemini-3-Flash and Qwen3-VL-235B-A22B substantially.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Reframes multiphysics simulation from a fixed downstream tool into a two-stage adaptive workspace with semantic primitives and residual-driven hypothesis revision.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Broad evaluation across rigid-body, continuum, and real-world videos with clean ablations over perception, simulation, feedback, optimizers, backends, and backbones; lacks runtime/cost reporting.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative, intuitive figures, and thorough appendix documentation of tool signatures, benchmarks, and system prompts.
- Value: ⭐⭐⭐⭐⭐ Establishes a strong, generalizable training-free paradigm for execution-grounded physical reasoning with direct applicability to embodied AI and world-model agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Thinking with Imagination: Agentic Visual-Spatial Reasoning with World Simulators](../../NeurIPS2026/vlm_reasoning/thinking_with_imagination_agentic_visual_spatial_reasoning_with_world_simulators.md)
- [\[ICLR 2026\] Reasoning in Space via Grounding in the World](../../ICLR2026/vlm_reasoning/reasoning_in_space_via_grounding_in_the_world.md)
- [\[CVPR 2025\] Thinking in Dynamics: How Multimodal Large Language Models Perceive, Track, and Reason Dynamics in Physical 4D World](../../CVPR2025/vlm_reasoning/thinking_in_dynamics_how_multimodal_large_language_models_perceive_track_and_rea.md)
- [\[ICLR 2027\] Reason Through the Latent! Making Latent Visual Reasoning Necessary](reason_through_the_latent_making_latent_visual_reasoning_necessary.md)
- [\[ICLR 2026\] SpaCE-Eval: A Benchmark for Real-World Multi-Modal Reasoning](../../ICLR2026/vlm_reasoning/space-eval_a_benchmark_for_real-world_multi-modal_reasoning.md)

</div>

<!-- RELATED:END -->
