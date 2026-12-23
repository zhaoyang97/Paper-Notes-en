---
title: >-
  [Paper Note] ROMA: LLM System for Real-World Object-Centric Multi-Sensory Active Perception
description: >-
  [ICLR 2027][Robotics & Embodied AI][Active Perception] ROMA closes a real-world reasoning-interaction-feedback loop across vision, audio, touch, and force using ROMI-2K and ROMA-7B, reaching 72.9% on ROMA Bench and 64.7% on real-world multi-chain tasks.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Active Perception
  - Multi-Sensory Fusion
  - Physical Interaction
date: 2026-12-19
content_hash: 0575cecbc7b52cce
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/roma_llm_system_for_real-world_object-centric_multi-sensory_active_perception/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/roma_llm_system_for_real-world_object-centric_multi-sensory_active_perception/) for clean math rendering, diagrams, and cross-venue search.

# ROMA: LLM System for Real-World Object-Centric Multi-Sensory Active Perception

**Conference**: ICLR 2027  
**arXiv**: [2610.06955](https://arxiv.org/abs/2610.06955)  
**OpenReview**: [https://openreview.net/forum?id=ha1E1bva10](https://openreview.net/forum?id=ha1E1bva10)  
**Code**: [https://github.com/GeWu-Lab/ROMA](https://github.com/GeWu-Lab/ROMA)  
**Area**: Robotics & Embodied AI  
**Keywords**: active perception, multi-sensory fusion, embodied AI, physical interaction, multimodal LLM  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/roma_llm_system_for_real-world_object-centric_multi-sensory_active_perception/](https://en.papernotes.org/ICLR2027/robotics/roma_llm_system_for_real-world_object-centric_multi-sensory_active_perception/)  

## TL;DR
This paper introduces ROMA, an LLM-based system for real-world object-centric multi-sensory active perception, together with the ROMI-2K dataset (~2,000 objects, 6 atomic interactions) and ROMA Bench, enabling a 7B model (ROMA-7B) to achieve 72.9% overall accuracy offline (surpassing GPT-6 Astra's 72.3%) and 64.7% on real-world multi-chain tasks.

## Background & Motivation
Humans understand the physical world through an inherently active process: when vision alone cannot reveal an object's weight or internal contents, we lift it to gauge gravity force or shake it to listen for acoustic cues, stopping once sufficient evidence is gathered. In contrast, most existing multi-sensory embodied systems (such as See-Hear-Feel and MLA) treat sensory streams as passive inputs to be fused rather than evidence to be actively acquired through physical interaction. Recent efforts move in this direction, yet MOSAIC exhaustively executes all predefined actions without selective planning, and MultiPLY pairs LLM interaction selection with simulated environments and simplified sensory feedback.

Bringing multi-sensory active perception into the real world hits a dual bottleneck across data and physical execution. On the data side, existing real-world multi-sensory datasets suffer from a trade-off between object diversity and interaction diversity: interaction-centric datasets like Hoi! cover only 381 objects, whereas object-centric datasets like X-Capture rely on simple actions such as hitting. On the system side, active perception imposes far stricter grasping demands than standard pick-and-place, since the gripper must stay stable on transparent or reflective objects with incomplete depth maps while enduring vigorous shaking, rotation, collision, and squeezing to capture reliable optical tactile and world-frame force signals.

To bridge both gaps, the authors unify data collection, hardware interaction interfaces, and two-stage model training, formalizing multi-step active exploration as "perception chains" that track how acquired evidence guides subsequent actions and is reused across attributes. **Core idea: build ROMI-2K by combining broad handheld object collection with structured robotic tabletop scenes, pair a point-cloud-completed and geometry-refined physical interface with ROMA-7B trained via dual multi-sensory alignment and Beta-distribution dynamic scene sampling, and close an iterative reasoning-interaction-feedback loop that decides what to grasp, how to interact, which modalities to collect, and when to stop.**

## Method

### Overall Architecture
Given an initial tabletop RGB observation and a natural-language task instruction, ROMA operates in an iterative reasoning-interaction-feedback loop. At each step, the multi-sensory LLM (ROMA-7B) assesses whether current evidence suffices; if not, it emits a target object bounding box, one of 6 atomic interactions, and the sensory modalities to query. The physical interface then translates these decisions into a stable robotic grasp and physical interaction, synchronously records vision, audio, touch, and force signals, and returns the requested modalities to the LLM until sufficient evidence is gathered to produce the final answer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Initial Tabletop Scene + Instruction"] --> B["ROMA-7B Multi-Sensory Reasoning<br/>Assess Evidence Sufficiency"]
    B -->|Evidence Insufficient| C["Action & Modality Special Tokens<br/>Predict Target Box, Action & Modalities"]
    C --> D["Physical Interface & Point Cloud Completion<br/>Complete Geometry, Refine Grasp & Execute 6 Actions"]
    D --> E["Base-Frame Force Transform & Sensing<br/>Wrist RGB + Audio + Dual Touch + Gravity Force"]
    E --> B
    B -->|Evidence Sufficient| F["Output Final Physical Property Answer"]
```

### Key Designs

**1. ROMI-2K Dual-Source Collection & Perception-Chain Tasks: Resolving the object-vs-interaction diversity trade-off**

To obtain both broad object coverage and realistic multi-object scene supervision, the authors combine two complementary real-world collection platforms. First, a modified Agilex Pika Sense handheld UMI device equipped with a microphone and two GelSight Mini optical tactile sensors captures 1,657 object-content combinations across 3 grasp locations per object and 6 atomic interactions (lift, press, collide, shake, rotate, squeeze). Second, a robotic tabletop platform using an xArm 6 arm and Robotiq 2F-140 gripper places 1-5 objects per scene (empty or containing an item) and programmatically executes all 6 interactions while recording RGB-D, audio, dual tactile frames, and six-axis force/torque data across 400 training scenes and 100 object-disjoint test scenes with 56 unseen objects (ROMA Bench).

Raw trajectories are pre-annotated by Gemini 3.5 Flash and manually verified for global and local material, hardness, roughness, texture, internal contents, and audible cues. Target attributes are linked to their required action-modality sequences as perception chains, yielding three task families: Single-Chain (single attribute), Multi-Chain (multiple attributes requiring planning and evidence reuse across shared interactions), and Intent-Driven (inferring target attributes from implicit user goals). To avoid ambiguous absolute scales on hardness, roughness, and weight, questions are formulated as cross-object comparisons.

**2. Physical Interface & Point Cloud Completion: Guaranteeing stable grasps for vigorous multi-sensory interactions**

Standard pick-and-place grasping fails in active perception because transparent or reflective surfaces corrupt depth maps, and shallow or off-center grasps slip during shaking or colliding. Built on training-free AnyGrasp, ROMA's four-stage grasp interface first projects the target bounding box into multi-view fused point clouds, removes depth outliers via IQR, and estimates object center and dimensions. It then repairs missing geometry with two lightweight symmetry-based completions: PCA reflection over the top 30% of points along the z-axis, and convex-hull filling (sampling 2,000 points) across the top 15% slice for upward-facing container openings.

Candidate AnyGrasp poses are filtered by height, workspace bounds, and horizontal/vertical orientation constraints, then refined using estimated object geometry for gripper width, horizontal center, and approach depth—explicitly compensating for the circular fingertip trajectory of the four-bar-linkage Robotiq 2F-140 gripper rather than assuming a parallel jaw. During execution, a two-stage adaptive grasp first touches the object at 1 N to measure width, closes an additional 25 mm to measure peak resistance force, and applies twice that force as the final grip, stabilizing all 6 subsequent interactions without per-object tuning.

**3. Base-Frame Force Transformation & Multi-Sensory Acquisition: Aligning pose-dependent wrist force into model-readable evidence**

Each interaction records a wrist-camera RGB frame, a cropped audio clip, two optical tactile images (start and mid-interaction), and 30 Hz six-axis force/torque readings. Because the wrist-mounted force sensor reports values in a rotating sensor frame mixed with the empty gripper's gravity load, raw readings vary across poses for the same object weight. ROMA calibrates the empty-gripper baseline $F_{\mathrm{raw}}^{0}$ at the home pose for 2 seconds and rotates the compensated force into the robot base frame:

$$F_{\mathrm{trans}} = R_{\mathrm{B}\leftarrow\mathrm{G}} R_{\mathrm{G}\leftarrow\mathrm{S}} (F_{\mathrm{raw}} - F_{\mathrm{raw}}^{0})$$

The average gravity-direction component during the interaction is passed to the LLM as textual evidence, balancing noise robustness with numerical readability. All training and inference rely strictly on arm-mounted sensors (dropping the third-person camera) for compact system integration.

**4. Action/Modality Special Tokens & Two-Stage Alignment SFT: Teaching a 7B model to plan perception chains**

ROMA-7B builds on Qwen2.5-Omni 7B with a 2-frame AnyTouch 2 tactile encoder. To interface cleanly with the robot, the authors add 6 action tokens (`<lift>`, `<press>`, `<collide>`, `<shake>`, `<rotate>`, `<squeeze>`), `<grasp_start>`/`<grasp_end>` delimiters for bounding boxes, and modality tokens for touch and force. Following tool-token re-initialization, each new token is initialized from the mean input/output embeddings of its corresponding English words plus Gaussian noise. At inference time, action tokens act as stop tokens that trigger physical execution and inject newly acquired feedback.

Training proceeds in two stages. Stage 1 performs dual multi-sensory alignment: beyond standard audio-text and tactile-text instruction tuning, it adds joint audio-visual-text and tactile-visual-text alignment so non-visual cues—often ambiguous in isolation (e.g., similar impact sounds from a plastic box and a plastic cup)—are grounded in object-level visual semantics. Stage 2 performs active perception SFT over handheld interaction QA, composited 1-3 object pseudo-scenes, and real tabletop scenes. To transition smoothly from single-object interaction supervision to real multi-object scenes with force feedback, sample positions are drawn from $\mathrm{Beta}(1, \alpha)$ for handheld/pseudo-scene data (front-loaded) and $\mathrm{Beta}(\alpha, 1)$ for real scenes (back-loaded, $\alpha=2.5$), then sorted for training.

### A Worked Example
Consider a tabletop with several opaque containers where the instruction asks which object holds internal contents and has harder material. Observing the initial RGB image, ROMA-7B determines that visual cues alone cannot verify internal items or distinguish subtle hardness differences. In turn 1, it emits the bounding box of candidate A with `<shake>` and requests audio; the stop token triggers point-cloud completion, refined grasping, and 7 reciprocating shake cycles, returning the audio segment. Hearing no clear rattling, the model follows up with `<rotate>` to check weak acoustic cues and reuses the same grasp to run `<press>` or `<squeeze>` for dual-finger tactile hardness feedback, avoiding redundant re-grasping. It then probes candidate B similarly, compares the complementary audio and tactile evidence, and terminates with the final answer once sufficient evidence is collected.

### Loss & Training
- **Stage 1 (Audio Alignment)**: Trains only the audio branch (encoder + adapter) while freezing the LLM, vision, and tactile branches; uses AudioCaps and object-filtered AudioSet (300,000 sampled QA pairs) combined with the ROMI-2K handheld subset (lr $1\times 10^{-4}$, effective batch size 96, 1 epoch, max length 2,048).
- **Stage 1 (Tactile Alignment)**: Trains only the tactile adapter with AnyTouch 2 and other modules frozen; uses Touch and Go, PHYSICLEAR, TVL, and TacQuad (1 frame per contact, 10,821 QA pairs) plus the ROMI-2K handheld subset (lr $1\times 10^{-4}$, effective batch size 48, 1 epoch).
- **Stage 2 (Multi-Sensory Active Perception SFT)**: Fine-tunes only the LLM with all sensory branches frozen; combines both ROMI-2K subsets plus HOTS tabletop detection data early in training, using Beta dynamic scene sampling ($\alpha=2.5$), lr $1\times 10^{-5}$, effective batch size 24, 1 epoch, max sequence length 8,192 (BF16, cosine schedule, warmup ratio 0.03, gradient clipping 4.0).

## Key Experimental Results

### Main Results
Evaluated on ROMA Bench (2,100 offline scene-level tasks with 56 unseen objects; bounding-box overlap below 70% counts as failure) and real-world tabletop execution (8 recreated scenes, 132 free-form QA tasks), ROMA-7B is compared against closed-source frontier models (GPT-6 Astra at high reasoning effort, GPT-5.4 at medium, Gemini 3.5 Flash at low thinking) and open-source omni models (Qwen2.5-Omni 7B, Qwen3-Omni 30B-A3B):

| Model | ROMA Bench Single (%) | ROMA Bench Multi (%) | ROMA Bench Intent (%) | ROMA Bench Total (%) | Real Single (%) | Real Multi (%) | Real Intent (%) | Real Total (%) |
|-------|------|------|------|------|------|------|------|------|
| Qwen 2.5-Omni | 21.1 | 21.2 | 26.3 | 22.0 | 20.4 | 29.4 | 18.5 | 23.5 |
| Qwen 3-Omni | 24.7 | 13.3 | 28.8 | 19.7 | 33.3 | 15.7 | 18.5 | 23.5 |
| GPT-5.4 | 45.1 | 38.4 | 56.0 | 43.5 | 42.6 | 29.4 | 55.6 | 40.2 |
| Gemini 3.5 Flash | 54.4 | 49.9 | 59.4 | 53.0 | 50.0 | 29.4 | 48.1 | 41.7 |
| GPT-6 Astra | **76.9** | 66.6 | **79.9** | 72.3 | **64.8** | 60.8 | **66.7** | **63.6** |
| **ROMA-7B (Ours)** | 71.1 | **74.1** | 73.1 | **72.9** | 57.4 | **64.7** | 63.0 | 61.4 |

Under relaxed localization with oracle bounding boxes among options (Appendix Tab. 7), ROMA-7B further climbs to **76.0%** overall (**76.4%** on Multi-Chain), maintaining its lead over GPT-6 Astra (73.5% total, 66.9% Multi-Chain) and Gemini 3.5 Flash (68.8%).

### Ablation Study
Component ablations and missing-modality stress tests (returning "Not Available" when a requested modality is removed) on ROMA Bench:

| Config | Single-Chain (%) | Multi-Chain (%) | Intent-Driven (%) | Total (%) | Note |
|--------|------|------|------|------|------|
| **ROMA-7B (full model)** | 71.1 | 74.1 | 73.1 | **72.9** | Full two-stage alignment + SFT |
| w/o Handheld Data | 69.2 | 72.0 | 70.9 | 70.9 | -2.0% total; weaker object-level generalization |
| w/o Dual Alignment | 70.3 | 71.3 | 72.4 | 71.1 | -1.8% total; sharp -2.8% drop on Multi-Chain |
| w/o Beta Dynamic Sampling | 70.0 | 73.1 | 70.0 | 71.5 | -1.4% total; -3.1% on Intent-Driven |
| w/o Special Token Init | 69.0 | 73.3 | 73.4 | 71.8 | -1.1% total; mainly hurts Single-Chain |
| Missing Audio (- Audio) | 65.3 | 64.3 | 61.0 | 64.1 | Single-Chain Inside drops from 59.0% to 24.4% |
| Missing Touch (- Touch) | 63.4 | 59.5 | 71.5 | 62.7 | Single-Chain Roughness/Texture fall to 25.6% / 35.7% |
| Missing Force (- Force) | 61.9 | 61.6 | 65.0 | 62.2 | Single-Chain Weight drops from 91.5% to 46.4% |

### Key Findings
- **Long-horizon Multi-Chain reasoning is ROMA's decisive edge**: While GPT-6 Astra excels at Single-Chain and Intent-Driven tasks thanks to strong visual grounding, ROMA-7B leads GPT-6 Astra by 7.5 points on Multi-Chain offline (74.1% vs 66.6%) and ranks first on real-world Multi-Chain tasks (64.7% vs 60.8%) where cross-object evidence integration and reuse matter most.
- **Extending perception chains selectively beats premature stopping**: With oracle boxes (Tab. 3), exhaustive exploration requires 3.68 grasps and 22.09 interactions per scene. GPT-5.4 stops prematurely after 1.20 interactions (63.3% accuracy), GPT-6 Astra scales to 2.61 interactions (73.5%), and ROMA-7B performs 2.75 grasps and 5.40 interactions per scene (1.97 per object) to achieve the top 76.0% accuracy—with matching behavior on the real robot (4.97 interactions per scene).
- **Frontier MLLMs lack interaction-grounded sensory semantics**: Action-frequency analysis shows GPT-5.4 and Gemini 3.5 Flash heavily skew toward `lift` and `squeeze`, and even make physical errors like requesting gravity force during vigorous shaking or mistaking squeeze force for grasping force. ROMA-7B diversifies across complementary primitives—pairing `rotate` with `shake` for weak internal sounds, `press` with `squeeze` for localized compliance, and `collide` to probe unseen bottom surfaces.
- **Graceful degradation and a surprising force caveat**: Removing any single modality lowers total accuracy to 62%-64% without total collapse. Unexpectedly, removing force slightly raises Single-Chain Inside accuracy (59.0% -> 61.5%), indicating that scalar mean gravity force can still introduce noise during complex content inference.

## Highlights & Insights
- **Handheld UMI + robotic tabletop dual pipeline with Beta curriculum**: Combining an inexpensive modified Pika Sense (1,657 object-content pairs) with 400 force-equipped tabletop scenes and sorting SFT data via $\mathrm{Beta}(1,\alpha)$ vs. $\mathrm{Beta}(\alpha,1)$ creates a smooth curriculum from object-level physics to scene-level planning—a reusable recipe for embodied multimodal data scaling.
- **Visual-anchored dual alignment for ambiguous non-visual signals**: Grounding audio and touch jointly with vision and text directly addresses sensory ambiguity (such as acoustically similar plastic containers), proving essential for multi-chain cross-modal reasoning (-2.8% without it).
- **End-to-end real-world grasping engineering**: Symmetry-based PCA completion, convex-hull rim filling, four-bar linkage circular fingertip compensation, two-stage adaptive gripping force, and empty-gripper-compensated base-frame force transformation provide a practical blueprint for contact-rich real-robot active perception.
- **Perception-chain evaluation protocol**: ROMA Bench unifies object localization, action/modality selection, multi-step evidence reuse, and termination into end-to-end success rate, exposing physical reasoning blind spots that passive multimodal benchmarks miss.

## Limitations & Future Work
- **Simplified force representation**: Using only the mean gravity-direction force as text discards rich six-axis force/torque temporal dynamics (friction, compliance, transient impact resistance) and slightly hurts content inference; dedicated force-trajectory encoders remain needed.
- **Fixed atomic primitives and decoupled manipulation**: Exploration is restricted to 6 predefined interactions purely for QA rather than downstream manipulation; feeding inferred physical properties into manipulation policies and enabling language-defined skill composition are natural next steps.
- **Growing sensory context and no persistent memory**: Retaining raw multi-sensory observations across long interaction chains bloats context length, and the system lacks cross-episode object memory; compact multi-sensory summarization and persistent object memory will be critical for long-term deployment.
- **Asymmetric baseline inference settings**: GPT-5.4 lacked object audio support in the evaluation setup, and GPT-5.4 / Gemini 3.5 Flash ran at medium/low reasoning levels while GPT-6 Astra ran at high effort; cross-model comparisons should be read with these compute and modality caveats in mind.

## Related Work & Insights
- **vs MultiPLY (CVPR 2024)**: MultiPLY pioneered LLM-driven active selection of physical interactions for vision, audio, touch, and temperature, but remained confined to simulation with simplified feedback; ROMA brings the paradigm to real-world tabletop robotics with ~2,000 real objects and robust physical execution.
- **vs MOSAIC (ICRA 2024)**: MOSAIC learns unified multi-sensory object representations from real interactions but exhaustively executes every predefined action; ROMA selectively plans perception chains, cutting per-scene interactions from 22.09 (exhaustive) to 5.40 while supporting multi-attribute and intent-driven queries.
- **vs Passive Multi-Sensory Manipulation (See-Hear-Feel / MLA / AnyTouch 2)**: Prior work focuses on fusing given sensory streams or pretraining tactile encoders; ROMA builds directly on AnyTouch 2 for tactile encoding but shifts the core problem upstream to actively choosing what evidence to acquire before acting.

## Rating
- Novelty: ⭐⭐⭐⭐☆ First cohesive real-world closed-loop system uniting a large multi-sensory interaction dataset, robust grasp interface, active-perception LLM, and perception-chain benchmark.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 2,100 offline tasks, 132 real-robot free-form tasks, oracle-box decoupling, interaction statistics, component ablations, and missing-modality tests.
- Writing Quality: ⭐⭐⭐⭐☆ Clear narrative and well-motivated problem framing, backed by unusually detailed hardware, geometry-refinement, and prompt appendices that aid reproducibility.
- Value: ⭐⭐⭐⭐⭐ Open-sourced ROMI-2K, ROMA Bench, and the practical real-robot grasp/force interface establish valuable infrastructure for active multi-sensory embodied agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] Real-World Reinforcement Learning of Active Perception Behaviors](../../NeurIPS2025/robotics/real-world_reinforcement_learning_of_active_perception_behaviors.md)
- [\[ICLR 2027\] Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence](capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence.md)
- [\[ICLR 2027\] Reactive Real-Time Flow Policies via Asynchronous Distribution Alignment](reactive_real-time_flow_policies_via_asynchronous_distribution_alignment.md)
- [\[ICLR 2027\] OpenViTac: Learning and Benchmarking Visuo-Tactile Policies in a Unified Sim-and-Real Framework](openvitac_learning_and_benchmarking_visuo-tactile_policies_in_a_unified_sim-and-.md)
- [\[ICLR 2027\] World Action Modeling with Progressive Visual Planning](world_action_modeling_with_progressive_visual_planning.md)

</div>

<!-- RELATED:END -->
