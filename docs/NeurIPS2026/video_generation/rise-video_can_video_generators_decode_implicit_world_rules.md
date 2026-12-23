---
title: >-
  [Paper Note] RISE-Video: Can Video Generators Decode Implicit World Rules?
description: >-
  [NeurIPS 2026][Video Generation][Text-Image-to-Video] Presents RISE-Video, a cognitive reasoning-centric benchmark for Text-Image-to-Video (TI2V) evaluation across 8 knowledge domains with 467 expert-annotated samples, decoupling reasoning alignment, temporal consistency, physical rationality, and visual quality to expose severe reasoning deficits in state-of-the-art video generators.
tags:
  - "NeurIPS 2026"
  - "Video Generation"
  - "Text-Image-to-Video"
  - "Implicit World Rules"
  - "Reasoning Benchmark"
  - "LMM-as-a-Judge"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/rise-video_can_video_generators_decode_implicit_world_rules/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/rise-video_can_video_generators_decode_implicit_world_rules/) for clean math rendering, diagrams, and cross-venue search.

# RISE-Video: Can Video Generators Decode Implicit World Rules?

**Conference**: NeurIPS 2026  
**arXiv**: [2602.05986](https://arxiv.org/abs/2602.05986)  
**OpenReview**: [https://openreview.net/forum?id=LriqPuIS7K](https://openreview.net/forum?id=LriqPuIS7K)  
**Code**: [https://github.com/VisionXLab/RISE-Video](https://github.com/VisionXLab/RISE-Video)  
**Area**: Others  
**Keywords**: Video Generation, Text-Image-to-Video, Implicit World Rules, Reasoning Benchmark, LMM-as-a-Judge  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/rise-video_can_video_generators_decode_implicit_world_rules/](https://en.papernotes.org/NeurIPS2026/video_generation/rise-video_can_video_generators_decode_implicit_world_rules/)  

## TL;DR
Presents RISE-Video, a cognitive reasoning-centric benchmark for Text-Image-to-Video (TI2V) evaluation across 8 knowledge domains with 467 expert-annotated samples, decoupling reasoning alignment, temporal consistency, physical rationality, and visual quality to expose severe reasoning deficits in state-of-the-art video generators.

## Background & Motivation
Recent breakthroughs in diffusion transformers and autoregressive architectures have propelled video generation into an era of unprecedented visual fidelity. Modern Text-to-Video (T2V) and Text-Image-to-Video (TI2V) models can synthesize high-resolution clips featuring stunning textures, dynamic lighting, and cinematic camera trajectories, fueling ambitious claims that generative models are rapidly evolving into foundational "world simulators." However, predominant evaluation frameworks, such as VBench and traditional perceptual metrics, concentrate almost exclusively on surface-level visual quality, motion coherence, and explicit prompt matching. This superficial evaluative lens conceals a fundamental question: do contemporary video generators genuinely internalize and reason over implicit physical and logical rules of the world, or do they merely mimic visual co-occurrence patterns?

Visual realism does not imply world simulation capability. In the physical realm, dynamic interactions are governed by implicit constraints—such as causal necessity, conservation laws, 3D spatial permanence, and structural logic. When presented with implicit tasks, existing state-of-the-art models frequently produce visually crisp yet cognitively absurd generations: drinking water without unscrewing the bottle cap, failing to adapt chameleon skin colors during camouflage, or allowing game hook mechanisms to phase through solid obstacles. The core tension lies in the fact that generative models struggle to spontaneously activate and resolve implicit prerequisites from initial visual conditions without explicit prompting; furthermore, existing benchmarks lack decoupled metrics to isolate these cognitive failures from general blurring or attribute drift.

To resolve the critical absence of rule-aware diagnostic tools for generative video synthesis, this paper introduces a specialized, reasoning-oriented diagnostic benchmark termed RISE-Video. **Core idea: construct RISE-Video, a comprehensive benchmark probing whether TI2V models can decode implicit world rules across eight structured knowledge domains, equipped with a four-dimensional decoupled evaluation protocol (Reasoning Alignment, Temporal Consistency, Physical Rationality, Visual Quality) and a hybrid LMM judge pipeline with deterministic geometric solvers to uncover the cognitive bottlenecks of world-simulating generative models.**

## Method

### Overall Architecture
RISE-Video implements an end-to-end evaluation pipeline consisting of benchmark dataset curation, TI2V video synthesis, multi-dimensional decoupled appraisal, and automated hybrid judging. Given an initial static image and a text prompt that deliberately leaves governing real-world rules implicit, the evaluated TI2V model generates the corresponding dynamic video sequence. The pipeline then applies reasoning-aware frame extraction to feed candidate frames into four orthogonal evaluation axes: Reasoning Alignment (RA), Temporal Consistency (TC), Physical Rationality (PR), and Visual Quality (VQ). For abstract schematic puzzle tasks where standard Large Multimodal Models (LMMs) suffer from geometric ambiguity, specialized deterministic algorithms and reference-assisted comparisons are deployed. Finally, a cost-effective GPT-5 / GPT-5-mini judging pipeline aggregates the individual scores into a weighted score and a rigorous four-way accuracy metric.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Initial Image + Text Prompt with Implicit Constraints"] --> B["Multi-Domain Implicit World Rules Benchmark Curation<br/>8 knowledge categories with 467 expert-annotated samples"]
    B --> C["TI2V Video Synthesis Phase<br/>Closed-source and open-source models generate clips"]
    C --> D["Decoupled Four-Dimensional Evaluation Protocol<br/>RA, TC, PR, and VQ with adaptive frame sampling"]
    D --> E["Specialized Deterministic Solvers for Schematic Puzzles<br/>Trajectory tracking, grid alignment, and dual reference LMM"]
    E --> F["Automated LMM Judge Pipeline & Composite Metrics<br/>GPT-5 / GPT-5-mini judging for weighted score & accuracy"]
    F --> G["Output: Holistic Diagnostic Report on World Rule Modeling"]
```

### Key Designs

**1. Multi-Domain Implicit World Rules Benchmark Curation: Comprehensive coverage from perceptual grounding to abstract inference**
To systematically assess the full spectrum of world simulation capabilities, RISE-Video categorizes dynamic knowledge into eight structured domains comprising 467 expert-verified samples:
- **Commonsense Knowledge**: Evaluates basic physical cause-and-effect (e.g., footprints left on fresh snow, ceramic vases shattering upon impact), everyday biological responses (e.g., skin swelling following a mosquito bite), and routine healthcare practices (e.g., tooth decay development).
- **Subject Knowledge**: Probes structured discipline-specific phenomena across physics (mechanics, electricity, optics), chemistry (chemical reactions, precipitate formation), geography (river formation, celestial orbital dynamics), and competitive sports mechanics (e.g., soccer shooting, gymnastics iron cross).
- **Perceptual Knowledge**: Validates the preservation and manipulation of low-level visual attributes across time, including size, color, count, and position, supplemented by an occlusion reasoning subset that tests whether models reconstruct partially hidden objects.
- **Societal Knowledge**: Measures adherence to human social constructs, including facial emotion recognition, behavioral norms (e.g., stopping at red traffic lights, proper garbage disposal), and cultural customs.
- **Experiential Knowledge**: Assesses procedural human-like understanding, such as inferring latent intentions (e.g., bringing a spoon to the mouth implies eating), tracking unique identities, and executing sequential prerequisites (e.g., peeling an orange before consuming it).
- **Spatial Knowledge**: Tests 3D camera trajectory transformations, object arrangement conditioned on relative proportions and geometries, and structural completion from partial components.
- **Temporal Knowledge**: Spans short-term events (seconds), medium-term intervals (minutes to months), long-term aging over years (e.g., a kitten growing into an adult cat), and reverse temporal causality (e.g., an adult elephant de-aging across ten rewound years).
- **Logical Capability**: Evaluates rule-governed visual execution, featuring classic arcade actions (e.g., Super Mario navigation), discrete puzzles (mazes, board games like Gomoku), and strict geometric structure deduction.

**2. Decoupled Four-Dimensional Evaluation Protocol: Disentangling reasoning alignment from attribute drift and artifacts**
Prior video benchmarks conflate visual blur, motion jitter, and cognitive errors. RISE-Video disentangles these phenomena into four complementary dimensions coupled with adaptive frame extraction strategies:
- **Reasoning Alignment (RA)**: Evaluates whether the generated sequence demonstrates correct knowledge-based inferences and outcome transformations. Human-curated, knowledge-aware binary questions (Yes/No) are queried against the LMM judge to generate a normalized 0–1 score. To optimize efficiency and precision, events requiring continuous progression tracking are uniformly sampled at 2 fps, whereas tasks focused solely on terminal milestones adopt low-rate sampling concentrated on the final frames.
- **Temporal Consistency (TC)**: Assesses whether the model isolates the instruction-induced change while strictly preserving all non-instructed elements (background textures, scene geometry, and character identities). The prompt instructions are explicitly provided to the LMM judge to mask intentional variations, scoring the stability of uninstructed elements on a 1–5 scale.
- **Physical Rationality (PR)**: Measures adherence to fundamental physical laws, including gravitational acceleration, object permanence, collision dynamics, and fluid mechanics on a 1–5 scale. Crucially, abstract planar puzzles lacking 3D physical constraints are explicitly excluded to prevent evaluation distortion.
- **Visual Quality (VQ)**: Focuses strictly on perceptual clarity, edge sharpness, and texture fidelity. To prevent native low-resolution inputs from being misclassified as generative blurring, all lower-clarity inputs undergo super-resolution preprocessing. The judge inspects 6 uniformly sampled interior frames (omitting the first and last frames to avoid boundary instability), scoring on a 1–3 scale.

**3. Specialized Deterministic Solvers for Schematic Puzzles: Bypassing linguistic limitations for abstract visual reasoning**
Abstract visual tasks within Logical Capability—such as maze navigation, symmetry generation, and board games—feature rigid geometric constraints that cannot be adequately described or judged via natural language prompts. RISE-Video implements specialized deterministic pipelines to ensure exactness:
- **Maze Navigation**: Bypasses LMM judging entirely. The agent's continuous path across all video frames is tracked via color segmentation to verify two strict invariant constraints: (1) no wall penetration, and (2) successfully reaching the designated target. The number of satisfied constraints $\{0, 1, 2\}$ maps directly to scores $\{0, 0.5, 1\}$.
- **Symmetry Generation**: To decouple reasoning alignment from temporal continuity, the final generated frame is mapped to HSV space to extract filled grid cells, ignoring cosmetic color differences. Misplaced cells (False Positives, FP) and missing cells (False Negatives, FN) are compared against the ground-truth (GT) grid:
  $$Accuracy_{grid} = 1 - \frac{FP + FN}{N}$$
  where $N$ denotes the total grid cells. The continuous score is discretized into $\{0, 0.5, 1\}$ using thresholds $[0, 0.85)$, $[0.85, 1)$, and $\{1\}$, reflecting human perceptual boundaries for structural symmetry.
- **Board Games**: Since rule correctness in complex board placements is difficult to articulate linguistically, a dual-input strategy is employed: the LMM judge receives both the final generated frame and an auxiliary GT reference image to perform direct visual-structural comparison.

**4. Automated LMM Judge Pipeline & Composite Metrics: Cost-effective human alignment and a stringent four-way accuracy test**
To deliver reproducible and scalable evaluations, the benchmark constructs an automated LMM judging pipeline. GPT-5 serves as the primary judge for RA, TC, and PR, while the cost-effective GPT-5-mini is utilized specifically for the Visual Quality dimension. Two aggregate metrics synthesize the multi-dimensional outcomes:
- **Weighted Score (W.Score)**: Provides a balanced evaluation weighted toward cognitive reasoning:
  $$W.Score = 0.4 \times RA + 0.25 \times TC + 0.25 \times PR + 0.1 \times VQ$$
  where each constituent metric is normalized to a 100-point scale.
- **Four-Way Full Accuracy (Accuracy)**: Implements an uncompromising gold standard: a test sample is classified as correct if and only if it achieves the maximum possible score across **all four dimensions simultaneously**. This metric provides an authentic reflection of whether a model can serve as an error-free world simulator.

### Loss & Training
As an evaluative diagnostic benchmark, RISE-Video does not introduce a newly trained generator model or loss optimization formulation. The operational inference and evaluation protocol is configured as follows:
1. **Generator Model Inference Protocol**: All 11 evaluated TI2V models (encompassing commercial closed-source APIs and open-source models) are conditioned on identical initial static frames and concise text prompts. Inference executes under official default sampling steps, native guidance scales, and recommended aspect ratios to synthesize 4- to 8-second video clips.
2. **Judge Execution and Reproducibility**: The LMM judges operate with temperature set to 0.0 to enforce deterministic, reproducible responses. All prompt templates provide explicit criteria checklists to eliminate scoring drift.
3. **Human Evaluation Ground Truth**: Ground-truth validation is established by five independent expert annotators whose blind ratings are averaged. Automated metric alignment is quantified via Mean Absolute Error (MAE) and Standard Deviation (STD) against this aggregated human baseline.

## Key Experimental Results

### Main Results
The benchmark performs a comprehensive evaluation across 11 leading TI2V generative models (6 closed-source commercial APIs and 5 open-source foundation models). Table 1 presents the comparative quantitative breakdown across the four decoupled metrics, the overall Weighted Score (W.Score), and the full-pass Accuracy.

| Models | Type | RA | TC | PR | VQ | W.Score | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hailuo 2.3** | Closed-source | **76.6%** | 87.2% | 71.0% | 92.0% | **79.4%** | **22.5%** |
| **Wan 2.6** | Closed-source | 70.0% | 88.8% | 72.5% | 94.5% | 77.8% | 21.3% |
| **Sora 2** | Closed-source | 64.0% | **92.2%** | 76.3% | 92.2% | 77.0% | 21.3% |
| **Veo 3.1** | Closed-source | 64.9% | 86.0% | **78.9%** | 91.9% | 76.4% | 22.3% |
| **Kling 2.6** | Closed-source | 53.7% | 86.4% | 78.0% | 95.1% | 72.1% | 19.5% |
| **Seedance 1.5-pro** | Closed-source | 61.2% | 81.1% | 70.7% | **96.2%** | 72.0% | 17.6% |
| **Wan2.2-I2V-A14B** | Open-source | 39.5% | 79.2% | 75.4% | 94.0% | 63.9% | 11.4% |
| **HunyuanVideo-1.5** | Open-source | 38.1% | 75.0% | 68.4% | 92.6% | 60.4% | 8.6% |
| **HunyuanVideo-1.5-distill** | Open-source | 38.9% | 74.0% | 65.8% | 92.9% | 59.9% | 7.3% |
| **Wan2.2-TI2V-5B** | Open-source | 32.6% | 70.5% | 72.8% | 89.7% | 57.8% | 5.4% |
| **CogVideoX1.5-5B** | Open-source | 30.7% | 62.3% | 56.7% | 74.5% | 49.5% | 1.9% |

### Ablation Study
To validate the reliability of the automated judging pipeline, the authors conduct an ablation study benchmarking different LMM judges against the consensus of five human expert raters across each metric's native scale (RA in [0,1], TC and PR in [1,5], VQ in [1,3]).

| Judge Model Candidate | RA (MAE ↓) | RA (STD ↓) | TC (MAE ↓) | TC (STD ↓) | PR (MAE ↓) | PR (STD ↓) | VQ (MAE ↓) | VQ (STD ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-VL-235B | 0.12 | 0.25 | **0.42** | **0.80** | 0.82 | 0.86 | 0.25 | 0.41 |
| Gemini-3-Flash | 0.13 | 0.26 | 1.08 | 1.15 | 1.52 | 0.96 | 0.84 | 0.63 |
| **GPT-5 (Ours)†** | **0.11** | **0.23** | 0.51 | 0.85 | **0.80** | **0.76** | **0.22** | **0.36** |

*Note: † The GPT-5 configuration deploys gpt-5-mini specifically for Visual Quality (VQ) to balance cost efficiency and scoring precision.*

### Key Findings
- **Severe bottleneck in full-pass accuracy**: Under the strict Accuracy metric requiring perfect scores across all four dimensions, even the top-performing model, Hailuo 2.3, achieves only 22.5% accuracy. Veo 3.1 and Sora 2 follow closely with 22.3% and 21.3%, respectively. All open-source models score below 12%, with CogVideoX1.5-5B plunging to 1.9%, illustrating that current models cannot reliably navigate combined physical and logical constraints.
- **Pronounced performance divide between closed and open systems**: The strongest open-source model, Wan2.2-I2V-A14B, reaches a weighted score of 63.9%, trailing Hailuo 2.3 by 15.5 percentage points. This gap is overwhelmingly driven by Reasoning Alignment (39.5% vs. 76.6%), indicating that open-source models frequently miss implicit causal goals entirely.
- **Perception is mastered, while logic remains a steep hurdle**: Across the eight knowledge domains, models attain their highest scores in Perceptual Knowledge (Wan 2.6 scores 90.7 WS with 38.6% Accuracy). In contrast, Logical Capability exhibits catastrophic failure across all architectures (e.g., CogVideoX1.5 scores 29.7 WS and 0.0% Accuracy). In interactive settings such as the Gold Miner game, no model successfully coordinated the mechanical hook trajectory with object collision, instead generating warped hooks or telekinetic object movement.
- **Instruction responsiveness trade-offs and motion suppression**: Several models exhibit conservative generation behavior to maintain consistency. Kling 2.6 frequently generates near-static videos when prompted for physical transitions (e.g., chameleon camouflage or capillary dye uptake). Conversely, Sora 2 and Veo 3.1, while more dynamic, occasionally exhibit abrupt temporal discontinuities and frame jumping.

## Highlights & Insights
- **From aesthetic benchmarks to cognitive world modeling**: Shifts the evaluative focus of video synthesis away from surface-level aesthetic benchmarks (like FID or VBench) toward the systematic decoding of implicit real-world causal rules.
- **Deterministic solvers conquer multimodal judge limitations**: Pioneeringly combines continuous color-based collision tracking and HSV grid alignment to evaluate rigid geometric and maze tasks, overcoming hallucination and linguistic ambiguity in multimodal LMM evaluators.
- **Highly aligned, cost-effective hybrid judging**: Demonstrates that pairing GPT-5 for complex reasoning and physical judgment with gpt-5-mini for perceptual visual quality achieves human-level alignment (0.11 MAE on RA, 0.22 on VQ) at sustainable evaluation costs.

## Limitations & Future Work
- **Evaluation dataset scale**: While the 467 expert-annotated samples provide rich diagnostic coverage, a larger dataset is desirable to support direct reinforcement learning fine-tuning (RLVR/DPO) for video models.
- **Temporal duration horizon**: The current evaluation is conducted on standard 4- to 8-second clips; evaluating cumulative error drift over extended multi-minute video rollouts remains an open frontier.
- **Future directions**: The authors anticipate utilizing the decoupled metrics as verifiable dense reward models to guide post-training and alignment for next-generation world simulators.

## Related Work & Insights
- **vs. VBench / TC-Bench**: While VBench evaluates 16 diverse dimensions, it heavily prioritizes explicit text prompt alignment, frame quality, and temporal coherence. RISE-Video is explicitly tailored to assess implicit knowledge and latent cognitive deductions absent from literal text prompts.
- **vs. Videophy-2**: Videophy-2 focuses primarily on physical commonsense in action-centric videos. In contrast, RISE-Video encompasses an eight-dimensional taxonomy spanning abstract logic, societal conventions, and discipline-specific phenomena, incorporating non-linguistic geometric verification pipelines.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering benchmark focused specifically on implicit world rule reasoning for TI2V models with specialized non-linguistic evaluation solvers]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluates 11 frontier commercial and open-source models with comprehensive multi-metric breakdowns and thorough human alignment ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Impeccably organized, clearly formalizes the taxonomy and metric formulations, and provides insightful error analysis]
- Value: ⭐⭐⭐⭐⭐ [Addresses the most critical milestone between visual video generation and true physical world simulation, offering actionable diagnostics for future architectures]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] Walking in the Implicit: Interactive World Exploration via Neural Scene Representation](https://en.papernotes.org/ECCV2026/video_generation/walking_in_the_implicit_interactive_world_exploration_via_neural_scene_represent/)
- [\[ECCV 2026\] Target-Bench: Can Video World Models Achieve Mapless Path Planning with Semantic Targets?](https://en.papernotes.org/ECCV2026/video_generation/target-bench_can_video_world_models_achieve_mapless_path_planning_with_semantic_/)
- [\[NeurIPS 2026\] Teaching Video Generators to Remember: Eliciting Dynamic Memory for Out-of-Sight State Evolution](teaching_video_generators_to_remember_eliciting_dynamic_memory_for_out-of-sight_.md)
- [\[NeurIPS 2026\] Temporal Concentration from Rollout Errors: Implicit Preference Optimization for Text-to-Video Generation](https://en.papernotes.org/NeurIPS2026/video_generation/temporal_concentration_from_rollout_errors_implicit_preference_optimization_for_/)
- [\[NeurIPS 2026\] PanoWorld: Geometry-Consistent Panoramic Video World Modeling](panoworld_geometry-consistent_panoramic_video_world_modeling.md)

</div>

<!-- RELATED:END -->
