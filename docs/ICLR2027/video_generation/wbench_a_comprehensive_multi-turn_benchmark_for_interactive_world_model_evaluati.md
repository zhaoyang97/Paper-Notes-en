---
title: >-
  [Paper Note] WBench: A Comprehensive Multi-turn Benchmark for Interactive World Model Evaluation
description: >-
  [ICLR 2027][Video Generation][Interactive World Model] WBench evaluates 20 interactive video world models across 289 multi-turn cases, 1,058 turns, and 22 human-aligned metrics spanning quality, setting adherence, interaction, consistency, and physics.
tags:
  - ICLR 2027
  - Video Generation
  - Interactive World Model
  - Multi-turn Benchmark
  - Spatial Consistency
  - Physics Compliance
date: 2026-12-19
content_hash: 53c897e6411c2e74
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/wbench_a_comprehensive_multi-turn_benchmark_for_interactive_world_model_evaluati/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/wbench_a_comprehensive_multi-turn_benchmark_for_interactive_world_model_evaluati/) for clean math rendering, diagrams, and cross-venue search.

# WBench: A Comprehensive Multi-turn Benchmark for Interactive World Model Evaluation

**Conference**: ICLR 2027  
**arXiv**: [2605.25874](https://arxiv.org/abs/2605.25874)  
**OpenReview**: [https://openreview.net/forum?id=PQdqz0vaG5](https://openreview.net/forum?id=PQdqz0vaG5)  
**Code**: [https://github.com/meituan-longcat/WBench](https://github.com/meituan-longcat/WBench)  
**Area**: Video Generation  
**Keywords**: interactive world models, video generation benchmark, multi-turn evaluation, spatial consistency, physical plausibility  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/wbench_a_comprehensive_multi-turn_benchmark_for_interactive_world_model_evaluati/](https://en.papernotes.org/ICLR2027/video_generation/wbench_a_comprehensive_multi-turn_benchmark_for_interactive_world_model_evaluati/)  

## TL;DR
WBench introduces a 289-case, 1,058-turn benchmark and 22 human-validated automatic metrics for interactive video world models, unifying text, 6-DoF camera pose, and discrete action interfaces across 20 frontier models to show that rendering quality, navigation control, long-horizon memory, and physics compliance remain fragmented across paradigms.

## Background & Motivation
Rapid progress in Diffusion Transformers (DiT) and flow-matching video generation has pushed video synthesis beyond passive text-to-video into closed-loop interactive world models. Three distinct control paradigms have emerged: text-driven I2V models (such as Seedance 1.5, Wan 2.7, Kling 3.0, and YUME 1.5), camera-controlled world models (such as HY-World 1.5 and LingBot-World), and discrete action-conditioned models (such as Genie 3, Happy Oyster, and Matrix-Game 3.0). Yet evaluation has lagged behind model development, relying heavily on curated demos or narrow task-specific protocols that prevent systematic comparison and failure diagnosis across visual fidelity, controllability, memory, and physics.

Existing benchmarks leave clear gaps in both capability coverage and cross-paradigm comparability. Quality-focused suites such as VBench and EvalCrafter do not accept action inputs or probe multi-turn dynamics, while recent world-model benchmarks each test only a slice of the problem: WorldMark and MIND evaluate navigation and memory without semantic interactions, Omni-WorldBench introduces causal interactions but is limited to first-person views, and WorldLens focuses strictly on autonomous driving. Comparing models whose native inputs range from natural language to 6-DoF camera matrices and WASD keystrokes is further blocked by the lack of aligned action semantics and scale-invariant trajectory metrics.

With recent advances in monocular pose reconstruction (MegaSaM), video object tracking (SAM2), unified depth-and-pose estimation (Depth Anything 3), and strong vision-language models (VLMs), fine-grained automated diagnosis has become practical. Framing an interactive world model through five game-engine roles (Renderer, Director, Controller, Memory, and Engine), the **core idea is to decouple every test case into an explicit world setting and a multi-turn interaction sequence, align navigation across all three control interfaces, and diagnose models across video quality, setting adherence, interaction adherence, consistency, and physics compliance using 22 automatic sub-metrics.**

## Method

### Overall Architecture
WBench formalizes an interactive world model as a conditional generator $o_{t+1} \sim f_{\theta}(o_{t+1} \mid o_{\le t}, a_{\le t})$ and decomposes each test case into two explicit parts: a World Setting $\mathcal{W}$ that specifies the initial state $o_0$ via an initial frame plus environment/subject prompts, and a multi-turn Interaction sequence $\mathcal{I} = (a_0, \dots, a_{T-1})$ spanning $T$ consecutive control turns. To ensure fair cross-paradigm evaluation, WBench runs a dual-track protocol: all 20 models are benchmarked on a shared 158-case navigation split using their native control interfaces, while the 9 text-driven models are additionally evaluated on the full 289-case, 1,058-turn suite covering semantic interactions. All generated rollouts pass through 22 automatic sub-metrics linearly rescaled to $[0, 100]$, validated against 13,515 blind pairwise human comparisons from 400 crowdsourced annotators.

### Key Designs

**1. Decoupled world settings and multi-turn interaction taxonomy: isolating initialization errors from control failures**

Single-turn or tightly coupled prompts make it difficult to tell whether a model failed to understand the scene or failed to execute an action. WBench follows a setting-first construction workflow across 289 curated cases. Each world setting specifies four attributes: Scene (six categories covering nature, urban, indoor, workspace, fantasy, and sports/game, explicitly separating initially visible elements from offscreen elements expected to appear later), Style (52% photorealistic and 48% stylized, including anime, cartoon, CG, oil painting, ink wash, flat, and pencil sketch), Perspective (62% first-person, split into disembodied and embodied views, and 38% third-person), and Subject (humans, animals, robots, vehicles, and miscellaneous objects). Initial frames are synthesized with Nano Banana 2 and GPT-Image-1.5 or collected from web/manual captures and manually vetted.

Layered onto each setting is a causally ordered sequence of 2 to 9 turns (mean 3.7, with 4-turn sequences making up 51%) drawn from four interaction types: navigation (57%), subject action (20%, spanning manipulation, tool use, locomotion, combat, and gestures), event editing (17%, spanning environment changes, appearance-state changes, NPC motion, and mechanical, physical, and natural transitions), and perspective switching (6%, 61 turns covering same-subject, multi-subject, and scope-mode switches). Navigation sequences further span six trajectory topologies—round-trip (32%), progressive (22%), repeat (15%), loop (13%), L-shape, and zigzag—to probe both spatial revisitation and open-ended exploration.

**2. Unified cross-paradigm navigation interface and adaptive trajectory scoring: removing interface and step-size bias**

Because text-driven, camera-controlled, and action-conditioned models take incompatible control signals and move at different step sizes even when obeying the same command, naive fixed-scale trajectory comparisons unfairly penalize valid motions with different amplitudes. WBench defines canonical navigation actions using WASD translations (62.8%) and arrow-key rotations (37.0%) with perspective-aware semantics: in first-person views, WASD translates the camera and arrows rotate the viewpoint; in third-person views, WASD moves the subject and arrows orbit the camera around it. Each canonical command is translated into natural-language prompts, relative 6-DoF pose sequences, or discrete keystrokes, while closed web-only systems (Genie 3 and Happy Oyster) are evaluated programmatically via a browser-use agent holding each command for 5 seconds per turn.

For scoring, NavScore extracts globally consistent 6-DoF camera poses via MegaSaM and constructs an adaptive ground-truth (GT) trajectory per turn scaled to the model's predicted displacement or rotation angle (applying fallback lengths/angles when predicted translation is $<0.1$ or rotation $<3^\circ$ so non-responsive models are penalized). Both GT and predicted paths are resampled by arc length to $K=20$ points (linear interpolation for translation, Slerp for rotation) to decouple accuracy from frame rate and speed. NavScore combines global shape accuracy via normalized Absolute Trajectory Error ($\mathrm{nATE}_t, \mathrm{nATE}_r$) with cross-turn trajectory consistency ($\mathrm{cnATE}_t, \mathrm{cnATE}_r$) across repeated or symmetric action pairs (e.g., W$\leftrightarrow$S, left$\leftrightarrow$right):

$$\mathrm{Acc} = 1 - \frac{\mathrm{nATE}_t + \mathrm{nATE}_r}{2}, \quad \mathrm{Cons} = 1 - \frac{\mathrm{cnATE}_t + \mathrm{cnATE}_r}{2}, \quad \mathrm{NavScore} = \frac{\mathrm{Acc} + \mathrm{Cons}}{2}$$

For semantic interactions, event editing and subject action share a turn-level VLM protocol (Doubao-Seed-2.0-lite sampled at 3 fps) with five progressive binary checks (change detection, event occurrence, completion, detail accuracy, and anomaly absence, summed to $[0, 5]$ and rescaled to 100). Perspective switching applies a stricter all-or-nothing rule requiring transition visibility, target-type consistency, and structural compliance to hold simultaneously.

**3. Anti-stasis consistency suite with motion gating and unified depth reprojection: exposing false stability**

Standard frame-similarity metrics reward models that barely move, since near-static videos trivially preserve initial pixels. WBench counters this across its eight consistency sub-metrics with two key mechanisms. First, on round-trip trajectories, Spatial Consistency locates the return frame closest in MegaSaM rotation to the initial viewpoint and computes its DreamSim similarity $s_{\mathrm{ret}}$ with frame 0; Gated Spatial Consistency additionally samples 10 intermediate frames, finds their minimum similarity $s_{\mathrm{min}}$ to frame 0, and attenuates the score when scene motion is too small relative to $\tau = 0.15$:

$$s_{\mathrm{gated}} = s_{\mathrm{ret}} \cdot \min\!\left(1,\; \frac{1 - s_{\mathrm{min}}}{\tau}\right), \quad \tau = 0.15$$

Second, Depth Anything 3 jointly estimates per-frame depth maps and camera poses so both 3D Geometric Consistency (mapping diagonal-normalized reprojection displacement $\bar{e}_{\mathrm{rel}}$ via $s_{\mathrm{geo}} = 1 / (1 + \bar{e}_{\mathrm{rel}})$) and Photometric Consistency (PSNR between warped RGB pixels and target frames) are computed inside one unified depth-reprojection pipeline. These are complemented by TransNetV2 cut detection (Segment Continuity), SAM2 subject centroid stability weighted by target presence rate (Perspective Consistency), SAM2-masked DINOv2 adjacent-frame plus CLIP first-frame similarity (Subject Consistency), and consecutive-frame CLIP similarity (Background Consistency).

**4. Dual-track causal physics and ordinal-regression visual plausibility: capturing both causal logic and low-level artifacts**

Physical realism spans both high-level causal rules (e.g., splashes, collapses, shadows) and pervasive low-level rendering violations (e.g., interpenetration, geometric warping), which no single judge handles well alone. WBench splits physics evaluation into two complementary metrics. Causal Fidelity uses a two-stage Doubao-Seed-2.0-lite protocol on a 0–3 scale: Stage 1 grades global rendering physics and causal violations (effects without causes or missing consequences), while Stage 2 evaluates case-specific subsets of seven physics axes (fluid/smoke, collision, surface tracks, deformation/destruction, wind, reflection/lighting, and human motion) selected beforehand from metadata and the initial frame, manually verified, and held fixed across all models on 50 Track 2 cases.

Visual Plausibility targets low-level artifacts using a full-parameter fine-tuned Qwen3-VL-30B-A3B model trained on roughly 6,000 multi-model videos, each rated on a 1–5 scale by three trained experts. At the final prompt token, probabilities over the five ordered rating tokens `Perfect/Good/Fair/Poor/Bad` are renormalized into $\tilde{p}_c$, converted into a continuous expected score $\hat{s} = \sum_{k=1}^{5} k\tilde{p}_{c_k}$, and optimized with mean squared error $(\hat{s} - s)^2$. This preserves ordinal structure while producing continuous scores that achieve a 0.92 Pearson Linear Correlation Coefficient (PLCC) with human ground truth.

## Key Experimental Results

### Main Results
The table below summarizes representative models and paradigm averages on the 158-case WBench navigation split (all scores in $[0, 100]$, higher is better; Semantic Inter. Avg. averages event editing, subject action, and perspective switching on the 289-case full split for text-driven models only):

| Model (Paradigm) | Video Quality | Setting Adh. | Navigation | Semantic Inter. Avg. | Consistency | Physics |
|------------------|---------------|--------------|------------|----------------------|-------------|---------|
| Seedance 1.5 (Text) | **82.1** | 82.9 | 68.0 | 68.5 | 81.3 | 68.3 |
| Wan 2.7 (Text) | 81.5 | **91.4** | 66.0 | **74.1** | 81.6 | **71.8** |
| Kling 3.0 (Text) | 81.4 | 91.0 | 70.3 | 74.0 | 83.7 | 69.3 |
| YUME 1.5 (Text) | 77.6 | 72.4 | 72.0 | 40.5 | 80.1 | 65.2 |
| HY-Video 1.5 (Text) | 77.6 | 85.5 | 71.8 | 49.0 | 87.4 | 67.3 |
| **Text-Driven Avg. (9 models)** | **77.7** | **81.6** | **67.6** | **51.0** | **83.1** | **67.0** |
| LingBot-World (Camera) | 78.9 | 72.6 | 79.8 | – | **89.9** | 71.2 |
| HY-World 1.5 (Camera) | 78.1 | 72.2 | **87.5** | – | 86.9 | 66.3 |
| InSpatio-World (Camera) | 71.5 | 71.4 | 72.8 | – | 88.4 | 65.2 |
| **Camera-Controlled Avg. (5 models)** | **73.6** | **69.4** | **76.0** | **–** | **85.0** | **64.2** |
| Happy Oyster (Action) | 77.3 | 74.2 | 85.1 | – | 84.3 | 63.5 |
| Matrix-Game 3.0 (Action) | 75.5 | 63.7 | 83.5 | – | 74.5 | 59.4 |
| Genie 3 (Action) | 75.2 | 72.5 | 73.3 | – | 82.6 | 65.7 |
| **Action-Conditioned Avg. (6 models)** | **75.3** | **68.9** | **77.7** | **–** | **76.5** | **61.7** |

(Note: Semantic Inter. Avg. is the mean of Event Editing, Subject Action, and Perspective Switching from Table 2; Table 2's overall Interaction Average also includes Navigation, giving Kling 3.0 73.1, Wan 2.7 72.1, and Seedance 1.5 68.3.)

### Ablation Study
As a benchmark paper, WBench validates its metric design and isolates model bottlenecks through targeted diagnostic analyses and human alignment experiments:

| Diagnostic / Validation Axis | Metric / Check | Quantitative Outcome & Takeaway |
|------------------------------|----------------|---------------------------------|
| Spatial vs. Gated Spatial Consistency | Paradigm drop (Spatial $\to$ Gated) | Camera-controlled models drop **15.3 points** (84.5 $\to$ 69.2; LingBot-World 92.7 $\to$ 67.1) vs. 4.5 for text-driven models, confirming stasis-inflated scores |
| Camera Control vs. Perspective Consistency | Rank divergence among 11 world models | HY-World 1.5 ranks 1st in navigation but 8th in perspective consistency; Matrix-Game 3.0 ranks 3rd in navigation but 11th (13.3) in perspective consistency |
| Multi-turn Degradation (T1 $\to$ T4+) | Score change across 4 interaction types | Navigation plunges **-33 points** (most fragile), event editing **-13**, subject action **-9**, perspective switching **+2** (near floor at 30.7 avg.) |
| Human Preference Alignment (13,515 pairs) | Spearman $\rho$ across 10 aspects | All 10 aspects reach **$\rho \ge 0.94$**, with 4 (event editing, subject action, perspective switching, spatial consistency) reaching **$\rho = 1.00$** |
| Visual Plausibility Judge Validation | Fine-tuned Qwen3-VL-30B-A3B regression | Achieves **PLCC = 0.92** against three-expert ground-truth ratings |

### Key Findings
- **No single model or paradigm leads across all five dimensions**: Text-driven models top video quality (77.7), setting adherence (81.6, led by Wan 2.7 at 91.4), and physics (67.0, with Wan 2.7 hitting 83.3 in causal fidelity), whereas native control interfaces dominate navigation—action-conditioned (77.7) and camera-controlled (76.0) models beat text-driven models (67.6) by roughly 10 points. Open-source world models already lead specific axes, notably HY-World 1.5 in navigation (87.5) and LingBot-World in overall consistency (89.9).
- **Navigation is largely decoupled from rendering, memory, and physics**: Across all 20 models, navigation exhibits near-zero Pearson correlation with video quality ($r = -0.12$), consistency ($r = -0.05$), and physics ($r = -0.15$). In contrast, physics correlates strongly with video quality ($r = 0.84$) and consistency ($r = 0.72$), indicating that physical plausibility currently comes from broad generative pretraining priors rather than specialized control training.
- **Dynamic degree trades off sharply against consistency**: Dynamic degree correlates negatively with consistency ($r = -0.56$), showing that several high-consistency scores stem from minimal scene motion. Applying the motion gate drops InSpatio-World (dynamic degree 26.1) from 93.8 to 66.5 on spatial consistency, validating the need for anti-stasis gating.
- **Benchmark difficulty is structured by perspective, scene dynamism, and subject rigidity**: First-person navigation is substantially easier ($z = +1.0$) because keys map directly to camera motion, while third-person requires coordinated subject-camera control. Static, rigid settings such as workspaces ($z = +1.6$) and robots ($z = +1.0$) are easiest, whereas fast, non-rigid sports/game scenes ($z = -1.9$) and animal subjects ($z = -1.9$) are hardest.
- **Perspective switching is universally weak and navigation compounds errors rapidly over turns**: Even flagship text-driven models average only 30.7 on perspective switching (max 55.0 for Kling 3.0 and Wan 2.7). Over multiple turns, navigation loses 33 points by turn 4+ due to accumulating spatial reference-frame drift, though explicit geometric control (HY-World 1.5) degrades far more slowly than text prompting (Kling 3.0).

## Highlights & Insights
- **Adaptive ground-truth trajectories with arc-length resampling**: By scaling the synthetic GT path to each model's predicted motion amplitude and resampling uniformly by arc length, NavScore cleanly separates step-size differences from directional or geometric errors, enabling apples-to-apples navigation scoring across heterogeneous interfaces and frame rates.
- **Motion-gated spatial consistency closes the stasis loophole**: Multiplying round-trip return similarity by a normalized minimum-departure gate $1 - s_{\mathrm{min}}$ penalizes frozen videos without brittle optical-flow thresholds, offering a lightweight recipe reusable in any long-horizon memory or loop-closure video benchmark.
- **Ordinal expectation regression over rating tokens for VLM judges**: Renormalizing next-token probabilities across five ordered words (`Perfect` to `Bad`) and regressing their expectation with MSE avoids the collapse and high variance of discrete integer prompting, reaching 0.92 PLCC on subtle visual artifacts.
- **Exposing the split between camera control and subject-perspective control**: Pairing NavScore with SAM2-tracked centroid stability reveals that top camera-navigating models like HY-World 1.5 and Matrix-Game 3.0 frequently lose or distort the controlled subject in third-person views, pointing directly to joint camera-subject modeling as a key next milestone.

## Limitations & Future Work
- **Restricted to discrete turn-based action sequences**: WBench evaluates segmented multi-turn discrete commands rather than continuous joystick/mouse control or real-time low-latency interactive responsiveness.
- **Heavy reliance on a single commercial VLM judge for high-level metrics**: Setting adherence, semantic interactions, and causal fidelity all default to Doubao-Seed-2.0-lite; despite strong model-ranking correlation ($\rho \ge 0.94$), subtle physical glitches and judge-specific biases may remain, and Track 2 fine-grained physics dimensions currently cover 50 cases.
- **Incomplete cross-paradigm coverage for semantic interactions**: Because current camera-controlled and action-conditioned world models lack natural-language semantic interfaces, event editing, subject action, and perspective switching can only be evaluated on the 9 text-driven models; future unified world models will allow full-matrix comparison alongside real-time throughput metrics.

## Related Work & Insights
- **vs VBench / EvalCrafter / VideoPhy**: These video generation benchmarks evaluate single-turn perceptual quality, text alignment, or static physical commonsense without action conditioning or multi-turn state tracking; WBench incorporates VBench's quality suite into a broader five-dimension interactive evaluation framework.
- **vs WorldMark / MIND**: WorldMark standardizes WASD navigation interfaces and MIND tests round-trip memory consistency, but neither covers semantic interactions (subject action, event editing, perspective switching) or physical compliance; WBench builds on round-trip memory evaluation while adding motion gating and comprehensive semantic and physical diagnostics.
- **vs WorldScore / Omni-WorldBench / WorldLens**: WorldScore centers on camera-trajectory next-scene generation, Omni-WorldBench omits third-person views and perspective switching, and WorldLens is confined to autonomous driving; WBench unifies open-domain scenes, both first- and third-person perspectives, and all four interaction types in one multi-turn protocol.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Cleanly decouples world settings from multi-turn interactions and introduces practical metric innovations (adaptive GT NavScore, motion-gated spatial consistency, ordinal VLM plausibility regression).
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Benchmarks 20 recent open- and closed-source models across three paradigms, backed by 13,515 human pairwise comparisons from 400 annotators and deep cross-dimension correlation analyses.
- Writing Quality: ⭐⭐⭐⭐☆ Well-structured problem framing (the five game-engine roles), information-dense figures, and thorough appendix documentation of every metric formula and model configuration.
- Value: ⭐⭐⭐⭐⭐ Establishes an open, automated, human-aligned standard for interactive video world models with concrete diagnostic findings that directly guide future architecture and training priorities.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] PhiZero: A World Model Built Around Physical Language](phizero_a_world_model_built_around_physical_language.md)
- [\[ICML 2026\] V2V-Bench: A Comprehensive Benchmark for Video-to-Video Generation Evaluation](../../ICML2026/video_generation/v2v-bench_a_comprehensive_benchmark_for_video-to-video_generation_evaluation.md)
- [\[ICCV 2025\] WorldScore: A Unified Evaluation Benchmark for World Generation](../../ICCV2025/video_generation/worldscore_a_unified_evaluation_benchmark_for_world_generation.md)
- [\[CVPR 2026\] VGA-Bench: A Unified Benchmark and Multi-Model Framework for Video Aesthetics and Generation Quality Evaluation](../../CVPR2026/video_generation/vga-bench_a_unified_benchmark_and_multi-model_framework_for_video_aesthetics_and.md)
- [\[CVPR 2026\] Yume1.5: A Text-Controlled Interactive World Generation Model](../../CVPR2026/video_generation/yume15_a_text-controlled_interactive_world_generation_model.md)

</div>

<!-- RELATED:END -->
