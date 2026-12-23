---
title: >-
  [Paper Note] RoboSPA: Can VLA Models Go Beyond Simple Scenes and Handle Spatial Reasoning Complexities?
description: >-
  [EMNLP 2026][LLM Agent][VLA Models] Addressing the blind spots of existing VLA benchmarks confined to simple scenes and short-horizon instructions, RoboSPA establishes a 527K-trajectory benchmark across 5 difficulty levels, pairing Object-Normalized Target Accuracy (ONTA) with Progress Score (PS) to reveal dramatic performance collapses in fine-grained spatial reasoning and long-horizon execution.
tags:
  - "EMNLP 2026"
  - "LLM Agent"
  - "VLA Models"
  - "Fine-Grained Spatial Reasoning"
  - "Long-Horizon Procedural Planning"
  - "Embodied Diagnostic Benchmark"
  - "Evaluation Metrics"
date: 2026-11-10
content_hash: 35494bb1a6edec30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/llm_agent/robospa_can_vla_models_go_beyond_simple_scenes_and_handle_spatial_reason/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/llm_agent/robospa_can_vla_models_go_beyond_simple_scenes_and_handle_spatial_reason/) for clean math rendering, diagrams, and cross-venue search.

# RoboSPA: Can VLA Models Go Beyond Simple Scenes and Handle Spatial Reasoning Complexities?

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1021/)  
**Code**: [https://github.com/fanzhenxuan/RoboSPA](https://github.com/fanzhenxuan/RoboSPA)  
**Area**: LLM Agent / Embodied Benchmark  
**Keywords**: VLA Models, Fine-Grained Spatial Reasoning, Long-Horizon Procedural Planning, Embodied Diagnostic Benchmark, Evaluation Metrics  
**Web**: [https://en.papernotes.org/EMNLP2026/llm_agent/robospa_can_vla_models_go_beyond_simple_scenes_and_handle_spatial_reason/](https://en.papernotes.org/EMNLP2026/llm_agent/robospa_can_vla_models_go_beyond_simple_scenes_and_handle_spatial_reason/)  

## TL;DR
Addressing the blind spots of existing VLA benchmarks confined to simple scenes and short-horizon instructions, RoboSPA establishes a 527K-trajectory benchmark across 5 difficulty levels, pairing Object-Normalized Target Accuracy (ONTA) with Progress Score (PS) to reveal dramatic performance collapses in fine-grained spatial reasoning and long-horizon execution.

## Background & Motivation
Vision-Language-Action (VLA) foundation models have recently emerged as a transformative paradigm for embodied artificial intelligence, unifying visual perception, open-vocabulary semantic understanding, and low-level continuous action generation into unified end-to-end policies. Pretrained on massive multimodal datasets and demonstration corpora, state-of-the-art models exhibit remarkable instruction-following proficiency in standard robotic manipulation tasks. However, existing embodied benchmarks such as LIBERO, CALVIN, and RoboCasa primarily evaluate task completion in predefined, well-structured environments with clean tabletops and short-horizon horizons. In such settings, success typically relies on coarse-grained object category recognition and local reactive motor imitation, leaving the true reasoning capabilities of VLA models largely unexamined.

When robots move beyond pristine laboratory conditions into complex physical environments, practical manipulation demands competencies far beyond simple category-level instruction following. Specifically, daily embodied tasks present three critical hurdles: (1) fine-grained target disambiguation, where policies must differentiate visually similar candidate items using subtle metric distances, geometric dimensions, grid indexing, or referential spatial relations; (2) temporally extended execution, requiring multistep coordination under strict order constraints where intermediate control perturbations compound exponentially; and (3) scalable reasoning under growing visual clutter and task horizons. Crucially, conventional binary Success Rate (SR) acts as an uninformative summary statistic: it fails to diagnose whether a failure originates from visual spatial grounding or mechanical execution, while treating partial multistep progress identically to immediate step-one failure.

To overcome these structural limitations, the field requires a controlled, complexity-scalable benchmark that explicitly decouples fine-grained spatial cognition from long-horizon procedural planning with step-level diagnostic metrics. **Core idea: Introduce RoboSPA, a diagnostic robotic benchmark spanning 10 capability categories and 56 base tasks across five difficulty tiers (280 variants in total) with 527K trajectories across five distinct robot embodiments, introducing Object-Normalized Target Accuracy (ONTA) and Progress Score (PS) to expose and systematically quantify the spatial grounding and temporal memory bottlenecks of VLA models.**

## Method

### Overall Architecture
RoboSPA is constructed upon the SAPIEN physics simulator and the RoboTwin 2.0 manipulation framework, engineered to decouple and evaluate the operational boundaries of VLA agents across two primary axes: Fine-Grained Spatial Reasoning and Long-Horizon Procedural Planning. The benchmark encompasses 10 capability categories covering 56 base manipulation tasks. Each base task is systematically instantiated across five difficulty levels (L1 through L5), creating 280 distinct task variants. RoboSPA provides 527K expert demonstration trajectories (totaling 997 hours of interaction and 108M timesteps) collected across five physical robot embodiments: Aloha-AgileX, ARX-X5, Piper, Franka, and UR5. Beyond binary success evaluation, RoboSPA deploys dimension-specific diagnostic metrics and a fine-grained failure attribution taxonomy.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Multimodal Observation and Natural Language Instruction"] --> B["Dual-Dimension Capability Taxonomy<br/>5 Fine-Grained Spatial Classes + 5 Long-Horizon Planning Classes"]
    B --> C["Hierarchical Difficulty Scaling<br/>Increasing Candidate Object Count / Expanding Action Horizons (L1-L5, 280 Variants)"]
    C --> D["Cross-Embodiment Collection and Domain Randomization<br/>5 Robot Embodiments + 4 Environmental Perturbations (527K Trajectories / 997h)"]
    D --> E["Dimension-Specific Diagnostic Evaluation<br/>ONTA Chance-Corrected Spatial Accuracy + PS Subtask Progress Score"]
    E --> F["Output: Multidimensional Diagnostics and 6 Root-Cause Failure Modes"]
```

### Key Designs

**1. Dual-Dimension Capability Taxonomy: Explicitly Decoupling Spatial Geometry from Procedural Execution**

Traditional benchmarks treat manipulation tasks as monolithic instances, obscuring whether errors stem from visual spatial grounding or temporal sequencing. RoboSPA addresses this by structuring 10 capability categories under two core dimensions. The Fine-Grained Spatial Reasoning dimension contains five categories: Geometric Attribute Cognition (GAC, isolating targets via size, height, length, or base area), Spatial Distance Estimation (SDE, comparing relative metric proximity to reference objects), Canonical Position Indexing (CPI, resolving grid row-column coordinates and arbitrary scanning directions), Referential Relational Reasoning (RRR, locating targets through complex directional references), and Cross-View Reasoning (CVR, translating instructions from non-egocentric viewpoints such as opposite or lateral table perspectives). The Long-Horizon Procedural Planning dimension contains five complementary categories: Repetitive Procedure Following (RPF, executing repeated subgoals with precise stopping criteria), Order-Free Execution (OFE, fulfilling a set of unordered subgoals without omissions or unnecessary repetitions), Order-Constrained Execution (OCE, adhering to strict sequential preconditions), Composite Action Coordination (CAC, interleaving heterogeneous skills such as picking, pressing, hanging, and placing), and Memory-Intensive Planning (MIP, retaining initial spatial/color cues to execute delayed actions after visual stimuli are concealed).

**2. Hierarchical Difficulty Scaling: Measuring Reasoning Degradation under Scaled Cognitive Loads**

To evaluate model resilience under escalating cognitive burdens, RoboSPA establishes an explicit L1-to-L5 difficulty progression for every base task. In spatial reasoning tasks, difficulty scales monotonically with the number of candidate distractor objects, increasing scene clutter and target ambiguity. In long-horizon planning tasks, difficulty scales by extending the execution horizon and adding sequential subgoals (e.g., from a single step up to five chained subtasks), which systematically magnifies temporal compounding errors. Furthermore, to eliminate linguistic memorization, GPT-5.2 is employed to generate 60 diverse, linguistically varied instruction templates per task (50 dedicated to training and 10 strictly held out for evaluation), ensuring robust evaluation of zero-shot semantic generalization across varying complexity levels.

**3. Cross-Embodiment Collection and Domain Randomization: Testing Platform Invariance and Visual Robustness**

RoboSPA mitigates single-robot embodiment bias by collecting demonstrations across five popular hardware platforms: dual-arm setups (Aloha-AgileX, ARX-X5) and single-arm manipulators (Piper, Franka, UR5). While each embodiment features distinct kinematic topologies, joint limits, end-effector geometries, and workspace camera viewpoints, all platforms share unified task semantics, goal formulations, and success criteria. In addition to pristine scenes with clean backgrounds, RoboSPA incorporates a comprehensive domain randomization protocol comprising four visual perturbations: randomized background textures, tabletop clutter distractors, table height perturbations, and multidirectional lighting/illumination shifts, yielding 463K domain-randomized trajectories to rigorously assess visual out-of-distribution robustness.

**4. Dimension-Specific Diagnostic Evaluation: Overcoming the Blind Spots of Binary Success Rates**

Standard binary success rates provide misleading evaluations when candidate counts vary or when multistep tasks fail near completion. As candidate object counts ($n$) grow, chance-level accuracy ($1/n$) drops, rendering raw success rates incomparable across difficulty tiers. Conversely, in extended procedural tasks, failing at the final step is penalized identically to failing at the initial step. RoboSPA resolves these issues with two tailored metrics:

- **Object-Normalized Target Accuracy (ONTA)**: Inspired by Cohen's kappa, ONTA removes the chance baseline introduced by candidate set size $n$:
  $$
  \text{ONTA}(n) = \frac{\text{SR}(n) - 1/n}{1 - 1/n} \times 100
  $$
  An ONTA score of 100 indicates flawless spatial selection, 0 represents random guessing, and negative values reflect performance below chance.
- **Progress Score (PS)**: Quantifies the fractional completion of procedural subtasks. For an episode with $T$ required subtasks where $c_i$ subtasks are successfully executed in episode $i$, the overall Progress Score across $N$ test rollouts is defined as:
  $$
  \text{PS} = \frac{1}{N} \sum_{i=1}^{N} \frac{c_i}{T} \times 100
  $$
  This metric directly captures intermediate competence, separating execution durability from catastrophic early termination.

## Key Experimental Results

### Main Results
Four representative baseline VLA models were fully fine-tuned and evaluated on RoboSPA under a single-task protocol on the Aloha-AgileX dual-arm platform (100 test rollouts per task variant): diffusion-based RDT (1.2B), continuous policy GO-1 (2.8B), hierarchical open-world policy π0.5 (3.3B), and soft-prompted cross-embodiment transformer X-VLA (0.9B).

| Capability Category / Dimension | Metric | RDT (1.2B)<br/>L1 / L5 / Drop | GO-1 (2.8B)<br/>L1 / L5 / Drop | π0.5 (3.3B)<br/>L1 / L5 / Drop | X-VLA (0.9B)<br/>L1 / L5 / Drop |
|---|---|---|---|---|---|
| **Fine-Grained Spatial Reasoning (Avg.)** | SR (%) | 9.5 / 6.1 / 3.4 | 20.9 / 10.6 / 10.3 | 39.2 / 21.4 / 17.8 | **41.9 / 23.9 / 18.0** |
| Geometric Attribute Cognition (GAC) | SR (%) | 10.0 / 4.8 / 5.2 | 27.8 / 11.5 / 16.3 | 42.8 / 12.5 / 30.3 | 57.8 / 25.3 / 32.5 |
| Spatial Distance Estimation (SDE) | SR (%) | 15.2 / 9.4 / 5.8 | 20.2 / 11.6 / 8.6 | 35.0 / 23.4 / 11.6 | 41.4 / 34.6 / 6.8 |
| Canonical Position Indexing (CPI) | SR (%) | 15.0 / 8.6 / 6.4 | 22.0 / 7.2 / 14.8 | 44.0 / 23.6 / 20.4 | 31.8 / 8.8 / 23.0 |
| Referential Relational Reasoning (RRR) | SR (%) | 4.4 / 4.4 / 0.0 | 17.2 / 6.6 / 10.6 | 33.2 / 9.8 / 23.4 | 40.4 / 14.2 / 28.2 |
| Cross-View Reasoning (CVR) | SR (%) | 3.0 / 3.4 / -0.4 | 17.4 / 16.2 / 1.2 | 41.2 / 37.6 / 3.6 | 38.2 / 36.6 / 1.6 |
| **Long-Horizon Procedural Planning (Avg.)** | SR (%) | 24.1 / 7.7 / 16.4 | 29.3 / 7.0 / 22.3 | **71.2 / 23.1 / 48.1** | 58.8 / 15.9 / 42.9 |
| Repetitive Procedure Following (RPF) | SR (%) | 40.8 / 35.0 / 5.8 | 31.8 / 23.8 / 8.0 | 80.3 / 65.0 / 15.3 | 34.8 / 22.5 / 12.3 |
| Order-Free Execution (OFE) | SR (%) | 20.3 / 0.8 / 19.5 | 41.1 / 5.6 / 35.5 | 85.8 / 26.1 / 59.7 | 86.0 / 43.6 / 42.4 |
| Order-Constrained Execution (OCE) | SR (%) | 13.6 / 0.1 / 13.5 | 41.9 / 3.1 / 38.8 | 77.4 / 12.0 / 65.4 | 70.0 / 7.7 / 62.3 |
| Composite Action Coordination (CAC) | SR (%) | 27.5 / 2.4 / 25.1 | 24.2 / 2.6 / 21.6 | 58.6 / 12.5 / 46.1 | 58.9 / 5.9 / 53.0 |
| Memory-Intensive Planning (MIP) | SR (%) | 18.2 / 0.0 / 18.2 | 7.6 / 0.0 / 7.6 | 54.0 / 0.0 / 54.0 | 44.6 / 0.0 / 44.6 |
| **Overall Benchmark Average** | SR (%) | 16.8 / 6.9 / 9.9 | 25.1 / 8.8 / 16.3 | **55.2 / 22.3 / 32.9** | 50.4 / 19.9 / 30.5 |

### Diagnostic Metrics & Multi-Embodiment Analysis
The table below reports chance-normalized spatial grounding accuracy (ONTA), step-level completion progression (PS), and cross-embodiment performance for X-VLA:

| Diagnostic Metric / Dimension | RDT<br/>L1 / L3 / L5 | GO-1<br/>L1 / L3 / L5 | π0.5<br/>L1 / L3 / L5 | X-VLA<br/>L1 / L3 / L5 |
|---|---|---|---|---|
| **Spatial Reasoning ONTA (Avg.)** | -54.3 / -18.6 / -11.0 | -34.1 / -10.1 / -5.3 | -3.6 / 8.3 / 7.7 | **2.7 / 9.8 / 10.8** |
| Geometric Attribute Cognition (GAC) ONTA | -80.0 / -25.0 / -14.3 | -44.5 / -7.0 / -6.2 | -14.5 / 1.3 / -5.0 | 15.5 / 11.0 / 10.3 |
| Canonical Position Indexing (CPI) ONTA | -27.5 / -4.9 / 0.3 | -17.0 / -3.3 / -1.2 | 16.0 / 10.2 / 16.7 | -2.3 / 2.2 / 0.5 |
| **Procedural Planning PS (Avg.)** | 24.1 / 28.4 / 22.8 | 29.3 / 26.0 / 20.2 | **71.2 / 55.4 / 45.4** | 58.8 / 46.3 / 35.7 |
| Repetitive Procedure Following (RPF) PS | 40.8 / 46.3 / 44.5 | 31.8 / 35.0 / 32.0 | 80.3 / 78.7 / 77.3 | 34.8 / 34.8 / 31.9 |
| Memory-Intensive Planning (MIP) PS | 18.2 / 5.0 / 3.6 | 7.6 / 4.9 / 6.0 | 54.0 / 18.7 / 11.4 | 44.6 / 12.2 / 7.3 |
| **X-VLA Embodiment Spatial Avg. (SR %)** | Aloha: 41.8 / 17.2 | ARX-X5: 39.4 / 14.0 | Piper: 39.2 / 20.4 | UR5: **62.0 / 35.2** |
| **X-VLA Embodiment Planning Avg. (SR %)** | Aloha: 76.2 / 19.4 | ARX-X5: 83.2 / 23.6 | Piper: 84.2 / 13.6 | UR5: **95.0 / 14.2** |

### Key Findings
- **Severe Performance Collapse at High Difficulty**: All evaluated VLA models experience sharp degradation as task difficulty increases, with average success rates on L5 dropping below 25% (π0.5 at 22.3%, X-VLA at 19.9%, GO-1 at 8.8%, and RDT at 6.9%). On long-horizon planning, the top model π0.5 plunges from 71.2% at L1 to 23.1% at L5 (a 48.1 percentage point drop).
- **Catastrophic Failure on Memory Tasks**: In Memory-Intensive Planning (MIP), every evaluated baseline achieves a **0.0% success rate at L5**. Current policies rely almost entirely on immediate visual feedforward loops and lack episodic memory buffers or state-tracking mechanisms to recall hidden target configurations.
- **Near-Random Fine-Grained Spatial Grounding**: When chance baselines are removed via ONTA, RDT and GO-1 exhibit negative average scores (-11.0 and -5.3 at L5), performing worse than random choice. Even π0.5 and X-VLA maintain meager ONTA scores between 7.7 and 10.8, proving that high apparent performance in simple benchmarks is largely an artifact of coarse category discrimination rather than genuine spatial reasoning.
- **Decoupled Failure Modes**: Qualitative and quantitative failure attribution over 1,120 error rollouts demonstrates that in spatial tasks, 70%~78% of errors are **Target Grounding Errors** (selecting an incorrect distractor) rather than motor control failures. Conversely, in long-horizon planning, low-level **Manipulation Errors** account for ~50% of breakdowns, accompanied by frequent **Temporal Ordering Errors** and **Redundant Repetition Errors**.

## Highlights & Insights
- **Dual Diagnostic Metrics for Embodied AI**: The introduction of Object-Normalized Target Accuracy (ONTA) and Progress Score (PS) cleanly separates perceptual distractor effects from temporal error cascades, establishing a new diagnostic standard for robotic evaluation.
- **Systematic Benchmark for Fine-Grained Spatial Mechanics**: Moving beyond basic "pick the red cup" tasks, RoboSPA establishes the first large-scale evaluation of spatial distance, metric coordinates, cross-view reference shifts, and canonical indexing.
- **Scalable 5-Level Complexity Testbed**: The principled scaling of candidate counts and action horizons provides an essential proving ground for emerging research in embodied test-time reasoning and test-time compute scaling.

## Limitations & Future Work
- **Simulation-to-Reality Gap**: All 527K trajectories are generated within the SAPIEN physics simulator. Despite extensive domain randomization across lighting, textures, clutter, and table geometry, real-world unmodeled dynamics, non-rigid slip, and sensory latency remain uncaptured.
- **Focus on Tabletop Manipulation**: The benchmark focuses on tabletop manipulation tasks and does not cover whole-body mobile manipulation, large-scale navigation, or non-rigid deformable object handling.
- **Future Directions**: Integrating explicit 3D spatial representations (e.g., 3D bounding primitives or point-cloud tokens) and architectural memory mechanisms (e.g., recurrent state-space models or persistent memory vectors) represents the most urgent path forward to address the grounding and temporal failures identified by RoboSPA.

## Related Work & Insights
- **vs LIBERO / RoboCasa**: LIBERO focuses on lifelong multi-task learning while RoboCasa targets domestic kitchen tasks; neither provides controlled 5-tier complexity scaling or explicit stress testing of fine-grained geometric relations. RoboSPA provides systematic diagnostic granularity.
- **vs Open X-Embodiment / DROID**: While real-world cross-embodiment datasets offer rich physical diversity, they lack standardized step-level ground-truth annotations and automated causal failure attribution. RoboSPA leverages simulated environments to enable step-by-step diagnostic tracking across 108M frames.
- **vs RMBench / MIKASA-Robo**: Recent benchmarks explore robotic memory but do so in constrained, isolated settings. RoboSPA embeds memory constraints into a broader dual-dimension taxonomy that concurrently tests spatial disambiguation and composite action coordination.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First diagnostic benchmark to systematically decouple fine-grained spatial reasoning from procedural planning with chance-normalized metrics.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation of 4 competitive VLA baselines across 5 robot embodiments, 527K trajectories, and 280 task variants.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear structure, rigorous motivation, and thorough reporting of empirical figures and confidence intervals.
- Value: ⭐⭐⭐⭐⭐ Uncovers structural blind spots in contemporary VLA foundation models, serving as an indispensable testbed for future spatial and memory-augmented embodied agents.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICML 2026\] CoDA-Bench: Can Code Agents Handle Data-Intensive Tasks?](../../ICML2026/llm_agent/coda-bench_can_code_agents_handle_data-intensive_tasks.md)
- [\[ICLR 2026\] Can Language Models Discover Scaling Laws?](../../ICLR2026/llm_agent/can_language_models_discover_scaling_laws.md)

</div>

<!-- RELATED:END -->
