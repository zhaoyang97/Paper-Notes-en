---
title: >-
  [Paper Note] RoboSPA: Can VLA Models Go Beyond Simple Scenes and Short-Horizon Tasks?
description: >-
  [EMNLP 2026][Multimodal VLM][Embodied AI] Addressing the limitation of existing VLA benchmarks focusing predominantly on simple, structured scenes and short-horizon tasks, RoboSPA introduces a large-scale diagnostic benchmark covering 56 base tasks across 5 difficulty levels (280 task variants) and 527K expert trajectories, revealing severe performance collapses in fine-grained spatial grounding, multi-step execution, and memory-intensive planning via normalized accuracy and…
tags:
  - "EMNLP 2026"
  - "Multimodal VLM"
  - "Embodied AI"
  - "Vision-Language-Action Models"
  - "Fine-Grained Spatial Reasoning"
  - "Long-Horizon Procedural Planning"
  - "Diagnostic Benchmark"
content_hash: ead1bef5caf6cfd7
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/multimodal_vlm/robospa_can_vla_models_go_beyond_simple_scenes_and_short_horizon_tasks/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/multimodal_vlm/robospa_can_vla_models_go_beyond_simple_scenes_and_short_horizon_tasks/) for clean math rendering, diagrams, and cross-venue search.

# RoboSPA: Can VLA Models Go Beyond Simple Scenes and Short-Horizon Tasks?

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1021/)  
**Code**: [https://github.com/fanzhenxuan/RoboSPA](https://github.com/fanzhenxuan/RoboSPA)  
**Area**: Multimodal VLM  
**Keywords**: Embodied AI, Vision-Language-Action Models, Fine-Grained Spatial Reasoning, Long-Horizon Procedural Planning, Diagnostic Benchmark  
**Web**: [https://en.papernotes.org/EMNLP2026/multimodal_vlm/robospa_can_vla_models_go_beyond_simple_scenes_and_short_horizon_tasks/](https://en.papernotes.org/EMNLP2026/multimodal_vlm/robospa_can_vla_models_go_beyond_simple_scenes_and_short_horizon_tasks/)  

## TL;DR
Addressing the limitation of existing VLA benchmarks focusing predominantly on simple, structured scenes and short-horizon tasks, RoboSPA introduces a large-scale diagnostic benchmark covering 56 base tasks across 5 difficulty levels (280 task variants) and 527K expert trajectories, revealing severe performance collapses in fine-grained spatial grounding, multi-step execution, and memory-intensive planning via normalized accuracy and step-level progress metrics.

## Background & Motivation
Vision-Language-Action (VLA) models have emerged as a promising paradigm for general-purpose robotic manipulation by unifying multimodal perception, high-level language comprehension, and low-level continuous action generation. Despite rapid empirical progress, existing robotic manipulation datasets and evaluation benchmarks predominantly measure final task completion rates under well-structured, static scenes and short-horizon instructions. Everyday household and physical environments, however, demand cognitive capabilities that extend far beyond elementary pick-and-place tasks: agents must resolve subtle geometric distinctions among visually similar distractors, execute temporally extended sequences under cumulative motor errors, and generalize across scalable task complexities.

The fundamental gap in the field stems from the absence of a controlled evaluation framework that decouples spatial reasoning failures from long-horizon procedural breakdowns. Widely used datasets typically contain fewer than 200K trajectories, lack multi-level difficulty gradients, and evaluate tasks purely via end-to-end binary success rates. When a state-of-the-art VLA policy fails, practitioners cannot discern whether the breakdown was caused by inaccurate spatial disambiguation (e.g., misidentifying the third-farthest object), low-level motor execution errors, sequential ordering violations, or the catastrophic loss of intermediate memory.

This paper tackles this challenge by disentangling embodied task complexity into two orthogonal, foundational dimensions: fine-grained spatial reasoning and long-horizon procedural planning. By instantiating tasks across five calibrated difficulty tiers and multi-embodiment settings in simulation, the authors develop a scalable diagnostic testbed. **The core idea is to establish RoboSPA, a comprehensive benchmark and dataset featuring 56 base tasks across 10 capability categories and 5 hierarchical difficulty levels (280 variants total), introducing Object-Normalized Target Accuracy (ONTA) to eliminate chance baselines and Progress Score (PS) to reveal step-level execution dynamics.**

## Method

### Overall Architecture
RoboSPA is constructed upon the SAPIEN physics simulator and the RoboTwin 2.0 framework. It spans two core capability dimensions: Fine-Grained Spatial Reasoning and Long-Horizon Procedural Planning, organized into 10 distinct sub-categories and 56 base manipulation tasks. Each base task is instantiated across five difficulty levels (L1 to L5), generating 280 task variants. The dataset aggregates 527K expert demonstrations totaling 997 hours of interaction across five distinct robotic embodiments (Aloha-AgileX, ARX-X5, Piper, Franka, and UR5) in both pristine and domain-randomized scenes. To transcend binary success rates, RoboSPA provides specialized diagnostic metrics that quantify chance-corrected spatial target selection and fine-grained subtask progress.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Natural Language Instruction + Multi-View Observations"] --> B["Dual-Dimension Capability Taxonomy<br/>5 Spatial Reasoning + 5 Procedural Planning Categories"]
    B --> C["5-Level Hierarchical Difficulty Scaling<br/>Object Count Scaling vs. Horizon/Step Extension"]
    C --> D["Multi-Embodiment & Domain-Randomized Rollout<br/>5 Robotic Platforms + Visual & Physical Randomization"]
    D --> E["Diagnostic Metric & Step-Level Evaluation<br/>ONTA Chance Correction + PS Progress Score"]
```

### Key Designs

**1. Dual-Dimension Capability Taxonomy: Disentangling Spatial Cognition and Procedural Planning**

Rather than treating robotic manipulation tasks as isolated, unstructured instances, RoboSPA establishes an orthogonal 10-category taxonomy:
- **Fine-Grained Spatial Reasoning**: Encompasses Geometric Attribute Cognition (GAC, distinguishing targets by size, height, length, or base area), Spatial Distance Estimation (SDE, comparing relative or absolute proximity to references), Canonical Position Indexing (CPI, resolving targets via matrix row-column indexing and directional scanning), Referential Relational Reasoning (RRR, locating items via egocentric/allocentric relational prepositions), and Cross-View Reasoning (CVR, resolving spatial instructions from non-egocentric or opposite viewpoints).
- **Long-Horizon Procedural Planning**: Comprises Repetitive Procedure Following (RPF, repeating actions N times with precise termination), Order-Free Execution (OFE, fulfilling multi-target goals in arbitrary permutation), Order-Constrained Execution (OCE, strictly following sequential precedence constraints), Composite Action Coordination (CAC, chaining heterogeneous manipulation primitives like picking, pressing, hanging, and placing), and Memory-Intensive Planning (MIP, retaining occluded visual cues to execute delayed manipulation).

**2. Scalable Hierarchical Difficulty Design: Controlled Stress-Testing of Model Degradation**

To quantify how embodied policies degrade under mounting reasoning burdens, all 56 tasks are instantiated from L1 (easiest) to L5 (hardest):
- For spatial reasoning tasks, difficulty is scaled by increasing candidate distractor objects on the tabletop (e.g., from 2-3 objects at L1 up to 8-10 visually similar candidates at L5), intensifying target ambiguity.
- For procedural planning tasks, difficulty scales with the number of procedural subgoals and trajectory lengths (e.g., repetition counts from 1 to 5, multi-object steps expanding up to 800 timesteps). Instructions are generated via GPT-5.2 into 60 linguistic templates (50 for training, 10 strictly disjoint templates for zero-shot testing) to guarantee semantic invariance while preventing lexical overfitting.

**3. Chance-Corrected Diagnostic Metrics: Decoupling Spatial Grounding and Subtask Execution**

Conventional binary Success Rate (SR) becomes distorted as distractor counts change. RoboSPA introduces Object-Normalized Target Accuracy (ONTA), drawing inspiration from Cohen's kappa to subtract random guessing chance under $n$ candidates:
$$\text{ONTA}(n) = \frac{\text{SR}(n) - 1/n}{1 - 1/n} \times 100$$
A perfect target selection policy scores $\text{ONTA}=100$, uniform random guessing yields $\text{ONTA}=0$, and sub-chance performance turns negative. For long-horizon procedural tasks, RoboSPA introduces Progress Score (PS) to capture partial execution fidelity across $N$ rollout episodes with $T$ subtasks:
$$\text{PS} = \frac{1}{N} \sum_{i=1}^{N} \frac{c_i}{T} \times 100$$
where $c_i$ denotes the number of successfully executed subtasks in episode $i$, ensuring multi-stage accomplishments are not discarded by terminal-step slips.

**4. Comprehensive Multi-Embodiment and Domain-Randomized Environment Suite**

The benchmark incorporates 120 object categories and 581 assets sourced from RoboTwin-OD and RMBench. It supports five diverse robot morphologies: Aloha-AgileX (bimanual), ARX-X5 (bimanual), Piper (bimanual), Franka (single-arm), and UR5 (single-arm). In addition to clean setups, domain-randomized scenes alter background textures, inject tabletop clutter, introduce table-height perturbations, and randomize illumination to test visual and environmental robustness.

## Key Experimental Results

### Main Results
The authors fully fine-tune and evaluate four representative VLA models on the clean Aloha-AgileX dataset: RDT (1.2B diffusion model), GO-1 (2.8B autoregressive model), $\pi_{0.5}$ (3.3B hierarchical flow-matching policy), and X-VLA (0.9B soft-prompted cross-embodiment Transformer). Each model is evaluated across 100 rollout trials per task variant.

The table below reports Success Rates (SR, %) at difficulty levels L1 and L5, along with the performance drop ($\text{Drop} = \text{L1} - \text{L5}$):

| Task Dimension & Category | RDT (L1 / L5 / Drop) | GO-1 (L1 / L5 / Drop) | $\pi_{0.5}$ (L1 / L5 / Drop) | X-VLA (L1 / L5 / Drop) |
|---|---|---|---|---|
| **Fine-Grained Spatial Reasoning** | | | | |
| Geometric Attribute Cognition (GAC) | 10.0 / 4.8 / 5.2 | 27.8 / 11.5 / 16.3 | 42.8 / 12.5 / 30.3 | **57.8** / **25.3** / 32.5 |
| Spatial Distance Estimation (SDE) | 15.2 / 9.4 / 5.8 | 20.2 / 11.6 / 8.6 | 35.0 / 23.4 / 11.6 | **41.4** / **34.6** / **6.8** |
| Canonical Position Indexing (CPI) | 15.0 / 8.6 / 6.4 | 22.0 / 7.2 / 14.8 | **44.0** / **23.6** / 20.4 | 31.8 / 8.8 / 23.0 |
| Referential Relational Reasoning (RRR) | 4.4 / 4.4 / **0.0** | 17.2 / 6.6 / 10.6 | 33.2 / 9.8 / 23.4 | **40.4** / **14.2** / 28.2 |
| Cross-View Reasoning (CVR) | 3.0 / 3.4 / -0.4 | 17.4 / 16.2 / 1.2 | **41.2** / **37.6** / 3.6 | 38.2 / 36.6 / 1.6 |
| *Spatial Reasoning Average* | 9.5 / 6.1 / 3.4 | 20.9 / 10.6 / 10.3 | 39.2 / 21.4 / 17.8 | **41.9** / **23.9** / 18.0 |
| **Long-Horizon Procedural Planning** | | | | |
| Repetitive Procedure Following (RPF) | 40.8 / 35.0 / 5.8 | 31.8 / 23.8 / 8.0 | **80.3** / **65.0** / 15.3 | 34.8 / 22.5 / 12.3 |
| Order-Free Execution (OFE) | 20.3 / 0.8 / 19.5 | 41.1 / 5.6 / 35.5 | 85.8 / 26.1 / 59.7 | **86.0** / **43.6** / 42.4 |
| Order-Constrained Execution (OCE) | 13.6 / 0.1 / 13.5 | 41.9 / 3.1 / 38.8 | **77.4** / **12.0** / 65.4 | 70.0 / 7.7 / 62.3 |
| Composite Action Coordination (CAC) | 27.5 / 2.4 / 25.1 | 24.2 / 2.6 / 21.6 | 58.6 / **12.5** / 46.1 | **58.9** / 5.9 / 53.0 |
| Memory-Intensive Planning (MIP) | 18.2 / 0.0 / 18.2 | 7.6 / 0.0 / 7.6 | **54.0** / 0.0 / 54.0 | 44.6 / 0.0 / 44.6 |
| *Procedural Planning Average* | 24.1 / 7.7 / 16.4 | 29.3 / 7.0 / 22.3 | **71.2** / **23.1** / 48.1 | 58.8 / 15.9 / 42.9 |
| **Overall Benchmark Average** | 16.8 / 6.9 / 9.9 | 25.1 / 8.8 / 16.3 | **55.2** / **22.3** / 32.9 | 50.4 / 19.9 / 30.5 |

### Ablation Study / Diagnostic Analysis

**1. Object-Normalized Target Accuracy (ONTA) in Spatial Grounding**

Removing the chance baseline unmasks the true target selection competency across difficulty levels:

| Model | GAC (L1 / L3 / L5) | SDE (L1 / L3 / L5) | CPI (L1 / L3 / L5) | RRR (L1 / L3 / L5) | CVR (L1 / L3 / L5) | Spatial Mean (L1 / L3 / L5) |
|---|---|---|---|---|---|---|
| RDT | -80.0 / -25.0 / -14.3 | -27.2 / -9.1 / -4.6 | -27.5 / -4.9 / 0.3 | -91.2 / -25.1 / -7.6 | -45.5 / -28.8 / -28.8 | -54.3 / -18.6 / -11.0 |
| GO-1 | -44.5 / -7.0 / -6.2 | -19.7 / -6.7 / -2.1 | -17.0 / -3.3 / -1.2 | -65.6 / -18.9 / -5.1 | -23.9 / -14.7 / -11.7 | -34.1 / -10.1 / -5.3 |
| $\pi_{0.5}$ | -14.5 / 1.3 / -5.0 | 2.5 / 13.6 / 11.6 | 16.0 / 10.2 / 16.7 | -33.6 / 0.5 / -1.5 | 11.8 / 16.0 / 16.8 | -3.6 / 8.3 / 7.7 |
| X-VLA | 15.5 / 11.0 / 10.3 | 12.1 / 18.2 / 24.4 | -2.3 / 2.2 / 0.5 | -19.2 / 0.3 / 3.5 | 7.3 / 17.3 / 15.5 | 2.7 / 9.8 / 10.8 |

**2. Progress Score (PS) Dynamics Across Procedural Horizons**

Comparing step-level completion against final binary success highlights intermediate tracking capabilities:

| Category | RDT (L1 / L3 / L5) | GO-1 (L1 / L3 / L5) | $\pi_{0.5}$ (L1 / L3 / L5) | X-VLA (L1 / L3 / L5) |
|---|---|---|---|---|
| Repetitive Procedure Following (RPF) | 40.8 / 46.3 / 44.5 | 31.8 / 35.0 / 32.0 | 80.3 / 78.7 / 77.3 | 34.8 / 34.8 / 31.9 |
| Order-Free Execution (OFE) | 20.3 / 33.0 / 24.9 | 41.1 / 39.7 / 25.7 | 85.8 / 75.0 / 62.1 | 86.0 / 84.4 / 73.9 |
| Order-Constrained Execution (OCE) | 13.6 / 25.3 / 14.7 | 41.9 / 24.1 / 14.8 | 77.4 / 44.3 / 28.0 | 70.0 / 51.1 / 25.1 |
| Composite Action Coordination (CAC) | 27.5 / 32.5 / 26.5 | 24.2 / 26.2 / 22.7 | 58.6 / 60.5 / 48.0 | 58.9 / 49.0 / 40.1 |
| Memory-Intensive Planning (MIP) | 18.2 / 5.0 / 3.6 | 7.6 / 4.9 / 6.0 | 54.0 / 18.7 / 11.4 | 44.6 / 12.2 / 7.3 |
| *Planning Mean* | 24.1 / 28.4 / 22.8 | 29.3 / 26.0 / 20.2 | 71.2 / 55.4 / 45.4 | 58.8 / 46.3 / 35.7 |

### Key Findings
- **Precipitous Drop Under Scaled Complexity**: All baseline models suffer steep performance degradation as difficulty rises from L1 to L5. Even the strongest models fail to exceed 25% average success at L5 ($\pi_{0.5}$ reaches 22.3%, X-VLA reaches 19.9%), with planning success plunging by 43-48 percentage points.
- **Negative or Near-Chance Spatial Disambiguation**: ONTA scores demonstrate that RDT and GO-1 operate below chance across most spatial categories when clutter increases. Even top models ($\pi_{0.5}$ and X-VLA) achieve meager ONTA scores around 7.7–10.8, proving that current VLAs rely on semantic surface patterns rather than true relational geometry.
- **Catastrophic Failure on Memory Tasks**: In Memory-Intensive Planning (MIP), every evaluated model drops to exactly 0.0% success at L5 once key targets are occluded, confirming the total absence of persistent working memory in standard feed-forward and diffusion VLA architectures.
- **Divergent Failure Distributions**: Error breakdown indicates that spatial reasoning failures are heavily dominated by Target Grounding Errors (72%–78%), whereas long-horizon procedural planning collapses primarily due to low-level Manipulation Errors (~50%), followed by Temporal Ordering Errors and Redundant Repetition loops.

## Highlights & Insights
- **Chance-Corrected Metric Formulation**: Introducing ONTA solves the long-standing evaluation flaw where adding distractors artificially deflates success rates without distinguishing between random guessing and genuine spatial grounding.
- **Diagnostic Granularity via 6 Failure Modes**: By categorizing failures into Target Grounding, Target Execution, Manipulation, Memory, Temporal Ordering, and Redundant Repetition, RoboSPA provides clear diagnostic signatures for policy debugging.
- **Scalable Stress-Testing Blueprint**: The systematic 5-tier scaling mechanism provides an actionable methodology for benchmarking future embodied architectures against escalating horizon and distractor demands.

## Limitations & Future Work
- **Simulation-to-Reality Gap**: All demonstrations and evaluations are conducted in the SAPIEN physics simulator; transferability to real-world tactile dynamics, hardware latency, and sensor noise remains unvalidated.
- **Tabletop Dominated Workspace**: Tasks are currently confined to stationary tabletop manipulation, leaving mobile navigation and whole-body locomotion unaddressed.
- **Rigid-Body Focus**: Environments lack deformable, fluid, or articulated textile objects, as well as human-in-the-loop interactive adjustments.

## Related Work & Insights
- **vs CALVIN / LIBERO**: CALVIN and LIBERO explore multi-task and lifelong learning over short horizon steps, lacking multi-tier difficulty scaling and fine-grained spatial relational grounding; RoboSPA scales horizon up to 800 steps with 5 difficulty levels.
- **vs RoboTwin 2.0 / RMBench**: RoboSPA builds on RoboTwin's asset generation and RMBench's memory framing, but unifies spatial disambiguation, cross-view transformation, sequential order constraints, and multi-embodiment execution into a standardized benchmark.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering benchmark systematically decomposing embodied manipulation into 10 orthogonal spatial and procedural categories across 5 difficulty levels]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across 4 frontier VLA models, 5 robotic embodiments, 280 task variants, and 527K demonstrations with thorough error attribution]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally clear taxonomy, rigorous mathematical metric definitions, and insightful failure mode analysis]
- Value: ⭐⭐⭐⭐⭐ [Critical diagnostic benchmark exposing fundamental spatial and memory bottlenecks in contemporary VLA foundation models]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] VLA-Corrector: Lightweight Detect-and-Correct Inference for Adaptive Action Horizon](../../NeurIPS2026/multimodal_vlm/vla-corrector_lightweight_detect-and-correct_inference_for_adaptive_action_horiz.md)
- [\[EMNLP 2026\] VTCBench: Can Vision-Language Models Understand Long Contexts with Vision-Text Compression?](vtcbench_can_vision_language_models_understand_long_contexts_with_vision_text_co.md)
- [\[ICML 2026\] VLANeXt: A Recipe for Building Robust VLA Models](../../ICML2026/multimodal_vlm/vlanext_recipes_for_building_strong_vla_models.md)

</div>

<!-- RELATED:END -->
