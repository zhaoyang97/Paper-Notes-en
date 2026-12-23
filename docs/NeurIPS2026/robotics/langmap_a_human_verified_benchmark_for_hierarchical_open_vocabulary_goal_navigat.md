---
title: >-
  [Paper Note] LangMap: A Human-Verified Benchmark for Hierarchical Open-Vocabulary Goal Navigation
description: >-
  [NeurIPS 2026][Pretraining][Language Goal Navigation] Introduces HieraNav and LangMap, a human-verified benchmark spanning four hierarchical goal levels (scene, room, region, instance), alongside PlaNaVid, an RGB-only decoupled navigation baseline.
tags:
  - NeurIPS 2026
  - Pretraining
  - Language Goal Navigation
  - Embodied AI
  - Open-Vocabulary Navigation
date: 2026-10-30
content_hash: 3f4916d7f81af64b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/langmap_a_human_verified_benchmark_for_hierarchical_open_vocabulary_goal_navigat/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/langmap_a_human_verified_benchmark_for_hierarchical_open_vocabulary_goal_navigat/) for clean math rendering, diagrams, and cross-venue search.

# LangMap: A Human-Verified Benchmark for Hierarchical Open-Vocabulary Goal Navigation

**Conference**: NeurIPS 2026  
**arXiv**: [2602.02220](https://arxiv.org/abs/2602.02220)  
**Code**: [https://github.com/bo-miao/LangMap](https://github.com/bo-miao/LangMap)  
**Area**: Robotics  
**Keywords**: language goal navigation, hierarchical goal navigation, embodied benchmark, contrastive annotation, bounded diverse memory  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/langmap_a_human_verified_benchmark_for_hierarchical_open_vocabulary_goal_navigat/](https://en.papernotes.org/NeurIPS2026/robotics/langmap_a_human_verified_benchmark_for_hierarchical_open_vocabulary_goal_navigat/)  

## TL;DR
Introduces HieraNav and LangMap, an open-vocabulary embodied navigation benchmark with human-verified annotations across four hierarchical levels (scene, room, region, instance), together with PlaNaVid, a decoupled RGB-only baseline that outperforms heavy 3D-map methods without requiring depth, point clouds, or masks.

## Background & Motivation
Language-conditioned goal navigation (LGN) requires embodied robots to explore unfamiliar 3D indoor scenes and locate targets from natural language instructions without step-by-step navigational guidance. Earlier paradigms predominantly formulated this problem as ObjectNav, in which the agent succeeds by finding any instance of a coarse category. This setup fundamentally degrades the task into passive perception and detection while overlooking relational context and multi-instance disambiguation. In real-world environments, human users regularly specify goals conditioned on fine-grained context—such as finding a specific phone on a distinctive patterned bed—demanding spatial, hierarchical, and semantic reasoning that category-level setups cannot evaluate.

Recent benchmarks have turned to vision-language models (VLMs) to automatically generate instance-level descriptions from single-view 3D scan crops. However, current VLMs frequently suffer from spatial hallucinations and fail to capture unique discriminative details across multiple instances within the same scene. A manual inspection of 10 scenes from the widely used GOAT-Bench reveals that 39.8% of its instance instructions are either factually wrong (9.9%) or severely ambiguous (29.9%), matching multiple objects or lacking distinctive cues. Furthermore, intermediate semantic levels that bridge global indoor layouts and fine-grained instances—namely room-level and specific region-level goals—remain entirely missing due to the absence of grounded annotations.

To bridge this gap and establish a reliable evaluation standard, a benchmark must offer diverse goal granularities, discriminative ground truth, and comprehensive task coverage. **The core idea is to introduce LangMap, the first human-verified benchmark supporting four hierarchical semantic levels (scene, room, region, and instance) via contrastive multi-view annotation, and to propose PlaNaVid, an RGB-only decoupled framework with bounded diverse memory for multi-goal navigation.**

## Method

### Overall Architecture
The benchmark formulation HieraNav spans four semantic levels on top of real-world Matterport 3D scans: scene-level, room-level, region-level, and instance-level goals, configured across 18K single-goal tasks and 720 mixed-level multi-goal episodes. Built alongside this benchmark, PlaNaVid is a decoupled RGB-only navigation framework designed to tackle long-horizon multi-goal episodes without relying on depth sensors, explicit 3D occupancy maps, or instance segmentation masks.

PlaNaVid decomposes the navigation pipeline into two distinct phases: memory-guided high-level planning and reactive low-level policy navigation. In the planning phase, Bounded Diverse Memory (BDM) continuously updates a compact history of past observations and extracts diverse viewpoints via semantic retrieval to prompt a high-level VLM planner (Qwen2.5-VL-7B-Instruct). The planner selects an initial goal-relevant waypoint and heading angle. In the navigation phase, a goal-conditioned reactive policy (Uni-NaVid) translates raw RGB visual inputs directly into discrete locomotion commands while updating the bounded memory online for subsequent targets.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Hierarchical Natural Language Instructions<br/>(Scene / Room / Region / Instance)"] --> B["Contrastive Human Annotation Pipeline<br/>(Region Panoramas & Instance Multi-view Disambiguation)"]
    B --> C["HieraNav Single- & Multi-Goal Task Generation"]
    C --> D["Global-Uniform Update (GUU)<br/>Gap-aligned pruning for temporal coverage"]
    D --> E["Semantic-Diverse Retrieval (SDR)<br/>Max-Min greedy contextual state extraction"]
    E --> F["High-level VLM Planner (Qwen2.5-VL)<br/>Initial waypoint & heading angle selection"]
    F --> G["Goal-Conditioned Policy (Uni-NaVid)<br/>RGB-only reactive locomotion & online memory update"]
```

### Key Designs

**1. Contrastive Annotation Pipeline: Eliminating Cross-Instance and Region Ambiguities**

Prior benchmarks rely on automated VLMs to caption isolated object views, inevitably producing generic text that fails to distinguish an object from same-category distractors in the same environment. To eliminate this issue, LangMap implements a contrastive annotation protocol. For region annotation, annotators inspect panoramic views taken at the bounding-box pseudo-center of each room, cross-compare all same-category rooms within each home (such as multiple bedrooms), and craft concise and detailed descriptions anchored on distinctive visual features. For instance annotation, SentenceBERT clusters fine-grained labels into base categories; annotators simultaneously compare all instances belonging to the same base category in the scene, capturing discriminative intrinsic attributes (color, pattern, shape), spatial relations, and open-world semantics. Dense categories such as cabinets are contextualized by region labels to guarantee scene-wide uniqueness.

**2. Global-Uniform Update (GUU): Bounding Temporal Approximation Error under Capacity Limits**

In multi-goal episodes reaching up to 2500 steps, storing complete visual trajectories is computationally prohibitive and exceeds VLM context windows. PlaNaVid implements Global-Uniform Update (GUU) to maintain a bounded history $N_{\max}$ with near-uniform temporal distribution. At every step, the state $\mathbf{x}_t = (s_t, \mathbf{I}_t, \mathbf{e}_t, \mathbf{p}_t)$ is captured. Once capacity $N_{\max}$ is exceeded, gap-aligned pruning removes the historical frame with the minimum step spacing between adjacent frames:

$$i^*_{\text{prune}} = \arg\min_{0 < i < n-1} (s_i - s_{i-1})$$

Theoretically, for any step $t \in [0, T]$, the temporal approximation error is $\epsilon(t) \triangleq \min_{0 \le i < n} |t - s_i|$, whose worst-case bound satisfies $\epsilon_{\max} \le g_{\max}/2$ where $g_i = s_i - s_{i-1}$. Maintaining near-uniform gaps $\Delta \approx T / (n - 1)$ bounds the average step error to $\bar{\epsilon} \approx \Delta / 4$. With $N_{\max}=50$ over $T \approx 700$, GUU compresses memory footprint by 92.9% while keeping worst-case time error within 7 steps.

**3. Semantic-Diverse Retrieval (SDR): Greedy Max-Min Contextual Selection**

When triggering the VLM planner, feeding all stored frames is redundant and dilutes attention. PlaNaVid deploys Semantic-Diverse Retrieval (SDR) to select a compact subset of $K$ frames ($K=10$). The algorithm unconditionally anchors the latest observation $\mathbf{x}_{s_{n-1}}$ to avoid unnecessary movement overhead. The remaining $K-1$ memory snapshots are iteratively selected using a greedy Max-Min objective that minimizes maximum cosine similarity against all already selected frames:

$$i^*_{\text{select}} = \arg\min_{i \notin \mathcal{R}} \max_{j \in \mathcal{R}} \langle \hat{\mathbf{e}}_{s_i}, \hat{\mathbf{e}}_{s_j} \rangle$$

Here $\mathcal{R}$ denotes the set of selected memory indices and $\hat{\mathbf{e}}$ represents the $L_2$-normalized visual embedding. This guarantees that the selected frames span visually and functionally distinct rooms (e.g., kitchen, hallway, master bedroom), enabling the planner to assess room-level exploration options with minimal prompt length.

### A Worked Example
Consider a multi-goal episode requiring an agent to visit three consecutive targets: (1) "trash bin in the hallway", (2) "bedroom with large floor-to-ceiling windows", and (3) "white alarm clock on the nightstand":
1. **Subgoal 1**: Initialized at an arbitrary hallway corner, the reactive policy drives the robot forward using RGB views. The agent identifies and navigates within 1.0m of the trash bin and issues a STOP command. Meanwhile, GUU prunes redundant frames online, compressing the trajectory into a uniform 50-frame buffer.
2. **Subgoal 2**: Transitioning to the second goal without pose resets, SDR retrieves 10 maximally diverse viewpoints from the 50-frame memory. The VLM planner identifies that frame 23 contains a distant view of large windows, selects its coordinates as the initial waypoint, and replays the trajectory to reach that room entrance before handing over control to the reactive policy for final stopping.
3. **Subgoal 3**: Once inside the target bedroom, the robot uses LangMap's fine-grained instance description to disambiguate the white alarm clock from other bedside items, completing the full sequence.

## Key Experimental Results

### Main Results
Evaluation on LangMap benchmark comparing zero-shot 3D-mapping methods, modular systems, and reactive policies under concise instructions:

| Method | Observation | Mask | 3D Map | Local Nav. | Multi-Goal SR (%) | Multi-Goal SeqSR@2 (%) | Multi-Goal SPL (%) | Single-Goal SR (%) | Single-Goal SPL (%) | Latency (s/goal) |
|---|---|---|---|---|---|---|---|---|---|---|
| PSL | RGB (single) | × | × | Learned | 8.1 | 0.0 | 5.7 | 6.6 | 1.8 | - |
| SenseAct-M | RGB (single) | × | × | Learned | 15.5 | 1.0 | 8.4 | 8.7 | 4.6 | - |
| 3D-Mem-3B | RGB-D (pano.) | ✓ | ✓ | Shortest | 13.5 | 1.1 | 6.4 | 8.5 | 1.9 | 147.2 |
| 3D-Mem-7B | RGB-D (pano.) | ✓ | ✓ | Shortest | 30.1 | 5.1 | 17.3 | 13.7 | 6.2 | 95.6 |
| MTU3D | RGB-D (pano.) | ✓ | ✓ | Shortest | 41.2 | 11.0 | 24.3 | 29.9 | 15.3 | 52.1 |
| Uni-NaVid | RGB (single) | × | × | Learned | 34.4 | 10.4 | 15.0 | 30.3 | 15.3 | 19.0 |
| **PlaNaVid-3B (Ours)** | RGB (single) | × | × | Learned | 41.5 | 14.4 | 17.5 | 31.3 | 15.2 | 19.4 |
| **PlaNaVid-7B (Ours)** | RGB (single) | × | × | Learned | **42.8** | **14.6** | **18.1** | **31.7** | **15.4** | **19.7** |

Performance across hierarchical semantic levels for single-goal tasks:

| Method | Scene SR | Room SR | Region SR (Concise) | Region SR (Detailed) | Instance SR (Concise) | Instance SR (Detailed) |
|---|---|---|---|---|---|---|
| 3D-Mem-7B | 16.4 | 12.6 | 14.0 | 15.1 | 13.0 | 16.3 |
| MTU3D | 31.4 | 32.5 | 33.6 | 33.7 | 23.8 | 28.7 |
| Uni-NaVid | 33.8 | 33.2 | 30.1 | 31.7 | 26.2 | 28.8 |
| **PlaNaVid-7B (Ours)** | **35.8** | **34.7** | **31.1** | **33.2** | **27.8** | **29.6** |

### Ablation Study
Component ablation of Bounded Diverse Memory on multi-goal navigation:

| Mem | GUU | SDR | Multi-Goal SR (%) | SeqSR@2 (%) | SPL (%) | Stored Frames |
|---|---|---|---|---|---|---|
| × | × | × | 34.4 | 10.4 | 15.0 | - |
| ✓ | × | × | 40.4 | 13.2 | 16.9 | 656 |
| ✓ | ✓ | × | 40.9 | 13.2 | 17.3 | 50 |
| ✓ | × | ✓ | 42.0 | 14.2 | 17.8 | 629 |
| **✓** | **✓** | **✓** | **42.8** | **14.6** | **18.1** | **50** |

Annotation quality cross-benchmark matching comparison:

| Evaluator | Benchmark | Average Word Count | Text-to-View Accuracy (%) | Exclusive Win (%) |
|---|---|---|---|---|
| GPT-4o | GOAT-Bench | 21.1 | 58.4 | 6.2 |
| GPT-4o | **LangMap (Ours)** | **5.2** | **81.3** (+22.9) | **29.1** |
| Qwen3-VL | GOAT-Bench | 21.1 | 55.9 | 5.3 |
| Qwen3-VL | **LangMap (Ours)** | **5.2** | **79.7** (+23.8) | **29.1** |

### Key Findings
- **RGB-Only Decoupled Planning Outperforms Heavy 3D Setups**: PlaNaVid-7B operates solely on single-camera monocular RGB inputs and achieves a 42.8% multi-goal SR, surpassing MTU3D (41.2%) and 3D-Mem-7B (30.1%) which require panoramic depth sensors, instance segmentation masks, and explicit 3D voxel reconstruction.
- **Finer Granularity Shifts Failure Modes from Stopping to Exploration**: Diagnostic attribution shows that as goals shift from scene to instance levels, exploration failures increase from 24.3% to 48.9%, hierarchical disambiguation errors reach 19.7%, while control/termination errors drop from 75.7% to 31.4%. Small instance targets are easily missed without active fine-grained searching.
- **Persistent Long-Tail and Small-Object Gaps**: Across all evaluated methods, success rates on small objects (mean frame coverage below 3.3%) fall by over 10 points compared to non-small targets (e.g., 22.5% vs. 34.5% for PlaNaVid-7B).

## Highlights & Insights
- **Human Verification Disproves Automated VLM Annotation Feasibility**: Automated VLM generation of instance captions exhibits high hallucination and low discriminative capability. LangMap proves that contrastive human cross-checking produces descriptions that are four times more concise (5.2 vs. 21.1 words) yet achieve a massive 23-point improvement in visual matching accuracy.
- **Uniform Temporal Coverage Trumps Dense Memory Storage**: GUU demonstrates that simple gap-aligned pruning compresses historical trajectories 13-fold (from 656 frames to 50 frames) with zero performance degradation, establishing that broad topological coverage is far more critical for high-level VLM planners than high-frequency frame sequences.
- **Decoupled Architecture as a General Paradigm**: BDM functions as a modular drop-in module compatible with any reactive policy and VLM planner, providing an efficient template for multi-turn mobile manipulation and embodied assistants.

## Limitations & Future Work
- **Author-Admitted Limitations**: Contrastive human verification incurs high annotation costs (~630 person-hours), limiting quick scaling to thousands of new scans. Additionally, evaluations are restricted to static indoor HM3D scans without human agents or dynamic obstacles.
- **Independent Observations**: The robot motion primitives are constrained to 2D planar actions (0.25m forward, 30° turn), lacking camera pitch control. This hinders recognition of small objects resting on low carpets or high shelving.
- **Improvement Directions**: Developing hybrid annotation workflows where VLMs produce initial candidates scored by automated cross-view discriminability filters before human auditing, and extending PlaNaVid to support continuous action spaces with active gaze adjustment.

## Related Work & Insights
- **vs GOAT-Bench / PSL**: GOAT-Bench relies on single-view automated VLM captioning, yielding ~40% ambiguous or noisy instructions. LangMap introduces human-verified contrastive grounding across 349 clean categories and supports four distinct hierarchical levels.
- **vs 3D-Mem / MTU3D**: Both rely on depth sensing, semantic segmentation masks, and 3D mapping backends with high inference latencies. PlaNaVid demonstrates that a lightweight memory buffer coupled with an RGB reactive policy delivers higher multi-goal success rates at a fraction of the computational runtime.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Establishes the first four-level hierarchical open-vocabulary embodied navigation benchmark and proves that RGB-only memory-guided planning can beat heavy 3D-map methods.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation across 18K tasks, zero-shot and supervised models, detailed failure diagnostic attributions, and human auditor verification.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, logically compelling narrative with rigorous mathematical formulation of the memory error bounds.
- Value: ⭐⭐⭐⭐⭐ Serves as a definitive benchmark for hierarchical language grounding in embodied AI, offering a high-quality testbed and an effective baseline.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] Affogato: Open-Vocabulary Affordance Grounding with Automated Data Generation at Scale](https://en.papernotes.org/ECCV2026/robotics/affogato_open-vocabulary_affordance_grounding_with_automated_data_generation_at_/)
- [\[CVPR 2026\] Memory-Augmented Scene Understanding and Exploration for Open-World Aerial Object-Goal Navigation](../../CVPR2026/robotics/memory-augmented_scene_understanding_and_exploration_for_open-world_aerial_objec.md)
- [\[AAAI 2026\] Human-Centric Open-Future Task Discovery: Formulation, Benchmark, and Scalable Tree-Based Search](../../AAAI2026/robotics/human-centric_open-future_task_discovery_formulation_benchmark_and_scalable_tree.md)
- [\[NeurIPS 2026\] Learning Human-Intention Priors from Large-Scale Human Demonstrations for Robotic Manipulation](https://en.papernotes.org/NeurIPS2026/robotics/learning_human_intention_priors_from_large_scale_human_demonstrations_for_r/)
- [\[NeurIPS 2026\] CrafterDojo: A Suite of Foundation Models for Building Open-Ended Embodied Agents in Crafter](https://en.papernotes.org/NeurIPS2026/robotics/crafterdojo_a_suite_of_foundation_models_for_building_open-ended_embodied_agents/)

</div>

<!-- RELATED:END -->
