---
title: >-
  [Paper Note] CausalSpatial: A Benchmark for Object-Centric Causal Spatial Reasoning
description: >-
  [NeurIPS 2026][Multimodal VLM][Causal Spatial Reasoning] A diagnostic benchmark and 4D trajectory-guided world model COW evaluating and externalizing object-centric what-if physical dynamics simulation for MLLMs.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Causal Spatial Reasoning
  - World Model
  - 4D Trajectory
date: 2026-10-29
content_hash: 2775cfcab7c4e029
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/causalspatial_a_benchmark_for_object_centric_causal_spatial_reasoning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/causalspatial_a_benchmark_for_object_centric_causal_spatial_reasoning/) for clean math rendering, diagrams, and cross-venue search.

# CausalSpatial: A Benchmark for Object-Centric Causal Spatial Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2601.13304](https://arxiv.org/abs/2601.13304)  
**Code**: [https://github.com/CausalSpatial/CausalSpatial](https://github.com/CausalSpatial/CausalSpatial)  
**Area**: VLM Reasoning  
**Keywords**: causal spatial reasoning, multimodal benchmark, causal world model, 4D trajectory control, object-centric  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/causalspatial_a_benchmark_for_object_centric_causal_spatial_reasoning/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/causalspatial_a_benchmark_for_object_centric_causal_spatial_reasoning/)  

## TL;DR
This paper introduces CausalSpatial, the first object-centric benchmark diagnosing causal spatial reasoning in MLLMs, revealing severe hallucinations in textual chain-of-thought, and proposes COW, a 4D trajectory-controlled world model that externalizes physical dynamics simulation into video frames.

## Background & Motivation
Humans possess an innate capacity to perceive their physical environment and build an internal mental model of the 3D world. From a single static snapshot, we can instantaneously anticipate downstream physical consequences—such as whether sliding a mug will topple a vase, or whether pushing a storage box into a tight shelf will cause geometric conflict. This fundamental ability to ground causal inference into spatial configurations is termed "Causal Spatial Reasoning". While modern multimodal large language models (MLLMs) have demonstrated rapid progress in 2D visual recognition and static 3D spatial perception (e.g., estimating object orientation, camera viewpoints, and relative distances), these capabilities remain confined to answering "what/where an object is". They remain fundamentally incapable of addressing hypothetical "what-if" questions critical for real-world physical interactions.

Existing benchmarks either focus strictly on static spatial relations or assess temporal dynamics purely via passive video observation or unconstrained synthetic toy scenarios lacking physical fidelity. Crucially, they fail to probe whether models can dynamically simulate the causal consequences of object-level interventions—such as collisions, containment compatibility, or contact-induced occlusions. As a result, the community lacks a rigorous diagnostic benchmark to evaluate whether frontier MLLMs can perform temporally and physically consistent mental simulations.

Further behavioral diagnosis exposes that when confronted with counterfactual spatial queries, current MLLMs excessively rely on linguistic priors via ungrounded textual Chain-of-Thought (CoT). As the reasoning chain unfolds, the generated explanations drift away from the underlying 2D/3D visual geometry, yielding fluent, seemingly coherent, but factually ungrounded hallucinations. **The core idea is to advance spatial reasoning from static perception to dynamic 4D causal anticipation by introducing the object-centric benchmark CausalSpatial, while proposing the Causal Object World Model (COW) to externalize internal mental simulations into 4D trajectory-conditioned video rollouts, thereby anchoring multimodal reasoning firmly in visual reality.**

## Method

### Overall Architecture
CausalSpatial and COW together establish a closed-loop diagnostic and enhancement paradigm for causal spatial intelligence. Given an initial static image $I_0$ and a textual motion prompt $m$ denoting an object-level intervention (e.g., "if the toy car moves forward..."), standard MLLMs attempt to directly approximate the future state transition $f: S_0 \mid I_0, m \to S_{future}$ through purely autoregressive text generation. In contrast, the Causal Object World Model (COW) externalizes this implicit simulation into an explicit, visually verifiable video generation pipeline.

The system first parses the target entity, its 2D pixel coordinates, and its directional heading using MLLM prompting. It then extrapolates a continuous 4D spatiotemporal trajectory tensor modulated by rigid-body physical priors. Next, this trajectory tensor and motion descriptions are injected as continuous guidance into a trajectory-controllable video diffusion backbone (ATI), synthesizing visually and temporally consistent hypothetical outcome frames. Finally, an MLLM jointly reasons over the initial scene and key simulated frames to output physically grounded causal judgments.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Initial Image I0 + Motion Prompt m"] --> B["Instance Grounding & Motion Analysis<br/>Parse moving entity, 2D anchor & velocity direction"]
    B --> C["4D Trajectory Numerical Extrapolation<br/>Construct 6D state tensor sequence & apply physics"]
    C --> D["Controllable Video Diffusion Synthesis<br/>Propagate appearance features with spatial Gaussian masks"]
    D --> E["Temporally-Grounded Multimodal Decision<br/>Jointly infer with rollout frames to suppress hallucinations"]
    E --> F["Output: Grounded Collision/Compatibility/Occlusion/Trajectory Answer"]
```

### Key Designs

**1. Four Object-Centric Causal Anticipation Subtasks with Hierarchical Difficulty: Decoupling Physical Spatial Dimensions**
The benchmark systematically isolates the core physical dimensions of causal spatial interaction into four distinct subtasks:
- **Collision Anticipation**: Evaluates whether a designated object will collide with other obstacles when translated along a specified trajectory, and tests counterfactual reasoning by probing whether removing a specific secondary object alters the collision outcome.
- **Compatibility Anticipation**: Assesses the geometric containment feasibility of placing an object into a specified container, verifying fine-grained comprehension of 3D volume, aspect ratios, surface penetration, and gravity-induced physical stability.
- **Occlusion Anticipation**: Evaluates how moving an object alters the line-of-sight visibility of other background or foreground entities within the camera projection frustum.
- **Trajectory Anticipation**: Requires anticipating continuous physical motion paths governed by gravity, momentum transfer, bouncing, and multi-body collisions.

To systematically test compositional reasoning, each task is split into two difficulty levels:
- **Level 1 (One-to-One)**: Pairwise reasoning between the target entity and a single reference object.
- **Level 2 (One-to-Multiple)**: Multi-object interactions requiring simultaneous tracking of spatial dependencies across cluttered configurations.

All scenes are curated from over 50 realistic 3D asset classes across 130+ camera viewpoints and rendered with Blender's Bullet Physics Engine, ensuring ground-truth mesh-intersection calculations and physical correctness.

**2. 4D Trajectory Numerical Construction: Bridging Static States to Dynamics**
To convert ambiguous hypothetical language into structured physical signals, COW formulates the entity's dynamic state as a 6-dimensional spatiotemporal vector:
$$Obj_i = \{x, y, z, v_x, v_y, v_z\}$$
The initial 3D position $(x, y, z)$ and orientation vector $\vec{v} = (v_x, v_y, v_z)$ are estimated by prompting the MLLM on the initial image. For orientation-symmetric objects (such as billiard balls or vases), visual trajectory arrows in the prompt disambiguate the heading. The framework then performs forward numerical integration under external physical parameters (such as gravity), yielding an explicit sequence of pixel-level center coordinates forming trajectory tensor $\tau = (x_t, y_t)_{t=0}^T$.

**3. Trajectory-Controllable Video Diffusion Synthesis (COW): Externalizing Mental Simulation**
To transform discrete mathematical trajectories into rich, continuous visual evidence, COW leverages an image-to-video diffusion framework (based on the ATI architecture). The initial image is mapped into latent feature map $L_1 \in \mathbb{R}^{H \times W \times C}$ via a VAE encoder. For the target trajectory, appearance features are bilinearly sampled from $L_1$ at the starting coordinate. To prevent unintended camera drift and maintain background rigidity, stationary background anchor points $\Phi_s = \{\phi_s\}^N$ are sampled far from the moving entity.

At each generation step $t$, COW constructs a spatial Gaussian mask centered at trajectory point $(x_t, y_t)$ within the latent space, softly diffusing appearance features into neighboring latent cells:
$$F_{later} = \mathcal{W}_\theta(F_{init} \mid \tau^t, d)$$
By injecting these trajectory-conditioned latent features alongside motion text description $d$ into the cross-attention layers of a DiT backbone (Wan2.1-14B), COW synthesizes temporally coherent video sequences that faithfully respect geometric boundaries and physical contact dynamics.

### Loss & Training
CausalSpatial serves as an out-of-the-box diagnostic benchmark testing zero-shot generalization under hypothetical interventions. To discourage forced guessing and explicitly measure epistemic uncertainty, every multiple-choice query incorporates an explicit "Not Sure" option. Evaluation is conducted using two complementary metrics:
1. **True Positive Rate (TPR)**: Measures grounded accuracy across the full dataset:
$$\text{TPR} = \frac{N_{\text{correct}}}{N_{\text{total}}}$$
2. **Not Sure Rate (NSR)**: Measures the proportion of unconfident abstentions:
$$\text{NSR} = \frac{N_{\text{notsure}}}{N_{\text{total}}}$$

The video synthesis pipeline directly employs pre-trained video foundation models (Wan2.1-14B / DiT) without task-specific fine-tuning. During inference, only the initial 3 rollout frames are provided to the MLLM as visual evidence prompts.

## Key Experimental Results

### Main Results
CausalSpatial benchmarks frontier proprietary models (GPT-5, Gemini 2.5 series, Claude 3.7 Sonnet), open-source general MLLMs (Qwen3-VL series, Qwen2.5-VL, LLaVA-OneVision), and spatially-tuned specialized models (Spatial-VLM, Spatial-MLLM), alongside human evaluators:

| Model Category | Model Name | L1 Avg. (NSR) | L2 Avg. (NSR) | Overall Avg. | Rank |
|---|---|---|---|---|---|
| Human Reference | Human | 85.44 (-) | 83.54 (-) | **84.49** | - |
| Baseline | Random Guess | 30.34 (-) | 24.50 (-) | 28.60 | - |
| Spatially-Tuned MLLM | Spatial-VLM | 36.24 (3.83) | 28.25 (7.17) | 33.50 | 15 |
| Spatially-Tuned MLLM | Spatial-MLLM | 47.93 (1.91) | 24.56 (0.72) | 40.00 | 12 |
| Open-Source General | LLaVA-OneVision-8B-I | 38.17 (15.91) | 27.84 (23.30) | 34.62 | 14 |
| Open-Source General | Qwen2.5-VL-7B-I | 42.66 (2.21) | 33.79 (5.73) | 39.61 | 13 |
| Open-Source General | Qwen3-VL-2B-I | 46.69 (0.88) | 28.98 (1.79) | 40.60 | 11 |
| Open-Source General | Qwen3-VL-4B-I | 47.19 (6.92) | 40.11 (10.39) | 44.76 | 8 |
| Open-Source General | Qwen3-VL-8B-I | 47.55 (2.95) | 35.85 (7.89) | 43.53 | 9 |
| Open-Source General | Qwen3-VL-8B-Thinking | 49.43 (1.03) | 29.71 (1.79) | 42.65 | 10 |
| Open-Source General | Qwen3-VL-30B-A3B-I | 48.15 (1.47) | 41.32 (1.08) | 45.80 | 6 |
| Open-Source General | Qwen3-VL-30B-A3B-Thinking | 53.49 (0.00) | 44.79 (0.36) | **50.50** | 3 |
| Proprietary Frontier | GPT-5-mini | 42.31 (6.19) | 51.41 (3.94) | 45.44 | 7 |
| Proprietary Frontier | Claude 3.7 Sonnet | 50.12 (5.04) | 44.16 (17.29) | 48.07 | 5 |
| Proprietary Frontier | Gemini 2.5 Flash | 50.02 (0.15) | 46.53 (1.79) | 48.82 | 4 |
| Proprietary Frontier | Gemini 2.5 Pro | 51.44 (0.00) | 48.85 (0.36) | **50.55** | 2 |
| Proprietary Frontier | GPT-5 | 54.00 (1.47) | 54.52 (1.08) | **54.17** | 1 |

### Ablation Study
Ablation evaluating the effectiveness of externalizing visual dynamics with COW on Qwen3-VL-30B-A3B-Instruct (using only 3 generated rollout frames during inference without additional tuning):

| Subtask | Static Input Baseline | COW Visual Simulation | Gain / Change |
|---|---|---|---|
| Collision Anticipation | 30.16% | 32.56% | **+2.40%** |
| Trajectory Anticipation | 52.55% | 54.75% | **+2.20%** |
| Compatibility Anticipation | 52.78% | 53.60% | **+0.82%** |
| Occlusion Anticipation | 31.48% | 30.20% | -1.28% |
| Overall Average | 41.32% | 42.78% | **+1.46%** |

### Key Findings
- **Severe Machine-Human Gap**: Humans maintain high accuracy across both Level 1 (85.44%) and Level 2 (83.54%), whereas the best frontier model (GPT-5) achieves only 54.17%. In complex Level 2 multi-object collision scenarios, several open-source models collapse to near-random performance (e.g., LLaVA-OneVision at 15.38%).
- **Static Spatial Tuning Does Not Transfer to Dynamics**: Models specifically tuned for spatial perception (Spatial-VLM at 33.50%, Spatial-MLLM at 40.00%) underperform general foundation MLLMs, proving that static spatial measurement does not impart causal understanding of forces and dynamic interventions.
- **Extended Textual CoT Inflates Confidence Without Accuracy**: Scaling model parameters and enabling test-time "thinking" modes causes NSR to plunge from 18.77% to nearly zero (0.00%~0.10%), yet accuracy plateaus. Models become deceptively confident, constructing verbose justifications based on language priors while hallucinating geometric relations.
- **Efficacy and Horizon Limits of COW**: Providing just 3 rollout frames from COW delivers substantial gains on Collision (+2.40%) and Trajectory (+2.20%). However, Occlusion slightly drops (-1.28%) because occlusion state transitions often occur over longer time horizons than the immediate initial frames capture.

## Highlights & Insights
- **First Object-Centric Causal Spatial Benchmark**: Bridges the divide between static 3D perception and passive video tracking by formalizing object-level "what-if" physical interventions.
- **Uncovering Linguistic Drift in Multimodal CoT**: Demonstrates that generating more text tokens does not resolve physical reasoning deficits; without explicit spatial anchoring, language priors easily override visual cues.
- **Visual Externalization via World Models**: Demonstrates that externalizing mental physics into controllable video generation (COW) provides an effective inductive bias that grounds multimodal reasoning directly in pixel reality.

## Limitations & Future Work
- **Single-Image Physical Parameter Ambiguity**: Parsing 3D gravity vectors, velocities, and friction coefficients from a single RGB image remains inherently ill-posed, where initial estimation errors can cascade into physically implausible video rollouts.
- **Short-Horizon Rollout Limitations**: Feeding only the initial 3 frames limits performance on tasks requiring long-range temporal reasoning, such as delayed un-occlusion or multi-stage rebounds.
- **Lack of Non-Rigid Deformable Dynamics**: The current benchmark focuses predominantly on rigid-body interactions, leaving fluid, cloth, and elasto-plastic causal interactions for future investigation.

## Related Work & Insights
- **vs Static Spatial Benchmarks (CLEVR, GQA, CV-Bench)**: Prior benchmarks evaluate static object recognition or relative spatial coordinates, whereas CausalSpatial evaluates causal consequence prediction under hypothetical physical actions.
- **vs Spatially-Tuned Models (Spatial-VLM, Spatial-MLLM)**: Existing models excel at static coordinate regression and depth estimation but fail to generalize to dynamic counterfactual interventions.
- **vs Unconstrained World Models (Sora, Wan2.1, Genex)**: Standard generative world models focus on ego-motion camera flythroughs or unconstrained video synthesis, whereas COW introduces explicit 4D trajectory controls tailored for precise entity-level causal manipulation.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates an innovative object-centric causal spatial reasoning paradigm and introduces the first benchmark dedicated to counterfactual 4D physical anticipation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous evaluation spanning 17 frontier open/closed models, dual difficulty tiers, uncertainty calibration metrics (NSR), and human baselines.
- Writing Quality: ⭐⭐⭐⭐⭐ Exemplary clarity with insightful diagnostics identifying the breakdown of textual CoT in spatial domains.
- Value: ⭐⭐⭐⭐⭐ Offers critical diagnostic infrastructure and conceptual direction for embodied AI, physical world models, and grounded multimodal reasoning.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] From Document Layout to Causal Topology: An End-to-End Architecture for Temporal Causal Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/from_document_layout_to_causal_topology_an_end_to_end_architecture_for_temporal/)
- [\[ECCV 2026\] PerceptionComp: A Video Benchmark for Complex Perception-Centric Reasoning](https://en.papernotes.org/ECCV2026/vlm_reasoning/perceptioncomp_a_video_benchmark_for_complex_perception-centric_reasoning/)
- [\[NeurIPS 2026\] PRISM: A Benchmark for Programmatic Spatial-Temporal Reasoning](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/prism_a_benchmark_for_programmatic_spatial-temporal_reasoning/)
- [\[ECCV 2026\] Less is More: A Simple yet Effective Object-Centric Prompting Strategy for Vision-Language Reasoning in Autonomous Driving](https://en.papernotes.org/ECCV2026/vlm_reasoning/less_is_more_a_simple_yet_effective_object-centric_prompting_strategy_for_vision/)
- [\[NeurIPS 2026\] ElasticFit: Fit-Aware 3D Object Insertion via VLM Reasoning and Generative Adaptation](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/elasticfit_fit_aware_3d_object_insertion_via_vlm_reasoning_and_generative_adapta/)

</div>

<!-- RELATED:END -->
