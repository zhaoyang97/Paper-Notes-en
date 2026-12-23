---
title: >-
  [Paper Note] Embodied-R1.5: Evolving Physical Intelligence via Embodied Foundation Models
description: >-
  [NeurIPS 2026][Robotics][Embodied Foundation Model] Embodied-R1.5 unifies spatial cognition, task planning and correction, and embodied pointing within a single 8B foundation model, leveraging balanced multi-task reinforced fine-tuning and a Planner-Grounder-Corrector (PGC) closed-loop framework to achieve autonomous long-horizon manipulation and error recovery without large-scale action pretraining.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "Embodied Foundation Model"
  - "embodied reasoning"
  - "closed-loop autonomy"
  - "reinforced fine-tuning"
  - "vision-language-action model"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/embodied_r15_evolving_physical_intelligence_via_embodied_foundation_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/embodied_r15_evolving_physical_intelligence_via_embodied_foundation_models/) for clean math rendering, diagrams, and cross-venue search.

# Embodied-R1.5: Evolving Physical Intelligence via Embodied Foundation Models

**Conference**: NeurIPS 2026  
**arXiv**: [2606.11324](https://arxiv.org/abs/2606.11324)  
**Code**: [https://github.com/pickxiguapi/Embodied-R1.5](https://github.com/pickxiguapi/Embodied-R1.5)  
**Area**: Robotics  
**Keywords**: Embodied Foundation Model, embodied reasoning, closed-loop autonomy, reinforced fine-tuning, vision-language-action model  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/embodied_r15_evolving_physical_intelligence_via_embodied_foundation_models/](https://en.papernotes.org/NeurIPS2026/robotics/embodied_r15_evolving_physical_intelligence_via_embodied_foundation_models/)  

## TL;DR
Embodied-R1.5 unifies spatial cognition, task planning and correction, and embodied pointing within a single 8B foundation model, leveraging balanced multi-task reinforced fine-tuning and a Planner-Grounder-Corrector (PGC) closed-loop framework to achieve autonomous long-horizon manipulation and error recovery without large-scale action pretraining.

## Background & Motivation
Large multimodal models have shown remarkable prowess in virtual domains, yet translating their intelligence to the physical world to attain general physical intelligence remains an unsolved challenge. Embodied reasoning is considered a vital pathway to bridge the seeing-to-doing gap, demanding that an agent comprehend spatial physical structures, schedule sequential workflows, and ground intentions into precise physical coordinates. However, existing embodied models confront three critical bottlenecks: fragmented capabilities, where models specialize in isolated domains (e.g., purely spatial QA, high-level planning, or low-level grounding) or rely on cascading heterogeneous networks that suffer from heavy inter-model communication overhead and compounding errors; multi-task interference, where long-text reasoning, coordinate regression, and trajectory generation exhibit starkly different loss scales and output formats, leading to mutual capability erosion during joint training; and an absence of long-horizon closed-loop validation, with most benchmarks restricted to static visual question answering without assessing physical recovery under continuous execution and real-world disturbances.

Simply scaling up imitation learning with massive robot teleoperation datasets—the prevailing paradigm in conventional Vision-Language-Action (VLA) models—incurs prohibitive data collection expenses while remaining fragile against cross-embodiment and novel distribution shifts. Human motor intelligence does not depend on millions of repetitive trials for every new task, but rather on internalized mental models of 3D spatial geometry, functional affordances, and causal error-correction mechanisms. Consequently, unifying perception, reasoning, and closed-loop execution within an Embodied Foundation Model (EFM) is paramount.

This paper tackles these challenges by integrating all three embodied capability dimensions into a unified 8B architecture and enabling fully autonomous physical execution. **Core idea: construct the unified Embodied Foundation Model Embodied-R1.5 powered by a 15B-token tri-dimensional automated data suite and a multi-task balanced RL recipe (combining global batch advantage normalization and piecewise-linear verifiable rewards), driving a single-model Planner-Grounder-Corrector (PGC) closed-loop framework that substitutes internalized reasoning for large-scale action pretraining.**

## Method

### Overall Architecture
Embodied-R1.5 adopts a unified 8B multimodal autoregressive architecture (fine-tuned full-parameter on Qwen3-VL-8B-Instruct), unifying heterogeneous outputs—natural language reasoning, normalized $[0, 1000]$ 2D point coordinates, ordered trajectory sequences, and error diagnostic tags—into a single token sequence. By attaching a lightweight DiT-B flow-matching action expert to intermediate VLM representations, the model effortlessly extends to Embodied-R1.5-VLA for 7-DoF continuous action chunking. During deployment, a single model instance asynchronously serves as Planner, Grounder, and Corrector within the PGC framework, orchestrating long-horizon tasks and closed-loop self-correction via a minimal FIFO execution memory.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Multimodal Inputs<br/>RGB Observation + Instruction + Context"] --> B["Tri-Dimensional Data Suite<br/>Spatial/Correction/Pointing 15B+ Tokens"]
    B --> C["Two-Stage Training Recipe<br/>Full-Parameter SFT + Balanced RFT"]
    C --> D["Embodied-R1.5 Foundation Model (8B)"]
    D --> E["Flow-Matching Action Expert<br/>DiT-B Continuous Action Chunking (VLA)"]
    D --> F["PGC Closed-Loop Autonomy Framework<br/>Planner / Grounder / Corrector"]
    E --> G["Simulation Benchmarks<br/>SimplerEnv / LIBERO / ManiSkill"]
    F --> H["Real-Robot Long-Horizon Autonomy & Disturbance Recovery"]
```

### Key Designs

**1. Tri-Dimensional Data Suite: Filling Critical Physical Capability Blind Spots**
To address the lack of fine-grained tabletop spatial reasoning, realistic negative failure data, and part-level physical affordances, the authors establish three automated data production pipelines spanning 34 datasets and totaling over 15B tokens. Pipeline 1 (ER1.5-Spatial, ~20K samples) processes real-robot RGB images from Fractal, BridgeData V2, and DROID, utilizing MoGe-2 for metric monocular depth, Grounded-SAM for open-vocabulary segmentation, and RANSAC ground plane alignment to reconstruct 3D semantic scene graphs, programmatically synthesizing spatial relation, distance, and 3D depth QA. Pipeline 2 (ER1.5-Correction, ~80K samples) systematically organizes failure cases into planning failures (via five structural perturbation operators: step omission, redundancy, swapping, object substitution, action replacement) and execution failures (via video truncation and physics simulation disturbances), generating a three-tier "detection-localization-correction" hierarchy. Pipeline 3 (ER1.5-Pointing, ~400K samples) unifies Object Functional Grounding (OFG) and Visual Trace Generation (VTG) across 2D/3D spaces, employing Co-Tracker3 and Detectron2 to extract gripper and object flowlines while exploiting low-fidelity simulation for topological motion semantics.

**2. Multi-Task Balanced RL Recipe: Resolving Heterogeneous Gradient Conflicts**
Joint multi-task reinforcement learning typically suffers from intra-task variance imbalance (standard GRPO over-optimizes low-variance easy queries) and inter-task reward magnitude disparity (dense rewards dominate gradients over sparse tasks). This paper introduces a multi-task balanced RL recipe. First, rollout pass rates from the SFT checkpoint filter the dataset into ~200K medium-difficulty queries with maximal learning potential, dynamically discarding degenerate all-equal rollout groups. Second, global batch advantage normalization is introduced:
$$\hat{A}_{i} = \frac{R_{i} - \mu_{\text{group}}}{\sigma_{\text{batch}} + \epsilon}$$
Here, the group mean $\mu_{\text{group}}$ preserves relative intra-query ranking preferences, while the global batch standard deviation $\sigma_{\text{batch}}$ computed across all mixed tasks normalizes gradient scales across disparate capabilities without manual task weighting or historical state tracking.

**3. Piecewise-Linear Verifiable Reward Formulation: Dense Feedback for Continuous Outputs**
To overcome the sparsity of 0/1 binary rewards in coordinate regression and trajectory prediction, a unified piecewise-linear decay reward function is designed:
$$\phi(d;\, \tau_{p}, \tau_{z}) = \mathrm{clip}\left(\frac{\tau_{z} - d}{\tau_{z} - \tau_{p}},\, 0,\, 1\right)$$
Full credit (1.0) is assigned when error $d < \tau_{p}$, zero when $d \ge \tau_{z}$, and linear interpolation is applied in between. For keypoint pointing, nearest-neighbor distance $d_{\text{nn}}$ uses $(\tau_p, \tau_z) = (40, 150)$; 2D trajectory RMSE uses $(50, 120)$, while 3D trajectory integrates depth MAE with $(0.1, 0.4)$ and length mismatch penalties. Discrete questions use exact or symbolic math matching, while open-ended text plans utilize Skywork-Reward-V2 with sigmoid temperature scaling. Total reward combines format adherence: $R = 0.9 R_{\text{acc}} + 0.1 R_{\text{fmt}}$.

**4. Single-Model PGC Closed-Loop Framework: Zero-Loss Long-Horizon Autonomy**
Rather than orchestrating multi-agent systems with fragile message passing, PGC deploys a single Embodied-R1.5 instance asynchronously serving three complementary roles. The high-level Planner recursively decomposes the instruction into structured sub-tasks. The low-level Grounder adaptively triggers OFG to pinpoint interactive functional parts and VTG to generate waypoint trajectories. The Corrector periodically inspects execution progress against a lightweight FIFO visual buffer, classifying status into SUCCESS, PROCESS, or FAIL. Upon detecting slippage, grasp misses, or environmental perturbations, the Corrector records diagnostic attribution directly into memory, triggering the Planner to replan or retry without human intervention.

### A Worked Example
Taking the 10-step "Make Milk Tea" task as an illustration:
1. **Input**: System receives user instruction "make a cup of milk tea" alongside recipe SOP and initial camera observation.
2. **Planning**: Planner outputs structured sub-tasks: fetch cup $\to$ unscrew lid $\to$ deposit tea bag $\to$ dispense hot water $\to$ stir.
3. **Grounding**: For dispensing water, Grounder first calls OFG to locate the dispenser switch coordinate $[x, y]$, then calls VTG to produce a 3D forward pressing trace.
4. **Correction**: After the arm presses, Corrector observes the water valve remains closed (classified as FAIL due to inadequate contact force), logs attribution into FIFO memory, and commands Planner to re-execute the press. The second attempt succeeds, advancing the plan to the stirring phase.

### Loss & Training
Training proceeds in two stages. Stage 1 (SFT): Full-parameter causal language modeling on the 15B-token corpus for 1 epoch using AdamW, peak learning rate $2 \times 10^{-6}$ with cosine decay, 10% warmup, batch size 512, sequence length 8192, jointly training vision encoder and LLM backbone. Stage 2 (RFT): 2 epochs of reinforcement learning via extended EasyR1 with $n=8$ rollouts per prompt, AdamW learning rate $3 \times 10^{-6}$, and KL penalty $\beta = 0.01$. For VLA adaptation, the VLM backbone (LR $10^{-5}$) and DiT-B action head (LR $10^{-4}$) are trained for 80K steps on 8 $\times$ NVIDIA H20 GPUs with flow matching loss.

## Key Experimental Results

### Main Results
Embodied-R1.5 achieves state-of-the-art results on 16 of 24 Embodied VLM benchmarks and across 4 robotic manipulation suites.

| Benchmark Suite / Dataset | Metric | Embodied-R1.5 (8B) | Strong Baselines | Gain |
|---|---|---|---|---|
| **Planning & Correction (Avg)** | Accuracy (%) | **65.3** | Gemini-Robotics-ER-1.5 (41.3) / GPT-5.4 (53.8) | +24.0% / +11.5% |
| - RoboFAC (Error Correction) | Accuracy (%) | **77.2** | GPT-5.4 (70.1) / Qwen3-VL-8B (65.4) | +7.1% / +11.8% |
| - EgoPlan-2 (Ego Planning) | Accuracy (%) | **53.8** | GPT-5.4 (44.1) / Mimo-Embodied (43.0) | +9.7% / +10.8% |
| **Pointing & Location (Avg 9 tasks)** | Accuracy (%) | **72.8** | Embodied-R1 (58.7) / Qwen3-VL-8B (59.2) | +14.1% / +13.6% |
| - Part-Afford (Part Grounding) | Accuracy (%) | **82.9** | Molmo-D-7B (73.2) / Embodied-R1 (56.6) | +9.7% / +26.3% |
| - Where2Place (Region Grounding) | Accuracy (%) | **74.0** | Embodied-R1 (69.5) / Qwen3-VL-8B (64.0) | +4.5% / +10.0% |
| **Spatial Cognition (Avg 8 tasks)** | Accuracy (%) | **70.2** | Gemini-2.5-Pro (68.8) / GPT-5.4 (67.3) | +1.4% / +2.9% |
| - RoboSpatial | Accuracy (%) | **69.7** | Qwen3-VL-8B (65.4) / Gemini-2.5-Pro (59.9) | +4.3% / +9.8% |
| **SimplerEnv (Google Robot Visual)** | Success Rate (%) | **92.4** | $\pi_{0.5}$ (72.7) / $\pi_0$ (71.4) | +19.7% / +21.0% |
| - Open Top Drawer & Place Apple | Success Rate (%) | **97.2** | $\pi_0$ (46.6) / RT-1-X (21.3) | +50.6% / +75.9% |
| **LIBERO (No Action Pretraining)** | Success Rate (%) | **97.3** | $\pi_{0.5}$ (93.6) / OpenVLA-OFT (91.9) | +3.7% / +5.4% |
| **PartNet-Mobility (Unseen Cats)** | Success Rate | **0.66** | ManipLLM (0.54) / Implicit3D (0.41) | +12.0% |

### Ablation Study
Ablation analysis verifies the contribution of reinforced fine-tuning and specific RL algorithmic designs across capability dimensions.

| Config | Planning Avg (%) | Pointing Avg (%) | Cognition Avg (%) | Note |
|---|---|---|---|---|
| **Full Recipe (Embodied-R1.5)** | **65.3** | **72.8** | **70.2** | Complete SFT + Balanced RFT pipeline |
| Pure SFT Baseline | 62.6 | 69.0 | 68.9 | Lacks RL; pointing drops significantly (-3.8%) |
| w/o Difficulty-Aware Filtering | 63.8 | 70.4 | 69.1 | Gradients diluted by trivial/unlearnable samples |
| EMA-GRPO (Task Moving Avg) | 64.2 | 71.1 | 69.5 | Imbalanced task volumes distort historical statistics |
| Vanilla GRPO | 63.1 | 69.8 | 69.0 | Severe gradient conflict across heterogeneous tasks |

### Key Findings
- **Verifiable geometric rewards benefit pointing most**: Reinforced fine-tuning yields a +3.8% gain on Pointing compared to +1.3% on Cognition, demonstrating that continuous distance and IoU metrics provide dense, low-noise optimization landscapes for policy rollouts.
- **Internalized reasoning substitutes for action pretraining**: On LIBERO, removing action pretraining drastically degrades competitive baselines ($\pi_{0.5}$ drops from 96.9% to 93.6%, OpenVLA-OFT drops from 97.1% to 91.9%), whereas Embodied-R1.5-VLA attains 97.3% without any action pretraining, accelerating initial convergence by 10% at 10K steps.
- **Closed-loop robustness under active human disturbance**: In zero-shot real-robot experiments with active human relocation of objects and containers mid-execution, PGC autonomously recovers 100% of the time, proving the necessity of asynchronous visual error attribution over open-loop execution.

## Highlights & Insights
- **Unified single-instance closed loop**: Consolidating Planner, Grounder, and Corrector within a single 8B model eliminates inter-agent communication boundaries, preserving upstream task context during error attribution.
- **Global batch advantage normalization**: Formulating $\hat{A}_i = (R_i - \mu_{\text{group}}) / \sigma_{\text{batch}}$ elegantly reconciles intra-group sample ranking with inter-task gradient magnitude balance in heterogeneous multi-task RL.
- **Semantic generalization of motion traces**: Visual trace generation captures topological and directional semantics rather than photorealistic rendering, enabling low-fidelity simulation demonstrations to transfer effectively to the physical world.

## Limitations & Future Work
- **Monocular 2D perception constraints**: Operating solely on RGB images creates depth ambiguity in heavily occluded or cluttered environments; integrating native 3D representations (point clouds or voxel grids) is a logical extension.
- **Loosely coupled action head**: The VLA extension attaches a DiT-B flow expert to intermediate VLM features; unified autoregressive flow architectures blending action and text tokens bidirectionally warrant deeper investigation.
- **High-bandwidth contact dynamics**: Although vision-to-force handover succeeds on rigid insertion and wiping, dynamic non-rigid manipulation remains bounded by vision sampling latency.

## Related Work & Insights
- **vs Gemini-Robotics-ER-1.5 / GPT-5.4**: Proprietary foundation models excel in generic visual QA but lack explicit part-level functional affordances (OFG) and trajectory modeling; Embodied-R1.5 surpasses them decisively in planning (+24%) and pointing (+20%).
- **vs $\pi_{0.5}$ / OpenVLA**: Conventional VLAs require massive multi-embodiment action pretraining; Embodied-R1.5 demonstrates that pre-internalizing physical reasoning enables lightweight action adaptation with higher sample efficiency.
- **vs Embodied-R1**: Expands beyond point grounding into an all-in-one embodied foundation model unifying spatial understanding, hierarchical planning, and self-correcting closed-loop execution.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering unification of cognition, planning, correction, and pointing in a single EFM with balanced multi-task RL and PGC closed loop]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive verification over 24 VLM benchmarks, 4 manipulation suites, and dual-arm real-robot disturbance trials]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous presentation with systematic capability formalization, insightful ablations, and clear motivation]
- Value: ⭐⭐⭐⭐⭐ [Full open-source release of weights, 15B-token dataset, code, and EmbodiedEvalKit framework empowering community EFM research]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Embodied-R1: Reinforced Embodied Reasoning for General Robotic Manipulation](../../ICLR2026/robotics/embodied-r1_reinforced_embodied_reasoning_for_general_robotic_manipulation.md)
- [\[NeurIPS 2026\] Emergence of Physical Intelligence via Controllable Information Production](https://en.papernotes.org/NeurIPS2026/robotics/emergence_of_physical_intelligence_via_controllable_information_production/)
- [\[NeurIPS 2026\] CrafterDojo: A Suite of Foundation Models for Building Open-Ended Embodied Agents in Crafter](https://en.papernotes.org/NeurIPS2026/robotics/crafterdojo_a_suite_of_foundation_models_for_building_open-ended_embodied_agents/)
- [\[NeurIPS 2026\] ICAT: Incident-Case–Grounded Adaptive Testing for Physical-Risk Prediction in Embodied World Models](https://en.papernotes.org/NeurIPS2026/robotics/icat_incident-casegrounded_adaptive_testing_for_physical-risk_prediction_in_embo/)
- [\[NeurIPS 2026\] EmbodiedWorld-200K: Toward Embodied World Agents via Embodied-Planning Dataset and Interactive World Models](https://en.papernotes.org/NeurIPS2026/robotics/embodiedworld_200k_toward_embodied_world_agents_via_embodied_planning_datas/)

</div>

<!-- RELATED:END -->
