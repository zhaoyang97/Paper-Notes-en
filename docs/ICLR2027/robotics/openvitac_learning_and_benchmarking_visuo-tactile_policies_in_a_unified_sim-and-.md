---
title: >-
  [Paper Note] OpenViTac: Learning and Benchmarking Visuo-Tactile Policies in a Unified Sim-and-Real Framework
description: >-
  [ICLR 2027][Robotics & Embodied AI][Visuo-Tactile Manipulation] OpenViTac introduces a paired sim-and-real visuo-tactile manipulation benchmark across four capability dimensions and derives OpenVTLA, which achieves 68.7% sim and 54.6% real average success rates while showing strong sim-real co-training gains.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Visuo-Tactile Manipulation
  - VLA
  - Sim-to-Real Co-Training
date: 2026-12-19
content_hash: 4917d2ea5cd21ffb
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/openvitac_learning_and_benchmarking_visuo-tactile_policies_in_a_unified_sim-and-/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/openvitac_learning_and_benchmarking_visuo-tactile_policies_in_a_unified_sim-and-/) for clean math rendering, diagrams, and cross-venue search.

# OpenViTac: Learning and Benchmarking Visuo-Tactile Policies in a Unified Sim-and-Real Framework

**Conference**: ICLR 2027  
**arXiv**: [2610.10384](https://arxiv.org/abs/2610.10384)  
**OpenReview**: [https://openreview.net/forum?id=CewABh0Frn](https://openreview.net/forum?id=CewABh0Frn)  
**Paper**: [Project Page](https://fvl-repo.github.io/OpenViTac/)  
**Area**: Robotics & Embodied AI  
**Keywords**: Visuo-Tactile Manipulation, Embodied AI Benchmark, VTLA, Sim-to-Real Co-Training, Tactile Representation  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/openvitac_learning_and_benchmarking_visuo-tactile_policies_in_a_unified_sim-and-/](https://en.papernotes.org/ICLR2027/robotics/openvitac_learning_and_benchmarking_visuo-tactile_policies_in_a_unified_sim-and-/)  

## TL;DR
This paper introduces OpenViTac, a unified sim-and-real visuo-tactile manipulation benchmark spanning four capability dimensions (11 simulated and 8 paired real-world tasks), and derives OpenVTLA from a systematic study of tactile adaptation for pretrained VLAs, achieving 68.7% simulated and 54.6% real-world average success rates alongside clear gains from sim-real co-training.

## Background & Motivation
Vision-Language-Action (VLA) models and World-Action Models (WAMs) have advanced generalist robotic manipulation through large-scale visual and linguistic pretraining, yet vision alone cannot directly observe latent physical states such as weight, hardness, surface roughness, contact dynamics, or interaction forces. In delicate grasping, fine assembly, or visually ambiguous object discrimination, tactile sensing supplies local physical feedback complementary to global visual perception, driving rapid progress in Vision-Tactile-Language-Action (VTLA) policies such as FTP-1, N0-VTLA, and T-Rex.

Despite this momentum, visuo-tactile policy research lacks a unified, apples-to-apples evaluation platform. Established manipulation benchmarks such as LIBERO, RoboTwin, and RoboDojo target vision-only policies without tactile support, while recent tactile benchmarks (ManiFeel, Tabero, UniVTAC, NeoSim, SoftVTBench) remain limited to a single gripper and a single tactile sensor, cover narrow capability subsets, and lack task-level sim-real correspondence. Consequently, existing tactile representations, fusion mechanisms, and policy architectures cannot be fairly compared, leaving open how touch should best be integrated into pretrained VLAs.

To fill both this benchmarking gap and the methodological uncertainty around tactile adaptation, the authors build a multi-sensor, sim-real aligned evaluation platform, dissect the "tactile representation x tactile integration" design space on a shared pretrained $\pi_{0.5}$ backbone, and exploit the paired environments to study sim-real co-training. **Core idea: establish OpenViTac, a unified sim-and-real benchmark covering property perception, fragility-aware, contact-rich, and precision manipulation, and show that prepending compact tokens from a pretrained temporally-aware tactile encoder (AnyTouch2) directly to a pretrained VLA's visual token sequence (OpenVTLA) yields the strongest tactile adaptation without extra fusion modules or dedicated experts, while co-training with scene-diversified simulated demonstrations substantially improves real-world success and lighting robustness.**

## Method

### Overall Architecture
OpenViTac comprises three tightly connected components: first, a four-dimension visuo-tactile benchmark and multi-sensor data pipeline with aligned simulation and real-world tasks; second, a controlled design-space study on a shared pretrained $\pi_{0.5}$ backbone that produces the streamlined OpenVTLA policy; and third, a mixed-domain flow-matching co-training protocol that augments a fixed real-world demonstration budget with scene-diversified simulated trajectories.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Real-World Reference Scenes<br/>& Multi-View Object Images"] --> B["Four-Dimension Benchmark & Real-to-Sim Alignment<br/>Asset/Task Alignment + Multi-Sensor + Scene Diversity"]
    B --> C["Multimodal Observation Stream<br/>Main/Wrist RGB + Bilateral Tactile History + Language"]
    C --> D["Tactile Adaptation Study on Pretrained VLA<br/>4 Representations x 5 Integration Strategies"]
    D --> E["OpenVTLA Policy<br/>AnyTouch2 Temporal Encoder + Token-Level Concatenation"]
    B --> F["Sim-Real Co-Training<br/>Diversified Sim Demos + Fixed Real Demos Flow Matching"]
    E --> F
    F --> G["Consistent Sim & Real Evaluation<br/>11 Sim Tasks / 8 Paired Real Tasks"]
```

### Key Designs

**1. Four-Dimension Benchmark & Real-to-Sim Alignment: Closing the Multi-Sensor and Sim-Real Gap**

To prevent narrow task suites from obscuring where tactile feedback matters, OpenViTac organizes contact-rich manipulation into four complementary capability dimensions across 11 simulated tasks and 8 paired real-world tasks: Property Perception (PP: weight, hardness, and roughness classification, roughness-guided regrasp, and empty-can selection), Fragility-Aware Manipulation (FA: damage-free chip grasping), Contact-Rich Manipulation (CR: gear assembly and drawer pulling), and Precision Manipulation (PR: USB insertion and two block-insertion variants). Built on NVIDIA Isaac Sim 5.1.0, Isaac Lab 2.3.0, and TacEx tactile simulation, the platform supports two gripper types (Franka Hand, Robotiq) and three optical tactile sensors (GelSight, Xense, NeoteAI), exposing unified end-effector and joint-space state/action interfaces with multiple rotation parameterizations.

To align simulation with reality, the authors construct an agent-assisted real-to-sim pipeline. At the asset level, multi-view real images are reconstructed into simulation assets decomposed into functional parts; because TacEx renders physics-based tactile contact without rich visual textures, visual asset construction is decoupled from tactile simulation and linked through shared object geometry so RGB and touch remain consistent. At the task level, reference object placements, targets, and robot initial states instantiate executable sub-actions for trajectory collection. Scene diversification then varies backgrounds, workspace appearance, and surrounding context while holding task semantics fixed, broadening the simulated training distribution.

**2. Tactile Adaptation Study on Pretrained VLA: Disentangling Representation and Integration**

Because prior VTLA papers differ in sensors, backbones, and evaluation protocols, the true source of tactile gains has remained unclear. OpenViTac fixes the pretrained $\pi_{0.5}$ backbone and isolates two orthogonal design axes. Along the representation axis, it compares $\pi_{0.5}$'s native visual encoder SigLIP, the single-frame tactile encoder T3, and two temporally-aware tactile-specific encoders, Sparsh and AnyTouch2, testing the impact of tactile pretraining and short-horizon contact dynamics.

Along the integration axis, it benchmarks five representative pathways: (1) Token-Level Concatenation, prepending tactile tokens to the VLM input sequence; (2) Feature-Level Modulation via FiLM on intermediate visual features; (3) Action-Level Conditioning, bypassing the VLM to condition the action expert directly (as in N0-VTLA); (4) Tactile-Driven Expert, adding a dedicated tactile computation branch alongside the action expert (as in FTP-1); and (5) Tactile-Guided Refinement, injecting touch only at late action-generation stages (as in T-Rex). This controlled comparison directly establishes the advantage of early integration paired with temporally-aware tactile representations.

**3. OpenVTLA Policy: Minimalist Tactile Augmentation of a Pretrained VLA**

Guided by the design-space findings, OpenVTLA pairs the pretrained AnyTouch2 encoder with token-level concatenation. AnyTouch2 encodes bilateral fingertip tactile histories into compact tokens, which are projected to the VLM hidden dimension and prepended to the visual token sequence, leaving the original $\pi_{0.5}$ VLM backbone and flow-matching action pathway intact.

This design deliberately avoids introducing bespoke cross-modal fusion layers or separate tactile experts. Doing so prevents overfitting newly initialized parameters on limited visuo-tactile data while allowing touch to interact with vision and language across the full depth of the pretrained VLM, outperforming heavier expert-based and late-refinement architectures on property- and force-sensitive tasks.

**4. Sim-Real Co-Training: Cross-Domain Augmentation Without Explicit Alignment Losses**

To mitigate the cost of real-world teleoperation and improve visual robustness, the authors adopt a task-aware digital-cousin protocol that augments a fixed real demonstration set $\mathcal{D}_r$ with successful simulated demonstrations $\mathcal{D}_s$ collected under diversified scenes. Cross-domain alignment is restricted to robot embodiment, action/proprioceptive formats, coordinate frames, units, gripper conventions, control frequency, and approximate camera viewpoints—requiring neither paired trajectories nor explicit feature-alignment losses. Joint training simply mixes the two domains via an independent simulation sampling probability $\alpha$, transferring simulated visual diversity directly to real-world OpenVTLA and vision-only $\pi_{0.5}$ policies.

### Loss & Training
- **Co-training objective**: Mixed-domain training optimizes a weighted flow-matching behavior-cloning loss:

$$\mathcal{L}_{\mathrm{co}} = (1 - \alpha)\mathcal{L}_{\mathrm{BC}}(\mathcal{D}_{r}) + \alpha\mathcal{L}_{\mathrm{BC}}(\mathcal{D}_{s})$$

where $\mathcal{L}_{\mathrm{BC}}$ is the flow-matching behavior-cloning loss and $\alpha$ controls the simulation sampling probability independently of dataset size.
- **Single-task training and evaluation protocol**: A separate policy is trained per task. Simulation uses 100 episodes per task (300 for In-B v2), while real-world training samples 100 demonstrations per task (300 for In-B v2) from the 2,400-demo per-sensor pool. OpenVTLA, $\pi_{0.5}$, and FTP-1 are trained for 20k optimizer steps with a global batch size of 64, and every policy is evaluated at its final checkpoint without validation-based selection. Sim-real co-training fixes 100 real demos per task, adds 250 or 500 simulated demos, and evaluates 20 trials per condition.

## Key Experimental Results

### Main Results
The table below summarizes representative VLA, WAM, and VTLA policies across OpenViTac's 11 simulated tasks and 8 paired real-world tasks (unweighted task-level averages; note that while the paper's introduction cites 53.3%/48.5% for the strongest WAM baseline, we report the exact numbers from Tables 2 and 3).

| Family | Model | Sim PP (WC/HC/RC/RR/ECS) | Sim FA (GC) | Sim CR (GA/PD) | Sim PR (In-USB/B1/B2) | Sim Avg. (%) | Real Avg. (%) |
|--------|-------|--------------------------|-------------|----------------|-----------------------|--------------|---------------|
| VLA | $\pi_{0.5}$ | 53 / 60 / 64 / 52 / 48 | 39 | 87 / 99 | 14 / 9 / 9.3 | 48.6 | 41.0 |
| VLA | InternVLA-A1.5 | 53 / 76 / 65 / 77 / 47 | 53 | 79 / 98 | 3 / 6 / 9.3 | 51.5 | 43.1 |
| VLA | Lingbot-VLA-2 | 52 / 58 / 58 / 53 / 52 | 41 | 78 / 92 | 8 / 5 / 2.7 | 45.4 | 34.0 |
| VLA | Xiaomi-Robotics | 52 / 46 / 54 / 62 / 38 | 24 | 73 / 84 | 5 / 2 / 0 | 40.0 | 34.0 |
| WAM | FastWAM | 49 / 84 / 67 / 7 / 9 | 50 | 51 / 88 | 6 / 0 / 0 | 37.4 | 29.0 |
| VTLA | FTP-1 | 61 / 100 / 100 / 78 / 50 | 60 | 83 / 94 | 27 / 12 / 8.3 | 61.2 | 51.9 |
| VTLA | **OpenVTLA (Ours)** | **89 / 99 / 100 / 90 / 73** | **69** | **91 / 99** | **27 / 11 / 8.0** | **68.7** | **54.6** |

On the 8 real-world tasks, OpenVTLA achieves the highest or tied-highest success rate on RC (19/20), ECS (17/20), GC (19/20), GA (10/20), and In-USB (4/20), outperforming FTP-1 by 2.7 percentage points and the strongest VLA baseline (InternVLA-A1.5) by 11.5 points. Across 7 methods evaluated on all 8 shared tasks, sim-real correlation reaches Pearson $r = 0.967$ and MMRV $= 0.006$, with OpenVTLA and FTP-1 ranking first and second in both domains.

### Ablation Study
The first table consolidates tactile integration comparisons (Table 4), representation comparisons (Fig. 4), and controlled pretraining/temporal ablations (Appendix Tables S5–S6).

| Study | Config (Representation + Integration) | PP (%) | FA (%) | CR (%) | PR (%) | Avg. (%) | Note |
|-------|---------------------------------------|--------|--------|--------|--------|----------|------|
| Integration | **OpenVTLA (AnyTouch2 + (1) Concat)** | **90.2** | **69.0** | **95.0** | 15.3 | **68.7** | full model, best overall |
| Integration | $\pi_{0.5}^\dagger$ (Sparsh + (2) Modulation) | 82.2 | 49.0 | 73.0 | 5.0 | 56.5 | FiLM modulation, -12.2 pp |
| Integration | $\pi_{0.5}^\dagger$ (AnyTouch2 + (3) Action) | 70.8 | 43.0 | 62.0 | 4.7 | 48.6 | bypasses VLM, -20.1 pp |
| Integration | FTP-1 (T3 + (4) Expert) | 77.8 | 60.0 | 88.5 | **15.8** | 61.2 | dedicated tactile expert, -7.5 pp |
| Integration | $\pi_{0.5}^\dagger$ (AnyTouch2 + (5) Refine) | 63.0 | 51.0 | 81.0 | 8.7 | 50.4 | late refinement, -18.3 pp |
| Representation | Sparsh / SigLIP / T3 (+ (1) Concat) | — | — | — | — | 64.7 / 59.5 / 58.1 | all below AnyTouch2 (68.7%) |
| Pretraining | AnyTouch2 (Random Init.) | 78.5 | 34.0 | 82.0 | 10.2 | 56.5 | -12.2 pp overall; FA drops 35 pp |
| Temporal | AnyTouch2 (Repeated Current Frame) | 79.0 | 52.0 | 90.0 | 5.2 | 58.4 | -10.3 pp overall; PR & FA hit hard |

In sim-real co-training (Table 5, fixed 100 real demos per task, 20 trials per setting), adding 500 diversified simulated demonstrations improves real-world performance under both standard and perturbed lighting:

| Model | Extra Sim. Demos | Std. Lighting In-USB | Std. Lighting GA | Lighting Perturb. In-USB | Lighting Perturb. GA |
|-------|------------------|----------------------|------------------|--------------------------|----------------------|
| $\pi_{0.5}$ | 0 | 3/20 (15%) | 7/20 (35%) | 0/20 (0%) | 2/20 (10%) |
| $\pi_{0.5}$ | 250 | 5/20 (25%) | 9/20 (45%) | — | — |
| $\pi_{0.5}$ | 500 | 8/20 (40%) | 10/20 (50%) | 4/20 (20%) | 8/20 (40%) |
| OpenVTLA | 0 | 4/20 (20%) | 10/20 (50%) | 2/20 (10%) | 10/20 (50%) |
| OpenVTLA | 250 | 6/20 (30%) | 10/20 (50%) | — | — |
| OpenVTLA | 500 | **8/20 (40%)** | **12/20 (60%)** | **6/20 (30%)** | **12/20 (60%)** |

### Key Findings
- **Early VLM-level integration dominates late fusion**: With the same AnyTouch2 encoder, token-level concatenation at the VLM input (68.7%) outperforms action-level conditioning (48.6%) and late refinement (50.4%) by ~18–20 percentage points, showing that touch should participate in full cross-modal VLM reasoning rather than only patching downstream actions.
- **Both tactile pretraining and temporal context are critical**: Removing AnyTouch2 pretraining drops the average by 12.2 points, with fragility-aware grasping (FA) collapsing by 35.0 points; replacing tactile history with repeated current frames drops the average by 10.3 points, severely hurting property perception and precision insertion (PR drops from 15.3% to 5.2%).
- **Precision manipulation remains unsolved across all model families**: Even OpenVTLA achieves only 15.3% average success on PR in simulation (27% In-USB, 11% In-B v1, 8.0% In-B v2), indicating that optical touch plus standard behavior cloning is not yet sufficient for tight-tolerance insertion.
- **Touch and simulated diversity provide complementary robustness**: Under lighting perturbations, real-only $\pi_{0.5}$ collapses to 0% on In-USB and 10% on GA, whereas 500 simulated demos recover it to 20%/40%. OpenVTLA is far less sensitive—its GA success rate is completely unchanged by lighting perturbations (50% real-only, 60% co-trained)—while its slightly smaller average co-training gain (+15 pp vs +20 pp for $\pi_{0.5}$) points to residual sim-real differences in tactile signals.

## Highlights & Insights
- **A clean empirical recipe that beats architectural complexity**: Rather than inventing a heavy fusion module or dedicated tactile expert, the authors isolate representation and integration on a shared $\pi_{0.5}$ backbone and demonstrate that a pretrained temporally-aware encoder plus simple input token concatenation wins across the board. This minimalist recipe directly transfers to adapting pretrained VLAs to other physical modalities such as force/torque or audio.
- **Decoupled visual assets and physics-based tactile rendering**: By constructing realistic visual meshes independently from TacEx tactile simulation and binding them via shared geometry, OpenViTac resolves TacEx's lack of rich visual textures while preserving consistent RGB-tactile alignment and enabling flexible scene randomization.
- **High rank-order fidelity between simulation and reality**: Achieving Pearson $r = 0.967$ and MMRV $= 0.006$ across 7 policies on 8 shared tasks validates OpenViTac as a reliable, low-cost simulation proxy for comparative visuo-tactile policy evaluation even while tactile sim-to-real fidelity continues to mature.

## Limitations & Future Work
- **Residual tactile sim-to-real gap**: The authors acknowledge that tactile rendering, sensor modeling, and multimodal calibration still leave cross-domain discrepancies in contact signals, partially explaining why co-training yields slightly smaller gains for OpenVTLA (+15 pp) than for vision-only $\pi_{0.5}$ (+20 pp).
- **Single-task evaluation and rigid parallel-jaw scope**: All policies are trained and evaluated per task rather than as multi-task generalist policies or under cross-sensor zero-shot transfer; moreover, tasks focus on rigid objects and parallel-jaw grippers, omitting deformable manipulation, surface-interaction skills, long-horizon household tasks, and dexterous hands.
- **Low precision-insertion success and minor numerical mismatch in the paper**: Sub-millimeter insertion (PR) remains below 30% for every evaluated model, pointing toward closed-loop force control or RL post-training as necessary next steps; additionally, the introduction's reported strongest WAM baseline numbers (53.3% sim, 48.5% real) do not match FastWAM's entries in Tables 2 and 3 (37.4% sim, 29.0% real), so readers should rely on the main tables.

## Related Work & Insights
- **vs UniVTAC / NeoSim / Tabero**: Prior visuo-tactile benchmarks support only a single gripper and a single tactile sensor and lack task-matched real-world evaluations or scene diversification. OpenViTac expands hardware coverage to 2 grippers and 3 sensors with 8 paired real tasks and quantitative sim-real correlation ($r = 0.967$), though it does not yet cover deformable objects as in SoftVTBench.
- **vs FTP-1 / N0-VTLA / T-Rex**: FTP-1 adds a dedicated tactile expert, N0-VTLA conditions the action expert directly, and T-Rex refines actions at late generation stages. Under a controlled $\pi_{0.5}$ backbone, OpenViTac demonstrates that pairing a pretrained temporally-aware tactile encoder (AnyTouch2) with simple VLM-input token concatenation outperforms all three more complex integration schemes.
- **vs SIMPLER / Sim-and-Real Co-Training**: Extending SIMPLER's rank-consistency validation and digital-cousin co-training from vision-only policies to visuo-tactile manipulation, this work shows that simulated visual diversity and ambient-light-invariant tactile feedback reinforce each other under real-world visual disturbances.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Well-constructed sim-real aligned benchmark and a clean controlled study yielding a surprisingly effective minimalist VTLA recipe.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 11 sim and 8 real tasks, 11 models from three families, representation/integration/pretraining/temporal ablations, and lighting-perturbation co-training.
- Writing Quality: ⭐⭐⭐⭐☆ Clear structure and concise presentation, marred only by a minor numerical discrepancy between the introduction and Tables 2–3 for WAM baselines.
- Value: ⭐⭐⭐⭐⭐ Delivers both a high-consistency sim-real evaluation proxy and a directly reusable blueprint for adapting pretrained VLAs to tactile sensing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Reactive Real-Time Flow Policies via Asynchronous Distribution Alignment](reactive_real-time_flow_policies_via_asynchronous_distribution_alignment.md)
- [\[ICLR 2027\] The Low-Rank Structure of VLA Reinforcement Learning](the_low-rank_structure_of_vla_reinforcement_learning.md)
- [\[ICLR 2027\] TacForcing: Streaming Action Generation with Execution-Time Tactile Feedback](tacforcing_streaming_action_generation_with_execution-time_tactile_feedback.md)
- [\[ICLR 2026\] RobotArena ∞: Scalable Robot Benchmarking via Real-to-Sim Translation](../../ICLR2026/robotics/robotarena_infty_scalable_robot_benchmarking_via_real-to-sim_translation.md)
- [\[ICLR 2027\] Uncertainty Quantification for Flow-Based Generalist Robot Policies](uncertainty_quantification_for_flow-based_generalist_robot_policies.md)

</div>

<!-- RELATED:END -->
