---
title: >-
  [Paper Note] Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence
description: >-
  [ICLR 2027][Robotics & Embodied AI][Embodied VLM] Capek 0.5 organizes embodied post-training into four execution-centric specialists trained via GRPO and consolidates them with TIES plus routed MOPD, improving 28/34 (35B-A3B) and 30/34 (2B) benchmarks and boosting closed-loop robot execution.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Embodied Intelligence
  - Vision-Language Model
  - Model Consolidation
date: 2026-12-19
content_hash: f36d9ff1563b4724
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence/) for clean math rendering, diagrams, and cross-venue search.

# Capek 0.5: An Execution-Centric Vision-Language Model for Embodied Intelligence

**Conference**: ICLR 2027  
**arXiv**: [2608.06756](https://arxiv.org/abs/2608.06756)  
**OpenReview**: [https://openreview.net/forum?id=D2YgKYmfm4](https://openreview.net/forum?id=D2YgKYmfm4)  
**Area**: Robotics  
**Keywords**: Embodied Intelligence, Vision-Language Model, Execution-Centric Taxonomy, Reinforcement Learning, Model Merging & Distillation  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence/](https://en.papernotes.org/ICLR2027/robotics/capek_05_an_execution-centric_vision-language_model_for_embodied_intelligence/)  

## TL;DR
Capek 0.5 introduces an execution-centric embodied vision-language model family that first trains four same-origin capability specialists (Spatial Reasoning, Temporal Understanding, Action Guidance, and State Verification) via GRPO with verifiable rewards and then consolidates them into a single autoregressive checkpoint using TIES weight merging followed by routed Multi-Teacher On-Policy Distillation (MOPD), improving 28/34 (35B-A3B) and 30/34 (2B) matched benchmarks while transferring to closed-loop EmbodiedBench and VIGIL execution.

## Background & Motivation
Vision-language models (VLMs) are increasingly deployed as the reasoning core of embodied agents, supplying semantic planning, visual reasoning, and language-grounded interfaces for robot control. Recent embodied VLMs—such as RoboPoint, RoboBrain, RynnBrain, Embodied-R1.5, and HY-Embodied-VLM-1.0—have expanded into affordance grounding, trajectory prediction, and temporal understanding. Yet physical robot execution is inherently iterative and closed-loop: every action alters scene geometry and physical states, continually renewing what the agent must perceive, reason over, and verify before deciding the next move.

Most existing post-training pipelines organize training around isolated tasks, datasets, or benchmark objectives, creating two structural bottlenecks. First, even when heterogeneous data are pooled into a single training run, their supervision signals, output formats (discrete choices, time spans, normalized points/boxes/ordered trajectories, and physical predicates or progress JSON), and reward geometries conflict sharply—inviting optimization interference and making it hard to audit which capabilities were actually learned or retained. Second, while public benchmarks thoroughly test spatial, temporal, and grounding skills, they rarely evaluate whether an agent can verify post-action physical states and estimate task progress toward completion.

To address both gaps, the authors decouple capability acquisition from capability consolidation and organize data, rewards, and evaluation around functional roles in the execution loop. **Core idea: define an execution-centric taxonomy of four capability families (Spatial Reasoning, Temporal Understanding, Action Guidance, and State Verification), train four same-origin specialists independently from a shared Qwen backbone using verifiable-reward GRPO, and consolidate them into one inference-time checkpoint via TIES weight-space initialization followed by routed Multi-Teacher On-Policy Distillation (MOPD).**

## Method

### Overall Architecture
Capek 0.5 is instantiated at two capacity scales on top of Qwen vision-language backbones: the primary MoE track Capek 0.5-35B-A3B (initialized from Qwen3.6-35B-A3B, activating ~3B parameters per token) and a compact dense track Capek 0.5-2B (initialized from Qwen3.5-2B). All tasks share a unified autoregressive text interface without task-specific decoding heads: points, bounding boxes, and ordered trajectories are emitted in normalized $[0,1000]^2$ image coordinates, temporal intervals as start–end timestamps, and state judgments as canonical labels or structured JSON fields.

Post-training proceeds in two decoupled stages. First, capability-aligned supervision is constructed for each of the four families, and four specialists are independently post-trained via GRPO from the exact same backbone checkpoint. Second, the four specialist task vectors are merged via TIES to initialize a unified student, which is then refined via routed MOPD using the four frozen specialists as teachers on student-generated prefixes. Specialist routing exists only during consolidation; deployment runs a single standard autoregressive checkpoint.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Shared Qwen Backbone<br/>35B-A3B / 2B"] --> B["Execution-Centric Taxonomy & Data<br/>Spatial / Temporal / Guidance / State"]
    B --> C["Same-Origin Specialist GRPO<br/>Verifiable Rewards + Rollout Filtering"]
    C --> D["TIES Weight-Space Initialization<br/>Trim 80% Low-Magnitude Vectors + Sign Election"]
    C -->|Frozen 4 Specialist Teachers| E["Routed Multi-Teacher On-Policy Distillation<br/>Per-Sample Teacher Routing + Reverse-KL Advantage"]
    D --> E
    E --> F["Unified Autoregressive Model Capek 0.5<br/>Single Checkpoint / Closed-Loop Execution"]
```

### Key Designs

**1. Execution-Centric Taxonomy & Data: Organizing Heterogeneous Supervision by Closed-Loop Role**

Rather than partitioning training by source dataset, Capek 0.5 groups recurring embodied information needs into four functional families, assigning one specialist per family while accommodating complementary output formats within each branch. Spatial Reasoning integrates SenseNova-SI-8M, VSI-590K, MindCube, and EmbSpatial-SFT to cover relative direction, metric depth/size estimation, cross-view correspondence, and scene reasoning. Temporal Understanding unifies closed-form video reasoning (CLEVRER, NExT-QA, PerceptionTest, STAR, LLaVA-Video, LongVideoReason), temporal and spatiotemporal grounding (Charades, DiDeMo, HiREST, QuerYD, LLaVA-ST), and open-domain robot/egocentric video understanding (ShareGPT4Video, VideoEspresso, Cosmos-Reason1 variants). Action Guidance maps referring grounding, pointing, affordance localization (including explicit negative abstention cases), and ordered manipulation/navigation waypoints from PixMo, RoboPoint, DROID, AgiBot World, RoboMIND 2.0, ShareRobot, and related corpora into a shared $[0,1000]^2$ coordinate system.

To close the missing verification loop, State Verification is built from BEHAVIOR-1K household manipulation trajectories anchored at primitive, skill, and task checkpoints across two execution-aligned levels. Physical-State Verification (PSV) supplies minimal local visual evidence (a keyframe or short transition clip) to check object states and relations such as open/closed, powered on/off, grasp, containment, and support. Progress-Value Estimation (PVE) supplies only the causal observation prefix up to the current checkpoint—strictly hiding future observations—to predict task progress and, when annotated, the immediate next action. Progress uses two explicitly separated label spaces: fraction of satisfied BDDL goal conditions and fraction of completed primitive child skills (including navigation). All records are deduplicated at the logical-sample level and preserve original dataset splits to prevent leakage.

**2. Same-Origin Specialist GRPO: Decoupling Heterogeneous Reward Geometries**

Because the four capability families have sharply different parsers and reward geometries, joint RL from scratch suffers from cross-task interference. Capek 0.5 trains all four specialists independently from the same backbone checkpoint using Group Relative Policy Optimization (GRPO), preserving architecture and tokenizer compatibility for later merging. For each prompt, the rollout policy samples $G=8$ responses, normalizes rewards within the group into a response-level advantage without a learned value network, and applies a token-level clipped policy objective. Prompts with zero within-group reward variance yield zero advantage, so uniformly high-reward prompts are downsampled while uniformly low-reward prompts are audited for ambiguity, insufficient visual evidence, or parser errors.

Every specialist shares a unified reward template combining binary format validity and task accuracy, $R(\hat{y}, y^\star) = \lambda_{\mathrm{fmt}} R_{\mathrm{fmt}}(\hat{y}) + \lambda_{\mathrm{acc}} R_{\mathrm{acc}}(\hat{y}, y^\star)$, paired with capability-specific verifiable scorers. Temporal localization uses temporal IoU ($R_{\mathrm{tIoU}}$), and spatiotemporal grounding averages temporal IoU with frame-level mean box IoU. Ordered trajectories are normalized to $[0,1]^2$, resampled to five uniformly spaced arc-length waypoints, and scored via an exponential kernel over the order-preserving discrete Fréchet distance (DFD):

$$R_{\mathrm{traj}}(\bar{P}, \bar{Q}) = \exp\!\left(-10 \cdot D_{\mathrm{DFD}}(\bar{P}, \bar{Q})\right)$$

For State Verification, PSV rewards normalized exact match, whereas PVE scores progress $\hat{p} \in [0,100]$ with a 25-percentage-point truncated proximity reward $r_{\mathrm{value}} = \max(0, 1 - |\hat{p} - p|/25)$ and combines it with next-action agreement and JSON validity as $R_{\mathrm{prog+act}} = 0.5 r_{\mathrm{value}} + 0.4 r_{\mathrm{action}} + 0.1 r_{\mathrm{fmt}}$ when next-action targets exist.

**3. TIES Weight-Space Initialization: Conflict-Aware Parameter Merging Before Distillation**

Distilling directly from the raw backbone often struggles to preserve all four specialists uniformly—especially on temporal and spatial benchmarks. Because all four specialists share the same origin $\theta_0$, their task vectors $\Delta_e = \theta_e - \theta_0$ live in aligned parameter coordinates. Capek 0.5 first constructs a unified student initialization via TIES merging: it trims the lowest-magnitude $\tau = 80\%$ entries in each specialist task vector, elects a coordinate-wise consensus sign across the four experts, and averages only sign-consistent updates with scale $\lambda = 1.0$ back onto $\theta_0$. At negligible compute cost, this step injects complementary spatial and temporal parameter updates into the student before policy-space distillation begins.

**4. Routed Multi-Teacher On-Policy Distillation: Aligning Student Rollouts to Responsible Experts**

Weight merging alone still allows fine-grained regressions on tasks such as multi-view spatial reasoning (MindCube) and task progress prediction (StateBench-T). Starting from $\theta_{\mathrm{TIES}}$, Capek 0.5 runs routed MOPD: for each input $x$, the student policy $\pi_\theta$ generates an on-policy response $y$, and the sample is routed to its responsible frozen specialist teacher $q_r$, which supervises every student-generated prefix $h_t = (x, y_{<t})$ by minimizing token-level reverse KL divergence. Rather than computing full-vocabulary KL, training optimizes a sampled surrogate using a clipped per-token distillation advantage:

$$\hat{A}_t^{\mathrm{MOPD}} = \operatorname{clip}\!\left(\operatorname{sg}\!\left[\log \frac{q_r(y_t \mid h_t)}{\pi_\theta(y_t \mid h_t)}\right], -\epsilon_{\max}, \epsilon_{\max}\right)$$

Optimizing this advantage with a token-mean policy-gradient update corrects exposure bias on the student's own trajectories while querying only one matched teacher per sample, preventing format blending across incompatible output contracts.

### Loss & Training
Training runs on verl and Megatron-LM with vLLM rollouts in bfloat16. On the 35B-A3B track, specialist GRPO uses learning rate $1\times 10^{-6}$, 8 rollouts per prompt, and TP2/EP8 parallelism; Spatial and Guidance (affordance) use global batch size 128 and KL coefficient 0.01, whereas Temporal and Guidance (trajectory) use global batch size 64 (with KL disabled and max response length extended to 8,192 for trajectory, versus 5,120 for other branches). Routed MOPD initializes from the TIES checkpoint and runs for 1 epoch with global batch size 240, learning rate $1\times 10^{-6}$, 2 student rollouts per prompt, and max prompt/response lengths of 10,240/5,120 on 12 actor GPUs (TP2/EP4). Evaluation uses the DeepInsight harness (128K context, up to 64 video frames, temperature 0.7, top-p 0.95, top-k 20, thinking enabled).

## Key Experimental Results

### Main Results
All public benchmarks and the newly introduced Capek-StateBench are rerun under the unified DeepInsight protocol (no numbers copied from external reports). On the primary 35B-A3B track, Capek 0.5 improves 28 of 34 matched rows over Qwen3.6-35B-A3B (10/10 Action Guidance, 5/5 Temporal Understanding, 2/2 State Verification, 6/9 Spatial Reasoning, and 5/8 General controls); on the 2B track, Capek 0.5-2B improves 30 of 34 matched rows over Qwen3.5-2B. Representative 35B-A3B results against comparable active-compute baselines are summarized below:

| Capability | Benchmark (Metric) | Qwen3.6-35B-A3B | Capek 0.5-35B-A3B | RynnBrain-30B-A3B | Embodied-R1.5-8B | RynnBrain1.1-9B | HY-Embodied1.0-30B-A3B |
|---|---|---|---|---|---|---|---|
| Spatial | VSI-Bench (%) | 60.83 | 70.69 (+9.86) | 75.30 | 64.78 | **75.73** | 59.47 |
| Spatial | MindCube (%) | 58.67 | 69.90 (+11.23) | 61.62 | 32.76 | **79.24** | 64.67 |
| Spatial | RoboSpatial-Home (%) | 63.46 | **72.80** (+9.34) | 63.95 | 63.75 | 59.67 | 65.98 |
| Guidance | PointBench (%) | 76.66 | **81.22** (+4.56) | 53.91 | 61.72 | 53.63 | 69.33 |
| Guidance | PixMoPointsEval (F1 %) | 62.42 | **74.06** (+11.64) | 63.29 | 65.96 | 61.25 | 57.94 |
| Guidance | Where2Place (%) | 57.61 | 73.52 (+15.91) | 66.51 | 73.15 | **74.63** | 60.74 |
| Guidance | NaviTrace (Norm. Score) | 30.87 | **42.80** (+11.93) | -25.27 | -25.77 | -12.39 | -36.42 |
| Guidance | VABench-trace (RMSE ↓) | 139.28 | 108.15 (-31.13) | 173.44 | **85.57** | 177.42 | 132.40 |
| Guidance | ShareRobot-Traj. (DFD ↓) | 0.3518 | 0.2390 (-0.1128) | 0.3061 | 0.3052 | 0.2757 | **0.2317** |
| Temporal | EgoTempo (%) | 38.20 | **44.60** (+6.40) | 30.00 | 32.60 | 32.40 | 19.20 |
| Temporal | Video-MME (%) | 71.33 | **74.19** (+2.86) | 66.67 | 65.44 | 68.30 | 62.81 |
| Temporal | QVHighlights-TimeLens (mIoU) | 54.82 | **58.26** (+3.44) | 39.37 | 47.53 | 31.22 | 35.07 |
| State | Capek-StateBench-P (%) | 65.80 | **76.80** (+11.00) | 73.40 | 60.60 | 61.20 | 55.80 |
| State | Capek-StateBench-T (Joint) | 43.76 | **46.21** (+2.45) | 33.39 | 32.06 | 37.52 | 37.38 |
| General | MMMU / MMLU-Pro (%) | 74.86 / 84.39 | **76.19** / **84.77** | 57.62 / 60.06 | 54.95 / 59.98 | 58.86 / 79.23 | 69.14 / 77.19 |

On strictly held-out closed-loop embodied benchmarks—EmbodiedBench (EB-HAB and EB-ALF, 300 episodes each) and VIGIL (1,000 episodes separating world completion $W$ from benchmark success $B$ with correct terminal reporting)—Capek 0.5-35B-A3B delivers consistent transfer gains over its backbone:

| Environment | Metric | Qwen3.6-35B-A3B | Capek 0.5-35B-A3B | RynnBrain1.1-9B | RoboBrain2.0-32B | Embodied-R1.5 |
|---|---|---|---|---|---|---|
| EmbodiedBench EB-HAB | Avg / Long SR (%) | 46.0 / 28.0 | **63.0** / **54.0** | 44.7 / 22.0 | 38.3 / 22.0 | 21.7 / 16.0 |
| EmbodiedBench EB-ALF | Avg / Long SR (%) | 50.7 / 56.0 | **55.3** / **62.0** | 35.3 / 38.0 | 25.0 / 12.0 | 14.7 / 6.0 |
| VIGIL (1,000 episodes) | Score / $W$ / $B$ (%) | 30.2 / 37.4 / 28.8 | 36.4 / **38.6** / 32.2 | 29.1 / 34.3 / 23.4 | **38.1** / 36.2 / **34.3** | 31.7 / 33.4 / 31.7 |

### Ablation Study
Controlled consolidation ablation on the 35B-A3B track compares the shared backbone, each matching specialist expert, data-mixing RL (Mix-RL), TIES-only, MOPD-only, and TIES+MOPD under identical prompts, parsers, and scorers:

| Capability | Signature Benchmark | Shared Start | Matching Expert | Mix-RL | TIES | MOPD | TIES+MOPD |
|---|---|---|---|---|---|---|---|
| Spatial | MindCube (%) | 58.67 | 71.52 | 60.38 | 58.38 | 68.48 | **69.90** |
| Spatial | VSI-Bench (%) | 60.83 | 70.99 | 65.05 | **71.02** | 69.54 | 70.69 |
| Temporal | EgoTempo (%) | 38.20 | 50.80 | 42.80 | **49.40** | 43.20 | 44.60 |
| Temporal | LongVideoBench (%) | 60.48 | 65.31 | 63.31 | **65.14** | 64.48 | 64.89 |
| Guidance | VABench-point (%) | 54.71 | 59.00 | 58.33 | 57.67 | **59.78** | 59.33 |
| Guidance | VABench-trace (RMSE ↓) | 139.28 | 100.43 | 121.80 | 117.49 | 108.83 | **108.15** |
| State | StateBench-P (%) | 65.80 | 80.00 | 70.40 | 68.00 | 75.80 | **76.80** |
| State | StateBench-T (Joint) | 43.76 | 47.88 | **48.23** | 43.55 | 45.52 | 46.21 |

### Key Findings
- **Decoupled specialization + consolidation outperforms Mix-RL**: Although Mix-RL beats the shared backbone on all eight probes, it retains only a small fraction of specialist gains on most rows (e.g., MindCube rises only from 58.67 to 60.38 versus 71.52 for the specialist), confirming cross-objective interference under naive joint RL.
- **TIES and MOPD exhibit complementary retention profiles**: TIES-only best preserves spatial and temporal experts (leading consolidated runs on VSI-Bench at 71.02 and EgoTempo at 49.40) but regresses slightly below the backbone on MindCube and StateBench-T; MOPD-only excels on action guidance and physical-state verification but loses more temporal performance. Combining them in TIES+MOPD achieves the best consolidated score on 3 rows and second-best on the remaining 5, outperforming MOPD-only on 7 of 8 probes.
- **Strong scaling to 2B and closed-loop compositionality**: The 2B dense model exhibits even larger execution-facing jumps (VABench-point +28.87, NaviTrace +54.67, VABench-trace RMSE -94.84 pixels). In held-out closed-loop simulation, 35B-A3B improves EB-HAB long-horizon SR by +26.0 points and VIGIL pixel grounding ($B$: 52.8% → 72.8%) and approach-and-interact ($B$: 18.4% → 28.8%), though LiveCodeBench v6 dips modestly from 77.31% to 72.91%.

## Highlights & Insights
- **Auditable specialist-to-unified engineering loop**: Training four same-origin specialists establishes an explicit upper bound for every capability family, allowing practitioners to quantify exact consolidation losses instead of tuning opaque multi-task data mixtures.
- **Causal-prefix state verification and dual progress semantics**: Constructing physical-state checks from local transition windows and progress/next-action readouts from strictly causal prefixes—backed by Capek-StateBench—addresses the long-neglected "verify and know when to stop" stage of embodied execution.
- **Generalizable recipe for heterogeneous post-training**: The sequence of same-origin verifiable GRPO → TIES parameter initialization → single-epoch routed on-policy reverse-KL distillation requires no robotics-specific heads and transfers cleanly to other multi-capability LLM/VLM post-training settings such as coding, math, and multimodal tool use.

## Limitations & Future Work
- **Simulation-only closed-loop evaluation and no tool orchestration yet**: All interactive evaluations run in Habitat, ALFRED, and AI2-THOR/ProcTHOR; physical-robot deployment and agentic orchestration over perception tools, executable code, and low-level skill APIs remain future work.
- **Narrow state-verification data source and residual consolidation loss**: All State Verification training data originate from BEHAVIOR-1K household simulations, leaving outdoor or industrial generalization untested. Moreover, consolidation still incurs measurable drops relative to standalone experts on EgoTempo (50.80 → 44.60) and VABench-trace (100.43 → 108.15), alongside minor regressions against the backbone on OmniSpatial, All-Angles-Bench, ERQA, and LiveCodeBench v6.
- **Persistent bottlenecks in closed-loop distance estimation and multi-step composition**: On VIGIL, Capek 0.5-35B-A3B still trails RoboBrain2.0-32B in overall Score (36.4 vs. 38.1) and benchmark success $B$ (32.2% vs. 34.3%), with low absolute success on distance approach (19.2%) and complex compositional families (SI, SM, CR all below 8%), motivating closed-loop environment feedback or multi-turn recovery training.

## Related Work & Insights
- **vs RynnBrain / RoboBrain 2.0 & 2.5**: Prior embodied foundation models also target spatial, affordance, and trajectory tasks, yet often suffer severe regressions on general multimodal and language benchmarks (e.g., MMMU and MMLU-Pro) and under-cover state verification. Capek 0.5 preserves broad general competence while strengthening all four execution capabilities, though RynnBrain1.1-9B still leads on select spatial benchmarks (VSI-Bench, MindCube) and RoboBrain2.0-32B edges ahead on VIGIL Score.
- **vs Mix-RL and pure weight merging (TIES / Task Arithmetic)**: Mix-RL avoids multi-stage orchestration but leaves substantial specialist headroom on the table, while pure TIES merging is training-free yet suffers targeted regressions. Capek 0.5 demonstrates that using TIES to warm-start single-epoch routed MOPD captures the complementary strengths of both parameter-space and policy-space consolidation.

## Rating
- Novelty: ⭐⭐⭐⭐ Introduces a clean execution-centric capability taxonomy, the Capek-StateBench suite, and a disciplined GRPO → TIES → routed MOPD consolidation recipe.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 35B-A3B and 2B tracks, 34 unified-protocol benchmarks, an 8-probe controlled consolidation ablation, and two held-out closed-loop simulators.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured and transparent, detailing data curation, reward formulas, training hyperparameters, evaluation prompts, and qualitative rollout analyses.
- Value: ⭐⭐⭐⭐⭐ Offers a practical, auditable blueprint for unifying heterogeneous embodied capabilities without sacrificing general VLM competence.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] TacForcing: Streaming Action Generation with Execution-Time Tactile Feedback](tacforcing_streaming_action_generation_with_execution-time_tactile_feedback.md)
- [\[ICLR 2027\] ROMA: LLM System for Real-World Object-Centric Multi-Sensory Active Perception](roma_llm_system_for_real-world_object-centric_multi-sensory_active_perception.md)
- [\[ICLR 2027\] Commanding Humanoid by Free-form Language: A Large Language-Action Model with Unified Motion Vocabulary](commanding_humanoid_by_free-form_language_a_large_language-action_model_with_uni.md)
- [\[ICLR 2027\] Revisiting Open-Loop Execution in Robotics: Toward Reactive, Higher-Performing Policies](revisiting_open-loop_execution_in_robotics_toward_reactive_higher-performing_pol.md)
- [\[ICLR 2027\] SimpleVLN: Towards Simple and Frontier Vision-Language Navigation](simplevln_towards_simple_and_frontier_vision-language_navigation.md)

</div>

<!-- RELATED:END -->
