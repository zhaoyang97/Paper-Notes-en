---
title: >-
  [Paper Note] Generative Scenario Rollouts for End-to-End Autonomous Driving
description: >-
  [NeurIPS 2026][Autonomous Driving][Scenario Rollout] A plug-and-play VLA driving framework unifying language-conditioned autoregressive scenario generation, temporal consistency loss, and multi-objective GRPO reinforcement learning for safe end-to-end planning.
tags:
  - Autonomous Driving
  - Autonomous Driving
  - Vision-Language-Action
  - Autoregressive Generation
  - Reinforcement Learning
date: 2026-10-27
content_hash: 1cff7c173ef83cf9
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/autonomous_driving/generative_scenario_rollouts_for_end-to-end_autonomous_driving/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/autonomous_driving/generative_scenario_rollouts_for_end-to-end_autonomous_driving/) for clean math rendering, diagrams, and cross-venue search.

# Generative Scenario Rollouts for End-to-End Autonomous Driving

**Conference**: NeurIPS 2026  
**arXiv**: [2601.11475](https://arxiv.org/abs/2601.11475)  
**OpenReview**: [https://openreview.net/forum?id=4CvrLyVNLO](https://openreview.net/forum?id=4CvrLyVNLO)  
**Code**: [https://github.com/qualcomm-ai-research/gero](https://github.com/qualcomm-ai-research/gero)  
**Area**: Autonomous Driving
**Keywords**: End-to-End Autonomous Driving, Vision-Language-Action, Scenario Rollout, Autoregressive Generation, Reinforcement Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/autonomous_driving/generative_scenario_rollouts_for_end-to-end_autonomous_driving/](https://en.papernotes.org/NeurIPS2026/autonomous_driving/generative_scenario_rollouts_for_end-to-end_autonomous_driving/)  

## TL;DR
GeRo is a plug-and-play Vision-Language-Action (VLA) framework that jointly unifies motion planning with language-grounded autoregressive scenario generation in a compact latent token space, utilizing temporal consistency regularization and multi-objective GRPO reinforcement learning to dramatically improve long-horizon planning robustness and language-action alignment.

## Background & Motivation
End-to-end autonomous driving systems are transitioning from conventional perception-planning pipelines toward Vision-Language-Action (VLA) models. By leveraging the world knowledge and commonsense reasoning of multimodal large language models (MLLMs), VLA systems hold great potential for navigating open-world environments, dense traffic negotiations, and safety-critical long-tail edge cases. However, existing VLA planners suffer from two fundamental bottlenecks. First, current approaches predominantly rely on imitation learning over single-step or short-horizon trajectory annotations, treating foundation models as passive trajectory decoders and severely under-utilizing their innate autoregressive generative capabilities for counterfactual reasoning and forward scenario simulation. Second, linguistic supervision in existing driving benchmarks is largely static, descriptive, and disconnected from procedural vehicle dynamics (e.g., describing static scene objects rather than unfolding multi-step maneuvers), frequently leading to severe language-action misalignment where verbalized intents contradict physical trajectory executions.

Achieving dependable autonomous driving requires an embodied agent to anticipate not only "what is occurring right now" but also "how the future environment and multi-agent interactions will unfold under procedural intent." Yet, addressing this challenge presents a core tension: high-dimensional pixel-level video generation models are computationally prohibitive for real-time onboard control and struggle with exact geometric precision, whereas unconstrained motion forecasting models lack semantic grounding and suffer from severe error accumulation and distributional drift over multi-step rollouts.

This paper tackles the issue by unifying scenario generation, motion forecasting, and trajectory planning within a compact, shared latent token space. **Core idea: propose GeRo, a plug-and-play generative scenario rollout framework that performs language-conditioned autoregressive rollouts over compact ego and agent latent tokens learned via joint pretraining, stabilizes multi-step generation with a dual temporal consistency loss, and optimizes driving safety and semantic alignment through on-policy GRPO reinforcement learning.**

## Method

### Overall Architecture
GeRo implements a two-stage paradigm that decouples representation binding from long-horizon rollout policy optimization. The framework accepts a temporal sequence of multi-view surrounding camera images, a high-level scenario description prompt, and interactive ego-action visual question-answering (VQA) queries. It outputs the future waypoints for the ego vehicle, multimodal trajectory forecasts for surrounding dynamic agents, and semantically coherent natural language explanations articulating ego driving rationale.

The architecture comprises two central stages: (1) Latent Token Pretraining, which learns a compact shared embedding space binding visual observations, ego/agent kinematics, and linguistic semantics through joint supervision of planning, motion forecasting, and language prediction heads; and (2) Language-Conditioned Scenario Rollout, which autoregressively generates future latent tokens for $T$ temporal steps. The rollout tokens are decoded into physical trajectories and procedural answers at each step, regularized via temporal consistency against reference distributions and optimized using on-policy Generalized Rollout Policy Optimization (GRPO) with safety and semantic rewards.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-View Images + Scenario Prompts + Ego-Action Queries"] --> B["Stage 1: Latent Token Pretraining<br/>Vision Encoding + MLLM Multimodal Representation Binding"]
    B --> C["Stage 2: Autoregressive Scenario Rollout<br/>Multi-Step Token Rollout with Trajectory and Text Decoding"]
    C --> D["Temporal Consistency Regularization<br/>Ground-Truth and Model-Based KL-Divergence Alignment"]
    C --> E["GRPO Reinforcement Feedback<br/>Collision Avoidance + TTC + Semantic Alignment Rewards"]
    D --> F["High-Fidelity Trajectories + Grounded Semantic Rationales"]
    E --> F
```

### Key Designs

**1. Compact Latent Token Space Pretraining: Bridging Dynamics and Linguistic Semantics**

To eliminate the prohibitive computational footprint of pixel-space video rollouts while preventing semantic detachment, GeRo pretrains the VLA model to encode ego vehicle kinematics and surrounding agent behaviors into compact latent tokens $z_t^e$ and $\{z_t^{(a_i)}\}$. The model is jointly supervised across three distinct tasks: a VAE planning head supervised by waypoint L1 regression and collision penalty for ego navigation; a motion prediction head supervised by multi-agent trajectory L1 loss and auxiliary 3D bounding box regression alongside Focal Loss for classification; and the language model supervised via causal cross-entropy on scene descriptions and driving Q&A. This multitask binding forces the latent tokens to capture both fine-grained geometric kinematics and high-level reasoning contexts, forming an expressive prior space that prevents degenerate rollout modes.

**2. Language-Conditioned Autoregressive Scenario Rollouts: Grounded Multi-Step Forecasting**

Building upon the pretrained latent space, GeRo reformulates long-horizon motion planning as an autoregressive generative process over latent tokens. For rollout step $\Delta \in [0, T-1]$, the generator consumes historical tokens, current visual context, scenario descriptions, and a step-specific ego-action query $q_{t,\Delta+1} \in \mathcal{Q}$ to predict the next-step tokens $\tilde{z}_{t+\Delta+1}$ and language response. The predicted latent tokens are immediately decoded by the VAE into future ego waypoints and by MLP heads into multi-agent motion paths, while recursively feeding back into the autoregressive loop. Because the rollout is sequentially conditioned on evolving procedural queries, the model explicitly simulates multi-stage maneuvers (such as waiting for oncoming traffic, yielding, and completing an overtake) with strict causal grounding.

**3. Dual Temporal Consistency Regularization: Mitigating Autoregressive Compounding Drift**

Autoregressive rollouts are inherently prone to compounding errors and catastrophic distribution shift over extended horizons. GeRo introduces a dual-regime temporal consistency loss $\mathcal{L}_{\text{roll}}$ to stabilize multi-step trajectory generation. When ground-truth trajectory annotations are accessible, rollouts are directly constrained via imitation learning targets. In the absence of annotations (or during unsupervised rollouts), GeRo employs the frozen pretrained VLA model over future frame sequences to derive reference target tokens $z_{t+\Delta}$, minimizing the Kullback-Leibler (KL) divergence between rollout predictions and the pretrained distribution:

$$\mathcal{L}_{\text{tc}}(\{\tilde{z}_{t+\Delta}\}) = \text{KL}\big(\{\tilde{z}_{t+\Delta}\}\,\|\,\{z_{t+\Delta}\}\big)$$

The total rollout objective aggregates temporal consistency, planning, and motion supervision over all $T$ rollout steps:

$$\mathcal{L}_{\text{roll}} = \sum_{\Delta=1}^{T} \Big[\mathcal{L}_{\text{tc}}(\{\tilde{z}_{t+\Delta}\}) + \mathcal{L}_{\text{plan}}(\{\tilde{\tau}_{t+\Delta}\}) + \mathcal{L}_{\text{mot}}(\{\tilde{\tau}_{t+\Delta}\})\Big]$$

This mechanism anchors rollout dynamics to physically plausible manifolds, dampening error accumulation.

**4. Multi-Objective GRPO Reinforcement Learning: Enforcing Safety and Intent Fidelity**

Because pure imitation learning remains vulnerable to covariate shift and cannot adequately reward safety margins in long-tail interactions, GeRo incorporates an on-policy post-training stage using Generalized Rollout Policy Optimization (GRPO). At each rollout step, GeRo computes a composite surrogate reward function penalizing collision rate $\text{Coll}(\cdot)$, penalizing reciprocal time-to-collision $\text{TTC}^{-1}(\cdot)$, and minimizing cross-entropy language misalignment $\mathcal{L}_{\text{VLA}}$:

$$\mathbf{R}_{t+\Delta} = -\text{Coll}(\{\tilde{\tau}_{t+\Delta}\}) - \text{TTC}^{-1}(\{\tilde{\tau}_{t+\Delta}\}) - \mathcal{L}_{\text{VLA}}(\tilde{q}_{t+\Delta})$$

By estimating advantage values $\mathbf{A}_{t+\Delta} = \mathbf{R}_{t+\Delta} - b_{t+\Delta}$ against baseline reward $b_{t+\Delta}$, GRPO updates policy parameters across the rollout horizon:

$$\mathcal{L}_{\text{GRPO}} = -\mathbb{E}\left[\sum_{\Delta=1}^{T}\mathbf{A}_{t+\Delta}\right]$$

This joint optimization aligns rollout policies with both physical obstacle clearance and faithful linguistic reasoning, eliminating hallucinations and hazardous aggressive maneuvers.

### Loss & Training
GeRo uses a two-stage training scheme:
1. **Stage 1 (Pretraining)**: Optimizes $\mathcal{L}_{\text{pre}} = \mathcal{L}_{\text{plan}} + \mathcal{L}_{\text{mot}} + \mathcal{L}_{\text{VLA}}$ for 24 epochs using 8 NVIDIA H100 GPUs.
2. **Stage 2 (Rollout Generation & RL)**: Jointly optimizes $\mathcal{L} = \mathcal{L}_{\text{roll}} + \mathcal{L}_{\text{GRPO}}$ for 24 epochs. The model is trained with AdamW, cosine annealing scheduling, an initial learning rate of $2 \times 10^{-4}$, and weight decay of 0.01. The rollout horizon is set to $T=8$ with uniform strides $r \in [1, 4]$, covering up to 32 future frames.

## Key Experimental Results

### Main Results
On the official Bench2Drive closed-loop benchmark (220 routes) and nuScenes open-loop planning benchmark, GeRo built upon Qwen2.5VL-3B and ORION backbones demonstrates substantial performance improvements:

| Method | Benchmark | Condition | Driving Score (DS) ↑ | Success Rate (SR %) ↑ | Avg. L2 Error (m) ↓ |
|---|---|---|---|---|---|
| UniAD-Base | Bench2Drive | NC | 45.81 | 16.36 | 0.73 |
| VAD-Base | Bench2Drive | NC | 42.35 | 15.00 | 0.91 |
| DriveTransformer-Large | Bench2Drive | NC | 63.46 | 35.01 | 0.62 |
| Qwen2.5VL (baseline) | Bench2Drive | NC | 63.90 | 31.60 | 0.87 |
| ORION (baseline) | Bench2Drive | NC | 77.74 | 54.62 | 0.68 |
| **GeRo (Qwen2.5VL)** (Ours) | Bench2Drive | NC | **79.60** (+15.7) | **57.80** (+26.2) | **0.60** (-0.27) |
| **GeRo (ORION)** (Ours) | Bench2Drive | NC | **81.90** (+4.16) | **60.10** (+5.48) | **0.57** (-0.11) |

In the Bench2Drive Multi-Ability evaluation, GeRo (Qwen2.5VL) elevates the mean ability score from 25.60% to 61.98% (+142% relative gain), with Emergency Braking jumping from 30.11% to 83.10% and Overtaking jumping from 28.91% to 72.81%.

### Ablation Study
A detailed ablation of GeRo built on Qwen2.5VL-3B on Bench2Drive confirms the impact of each core component:

| Config | Scene Desc & VQA Pretrain | Rollout Consistency $\mathcal{L}_{\text{tc}}$ | Rollout Traj Sup ($\mathcal{L}_{\text{plan}}+\mathcal{L}_{\text{mot}}$) | GRPO Safety (Coll+TTC) | GRPO Language ($\mathcal{L}_{\text{VLA}}$) | Driving Score (DS) | Success Rate (SR %) | Note |
|---|---|---|---|---|---|---|---|---|
| Baseline | ✗ | ✗ | ✗ | ✗ | ✗ | 58.2 | 27.4 | Pure trajectory pretraining |
| + Pretrain Lang Alignment | ✓ | ✗ | ✗ | ✗ | ✗ | 63.9 | 31.6 | Incorporates VQA semantic binding |
| + Self-Supervised Rollout | ✓ | ✓ | ✗ | ✗ | ✗ | 67.8 | 40.1 | KL divergence pseudo-label rollout |
| + Full Trajectory Rollout | ✓ | ✓ | ✓ | ✗ | ✗ | 74.4 | 50.4 | Ground-truth rollout supervision |
| + GRPO Safety Rewards | ✓ | ✓ | ✓ | ✓ | ✗ | 78.5 | 55.7 | Collision and TTC penalty |
| **Full GeRo** | ✓ | ✓ | ✓ | ✓ | ✓ | **79.6** | **57.8** | Full model: physical safety + language alignment |

### Key Findings
- **Generative rollouts unlock hidden VLA potential**: Comparing the baseline VLA (63.9 DS) to model-based self-supervised rollout alone (+3.9 DS, +8.5% SR) shows that autoregressive forward simulation over latent tokens provides crucial long-horizon predictive capability even without ground-truth labels.
- **RL feedback addresses imitation failure modes**: Adding GRPO safety rewards boosts DS by +4.1 and SR by +5.3%, while integrating ego-action Q&A rewards yields an additional +1.1 DS and +2.1% SR, resolving semantic misalignment in complex multi-step maneuvers.
- **Superior zero-shot sim-to-real transfer**: On the nuScenes validation split evaluated zero-shot (trained exclusively on Bench2Drive/CARLA), GeRo (Qwen) cuts L2 trajectory error from 0.96m to 0.45m (-53.1%) and slashes collision rate from 0.60 to 0.25 (-58.3%), verifying that scenario-grounded rollouts resist simulator overfitting.

## Highlights & Insights
- **Plug-and-play generative rollout framework**: Integrates autoregressive multi-step scenario forecasting directly into modern VLA planners without costly pixel-space rendering, preserving fast inference while acquiring world-model foresight.
- **Ego-action Q&A driven procedural alignment**: Employs sequential language queries during rollouts to guide behavioral unfolding, directly translating semantic intent into physical waypoint execution and resolving the classic "speak one thing, do another" dilemma.
- **Dually-regularized rollout stability**: Couples teacher-student KL divergence regularization with multi-objective GRPO policy optimization, simultaneously stabilizing long-horizon rollouts against error drift and overcoming imitation learning distribution shift.

## Limitations & Future Work
- **Computational overhead during multi-step rollout**: Unrolling 8 autoregressive steps during test-time inference introduces additional computational burden for onboard embedded compute platforms; dynamic adaptive rollout horizon triggering should be explored.
- **Spatial geometric sensitivity**: The latent token abstraction relies on sequence attention, which may occasionally under-represent fine-grained 3D ground elevations or subtle road boundary cues compared to dense vectorized maps.
- **Simplified multi-agent game dynamics**: Surrounding traffic participants are forecasted as conditional prediction targets without explicitly simulating non-stationary reactive game-theoretic counter-responses from human drivers to ego actions.

## Related Work & Insights
- **vs UniAD / VAD**: Conventional end-to-end planners rely on vectorized tokens or modular transformer query passing, lacking commonsense world reasoning and failing in ambiguous edge cases; GeRo leverages multimodal LLMs and autoregressive generative rollouts to empower the planner with causal long-horizon reasoning.
- **vs ORION / SimLingo**: Existing driving VLMs typically perform single-shot imitation learning, neglecting the generative rollout power of foundation models; GeRo unifies token-level scenario generation, procedural Q&A guidance, and GRPO reinforcement learning to ensure closed-loop safety.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant integration of language-grounded autoregressive scenario generation and VLA motion planning in compact latent space.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation covering closed-loop Bench2Drive, open-loop nuScenes, zero-shot transfer, and exhaustive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology formulation, transparent mathematical derivation, and intuitive design philosophy.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational blueprint for bridging generative world models and safety-critical embodied control in autonomous driving.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MAPLE: Latent Multi-Agent Play for End-to-End Autonomous Driving](https://en.papernotes.org/NeurIPS2026/autonomous_driving/maple_latent_multi-agent_play_for_end-to-end_autonomous_driving/)
- [\[ECCV 2026\] LMGenDrive: Bridging Multimodal Understanding and Generative World Modeling for End-to-End Driving](https://en.papernotes.org/ECCV2026/autonomous_driving/lmgendrive_bridging_multimodal_understanding_and_generative_world_modeling_for_e/)
- [\[ECCV 2026\] PriorEye: Geospatial Visual Priors for End-to-End Autonomous Driving](https://en.papernotes.org/ECCV2026/autonomous_driving/prioreye_geospatial_visual_priors_for_end-to-end_autonomous_driving/)
- [\[ECCV 2026\] HAD: Combining Hierarchical Diffusion with Metric-Decoupled RL for End-to-End Driving](https://en.papernotes.org/ECCV2026/autonomous_driving/had_combining_hierarchical_diffusion_with_metric-decoupled_rl_for_end-to-end_dri/)
- [\[CVPR 2026\] DriveMoE: Mixture-of-Experts for Vision-Language-Action Model in End-to-End Autonomous Driving](../../CVPR2026/autonomous_driving/drivemoe_mixture-of-experts_for_vision-language-action_model_in_end-to-end_auton.md)

</div>

<!-- RELATED:END -->
