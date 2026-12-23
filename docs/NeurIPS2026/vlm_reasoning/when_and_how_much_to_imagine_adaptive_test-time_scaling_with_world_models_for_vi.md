---
title: >-
  [Paper Note] When and How Much to Imagine: Adaptive Test-Time Scaling with World Models for Visual Spatial Reasoning
description: >-
  [NeurIPS 2026][VLM Reasoning][visual spatial reasoning] Addressing the computational waste and misleading hallucination noise caused by always-on visual world model exploration in multimodal spatial reasoning, this paper proposes AVIC, an adaptive test-time scaling framework, and its RL-trained counterpart AVIC-R, which selectively decides when and how much to imagine based on visual evidence sufficiency, matching or outperforming always-on baselines and proprietary models wi…
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "visual spatial reasoning"
  - "world models"
  - "test-time scaling"
  - "adaptive gating"
  - "GRPO"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi/) for clean math rendering, diagrams, and cross-venue search.

# When and How Much to Imagine: Adaptive Test-Time Scaling with World Models for Visual Spatial Reasoning

**Conference**: NeurIPS 2026  
**arXiv**: [2602.08236](https://arxiv.org/abs/2602.08236)  
**Paper**: [https://arxiv.org/abs/2602.08236](https://arxiv.org/abs/2602.08236)  
**Code**: [https://adaptive-visual-tts.github.io](https://adaptive-visual-tts.github.io)  
**Area**: VLM Reasoning  
**Keywords**: visual spatial reasoning, world models, test-time scaling, adaptive gating, GRPO  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_reasoning/when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi/](https://en.papernotes.org/NeurIPS2026/vlm_reasoning/when_and_how_much_to_imagine_adaptive_test-time_scaling_with_world_models_for_vi/)  

## TL;DR
Addressing the computational waste and misleading hallucination noise caused by always-on visual world model exploration in multimodal spatial reasoning, this paper proposes AVIC, an adaptive test-time scaling framework, and its RL-trained counterpart AVIC-R, which selectively decides when and how much to imagine based on visual evidence sufficiency, matching or outperforming always-on baselines and proprietary models with substantially fewer world model calls and token overhead.

## Background & Motivation
Multimodal Large Language Models (MLLMs) have made tremendous strides across general visual perception and cross-modal comprehension, yet visual spatial reasoning remains a persistent Achilles' heel. When questions hinge on unseen vantage points, occluded objects, or geometric scene transformations induced by counterfactual physical actions, static 2D snapshot observations inherently lack sufficient deterministic evidence. In contrast, humans naturally resolve such spatial ambiguities via mental simulation—mentally projecting how a physical environment would evolve under alternative viewpoints or movements. Inspired by this cognitive mechanism, recent efforts have augmented MLLMs with action-conditioned visual world models to synthesize novel perspectives at inference time, achieving test-time computation scaling (TTS).

However, existing frameworks almost ubiquitously operate under an "always-on" and exhaustive paradigm, triggering the world model uniformly on every query and generating a fixed number of prospective views via beam search. Systematic empirical diagnosis reveals that this indiscriminate imagination is fundamentally flawed: on real-world spatial benchmarks like SAT-Real, over 54% of instances can be answered accurately using the original static observation alone without any world model invocation, while genuine performance gains occur in only 14% of cases. Excessive or unnecessary imagination not only incurs tens of times higher latency and token budgets, but also frequently introduces rendering artifacts, geometric distortions, or task-critical object omissions that mislead downstream reasoning and degrade final accuracy below that of the baseline.

To resolve this critical duality between "when to imagine" and "how much visual evidence is needed", this work conceptualizes test-time visual imagination as a controllable, scarce cognitive resource that requires adaptive allocation. **Core Idea: Introduce AVIC, an adaptive test-time imagination control framework that explicitly gauges visual evidence sufficiency to gate world model calls and plan dynamic-length action trajectories evaluated via a trajectory-level verifier; further introduce AVIC-R to train the gating policy end-to-end using GRPO with an asymmetric penalty structure without requiring ground-truth trajectory annotations.**

## Method

### Overall Architecture
The overall inference pipeline of AVIC comprises three core phases: first, an explicit Policy Model evaluates the sufficiency of the observed visual evidence given the input image, question, and candidate options, outputting a binary gating decision (`skip` or `call_wm`); if skipped, the reasoner answers directly, whereas if triggered, the policy yields a dynamic-length discrete action plan. Next, the visual world model executes the action plan to render prospective visual trajectories, which are evaluated by a Trajectory-Level Verifier for global spatio-temporal coherence to select the optimal perspective trajectory. Finally, the downstream Reasoner aggregates the original observation and selected imagined views to deduce the final spatial answer. In AVIC-R, the policy model is optimized online via lightweight GRPO reinforcement learning in a frozen environment.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Query<br/>Image I + Question q + Candidates A"] --> B["Adaptive Gating & Action Planning<br/>Evaluate visual sufficiency & sample (d, π)"]
    B -->|d = skip| E["Downstream Multimodal Reasoner<br/>Answer directly from static observation"]
    B -->|d = call_wm| C["World Model Trajectory Rendering<br/>Simulate prospective views along action sequence π"]
    C --> D["Trajectory-Level Verifier<br/>Score candidate trajectories on spatio-temporal coherence"]
    D -->|Select optimal trajectory π*| F["Downstream Multimodal Reasoner<br/>Joint reasoning over initial & imagined views"]
    E --> G["Final Spatial Reasoning Output"]
    F --> G
```

### Key Designs

**1. Adaptive Gating and Dynamic Action Planning: On-demand test-time compute allocation**
Existing approaches uniformly query the world model across all queries, incurring unnecessary latency on trivial or already-sufficient samples. AVIC introduces a lightweight policy model $\theta(d, \pi \mid I, q, \mathcal{A})$ that predicts a binary gating decision $d \in \{\text{skip}, \text{call\_wm}\}$ and a sequence of discrete actions $\pi = (u_1, \dots, u_T)$ with $u_t \in \mathcal{U}$ (e.g., forward 0.25 m, rotate 9 degrees) of variable length ($T \le 6$). In training-free AVIC, the policy samples $M$ candidate rollouts via independent decoding and performs majority voting over $d$, exploiting self-consistency to capture uncertainty in visual sufficiency. When $d = \text{skip}$, the model sets $\pi = \varnothing$ and entirely bypasses the expensive world model; when $d = \text{call\_wm}$, it constructs a concise, goal-directed camera plan to inspect occluded regions, enabling elastic computation across instances.

**2. Trajectory-Level Verifier: Filtering optimal viewpoints via holistic spatio-temporal coherence**
When diverse action plans produce multiple imagined perspectives, prior beam-search schemes score isolated keyframes independently, ignoring temporal and geometric continuity across multi-step camera moves and making them susceptible to local rendering hallucinations. AVIC incorporates a trajectory-level verifier $V(I, q, \mathcal{I}_{\pi^{(m)}})$ that evaluates the entire imagined sequence $\mathcal{I}_{\pi^{(m)}} = W(I, \pi^{(m)})$ as an integrated physical trajectory. The verifier assigns a scalar quality score $s^{(m)}$ assessing whether the trajectory faithfully resolves target spatial relations without structural collapse or object omission, and selects the single best trajectory $\pi^* = \arg\max_m s^{(m)}$ for downstream reasoning, drastically reducing noise introduced by generative view synthesis.

**3. Cost-Aware Annotation-Free Reinforcement Learning: End-to-end policy emergence via asymmetric penalties**
Because gold-standard annotations specifying exactly when and how an agent should imagine do not exist in spatial reasoning, supervised fine-tuning or behavior cloning is infeasible. AVIC-R addresses this by training the policy model (Qwen2.5-VL-7B) end-to-end via Group-Relative Policy Optimization (GRPO) against frozen QA and world model modules, driven by a four-component composite reward:
$$r = \mathbf{1}_{\text{correct}} - c\,|\pi| - \beta_s\,\mathbf{1}_{\text{wrong-skip}} - \beta_p\,\mathbf{1}_{\text{parse-fail}}$$
Here, $c\,|\pi|$ ($c=0.1$) penalizes trajectory length to favor compact imagination plans, and $\beta_p=0.5$ penalizes unparseable output formatting. Crucially, the asymmetric wrong-skip penalty $\beta_s\,\mathbf{1}_{\text{wrong-skip}}$ ($\beta_s=0.5$) prevents policy collapse. Without this penalty, an incorrect skip costs zero while an incorrect call pays at least $c\,|\pi|$, creating an optimization bias toward skipping whenever uncertain. Setting a severe -0.5 penalty for wrong skips makes skipping under uncertainty strictly worse than taking a short exploratory call ($-0.1 \sim -0.3$), incentivizing targeted active visual exploration.

### Loss & Training
During AVIC-R optimization, $K=16$ rollouts per prompt are sampled to calculate group-normalized advantages $A_i = (r_i - \mu_q) / (\sigma_q + \epsilon)$, absorbing question-level intrinsic difficulty variations. Optimization follows a token-level PPO-clipped objective regularized by a KL divergence anchor relative to the reference base policy $\theta_{\text{ref}}$ ($\beta_{\text{KL}}=0.1$). Only LoRA adapters ($r=8, \alpha=16$) on attention projections are tuned ($\sim$5M parameters) for 140 steps. To prevent vanishing gradients on uniformly easy queries, the training curriculum uses a curated balanced split containing 30% easy-skip instances and 70% needs-imagination instances pre-scored by GPT-4o.

## Key Experimental Results

### Main Results
On the comprehensive spatial benchmark SAT-Real across five categories (Egocentric Movement EgoM, Object Movement ObjM, Action Consequence EgoAct, Goal Direction Goal, and Perspective Pers), AVIC and AVIC-R were evaluated against static baselines and the always-on beam-search baseline MindJourney.

| Method | Policy Model | EgoM | ObjM | EgoAct | Goal | Pers | Average Acc. (%) | Tokens (K) | Avg. WM Calls |
|---|---|---|---|---|---|---|---|---|---|
| InternVL3-14B | – | 56.5 | 69.5 | 54.0 | 73.5 | 45.4 | 59.3 | 0.2 | 0 |
| + MindJourney | – | 69.6 | 60.9 | 78.4 | 79.4 | 42.4 | 66.7 | 2.5 | 12.34 |
| + AVIC (Ours) | InternVL3-14B | 95.6 | 73.9 | 62.1 | 76.4 | 42.4 | 68.0 | 2.0 | 0.64 |
| + AVIC-R (Ours) | Qwen2.5VL-7B | 82.6 | 52.1 | 70.2 | 85.2 | 54.5 | **69.3** | 4.8 | 3.03 |
| GPT-4o | – | 56.5 | 85.0 | 50.0 | 64.0 | 45.0 | 60.3 | 0.9 | 0 |
| + MindJourney | – | 78.3 | 60.9 | 78.4 | 70.6 | 57.5 | 69.3 | 26.0 | 12.34 |
| + AVIC (Ours) | GPT-4o | 86.9 | 60.9 | 64.8 | 82.3 | 48.4 | 69.3 | 9.5 | 0.72 |
| + AVIC-R (Ours) | Qwen2.5VL-7B | 82.6 | 82.6 | 81.0 | 91.1 | 51.2 | **77.3** | 5.4 | 3.03 |
| GPT-4.1 | – | 95.7 | 73.9 | 78.3 | 88.2 | 39.4 | 74.0 | 0.7 | 0 |
| + MindJourney | – | 100.0 | 82.6 | 86.5 | 79.4 | 45.4 | 77.3 | 67.1 | 12.34 |
| + AVIC (Ours) | GPT-4.1 | 100.0 | 78.2 | 83.7 | 85.2 | 54.5 | 79.3 | 7.6 | 0.73 |
| + AVIC-R (Ours) | Qwen2.5VL-7B | 91.3 | 86.9 | 83.7 | 85.2 | 57.5 | **80.0** | 5.2 | 3.03 |
| o1 | – | 78.3 | 82.6 | 73.0 | 73.5 | 69.7 | 74.6 | 1.4 | 0 |
| + MindJourney | – | 100.0 | 65.2 | 78.4 | 82.4 | 63.7 | 77.3 | 39.4 | 12.34 |
| + AVIC (Ours) | o1 | 100.0 | 86.9 | 86.4 | 91.1 | 66.6 | **85.3** | 14.6 | 1.28 |
| + AVIC-R (Ours) | Qwen2.5VL-7B | 86.9 | 65.2 | 81.0 | 94.1 | 69.6 | 80.0 | 6.1 | 3.03 |

When transferred to the Room-to-Room (R2R) embodied navigation task under MapGPT (GPT-4o), AVIC reduced Navigation Error (NE) from 6.04 to 5.97, while increasing Success Rate (SR) from 36.0% to 37.5% and SPL from 30.8% to 31.9%.

### Ablation Study
Ablations on GPT-4.1 dissect the contributions of action scaling, selective gating, and the world model, alongside the skip-wrong penalty in AVIC-R:

| Config | Gating | Action Scaling | World Model | Avg. WM Calls | Accuracy (%) | Note |
|---|---|---|---|---|---|---|
| Static Baseline | – | – | – | 0 | 74.0 | Single-view static inference |
| Always-on Exhaustive | – | – | ✓ | 12.34 | 77.3 | Unconstrained beam exploration, heavy noise |
| Gating Only (Binary) | ✓ | – | ✓ | 0.51 | 73.3 | Bypasses without action planning, degrades accuracy |
| Full AVIC | ✓ | ✓ | ✓ | 0.73 | **79.3** | Gating + action scaling, optimal trade-off |
| AVIC-R w/o skip-wrong | ✓ | ✓ | ✓ | – | 62.67 | Collapses to always-skip, dropping 14.66% |
| AVIC-R (Full Reward) | ✓ | ✓ | ✓ | 3.03 | **77.33** | Asymmetric penalty enforces balanced exploration |

### Key Findings
- **World models are most critical for action-conditioned reasoning**: Fine-grained taxonomy reveals that world models yield the highest boost on Action-Conditioned (AC, +57.1%) and Limited Observability (LO) queries where future states are unseen. Conversely, for Viewpoint-Dependent (VD) tasks requiring only coordinate frame shifts over existing pixels, imagination gains are marginal or negative due to rendering artifacts.
- **Spatial reasoning requires concise, targeted imagination**: Sweeping the number of imagined viewpoints reveals that 1 to 2 targeted views capture the vast majority of performance gains (74% to 80%). Increasing views beyond two causes accuracy saturation and subsequent decline, as accumulated geometric noise confuses the reasoner.
- **Small open-source policies excel via RL over unguided commercial models**: Qwen2.5-VL-7B trained via AVIC-R achieves 77.3% accuracy guiding GPT-4o, outperforming the variant using GPT-4o itself as the policy model (69.3%), demonstrating the effectiveness of cost-aware RL rewards.

## Highlights & Insights
- **From indiscriminate exploration to adaptive cognitive allocation**: Challenges the conventional assumption that visual test-time scaling should generate exhaustive search trees, proving that selective gating cuts token and call overhead by an order of magnitude.
- **Asymmetric reward shaping resolves RL policy collapse**: Offsetting the natural cost penalty of world model queries with an asymmetric penalty for incorrect skips prevents policy models from passively falling into the trivial all-skip trap.
- **Generalization to embodied navigation**: Demonstrates that test-time visual imagination control seamlessly integrates into multi-step agent navigation (MapGPT), pruning unnecessary camera simulation steps during graph exploration.

## Limitations & Future Work
- **Reliance on world model fidelity**: The downstream performance remains bounded by the generative capabilities of the visual world model; severe geometric drifting in complex scenes can propagate errors to the reasoner.
- **Discrete low-dimensional action space**: Current primitive actions are restricted to discrete rotations and translations, limiting applicability to continuous 6-DoF camera trajectories or fine-grained robotic manipulation.
- **Single-turn horizon focus**: The current benchmark verification is predominantly centered around single-turn QA and short-horizon navigation, leaving long-horizon temporal memory management for future research.

## Related Work & Insights
- **vs MindJourney / SpatialDreamer**: MindJourney applies exhaustive beam search across all samples uniformly. AVIC achieves higher accuracy with ~10% of the token cost and a fraction of the world model invocations through adaptive gating.
- **vs Static CoT / SpatialVLM**: Static MLLM reasoning relies exclusively on 2D in-context tokens or multi-image inputs, struggling when critical visual evidence is occluded. AVIC endows models with active mental imagery.
- **vs Supervised Action Planning**: AVIC-R avoids the need for labor-intensive expert trajectory labeling, leveraging GRPO and downstream QA rewards to self-discover when and how to invoke visual imagination.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneers adaptive test-time scaling for visual world models and formulates an annotation-free RL gating mechanism]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across SAT-Real, MMSI, and R2R with in-depth error taxonomy]
- Writing Quality: ⭐⭐⭐⭐⭐ [Rigorous formulation, clear narrative, and compelling empirical motivation]
- Value: ⭐⭐⭐⭐⭐ [Establishes a foundational paradigm for cost-efficient test-time compute in multimodal spatial reasoning]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] AVIS: Adaptive Test-Time Scaling for Vision–Language Models](avis_adaptive_test-time_scaling_for_visionlanguage_models.md)
- [\[NeurIPS 2026\] Test-time scaling of diffusions with flow maps](test-time_scaling_of_diffusions_with_flow_maps.md)
- [\[NeurIPS 2026\] Temporal Backtracking Search for Test-time Generative Video Reasoning](temporal_backtracking_search_for_test-time_generative_video_reasoning.md)
- [\[ECCV 2026\] On Test-Time Scaling for Vision-Language Models](https://en.papernotes.org/ECCV2026/vlm_reasoning/on_test-time_scaling_for_vision-language_models/)
- [\[ECCV 2026\] GAIA: A Data Flywheel System for Training GUI Test-Time Scaling Critic Models](https://en.papernotes.org/ECCV2026/vlm_reasoning/gaia_a_data_flywheel_system_for_training_gui_test-time_scaling_critic_models/)

</div>

<!-- RELATED:END -->
