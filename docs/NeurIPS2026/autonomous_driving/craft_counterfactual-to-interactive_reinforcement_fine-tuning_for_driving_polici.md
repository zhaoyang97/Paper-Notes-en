---
title: >-
  [Paper Note] CRAFT: Counterfactual-to-Interactive Reinforcement Fine-Tuning for Driving Policies
description: >-
  [NeurIPS 2026][Causal Inference][Reinforcement Learning] CRAFT decomposes closed-loop driving post-training into dense counterfactual proxy optimization and grounded interaction residual correction with asymmetric KL self-distillation.
tags:
  - Autonomous Driving
  - Causal Inference
  - Autonomous Driving
  - Reinforcement Learning
  - Bench2Drive
date: 2026-10-27
content_hash: dfeb10c24c033d79
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/autonomous_driving/craft_counterfactual-to-interactive_reinforcement_fine-tuning_for_driving_polici/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/autonomous_driving/craft_counterfactual-to-interactive_reinforcement_fine-tuning_for_driving_polici/) for clean math rendering, diagrams, and cross-venue search.

# CRAFT: Counterfactual-to-Interactive Reinforcement Fine-Tuning for Driving Policies

**Conference**: NeurIPS 2026  
**arXiv**: [2605.04470](https://arxiv.org/abs/2605.04470)  
**OpenReview**: [https://openreview.net/forum?id=jvYypWtfPg](https://openreview.net/forum?id=jvYypWtfPg)  
**Code**: [https://currychen77.github.io/CRAFT](https://currychen77.github.io/CRAFT)  
**Area**: Autonomous Driving  
**Keywords**: autonomous driving, reinforcement learning, closed-loop evaluation, counterfactual proxy, residual correction  
**Web**: [https://en.papernotes.org/NeurIPS2026/autonomous_driving/craft_counterfactual-to-interactive_reinforcement_fine-tuning_for_driving_polici/](https://en.papernotes.org/NeurIPS2026/autonomous_driving/craft_counterfactual-to-interactive_reinforcement_fine-tuning_for_driving_polici/)  

## TL;DR
Addressing the severe distribution shift encountered when deploying open-loop imitation driving policies into closed-loop interactive environments, CRAFT introduces a proxy-residual reinforcement fine-tuning framework that unifies dense group-normalized counterfactual advantages with grounded, dual-clipped residual corrections from safety-critical closed-loop events, achieving state-of-the-art gains across diverse policy architectures on Bench2Drive.

## Background & Motivation
Modern end-to-end autonomous driving systems have rapidly evolved from traditional modular pipelines into unified planning networks, vision-language-action (VLA) models, and world action models. Nevertheless, their dominant training paradigm remains open-loop imitation learning (IL) on human expert demonstrations. When deployed in interactive closed-loop environments, minor compounding errors inevitably steer the ego vehicle away from the demonstration distribution, inducing substantial policy-induced distribution shift and leading to critical failures in long-tail or safety-critical traffic scenarios.

To mitigate this distribution shift, existing post-training paradigms face an inherent dilemma. Closed-loop reinforcement learning (RL) fine-tunes policies via interactive simulators to obtain physically grounded environmental feedback; however, safety-critical or informative interaction events are exceedingly sparse along normal driving routes, resulting in high return variance, fragile critic estimation, and poor sample efficiency. Conversely, counterfactual fine-tuning evaluates multiple candidate futures from the identical visited state to generate dense group-relative comparisons (such as GRPO); yet non-reactive counterfactual simulators fail to reflect genuine multi-agent interactions, inherently injecting dynamics bias into future advantage estimation. **The core idea is to decompose the closed-loop policy gradient into a dense counterfactual proxy and a grounded residual correction under the exact same visited-state distribution, utilizing group-normalized counterfactual returns as an efficient baseline proxy and interaction-critical closed-loop events to eliminate counterfactual bias, stabilized by asymmetric KL self-distillation.**

## Method

### Overall Architecture
CRAFT establishes an on-policy post-training pipeline for pre-trained autonomous driving policies. At each environment step, the policy evaluates candidate trajectories, selecting an action trajectory for closed-loop execution. Concurrently, a lightweight counterfactual virtual world simulates candidate rollouts from the same visited state to calculate dense, group-normalized advantages. Simultaneously, real-world execution transitions are monitored for safety-critical infraction events to compute bounded corrective advantages via dual clipping. Finally, asymmetric KL divergence constraints with an exponential moving average (EMA) teacher anchor the policy within the pre-trained behavior manifold, jointly optimizing the scoring module.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Observations & Candidate Trajectories"] --> B["Dense Counterfactual Proxy<br/>Virtual rollouts + group-normalized advantage"]
    A --> C["Closed-Loop Execution<br/>Selected trajectory tracked by controller"]
    C --> D["Grounded Residual Correction<br/>Critical event detection + dual clipping"]
    B --> E["Proxy-Residual Joint Optimization"]
    D --> E
    F["EMA Teacher Policy"] -->|Asymmetric KL constraint| G["On-Policy Self-Distillation"]
    G --> E
    E --> H["Updated Policy Scoring Parameters"]
```

### Key Designs

**1. Exact Proxy-Residual Decomposition and Conditional Variance Reduction: Aligning Gradients Without State Mismatch**
To combine dense counterfactual supervision with real closed-loop interaction under identical distributions, CRAFT proves that the closed-loop policy gradient under on-policy state visitation $d_{\mathrm{real}}^{\pi_\theta}$ decomposes exactly into proxy and residual components:
$$\nabla_\theta J_{\mathrm{real}}(\pi_\theta) = \mathbb{E}_{s\sim d_{\mathrm{real}}^{\pi_\theta},\,\tau\sim\pi_\theta}\big[\nabla_\theta \log \pi_\theta(\tau\mid s)\,\Phi_{\pi_\theta}(s,\tau)\big] + \mathbb{E}_{s\sim d_{\mathrm{real}}^{\pi_\theta},\,\tau\sim\pi_\theta}\big[\nabla_\theta \log \pi_\theta(\tau\mid s)\,\Delta_{\pi_\theta}(s,\tau)\big]$$
where $\Phi_{\pi_\theta}(s,\tau)$ represents the dense counterfactual proxy and $\Delta_{\pi_\theta}(s,\tau) = A_{\pi_\theta}^{\mathrm{real}}(s,\tau) - \Phi_{\pi_\theta}(s,\tau)$ denotes the residual mismatch. When the covariance satisfies $\mathrm{Cov}_\tau(A_{\pi_\theta}^{\mathrm{real}}, \Phi_{\pi_\theta}) > \frac{1}{2}\mathrm{Var}_\tau(\Phi_{\pi_\theta})$, the variance of the residual term is strictly lower than that of the unassisted real advantage. Consequently, real closed-loop interaction only needs to learn the remaining discrepancy, drastically lowering gradient variance.

**2. Dense Counterfactual Proxy: Group-Normalized Multi-Future Evaluation**
For each visited state $s_i$, candidate trajectories $\{\tau_g\}_{g=1}^G$ are rolled out over a finite virtual horizon ($H=20$ steps, $\Delta t=0.1\,\text{s}$) using a batched PID tracker and a kinematic bicycle model. Incorporating route progress, centerline deviation penalties, deviation recovery rewards, and speed-scaled collision costs, candidate returns $\tilde{R}_{i,g}$ are normalized across valid candidate groups:
$$\tilde{A}_{i,g} = \frac{\tilde{R}_{i,g} - \mu_i}{\max(\sigma_i, \sigma_{\min})}, \quad \mu_i = \frac{1}{|G_i|}\sum_{g\in G_i} \tilde{R}_{i,g}$$
Setting $\Phi_{\pi_\theta}(s_i,\tau_g) = \tilde{A}_{i,g}$, the proxy objective $\mathcal{L}_{\mathrm{cp}} = -\frac{1}{B}\sum_{i=1}^B \sum_{g=1}^G \pi_\theta(\tau_g\mid s_i)\tilde{A}_{i,g}$ provides dense group-relative guidance over the discrete candidate space at every on-policy state without executing counterfactuals in the simulator.

**3. Grounded Residual Correction with Dual Clipping: Value-Free Infraction Grounding**
Rather than fitting an unwieldy full-state critic network, CRAFT approximates the dominant residual mismatch using event-driven corrective feedback from executed closed-loop transitions (detecting collisions, red-light violations, stop-sign infractions, and off-road excursions). Corrective returns are scaled and clipped into $[-1, 1]$ to form bounded advantages $\hat{A}_t^{\mathrm{gr}}$. To prevent catastrophic failure rollouts from destabilizing optimization, a dual-clipping objective is enforced:
$$\mathcal{L}_{\mathrm{gr}} = -\mathbb{E}_{t\in\mathcal{B}}\left[\max(\ell_t(\theta), c\hat{A}_t^{\mathrm{gr}})\mathbf{1}_{\hat{A}_t^{\mathrm{gr}}<0} + \ell_t(\theta)\mathbf{1}_{\hat{A}_t^{\mathrm{gr}}\ge 0}\right]$$
with $\ell_t(\theta) = \min(\rho_t(\theta)\hat{A}_t^{\mathrm{gr}}, \mathrm{clip}(\rho_t(\theta), 1-\epsilon_{\mathrm{clip}}, 1+\epsilon_{\mathrm{clip}})\hat{A}_t^{\mathrm{gr}})$ and $c=2.0$. This ensures that rare catastrophic errors provide decisive negative gradient feedback without dominating the parameter updates.

**4. On-Policy Asymmetric KL Self-Distillation: Anchoring the Pre-Trained Policy Manifold**
Unconstrained reinforcement updates risk eroding foundational multimodal driving abilities. CRAFT maintains an exponential moving average (EMA) teacher model $\pi_T$ with momentum $m=0.99$, applying asymmetric bidirectional KL divergence penalties:
$$\mathcal{L}_{\mathrm{dist}} = \mathbb{E}\left[\log \frac{\pi_\theta(\tau\mid s)}{\pi_T(\tau\mid s)}\right], \quad \mathcal{L}_{\mathrm{KL}} = \mathbb{E}\left[\log \frac{\pi_T(\tau\mid s)}{\pi_\theta(\tau\mid s)}\right]$$
A dominant reverse KL weight $\beta_r = 0.5$ penalizes exploratory drift outside the reliable pre-trained manifold, while a modest forward KL weight $\beta_f = 0.1$ maintains trajectory entropy and prevents premature mode collapse.

### Loss & Training
The overall CRAFT objective combines all four loss components:
$$\mathcal{L}_{\mathrm{all}} = \lambda_{\mathrm{cp}}\mathcal{L}_{\mathrm{cp}} + \lambda_{\mathrm{gr}}\mathcal{L}_{\mathrm{gr}} + \beta_r\mathcal{L}_{\mathrm{dist}} + \beta_f\mathcal{L}_{\mathrm{KL}}$$
with hyperparameter weights set to $\lambda_{\mathrm{cp}} = 1.0$, $\lambda_{\mathrm{gr}} = 0.5$, $\beta_r = 0.5$, and $\beta_f = 0.1$. Training strictly freezes the visual encoder, map reconstruction, object detection, and trajectory generation backbones, updating only the classification head that scores candidate trajectories (or the LoRA adapter for VLA decision experts). Fine-tuning finishes in 6–10 hours on a single 8-GPU node.

## Key Experimental Results

### Main Results
On the Bench2Drive closed-loop benchmark, CRAFT is evaluated against pre-trained baselines and standard RL fine-tuning methods (REINFORCE++, PPO, and GRPO) across three distinct driving policy architectures: hierarchical planning (HiP-AD), vision-language-action (MindDrive), and vocabulary scoring (SparseDriveV2).

| Driving Policy & Architecture | Fine-Tuning Method | Driving Score (DS) ↑ | Success Rate (SR %) ↑ | Multi-Ability Mean (%) ↑ |
|---|---|---|---|---|
| **HiP-AD** (Hierarchical Planning) | Pre-trained | 73.46 | 53.64 | 51.80 |
| HiP-AD | REINFORCE++ | 74.82 | 55.00 | 53.30 |
| HiP-AD | PPO | 73.58 | 53.18 | 47.70 |
| HiP-AD | GRPO | 75.27 | 55.91 | 52.20 |
| HiP-AD | **CRAFT (Ours)** | **75.79** | **56.36** | **55.20** |
| **MindDrive** (Vision-Language-Action) | Pre-trained | 62.60 | 40.45 | 40.00 |
| MindDrive | REINFORCE++ | 63.68 | 41.36 | 42.60 |
| MindDrive | PPO | 64.61 | 42.73 | 43.90 |
| MindDrive | GRPO | 65.12 | 43.18 | 44.70 |
| MindDrive | **CRAFT (Ours)** | **67.45** | **46.36** | **46.60** |
| **SparseDriveV2** (Vocabulary Scoring) | Pre-trained | 66.43 | 45.45 | 44.60 |
| SparseDriveV2 | REINFORCE++ | 66.60 | 46.36 | 45.20 |
| SparseDriveV2 | PPO | 67.44 | 49.09 | 48.50 |
| SparseDriveV2 | GRPO | 68.40 | 48.18 | 47.70 |
| SparseDriveV2 | **CRAFT (Ours)** | **71.10** | **50.45** | **49.90** |

### Ablation Study
Component-wise ablation of Self-Distillation (SD), Counterfactual Proxy (CP), and Grounded Residual (GR) on SparseDriveV2:

| Configuration | SD (Distillation) | CP (Proxy) | GR (Residual) | Driving Score (DS) ↑ | Route Completion (RC) ↑ | Infraction Score (IS) ↑ | Success Rate (SR %) ↑ |
|---|---|---|---|---|---|---|---|
| Pre-trained baseline | ✗ | ✗ | ✗ | 66.43 | 77.53 | 0.80 | 45.45 |
| + Self-distillation only | ✓ | ✗ | ✗ | 66.49 | 76.65 | 0.81 | 46.36 |
| + Counterfactual proxy (GRPO-like) | ✓ | ✓ | ✗ | 68.40 | 78.28 | 0.82 | 48.18 |
| **Full CRAFT model** | ✓ | ✓ | ✓ | **71.10** | **80.01** | **0.84** | **50.45** |

### Key Findings
- **Crucial Role of Grounded Residuals in Safety**: Incorporating Grounded Residual (GR) correction yields the single largest boost in safety-critical metrics, lifting IS from 0.82 to 0.84, SR by +2.27%, and DS by +2.70 points, proving that closed-loop grounding is indispensable for counteracting simulator bias.
- **Superior Scaling Stability**: Scaling fine-tuning data reveals that pure interactive RL (PPO/REINFORCE++) rapidly saturates with high variance, while pure counterfactual optimization (GRPO) plateaus due to persistent proxy bias; CRAFT is the only paradigm that scales monotonically with increased data volume.
- **Distribution Shift Correction**: Qualitative inspection of a pedestrian-crossing bottleneck shows that while pre-trained policies persistently assign high probability mass to aggressive acceleration modes, CRAFT successfully shifts the dominant mode toward brake-compatible behaviors.

## Highlights & Insights
- **Principled Proxy-Residual Synergy**: Orthogonally decomposes dense candidate estimation from sparse collision grounding, offering a theoretically proven gradient formulation that resolves the sample efficiency versus simulator bias trade-off.
- **Value-Free Dual-Clipped Optimization**: Bypasses unstable, compute-intensive critic networks by leveraging dual clipping directly on event-driven infraction advantages, keeping gradients informative yet strictly bounded.
- **Modular Efficiency**: Exclusively updates high-level trajectory scoring or LoRA adapters while freezing visual representation backbones, enabling reliable on-policy closed-loop RL convergence in under 10 hours.

## Limitations & Future Work
- **Kinematic Non-Reactive Proxy**: The counterfactual simulation relies on simplified kinematic bicycle models with braking heuristics for background agents, which cannot fully replicate complex multi-agent game-theoretic dynamics.
- **Conservative Shift in Transfer Regimes**: Out-of-distribution evaluation across benchmarks (e.g., from Bench2Drive to Longest6 v2) exhibits reduced route completion improvements, indicating slight behavioral over-conservatism in novel scenarios.
- **Future Directions**: Integrating lightweight neural world models to improve the fidelity of the counterfactual proxy and designing adaptive residual weighting schemes for highly dynamic traffic encounters.

## Related Work & Insights
- **vs CaRL / PPO**: CaRL demands extensive closed-loop rollouts with dense handcrafted rewards, and PPO's critic struggles with severe value instability; CRAFT requires no critic network, utilizing counterfactual rollouts as a dense baseline while real rollouts correct residuals, achieving 2-3x higher training throughput.
- **vs GRPO / NAVSIM**: Standard GRPO applications in non-reactive benchmarks suffer from irreversible counterfactual dynamics bias in closed-loop interactive tests; CRAFT bridges this critical reality gap via grounded residual feedback.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Formulates closed-loop autonomous driving policy adaptation through an elegant proxy-residual gradient decomposition with rigorous theoretical grounding.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across three distinct policy paradigms on Bench2Drive, complete with granular ability profiles, ablations, scaling analyses, and generalization tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally structured with clear mathematical derivations, well-documented implementation details, and transparent analytical reasoning.
- Value: ⭐⭐⭐⭐⭐ Provides an efficient, general-purpose post-training paradigm for safely aligning open-loop autonomous driving policies with closed-loop physical deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[AAAI 2026\] WorldRFT: Latent World Model Planning with Reinforcement Fine-Tuning for Autonomous Driving](../../AAAI2026/autonomous_driving/worldrft_latent_world_model_planning_with_reinforcement_fine-tuning_for_autonomo.md)
- [\[ICLR 2026\] $AutoDrive\text{-}P^3$: Unified Chain of Perception-Prediction-Planning Thought via Reinforcement Fine-Tuning](../../ICLR2026/autonomous_driving/autodrivetext-p3_unified_chain_of_perceptionpredictionplanning_thought_via_reinf.md)
- [\[CVPR 2026\] RLFTSim: Realistic and Controllable Multi-Agent Traffic Simulation via Reinforcement Learning Fine-Tuning](../../CVPR2026/autonomous_driving/rlftsim_realistic_and_controllable_multi-agent_traffic_simulation_via_reinforcem.md)
- [\[ICLR 2026\] SMART-R1: Advancing Multi-agent Traffic Simulation via R1-Style Reinforcement Fine-Tuning](../../ICLR2026/autonomous_driving/advancing_multi-agent_traffic_simulation_via_r1-style_reinforcement_fine-tuning.md)
- [\[NeurIPS 2026\] ReflectDrive-2: Reinforcement-Learning-Aligned Self-Editing for Discrete Diffusion Driving](reflectdrive-2_reinforcement-learning-aligned_self-editing_for_discrete_diffusio.md)

</div>

<!-- RELATED:END -->
