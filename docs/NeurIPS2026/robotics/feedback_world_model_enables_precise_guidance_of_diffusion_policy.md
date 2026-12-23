---
title: >-
  [Paper Note] Feedback World Model Enables Precise Guidance of Diffusion Policy
description: >-
  [NeurIPS 2026][Robotics & Embodied AI][World Model] An inference-time feedback world model with action-aware guidance that eliminates out-of-distribution prediction drift and boosts diffusion policy success without retraining.
tags:
  - NeurIPS 2026
  - Robotics & Embodied AI
  - World Model
  - Diffusion Policy
  - Test-Time Adaptation
date: 2026-10-25
content_hash: fe110e7ae892b8bb
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/feedback_world_model_enables_precise_guidance_of_diffusion_policy/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/feedback_world_model_enables_precise_guidance_of_diffusion_policy/) for clean math rendering, diagrams, and cross-venue search.

# Feedback World Model Enables Precise Guidance of Diffusion Policy

**Conference**: NeurIPS 2026  
**arXiv**: [2605.15705](https://arxiv.org/abs/2605.15705)  
**Code**: [https://ntumars.github.io/Feedback_World_Model/](https://ntumars.github.io/Feedback_World_Model/)  
**Area**: Robotics & Embodied AI  
**Keywords**: world model, diffusion policy, inference-time guidance, feedback correction, distribution shift  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/feedback_world_model_enables_precise_guidance_of_diffusion_policy/](https://en.papernotes.org/NeurIPS2026/robotics/feedback_world_model_enables_precise_guidance_of_diffusion_policy/)  

## TL;DR
Addressing the issue where open-loop world model prediction drift misguides diffusion policy denoising under distribution shift, this paper proposes an inference-time feedback world model that maintains a lightweight latent state to absorb real-time observation residuals and combines it with counterfactual variance-weighted action-aware guidance, substantially cutting prediction error and boosting policy success without retraining or extra data.

## Background & Motivation
World models enhance robot policy robustness and generalization by predicting future environmental transitions under candidate actions. In current robotic manipulation workflows, world models typically serve either as offline supervision signals or as test-time guidance modules during diffusion policy sampling, where predicted future states are matched against expert latent manifolds to steer action trajectories toward successful outcomes. However, these benefits hinge directly on the predictive fidelity of the world model. In practical manipulation tasks, minor shifts in initial arm poses, object layouts, or visual lighting often place the system into out-of-distribution (OOD) regimes, causing open-loop latent predictions to accumulate drift rapidly and feed erroneous guidance gradients back into the action generator.

Conventional solutions address this fragility primarily through offline data scaling and model pretraining—such as collecting massive real-world rollouts for fine-tuning or deploying multi-billion-parameter foundation video generators. Yet, interactive robotic data remains expensive and risky to acquire, offline rollouts cannot anticipate arbitrary deployment perturbations, and naive fine-tuning frequently causes distribution collapse or policy forgetting. In contrast, physical deployment inherently provides an underutilized free feedback signal: after executing each action, the robot directly perceives the true transition from environment sensors, exposing the exact mismatch between predicted and realized dynamics.

This work rethinks test-time prediction from a closed-loop control perspective: rather than treating the world model as an unalterable static open-loop predictor, real-time observation residuals can actively steer future latent rollouts without altering model weights. **The core idea is to introduce an inference-time latent-space observer that continuously absorbs physical transition residuals into a velocity-form correction, and combine it with offline counterfactual action variance to weight controllable latent dimensions, enabling precise, drift-free guidance for diffusion policies under distribution shift.**

## Method

### Overall Architecture
The Feedback-Guided Policy operates through two tightly coupled closed loops: an inner guidance loop during diffusion action denoising, and an outer observation loop across environment execution steps. During action generation, the diffusion policy starts from Gaussian noise; in the final low-noise denoising steps, candidate action chunks are passed into the frozen world model to predict future latent states. The model dynamically adjusts its predicted latent velocity using the residual accumulated from previous steps, computes an action-aware energy against a retrieved nearest expert latent, and steers denoising via analytic energy gradients. Once clean actions are executed on the robot, the outer loop acquires the true next observation, evaluates the latest prediction error against internal model beliefs, and updates the feedback state for the next interaction turn.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current Observation & Diffusion Initial Noise"] --> B["1. Latent-Space Observer & Velocity Correction<br/>Absorb past residuals to correct future candidate latents"]
    B --> C["2. Counterfactual Variance Action-Aware Weighting<br/>Downweight background variations & emphasize controllable factors"]
    C --> D["3. Expert Latent Alignment & Low-Noise Denoising Guidance<br/>Steer candidate action chunks toward expert manifold"]
    D --> E["4. Realized Transition Observation & Outer-Loop Belief Update<br/>Receive true next frame to update feedback residual"]
    E -->|Update residual et+1| B
```

### Key Designs

**1. Latent-Space Observer & Velocity Correction: Eliminating open-loop prediction drift without parameter fine-tuning**
Standard world models predict the next latent state open-loop via $\hat{z}_{t+1} = f_\theta(z_t, A_t)$, compounding estimation errors rapidly in OOD regimes. The proposed method recasts the learned dynamics in velocity form $v_t(A_t) = (\hat{z}_{t+1} - z_t)/\delta t$. The system maintains an auxiliary internal feedback state $\bar{z}_t$ (initialized to $z_0$) tracking where the model expects the state to be after executed actions, defining the accumulated discrepancy as $e_t = z_t - \bar{z}_t$. During diffusion guidance at time step $t$, this error is held fixed and injected through a positive-definite feedback gain $L$ into every noisy action candidate:
$$v^{\mathrm{fb}}_t(A_t^{(\tau)}) = v_t(A_t^{(\tau)}) + L e_t, \quad z^{\mathrm{fb}}_{t+1}(A_t^{(\tau)}) = z_t + \delta t \cdot v^{\mathrm{fb}}_t(A_t^{(\tau)})$$
Theoretically, this update acts as a latent-space asymptotic state observer. Under bounded, asymptotically convergent dynamics residuals ($\Delta_t \to \Delta_\infty$ with $\|\Delta_t\| \le \gamma$), the discrete error system $e_{t+1} = (I - \delta t L)e_t + \delta t \Delta_t$ converges exponentially provided $\rho(I - \delta t L) < 1$. Furthermore, the corrected one-step prediction error satisfies $\lim_{t \to \infty} \|z^{\mathrm{fb}}_{t+1}(A_t^{(0)}) - z_{t+1}\| = 0$, guaranteeing asymptotic unbiasedness for executed transitions.

**2. Counterfactual Variance Action-Aware Weighting: Suppressing guidance interference from uncontrollable background noise**
Standard Euclidean distance matching in unweighted latent space treats all feature dimensions uniformly. However, representations extracted by visual encoders entangle highly controllable variables (such as gripper position and object pose) with weakly controllable factors (such as ambient lighting and background patterns). To avoid steering actions based on visual distractors, this paper establishes an action-aware energy weighted by counterfactual variance. During offline preprocessing, $M$ observation states are sampled along demonstration trajectories. For each state, candidate actions are drawn from the demo pool to evaluate the output variance across each latent dimension $j$: $w_j = \frac{1}{M}\sum_{i=1}^M \mathrm{Var}_{a \sim \mathcal{A}_{\mathrm{demo}}}([f_\theta(z_i, a)]_j)$. Dimensions exhibiting larger variances are more responsive to action changes. After normalization and modulation by parameter $\beta \in [0, 1]$, the resulting weights $w_j^{(\beta)}$ scale the guidance loss:
$$E_{\mathrm{ctrl}}(A_t^{(\tau)}) = \sum_{j=1}^D w_j^{(\beta)} \left( z^{\mathrm{fb}}_{t+1, j}(A_t^{(\tau)}) - z^E_{i^\star, j} \right)^2$$

**3. Expert Latent Alignment & Low-Noise Denoising Guidance: Structuring energy gradients while preserving sampling diversity**
To ground corrected model predictions into valid manipulation goals, expert demonstrations are encoded offline into an expert latent memory $\mathcal{Z}^E$. During inference, the corrected future latent $z^{\mathrm{fb}}_{t+1}$ retrieves its nearest expert state $z^E_{i^\star}$ to formulate the energy basin. Because action representations in early denoising steps are dominated by high-variance noise, applying world model predictions too early yields ill-conditioned gradients. Hence, a low-noise window $\tau \le \tau_g$ is enforced: guidance is only activated during the final denoising steps via $\tilde{s} = s_\phi - \lambda \nabla_{A} E_{\mathrm{ctrl}}$, ensuring unguided semantic structuring in early stages and fine-grained dynamics steering near the clean manifold.

**4. Realized Transition Observation & Outer-Loop Belief Update: Closing the execution-observation loop**
After generating the clean action trajectory $A_t^{(0)}$ and executing the initial $T_a$ actions, the robot acquires the true next observation $o_{t+1}$, which is encoded into $z_{t+1}$. Concurrently, the internal belief state advances using the executed action's corrected velocity: $\bar{z}_{t+1} = \bar{z}_t + \delta t \cdot v^{\mathrm{fb}}_t(A_t^{(0)})$. The new discrepancy $e_{t+1} = z_{t+1} - \bar{z}_{t+1}$ captures the remaining model-plant mismatch, which is carried forward into time step $t+1$. This creates an outer-loop calibration cycle that dampens persistent model bias without modifying offline weights.

## Key Experimental Results

### Main Results
Evaluated on Robomimic (trained on a 20% demonstration subset) and LIBERO-Plus under robot initial-state OOD shifts, benchmarking against Base Diffusion Policy, Mixed BC (with rollout data), Filtered BC (successful rollouts only), Standard Guidance (Std. Guid.), and LPB-style Rollout Guidance (Rollout Guid.):

| Benchmark | Task | Base | Mixed BC | Filtered BC | Std. Guid. | Rollout Guid. | Ours |
|---|---|---|---|---|---|---|---|
| Robomimic | Square | 0.36 | 0.08 | 0.12 | 0.40 | 0.44 | **0.46** |
| Robomimic | Tool-Hang | 0.27 | 0.22 | 0.22 | 0.22 | 0.31 | **0.36** |
| Robomimic | Transport | 0.34 | 0.26 | 0.36 | 0.46 | 0.52 | **0.60** |
| LIBERO-Plus | Kitchen-S3 | 0.55 | 0.57 | **0.70** | 0.61 | 0.50 | 0.68 |
| LIBERO-Plus | Kitchen-S6 | 0.45 | 0.48 | 0.54 | 0.48 | 0.50 | **0.55** |
| LIBERO-Plus | Kitchen-S8 | 0.59 | 0.42 | 0.35 | 0.62 | 0.62 | **0.65** |
| LIBERO-Plus | LR-S6 | 0.26 | 0.24 | 0.24 | 0.21 | 0.24 | **0.36** |
| Average | All 7 Tasks | 0.40 | 0.32 | 0.36 | 0.43 | 0.45 | **0.52** |

On real-world robot platforms (Peach-P&P and Drawer-Open) under OOD initial configurations, the proposed method boosts task success rates from 40% to 80% on Peach-P&P and from 20% to 70% on Drawer-Open. Concurrently, the feedback mechanism reduces latent prediction MSE by 65.4% and 76.4%, respectively.

### Ablation Study & Robustness Analysis
Ablation of the Feedback World Model and Action-Aware Weighting on Robomimic tasks:

| Config | Square SR | Transport SR | Tool-Hang SR | Note |
|---|---|---|---|---|
| Base | 0.36 | 0.34 | 0.27 | Un-guided diffusion policy baseline |
| + Feedback WM | 0.40 | 0.54 | 0.32 | Online residual correction without feature weighting |
| + Action-aware (Ours) | **0.46** | **0.60** | **0.36** | Full model with counterfactual variance reweighting |

Robustness evaluation across five perturbation categories on LIBERO-Plus (pooled across 4 tasks):

| Perturbation | Base SR | Ours SR | Gain ($\Delta$SR) | Latent MSE Reduction |
|---|---|---|---|---|
| Robot initial states | 45.7% | 55.6% | +9.9 pp | 19.4% |
| Lighting | 42.2% | 46.7% | +4.5 pp | 47.8% |
| Background textures | 59.5% | 64.9% | +5.4 pp | 42.2% |
| Object layout | 67.2% | 75.2% | +8.0 pp | 12.3% |
| Sensor noise | 81.8% | 86.6% | +4.8 pp | 6.8% |

### Key Findings
- Augmenting policy training with uncurated offline rollouts (Mixed BC) severely degrades OOD performance (average success drops to 0.32), whereas inference-time feedback adapts reliably without parameter disruption.
- Latent feature dimensions display pronounced action anisotropy: the top 5% most responsive dimensions account for 20%–25% of total action variance, confirming the necessity of counterfactual reweighting.
- When transferred directly to the frozen 5B-parameter foundation model Fast-WAM-Joint on LIBERO-10, feedback reduces OOD latent MSE by 18.3%, cuts pixel reconstruction MSE by 18.0%, and increases policy success from 77.1% to 81.4% with zero weight updates.

## Highlights & Insights
- Successfully maps classic state observer theory from control engineering into latent generative policy guidance, establishing an analytical, provably unbiased convergence bound for frozen world models.
- Exploits offline counterfactual action perturbations to decouple controllable physical dynamics from visual distractors at negligible computation cost.
- Emphasizes the rich, zero-cost supervisory signal embedded in real-time physical interactions, providing an effective alternative to compute-heavy online RL fine-tuning.

## Limitations & Future Work
- Backpropagating guidance gradients through the world model across multiple diffusion denoising steps increases per-step control latency compared to unguided policies.
- The observer feedback gain currently uses an isotropic scalar ($L = lI$) rather than an adaptive, per-dimension Kalman-like gain schedule.
- Future directions include pairing feedback observers with single-step flow matching or consistency policies to minimize inference latency in dynamic real-time control.

## Related Work & Insights
- **vs Latent Policy Barrier (LPB)**: LPB relies on open-loop predictions to project actions onto expert manifolds; under distribution shift, these open-loop rollouts drift rapidly, while the proposed method corrects predictive bias online via sensory feedback.
- **vs DynaGuide / Value-Guided Policy Steering**: Existing approaches require training dedicated value networks or external dynamic critics; this method utilizes a lightweight analytic observer without training auxiliary evaluation networks.
- **vs PlaNet / Dreamer (RSSM Filtering)**: Traditional filtering architectures require joint training of recurrent observation models and inference networks; this work applies an analytic observer directly to pretrained, frozen foundation models.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Elegant fusion of control-theoretic observer formulations with diffusion policy guidance.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across simulation benchmarks, 5 perturbation types, real-robot tasks, and foundation model transfer.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous theoretical proofs and clear architectural explanations.
- Value: ⭐⭐⭐⭐☆ Delivers a practical, parameter-free adaptation paradigm for deploying embodied world models in OOD environments.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] UniT: Toward a Unified Physical Language for Human-to-Humanoid Policy Learning and World Modeling](unit_toward_a_unified_physical_language_for_human-to-humanoid_policy_learning_an.md)
- [\[NeurIPS 2026\] Doob-Based Generative Policy Optimization](https://en.papernotes.org/NeurIPS2026/robotics/doob-based_generative_policy_optimization/)
- [\[NeurIPS 2026\] SyncWorld: Visual Calibration Enables World Models as Zero-Shot Simulators](https://en.papernotes.org/NeurIPS2026/robotics/syncworld_visual_calibration_enables_world_models_as_zero-shot_simulators/)
- [\[ICML 2026\] Dual-Stream Diffusion for World-Model Augmented Vision-Language-Action Model](../../ICML2026/robotics/dual-stream_diffusion_for_world-model_augmented_vision-language-action_model.md)
- [\[NeurIPS 2026\] Action Chunking Proximal Policy Optimization with Feedback Correction](https://en.papernotes.org/NeurIPS2026/robotics/action_chunking_proximal_policy_optimization_with_feedback_correction/)

</div>

<!-- RELATED:END -->
