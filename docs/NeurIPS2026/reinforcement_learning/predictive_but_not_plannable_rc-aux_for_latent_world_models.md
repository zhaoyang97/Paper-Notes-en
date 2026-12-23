---
title: >-
  [Paper Note] Predictive but Not Plannable: RC-aux for Latent World Models
description: >-
  [NeurIPS 2026][Reinforcement Learning][latent world models] Addressing the spatiotemporal mismatch where reconstruction-free latent world models achieve accurate short-step prediction but suffer from planning failure along geometrically close yet unreachable shortcuts, this paper proposes RC-aux—a lightweight auxiliary objective that aligns open-loop rollout dynamics and learns budget-conditioned reachability with temporal hard negatives, boosting pixel-based planning with on…
tags:
  - "NeurIPS 2026"
  - "Reinforcement Learning"
  - "latent world models"
  - "goal-conditioned planning"
  - "reachability correction"
  - "multi-horizon prediction"
  - "temporal hard negatives"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/predictive_but_not_plannable_rc-aux_for_latent_world_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/predictive_but_not_plannable_rc-aux_for_latent_world_models/) for clean math rendering, diagrams, and cross-venue search.

# Predictive but Not Plannable: RC-aux for Latent World Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07278](https://arxiv.org/abs/2605.07278)  
**OpenReview**: [https://openreview.net/forum?id=dbTgKHgLeI](https://openreview.net/forum?id=dbTgKHgLeI)  
**Code**: [https://github.com/Guang000/RC-aux](https://github.com/Guang000/RC-aux)  
**Area**: Others  
**Keywords**: latent world models, goal-conditioned planning, reachability correction, multi-horizon prediction, temporal hard negatives  
**Web**: [https://en.papernotes.org/NeurIPS2026/reinforcement_learning/predictive_but_not_plannable_rc-aux_for_latent_world_models/](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/predictive_but_not_plannable_rc-aux_for_latent_world_models/)  

## TL;DR
Addressing the spatiotemporal mismatch where reconstruction-free latent world models achieve accurate short-step prediction but suffer from planning failure along geometrically close yet unreachable shortcuts, this paper proposes RC-aux—a lightweight auxiliary objective that aligns open-loop rollout dynamics and learns budget-conditioned reachability with temporal hard negatives, boosting pixel-based planning with only 3.74% parameter overhead.

## Background & Motivation
Latent world models have emerged as a foundational paradigm for goal-conditioned control and reinforcement learning from visual observations. Modern reconstruction-free and Joint-Embedding Predictive Architecture (JEPA) models, such as DINO-WM, PLDM, and LeWorldModel, eliminate pixel-level generative decoders by learning predictive transitions directly in compact latent feature spaces. During decision-making, an agent performs trajectory optimization—such as the Cross-Entropy Method (CEM)—by rolling out candidate action sequences in the latent dynamics model and ranking candidates according to the Euclidean distance between predicted terminal latents and the target goal embedding.

However, standard training objectives exhibit severe spatiotemporal mismatches against test-time planning. Temporally, dynamics backbones are overwhelmingly supervised with one-step or short-horizon consistency losses, whereas downstream planners evaluate long-horizon open-loop rollouts where single-step compounding errors accumulate rapidly. Spatially, Euclidean proximity in latent space does not inherently reflect finite-horizon reachability in the underlying environment. Under physical constraints such as obstacles, irreversible mechanics, or narrow contact bottlenecks, a candidate trajectory may terminate deceptively close to the goal in latent Euclidean distance while traversing an infeasible shortcut that requires an unattainable action budget. Latent planners guided by terminal Euclidean metrics are easily misled into optimizing plausible latent objectives that fail completely in real execution.

Resolving this tension requires directly structuring the latent dynamics and representation geometry around the operational queries posed during finite-budget planning. **Core idea: propose the Reachability-Correction auxiliary objective (RC-aux), which preserves the world model backbone intact while jointly aligning rollout dynamics via multi-horizon open-loop prediction and shaping representation geometry via budget-conditioned reachability with trajectory-induced temporal hard negatives, softly gating terminal planning costs at test time.**

## Method

### Overall Architecture
RC-aux retains the underlying reconstruction-free JEPA world-model backbone (such as LeWorldModel, comprising observation encoder $e_\theta$ and latent dynamics predictor $F_\theta$) without modifying its core architecture. It introduces two coupled auxiliary supervisory signals to align the model with planning search: multi-horizon open-loop rollout prediction along the time axis, and a budget-conditioned reachability predicate along the space axis.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Offline Trajectories<br/>Observations and Action Sequences"] --> B["Time Axis: Multi-Horizon Rollouts<br/>K-step autoregressive open-loop prediction"]
    A --> C["Space Axis: Reachability Predicate<br/>Positives, batch negatives, temporal hard negatives"]
    B --> D["Predicted Rollout Alignment<br/>Calibrate reachability head via stop-gradient states"]
    C --> E["Joint RC-aux Training Objective<br/>Rollout loss + backbone regularizer + reachability BCE"]
    D --> E
    E --> F["Downstream Planning: Reachability-Aware Search<br/>Terminal L2 cost gated by trajectory reachability"]
```

During training, the model receives context observations encoded into latent history $z_{t-L+1:t}$, rolls out $K$ steps into the future conditioned purely on an action sequence and its own intermediate predictions, and minimizes a multi-step open-loop error. Concurrently, an auxiliary reachability head $R_\phi(z, z', h)$ is supervised over state pairs sampled with explicit action budgets $h$, using both encoded representations and stop-gradient rollout predictions. At test time, candidate rollouts are evaluated by softly discounting terminal latent distance with trajectory-level reachability scores.

### Key Designs

**1. Multi-Horizon Open-Loop Prediction: Controlling Compounding Rollout Distortion**

Traditional world models trained solely with one-step predictive objectives exhibit compounding rollout error scaling with the dynamics Lipschitz constant $L_f$. Because downstream planners query multi-step open-loop trajectories, RC-aux explicitly enforces multi-horizon supervision:
$$
\ell_{\mathrm{mh}} = \sum_{k=1}^K w_k \|\hat{z}_{t+k} - z_{t+k}\|_2^2
$$
where $\hat{z}_{t+1:t+K}$ is generated purely by autoregressively feeding previous predicted latents back into the dynamics model, and $z_{t+k}$ are encoded true observations serving solely as regression targets. Theoretical analysis confirms that when the base planning objective is Lipschitz continuous, the square root of $\ell_{\mathrm{mh}}$ provides a direct upper bound on the planning-time cost distortion.

**2. Budget-Conditioned Reachability with Temporal Hard Negatives: Disentangling Attainability from Spurious Shortcuts**

Accurate multi-step predictions alone cannot prevent planners from selecting topologically blocked shortcuts. RC-aux introduces a budget-conditioned reachability head $R_\phi(z, z', h) = \sigma(r_\phi(z, z', h)) \in [0, 1]$, where the ordered pair $(z, z')$ preserves directed transitions and $h \in \{0, 1, \dots, H_{\max}\}$ specifies the finite action budget.

For state pairs $(z_i, z_j)$ within the same trajectory separated by offset $\Delta = j - i > 0$:
- If $h \ge \Delta$, the target is attained within budget, yielding a reachable positive label $y_{ijh} = 1$;
- If $h < \Delta$, the state is eventually visited along the trajectory but unattainable within budget $h$, yielding a **trajectory-induced temporal hard negative** label $y_{ijh} = 0$;
- Across distinct trajectories within the minibatch, pairs are assigned batch negative labels $y_{ijh}^- = 0$.

Temporal hard negatives are theoretically essential for identifiability: without them, a binary classifier could achieve zero loss simply by detecting trajectory co-occurrence while ignoring the budget variable $h$ entirely. Enforcing opposing labels for identical state pairs under different budgets forces $R_\phi$ to learn true finite-horizon directed reachability.

**3. Predicted Rollout Calibration and Reachability-Aware Planning: Distribution Matching and Soft Feasibility Gating**

Because the planner evaluates reachability on model-predicted states rather than clean offline dataset latents, RC-aux feeds intermediate predicted rollouts with stop-gradients $\tilde{z}_{t+k} = \operatorname{sg}(\hat{z}_{t+k})$ into the reachability head with empirical remaining offsets $\Delta_{k, \ell} = \ell - k$, mitigating distribution shift between training and test-time search.

During test-time planning with horizon $H$, let candidate action sequence $\tau = a_{t:t+H-1}$ yield terminal Euclidean cost $C_{\mathrm{base}}(\tau) = \|\hat{z}_{t+H} - z_g\|_2^2$. The trajectory reachability score is:
$$
R(\tau, z_g) = \max_{1 \le k < H} R_\phi(\hat{z}_{t+k}, z_g, H - k)
$$
The reachability-aware planning cost is defined as:
$$
C_{\mathrm{RC}}(\tau) = C_{\mathrm{base}}(\tau) \cdot \max(m, 1 - \lambda_{\mathrm{plan}} R(\tau, z_g))
$$
where $m > 0$ is a numerical floor and $\lambda_{\mathrm{plan}} \in [0, 1]$ is the coupling weight. Setting $\lambda_{\mathrm{plan}} = 0$ exactly recovers standard terminal Euclidean planning, while $\lambda_{\mathrm{plan}} > 0$ softly discounts the base cost for candidate rollouts that maintain high reachability within the remaining action budget.

### Loss & Training
The entire model is optimized end-to-end over sampled offline trajectory segments:
$$
\ell_{\mathrm{RC\text{-}aux}} = \ell_{\mathrm{mh}} + \alpha \ell_{\mathrm{reg}} + \beta \ell_{\mathrm{reach}}
$$
where $\ell_{\mathrm{reg}}$ represents the underlying backbone regularizer (the SIGReg isotropic Gaussian loss in LeWorldModel), and $\ell_{\mathrm{reach}}$ is evaluated via binary cross-entropy across encoded pairs $\mathcal{B}_{\mathrm{enc}}$ and stop-gradient predicted pairs $\mathcal{B}_{\mathrm{pred}}$:
$$
\ell_{\mathrm{reach}} = \frac{1}{|\mathcal{B}_{\mathrm{enc}}|} \sum_{\mathcal{B}_{\mathrm{enc}}} \omega_y \ell_{\mathrm{bce}}(z, z', h, y) + \rho_{\mathrm{pred}} \frac{1}{|\mathcal{B}_{\mathrm{pred}}|} \sum_{\mathcal{B}_{\mathrm{pred}}} \omega_y \ell_{\mathrm{bce}}(\tilde{z}, z', h, y)
$$
All experiments run on a single NVIDIA RTX A6000 Ada GPU. Adding the reachability MLP head expands parameters by only 0.68M (from 18.034M to 18.710M, a 3.74% increase), adding less than 0.8 ms per cost call during online search.

## Key Experimental Results

### Main Results
RC-aux is evaluated across five pixel-based goal-conditioned control tasks (TwoRoom, Reacher, Push-T, Wall, and Cube). Results are averaged across five fixed evaluation groups (50 episodes per group), benchmarking against LeWM baselines, continuation controls (LeWM-cont), pre-trained visual world models (DINO-WM), and offline RL/IL algorithms.

| Dataset | Metric | Ours (RC-aux) | LeWM-cont / LeWM (Baseline) | Prev. SOTA (DINO-WM) | Gain |
|---|---|---|---|---|---|
| TwoRoom | Success Rate (%) | **98.0 ± 1.4** | 88.8 ± 3.0 | 100.0 | +9.2 |
| Reacher | Success Rate (%) | **87.2 ± 6.4** | 82.8 ± 7.2 | 79.0 | +4.4 |
| Push-T | Success Rate (%) | **90.8 ± 3.3** | 91.2 ± 3.9 | 74.0 (DINO+prop: 92.0) | -0.4 |
| Wall | Success Rate (%) | **83.6 ± 3.6** | 50.4 ± 6.5 | 96.0 | **+33.2** |
| Cube | Success Rate (%) | **76.0 ± 7.5** | 72.8 ± 5.2 | 86.0 | +3.2 |

In the robot manipulation benchmark LIBERO-Goal (paired with an OFT-style action chunking head), RC-aux achieves a mean success rate of **0.812** under the standard non-repeat protocol (vs. 0.712 for LeWM), and **0.864** with repeat tuning.

### Ablation Study
The ablation isolates the contribution of training-time representation correction ($\lambda_{\mathrm{plan}} = 0$) from test-time reachability-aware search ($\lambda_{\mathrm{plan}} > 0$):

| Task | LeWM-family Control | RC-aux ($\lambda_{\mathrm{plan}}=0$, Repr. Only) | RC-aux Full ($\lambda_{\mathrm{plan}}>0$, Full Model) | Note |
|---|---|---|---|---|
| Wall | 50.4 ± 6.5 | 72.4 ± 3.6 | **83.6 ± 3.6** | Training correction yields +22.0% gain; planner gating provides additional +11.2% |
| TwoRoom | 88.8 ± 3.0 | 93.2 ± 1.1 | **98.0 ± 1.4** | Consistent additive improvements with reduced variance |
| Reacher | 82.8 ± 7.2 | 81.2 ± 5.4 | **87.2 ± 6.4** | Primarily benefits from search-time reachability gating |

### Key Findings
- **Critical in Obstacle-Constrained Geometries**: The most substantial gain occurs on Wall (+33.2%), where physical barriers cause Euclidean distance to severely diverge from actual reachable action steps.
- **Intrinsic Representation Improvement**: Even when test-time reachability gating is deactivated ($\lambda_{\mathrm{plan}} = 0$), the RC-aux trained model achieves 72.4% on Wall (vs. 50.4% baseline), demonstrating that multi-horizon prediction and temporal hard negatives fundamentally reshape the latent manifold.
- **Negligible Computational Overhead**: Unlike DINO-WM which requires a frozen DINOv2-S/14 encoder with 42.18M active scoring parameters taking over 4500 ms per call, RC-aux requires only 18.71M parameters and ~35 ms per call, introducing zero external pretraining dependencies.

## Highlights & Insights
- **Temporal Hard Negative Formulation**: Sampling same-trajectory pairs under insufficient action budgets uniquely identifies budget-dependent reachability, preventing trivial trajectory-matching degenerate solutions.
- **Orthogonal Training-Inference Alignment**: Multi-horizon rollouts constrain compounding dynamic drift while soft reachability gating prunes infeasible shortcuts at inference time.
- **Backbone-Agnostic Representation Transfer**: Beyond CEM-based trajectory planning, the learned representation significantly enhances downstream imitation learning heads on complex robotic tasks like LIBERO-Goal.

## Limitations & Future Work
- **Empirical Proxy Reliance**: Reachability labels are derived from offline trajectory offsets rather than the true underlying MDP shortest-path distance, making label accuracy dependent on dataset coverage.
- **Heuristic Cost Modulation**: The search-time reachability gate relies on multiplicative discounting rather than full uncertainty-aware, decision-theoretic feasibility verification.
- **Future Directions**: Exploring asymmetric quasimetric latent geometries, incorporating predictive uncertainty estimation, and scaling to complex dual-arm robotic manipulation.

## Related Work & Insights
- **vs. LeWorldModel (LeWM)**: LeWM stabilizes JEPA world modeling via SIGReg but suffers from spatial shortcut failures; RC-aux preserves its backbone and adds multi-horizon and reachability objectives.
- **vs. DINO-WM / PLDM**: DINO-WM relies on frozen external visual foundation models with substantial computational overhead; RC-aux trains end-to-end lightweight representations from scratch with comparable efficacy.
- **vs. Quasimetric & Temporal Straightening**: Rather than enforcing unconditional curvature flattening or static value metrics, RC-aux conditions explicitly on action budget $h$, directly matching model predictive control horizons.

## Rating
- Novelty: ⭐⭐⭐⭐ [Insightful formulation of temporal hard negatives and budget-conditioned reachability gating]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated on 5 pixel-control tasks, detailed ablations, runtime benchmarking, and LIBERO-Goal]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear theoretical grounding, well-structured exposition, and rigorous empirical validation]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, plug-and-play blueprint for transforming predictive latent models into plannable agents]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] DRILL: Training World Models to Improve Policies, Not Predict Pixels](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/drill_training_world_models_to_improve_policies_not_predict_pixels/)
- [\[NeurIPS 2026\] EpicWorldModel: Exploration-driven Planning with Latent World Models](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/epicworldmodel_exploration_driven_planning_with_latent_world_models/)
- [\[NeurIPS 2026\] Self-Improving World Modelling with Latent Actions](self-improving_world_modelling_with_latent_actions.md)
- [\[NeurIPS 2026\] Inverting the Bellman Equation: From Q-Values to World Models](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/inverting_the_bellman_equation_from_q_values_to_world_models/)
- [\[NeurIPS 2026\] Inverting the Bellman Equation: From $Q$-Values to World Models](https://en.papernotes.org/NeurIPS2026/reinforcement_learning/inverting_the_bellman_equation_from_q-values_to_world_models/)

</div>

<!-- RELATED:END -->
