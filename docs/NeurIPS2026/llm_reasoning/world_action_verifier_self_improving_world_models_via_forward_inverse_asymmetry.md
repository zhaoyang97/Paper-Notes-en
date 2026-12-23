---
title: >-
  [Paper Note] World Action Verifier: Self-Improving World Models via Forward-Inverse Asymmetry
description: >-
  [NeurIPS 2026][Reasoning][world models] Addressing poor generalization and action-following hallucinations in world models under scarce action-labeled interaction data, this paper proposes World Action Verifier (WAV), an asymmetric forward-inverse verification cycle that leverages video subgoal generation and sparse inverse dynamics to achieve sample-efficient self-improvement without expensive human demonstrations.
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "world models"
  - "inverse dynamics"
  - "self-improvement"
  - "active exploration"
  - "embodied AI"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_reasoning/world_action_verifier_self_improving_world_models_via_forward_inverse_asymmetry/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_reasoning/world_action_verifier_self_improving_world_models_via_forward_inverse_asymmetry/) for clean math rendering, diagrams, and cross-venue search.

# World Action Verifier: Self-Improving World Models via Forward-Inverse Asymmetry

**Conference**: NeurIPS 2026  
**arXiv**: [2604.01985](https://arxiv.org/abs/2604.01985)  
**OpenReview**: [https://openreview.net/forum?id=tWNWfy455E](https://openreview.net/forum?id=tWNWfy455E)  
**Code**: [https://world-action-verifier.github.io](https://world-action-verifier.github.io)  
**Area**: Robotics & Embodied AI  
**Keywords**: world models, inverse dynamics, self-improvement, active exploration, embodied AI  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_reasoning/world_action_verifier_self_improving_world_models_via_forward_inverse_asymmetry/](https://en.papernotes.org/NeurIPS2026/llm_reasoning/world_action_verifier_self_improving_world_models_via_forward_inverse_asymmetry/)  

## TL;DR
Addressing poor generalization and action-following hallucinations in world models under scarce action-labeled interaction data, this paper proposes World Action Verifier (WAV), an asymmetric forward-inverse verification cycle that leverages video subgoal generation and sparse inverse dynamics to achieve sample-efficient self-improvement without expensive human demonstrations.

## Background & Motivation
General-purpose world models—action-conditioned forward dynamics models predicting future environmental states from actions or action chunks—serve as foundational engines for scalable policy evaluation, offline reinforcement learning, and test-time planning in embodied artificial intelligence. However, building reliable world models remains bottlenecked by the challenge of action following: ensuring that predicted transitions faithfully respect physical interactions dictated by arbitrary actions. Unlike policy optimization, which primarily concentrates on high-return optimal actions, a robust world model must provide calibrated transitions across an expansive distribution of suboptimal, exploratory, and random actions encountered during policy search. In physical robotics, collecting such dense action-labeled interaction data is prohibitively expensive, labor-intensive, and inherently risky, leading models trained on sparse datasets to generate visually plausible yet physically ungrounded hallucinations in under-explored action regimes.

To enhance sample efficiency under constrained robot data budgets, conventional exploration paradigms rely either on on-policy exploration or info-max exploration guided by predictive uncertainty or learning progress. Nevertheless, these strategies depend on the internal epistemic states of the forward world model itself to score candidate interactions before collection. This reliance introduces an inescapable verification tension: self-assessment mechanisms remain relatively well-calibrated in well-explored regimes where additional data are largely redundant, but break down severely in under-explored regions where accurate verification is most critically needed, rendering the model incapable of distinguishing genuine information gains from blind hallucinations.

This work departs from single-model introspection by exploiting the fundamental statistical and distributional asymmetries between forward prediction and inverse inference via Bayesian factorization: while dense forward state prediction across high-dimensional scenes is statistically unstable and vulnerable to stochastic visual noise, verifying whether a target state is reachable via an action requires reasoning only over a compact set of agent-centric features. **Core idea: decompose action-conditioned state prediction into video-prior-verified state plausibility and sparse-inverse-dynamics-verified action reachability, organizing an asymmetric goal-oriented cycle that reliably prioritizes informative transitions for autonomous self-improvement.**

## Method

### Overall Architecture
World Action Verifier (WAV) establishes an active self-improvement framework for action-conditioned world models in a semi-supervised regime with scarce action-labeled robot data $\mathcal{D}_{\mathrm{act}}$ and abundant action-free video data $\mathcal{D}_{\mathrm{vid}}$. Grounded in the Bayesian factorization $p(s^{t+1} \mid s^t, a^t) \propto p(s^{t+1} \mid s^t) \cdot p(a^t \mid s^t, s^{t+1})$, WAV decomposes model verification into three coordinated components: (1) an action-free video prior acting as a diverse subgoal generator $g_\phi$; (2) a sparse inverse dynamics model (IDM) $h_\psi$ that infers underlying actions from action-relevant state slices; and (3) the forward world model $f_\theta$ slated for continuous refinement.

Rather than sampling candidate actions and rolling out forward predictions (which produces off-manifold divergence when the world model is undertrained), WAV executes a goal-oriented verification cycle: the video prior first samples plausible future subgoals from the current state; the sparse IDM subsequently infers the latent action required to attain each candidate subgoal; finally, the forward world model executes an imaginary rollout conditioned on the inferred action. By evaluating the discrepancy between the proposed subgoal and the forward rollout, WAV quantifies model surprise, prioritizes the most informative transitions for real-world interaction, and iteratively updates both the world model and the inverse model.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Current Environment State s^t"] --> B["Action-Free Video Subgoal Generation via Distributional Asymmetry<br/>Video prior g_phi samples K plausible future subgoals"]
    B --> C["Sparse Inverse Dynamics Inference via Dimensional Asymmetry<br/>Sparse model h_psi focuses on agent-centric features to recover action candidates"]
    C --> D["Goal-Oriented Forward-Inverse Cycle Verification<br/>World model f_theta executes forward rollout and calculates disagreement error"]
    D -->|Select maximum error action a*| E["Informative Transition Execution and Self-Improving Loop<br/>Execute informative interaction in environment and iteratively refine models"]
```

### Key Designs

**1. Action-Free Video Subgoal Generation via Distributional Asymmetry: Mitigating Visual Degradation under Sparse Robot Data**

High-dimensional generative world models fine-tuned solely on limited robot trajectories frequently suffer from catastrophic forgetting, yielding blurry, physically degenerate rollouts. WAV leverages the distributional asymmetry that raw video data on the web are orders of magnitude more plentiful than action-labeled robot datasets. It abstracts the marginal transition prior $p(s^{t+1} \mid s^t)$ into an action-free subgoal generator $g_\phi(s^{t+1} \mid s^t)$ pretrained directly on the large video corpus $\mathcal{D}_{\mathrm{vid}}$. To mitigate compounding temporal errors across long horizons, $s^{t+1}$ is instantiated as a temporally spaced subgoal attained over an action chunk. For any given state $s^t$, $g_\phi$ samples a diverse set of $K$ visually plausible future subgoals:
$$\{\tilde{s}^{t+1}_{k}\}_{k=1}^{K} \sim g_{\phi}(\cdot \mid s^{t})$$
This step ensures that all candidate targets evaluated downstream reside strictly on the manifold of natural environment dynamics, preventing the verification cycle from wasting exploration budgets on unrealistic states.

**2. Sparse Inverse Dynamics via Dimensional Asymmetry: Ensuring Low-Variance Action Inference under Scene Complexity**

In visual manipulation domains, robot control signals primarily affect localized agent-centric entities (such as end-effector pose, joint configurations, and contacted objects), whereas high-dimensional backgrounds and non-interactive scene components comprise the vast majority of raw observation dimensions. Consequently, dense forward world models must model the entire scene, leaving them vulnerable to extraneous environmental stochasticity. Exploiting the dimensional asymmetry between full state dimensions and compact action-relevant slices ($d_z \ll d_s$), WAV incorporates a learnable mechanism sparsity mask $M$ into the inverse dynamics model:
$$\hat{a}^{t} = h_{\psi}\left(M \odot s^{t}, M \odot s^{t+1}\right)$$
Theoretically (Proposition 3.1), under an ordinary least squares linear-Gaussian setup, the expected risk ratio of dense forward prediction error $\mathcal{E}_F$ to sparse inverse verification error $\mathcal{E}_I$ is lower-bounded by:
$$\frac{\mathbb{E}[\mathcal{E}_{F}]}{\mathbb{E}[\mathcal{E}_{I}]} \geq \left(\frac{d_{s}+d_{a}}{2d_{z}}\cdot\frac{d_{s}}{d_{a}}\right) \cdot \left(\frac{\sigma_{s}}{\lambda\,\sigma_{a}}\right)^{2} \cdot \left(\frac{n-2d_{z}-1}{n-(d_{s}+d_{a})-1}\right)$$
This ratio factorizes into three distinct terms: a dimensionality gain, a stochasticity amplification factor, and a finite-sample stability ratio. Furthermore, under time-lagged latent causal models (TLCM), as long as the insulated verification subset $\mathcal{S}$ remains on-support, the sparse IDM reliably identifies missing action labels even on compositional out-of-support (OOS) full-scene transitions, ensuring that verification error reflects genuine forward dynamics deficiency rather than action ambiguity.

**3. Goal-Oriented Forward-Inverse Cycle Verification: Preventing Hallucinatory Drift in Model Evaluation**

Standard active exploration approaches that sample actions prior to rolling out forward models (action-oriented loops) falter in early training phases: an inaccurate forward model generates degenerate, off-manifold states that instantly disrupt subsequent inverse or uncertainty estimators. WAV establishes a goal-oriented verification cycle that positions the forward world model as the final pressure-tested module. Given candidate subgoals $\tilde{s}^{t+1}_k$ from $g_\phi$, the sparse inverse model infers corresponding candidate actions $\hat{a}^t_k = h_\psi(s^t, \tilde{s}^{t+1}_k)$. The forward world model then rolls out predictions $\hat{s}^{t+1}_k = f_\theta(s^t, \hat{a}^t_k)$. Model discrepancy is quantified as:
$$\hat{\varepsilon}_k = \ell\left(f_{\theta}(s^t, \hat{a}^t_k), \tilde{s}^{t+1}_k\right)$$
WAV selects the action triggering the maximum discrepancy $a^\star = \arg\max_k \hat{\varepsilon}_k$ for execution in the real environment. Because this verification signal is anchored to realistic subgoals, it naturally filters out redundant trivial actions and steers exploration toward transitions that are physically reachable yet poorly modeled by the current world model.

### Loss & Training
The forward world model adopts a recurrent state-space model (RSSM) similar to Dreamer-v3, trained using observation reconstruction loss combined with KL-divergence latent dynamics objectives. The sparse IDM employs a space-time Transformer backbone conditioned on continuous latent actions, trained with an action regression loss regularized by an $\ell_1$ sparsity penalty:
$$\mathcal{L}_{\mathrm{IDM}} = \mathbb{E}\left[\|a^t - \hat{a}^t\|_2^2 + \alpha \|z_a^t\|_1\right]$$
During active self-improvement iterations, $K=16$ candidate subgoals are generated per step. The highest-surprise action sequence is executed in the environment, and the resulting transition tuple is appended to the replay buffer $\mathcal{D}_{\mathrm{act}}$ for iterative joint fine-tuning.

## Key Experimental Results

### Main Results
Evaluations were conducted across discrete MiniGrid tasks and six continuous manipulation benchmarks across RoboMimic (Lift, Can, Square) and ManiSkill (PullCube, PokeCube, LiftPeg). Baselines include Random exploration (RND), Uncertainty-based exploration, Progress-based curiosity, dense inverse models (Vanilla IDM), and an Oracle baseline selecting transitions based on ground-truth successor errors.

Under a constrained budget of 200 interaction trajectories, WAV consistently achieves the lowest 32-step forward observation prediction error (MSE) across all six robotic manipulation tasks:

| Task Benchmark | Metric | Random (RND) | Uncertainty | Progress | Vanilla IDM | WAV (Ours) |
|---|---|---|---|---|---|---|
| RoboMimic Can | 32-step MSE $\downarrow$ | $26.5 \pm 0.7$ | $22.9 \pm 0.6$ | $22.0 \pm 0.6$ | $20.2 \pm 0.2$ | **18.2 ± 0.5** |
| RoboMimic Lift | 32-step MSE $\downarrow$ | $23.3 \pm 0.8$ | $20.7 \pm 0.6$ | $19.6 \pm 0.6$ | $18.3 \pm 0.5$ | **16.4 ± 0.4** |
| RoboMimic Square | 32-step MSE $\downarrow$ | $39.7 \pm 0.8$ | $33.0 \pm 0.7$ | $35.1 \pm 0.7$ | $29.8 \pm 0.7$ | **26.0 ± 0.3** |
| ManiSkill PokeCube | 32-step MSE $\downarrow$ | $30.1 \pm 0.9$ | $25.2 \pm 0.7$ | $27.3 \pm 0.7$ | $23.4 \pm 0.6$ | **22.4 ± 0.5** |
| ManiSkill PullCube | 32-step MSE $\downarrow$ | $24.6 \pm 0.8$ | $19.9 \pm 0.5$ | $21.1 \pm 0.6$ | $18.2 \pm 0.5$ | **17.1 ± 0.4** |
| ManiSkill LiftPeg | 32-step MSE $\downarrow$ | $23.4 \pm 0.7$ | $19.4 \pm 0.6$ | $20.5 \pm 0.8$ | $17.5 \pm 0.5$ | **16.8 ± 0.5** |

### Ablation Study
Controlled experiments in the synthetic MiniGrid benchmark systematically isolated each of the three theoretical factors governing forward-inverse asymmetry, verifying the robustness of Sparse IDM against dense World Models and Vanilla IDMs:

| Controlled Factor | Experimental Configuration | World Model / Vanilla IDM Performance | WAV (Sparse IDM) Performance | Empirical Mechanism |
|---|---|---|---|---|
| Sample Size $n$ | Low-data regime ($n=400$) | Prediction accuracy drops significantly | Preserves high accuracy; widest performance gap | Forward estimator degrades when $n$ approaches $d_s+d_a$ |
| State Dimension $d_s$ | Object count increases from 6 to 14 | Rapid monotonic performance degradation | Remains nearly flat and invariant | Action-relevant dimension $d_z$ is invariant; $(d_s+d_a)/2d_z$ dominates |
| Stochasticity $\sigma_s$ | Noisy floor tiles vary from 0 to 4 | Sharp error spikes under visual floor noise | Completely insensitive to observation noise | Background noise inflates $\sigma_s$ while action imprint $\sigma_a$ remains clean |
| OOD Action Generalization | Unseen interaction combos (Toggle/Swap) | Vanilla IDM collapses on compositional OOD | Sparse IDM sustains robust action inference | Learnable sparsity mask decouples causal action features from background |

### Key Findings
- **Monotonic Rank Alignment with Oracle Error**: Evaluating sample difficulty ranking against Oracle ground truth using Spearman ($\rho$) and Kendall ($\tau$) coefficients revealed that WAV verification scores exhibit strong diagonal alignment with true model loss, whereas Uncertainty and Progress baselines show heavy dispersion and frequent rank inversions.
- **Superior Action Following Fidelity**: In the Action Following Score (AFS) metric, WAV substantially outperformed baselines. This confirms that acquiring WAV-prioritized samples forces the world model to preserve distinct dynamical evolutions across distinct actions rather than collapsing into trivial mode predictions.
- **22% Improvement in OOD Policy Refinement**: When evaluated under out-of-distribution visual shifts and novel object/interaction configurations, downstream diffusion policies refined through latent imagination (SAILOR protocol) on WAV-trained world models achieved over 22% higher task rewards, demonstrating a $2\times$ exploration sample efficiency gain.

## Highlights & Insights
- **Decoupled Verification from Generation**: Rather than trying to verify a world model using its own predictions—which creates a self-referential trap—WAV shows that inferring an action from an achievable state change is statistically far more tractable and noise-tolerant than predicting the entire future scene.
- **Natural Alignment with Physical Embodiment**: In robotic tasks, actuation is fundamentally localized to end-effectors and immediate contact interfaces. Enforcing feature sparsity isolates the low-dimensional control manifold, eliminating high-dimensional background clutter from error estimation.
- **Reusable Self-Improvement Blueprint**: By coupling action-free generative priors (plausibility) with sparse inverse models (reachability), WAV offers an extensible architecture to distill trillions of unlabelled internet video frames into robust physical simulators.

## Limitations & Future Work
- **Multi-Pass Inference Computational Overhead**: Each exploration iteration requires three sequential model forward passes (subgoal sampling, inverse inference, and forward rollout). This incurs approximately $3\times$ higher test-time compute than uniform random exploration, motivating future work on shared intermediate representations or early-exit mechanisms.
- **Sensitivity to Strong Contact Back-Action**: The theoretical guarantee assumes the verification subset $\mathcal{S}$ is weakly coupled to the remaining scene. In complex non-rigid interactions (such as manipulating deformable cloth or compliant soft grippers), large contact forces feed back directly into proprioception, potentially violating the source-set insulation assumption.
- **Action Aliasing over Long Horizons**: While effective for short action chunks, long-horizon subgoals could introduce multimodal action ambiguity where multiple distinct trajectories lead to the same visual outcome, requiring expressive multimodal inverse heads.

## Related Work & Insights
- **vs. Curiosity and Uncertainty-Driven Exploration (Pathak et al., Sekar et al.)**: Prior intrinsic exploration relies on ensemble disagreement or error of the forward model itself, which suffers from severe miscalibration in uncharted domains. WAV grounds exploration in an external video prior coupled with inverse cycle consistency.
- **vs. Unified Video-Action Models (CLAM, Vid2World, UniVLA)**: These models typically deploy future generation combined with inverse dynamics directly as an execution policy or data annotator. WAV repurposes this architecture as an external verifier that selectively upgrades action-conditioned world models.
- **vs. Inverse Reward World Model Tuning (RLIR)**: RLIR executes forward rollouts first and checks action recoverability, exposing the inverse model to out-of-distribution hallucinations during early training. WAV's goal-oriented inversion ensures every rollout is anchored to an in-distribution plausible video subgoal.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Identifies fundamental forward-inverse asymmetries and creatively unites video priors with sparse inverse dynamics for world model verification]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Rigorous synthetic controlled variable experiments on MiniGrid combined with six robotic manipulation benchmarks, complete proofs, and extensive ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally clear theoretical formulation, polished prose, and coherent narrative structure throughout]
- Value: ⭐⭐⭐⭐⭐ [Addresses the core vulnerability of action-conditioned world models, providing an actionable roadmap for self-improving physical simulators in embodied AI]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Axiomatic World Modeling for Physics Reasoning](https://en.papernotes.org/NeurIPS2026/llm_reasoning/axiomatic_world_modeling_for_physics_reasoning/)
- [\[ICLR 2026\] Neural Theorem Proving for Verification Conditions: A Real-World Benchmark](../../ICLR2026/llm_reasoning/neural_theorem_proving_for_verification_conditions_a_real-world_benchmark.md)
- [\[CVPR 2026\] Latent Chain-of-Thought World Modeling for End-to-End Autonomous Driving](../../CVPR2026/llm_reasoning/latent_chain-of-thought_world_modeling_for_end-to-end_autonomous_driving.md)
- [\[ICLR 2026\] OpenEstimate: Evaluating LLMs on Reasoning Under Uncertainty with Real-World Data](../../ICLR2026/llm_reasoning/openestimate_evaluating_llms_on_reasoning_under_uncertainty_with_real-world_data.md)
- [\[AAAI 2026\] Improving Value-based Process Verifier via Low-Cost Variance Reduction](../../AAAI2026/llm_reasoning/improving_value-based_process_verifier_via_low-cost_variance_reduction.md)

</div>

<!-- RELATED:END -->
