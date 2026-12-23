---
title: >-
  [Paper Note] ReflectDrive-2: Reinforcement-Learning-Aligned Self-Editing for Discrete Diffusion Driving
description: >-
  [NeurIPS 2026][Autonomous Driving][Discrete Diffusion] ReflectDrive-2 introduces AutoEdit, an in-place token-to-token trajectory self-correction mechanism within a masked discrete diffusion planner, coupled via full-rollout reinforcement learning to achieve 91.0 PDMS on NAVSIM with camera-only input at 30.2 ms latency.
tags:
  - NeurIPS 2026
  - Autonomous Driving
  - Discrete Diffusion
  - Trajectory Planning
  - Reinforcement Learning
date: 2026-10-30
content_hash: c784f932e6a105da
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/autonomous_driving/reflectdrive-2_reinforcement-learning-aligned_self-editing_for_discrete_diffusio/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/autonomous_driving/reflectdrive-2_reinforcement-learning-aligned_self-editing_for_discrete_diffusio/) for clean math rendering, diagrams, and cross-venue search.

# ReflectDrive-2: Reinforcement-Learning-Aligned Self-Editing for Discrete Diffusion Driving

**Conference**: NeurIPS 2026  
**arXiv**: [2605.04647](https://arxiv.org/abs/2605.04647)  
**Paper**: [https://arxiv.org/abs/2605.04647](https://arxiv.org/abs/2605.04647)  
**Area**: Autonomous Driving  
**Keywords**: Autonomous Driving Planning, Discrete Diffusion, Self-Editing (AutoEdit), Reinforcement Learning Fine-Tuning, VLA Planner  
**Web**: [https://en.papernotes.org/NeurIPS2026/autonomous_driving/reflectdrive-2_reinforcement-learning-aligned_self-editing_for_discrete_diffusio/](https://en.papernotes.org/NeurIPS2026/autonomous_driving/reflectdrive-2_reinforcement-learning-aligned_self-editing_for_discrete_diffusio/)  

## TL;DR
ReflectDrive-2 introduces a masked discrete diffusion planner for autonomous driving that represents trajectories as discrete tokens and performs in-place self-editing (AutoEdit) without auxiliary networks, using full-rollout reinforcement learning to amplify the post-editing gain from +0.3 to +1.9 PDMS and reaching 91.0 PDMS on NAVSIM with camera-only input at 30.2 ms latency on NVIDIA Thor.

## Background & Motivation
End-to-end autonomous driving policies trained via imitation learning frequently face safety and feasibility failures in complex driving environments. Crucially, these planning errors are rarely arbitrary; rather, they concentrate heavily along two structured geometric axes: longitudinal speed misjudgments (such as overshooting, under-progress, or late deceleration) and lateral heading drifts (such as lane deviation, corner clipping, or boundary violations). These errors stem directly from the covariate shift accumulated during imitation learning. While traditional continuous diffusion planners require tens of iterative denoising steps to reverse continuous Gaussian noise without explicit semantic correction capability, autoregressive vision-language-action (VLA) planners suffer from sequential token-by-token decoding where any trajectory revision requires an expensive, full-sequence regeneration.

Masked discrete diffusion offers an appealing alternative because it natively supports in-place rewriting: any subset of discrete trajectory tokens can be re-masked or revised directly by the same underlying model without auxiliary refinement heads. However, simply stacking an inference-time self-editing step on top of a supervised drafter yields negligible closed-loop performance improvements. Under purely supervised training, the drafting and editing phases remain fundamentally decoupled: the drafter optimizes its own token imitation loss without any incentive to emit "revisable" candidates, while the editor learns only to correct synthetic perturbations without closed-loop feedback on which rewrites improve actual driving safety and progress.

To bridge this disconnect, this work reframes motion planning as an integrated decision–draft–reflect rollout within a unified discrete token space. **Core idea: train an in-place token-to-token editing mechanism (AutoEdit) against structure-aware longitudinal and lateral failure perturbations, and co-adapt the drafter and editor via reinforcement learning over the full composed rollout, ensuring that a single terminal driving reward guides both candidate drafting and reflective correction.**

## Method

### Overall Architecture
ReflectDrive-2 takes multimodal driving context as input, comprising panoramic visual tokens from surround cameras across two temporal frames, route-level natural language navigation instruction tokens, and ego-vehicle kinematic state tokens. The planning pipeline proceeds through three coupled phases: first, a goal-point prediction head predicts a discrete BEV goal posterior, from which candidate goal tokens are sampled via non-maximum suppression (NMS) to represent high-level behavioral hypotheses (such as lane following, yielding, or overtaking). Second, fixing the selected goal token as a behavior anchor, a masked discrete diffusion decoder generates an initial trajectory draft in parallel over a few parallel unmasking rounds. Third, AutoEdit inspects the draft's token-level confidence and performs in-place token-to-token replacement on low-confidence non-goal tokens, yielding the finalized plan.

Across the entire model, vision, instruction, ego-state, and trajectory tokens share a unified Transformer backbone. To maximize deployment efficiency on edge compute platforms, the architecture employs causal self-attention over the context prompt to permit cross-phase KV cache reuse, block-wise bidirectional attention over the action tokens to ensure parallel denoising fidelity, and a specialized compact Action-Expert FFN for trajectory decoding.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Driving Context<br/>Surround Images + Navigation Tokens + Ego State"] --> B["Goal Posterior Sampling & NMS<br/>Behavioral Hypothesis Generation"]
    B --> C["Goal-Conditioned Masked Diffusion Drafting<br/>Parallel Decoding with Fixed Goal Anchor"]
    C --> D["Structure-Aware AutoEdit In-Place Reflection<br/>Direct Token-to-Token Confidence Rewriting"]
    D --> E["Full-Rollout Reinforcement Learning Alignment<br/>Joint Credit Assignment via Terminal PDMS Reward"]
    E --> F["Safe & Compliant Executable Trajectory Output"]
```

### Key Designs

**1. Goal-Conditioned Masked Discrete Diffusion Drafting: Decoupling Behavioral Hypotheses from Trajectory Generation**
Standard diffusion planners frequently struggle with multimodal mode collapse or over-smoothing across incompatible routes. ReflectDrive-2 discretizes the 4-second future ego trajectory into 8 waypoints, each mapped to discrete longitudinal and lateral BEV coordinate tokens, forming a length-$L=16$ action sequence $\bm{x}_0=[x_1,y_1,\ldots,x_8,y_8]$ where the final coordinate pair $(x_8, y_8)$ anchors the behavioral destination. The network first predicts a goal-point posterior over discrete BEV coordinates, from which top-$k$ sampling followed by spatial NMS extracts distinct macroscopic behavioral hypotheses. During trajectory drafting, the chosen goal token is pinned into the sequence while the remaining 14 trajectory tokens are initialized as `[MASK]`. The model decodes them in parallel over a small budget of denoising rounds (e.g., 3 rounds), committing the most confident tokens at each round and decoupling generation latency from sequence length.

**2. Structure-Aware AutoEdit: In-Place Token-to-Token Editing Along Driving Failure Axes**
Unlike traditional masked diffusion editors that force modified positions back into `[MASK]` tokens, AutoEdit operates as a direct token-to-token rewrite operator without re-masking. During supervised training, clean expert waypoint trajectories $\bm{z}_0$ are subjected to structure-aware perturbation operators $\mathcal{T}$ that mirror the primary failure modes of imitation learning: longitudinal progress scaling and lateral heading rotation:
$$
\tilde{\bm{z}}_i = \mathrm{Interp}(\bm{z}_0, \beta d_i), \quad \beta \sim \mathcal{U}(\beta_{\min}, \beta_{\max}), \qquad \tilde{\bm{z}}_i = \mathbf{R}(\alpha)\bm{z}_i, \quad \alpha \sim \mathcal{U}(-\alpha_{\max}, \alpha_{\max})
$$
Once tokenized into $\tilde{\bm{x}}_0$, the model is supervised to recover the original clean tokens via cross-entropy loss $\mathcal{L}_{\mathrm{SAP}}$. At inference time, AutoEdit consumes the drafted concrete tokens $\bm{x}^{(k)}$, predicts replacement candidate tokens $\hat{\bm{x}}^{(k+1)}$, and applies a confidence-gated commit mask $\bm{m}^{(k)}$:
$$
\bm{x}^{(k+1)} = \bm{m}^{(k)} \odot \hat{\bm{x}}^{(k+1)} + (1 - \bm{m}^{(k)}) \odot \bm{x}^{(k)}
$$
Because the goal token remains fixed and no positions revert to `[MASK]`, the trajectory retains its topological continuity while fine-tuning problematic waypoints in-place.

**3. Full-Rollout Reinforcement Learning: Joint Credit Assignment across Drafting and Editing**
Supervised training on synthetic perturbations does not incentivize closed-loop reward alignment. ReflectDrive-2 models trajectory generation as a full draft-and-edit rollout $\rho_g=(\bm{x}_g^0, \ldots, \bm{x}_g^{S_{\mathrm{draft}}}, \ldots, \bm{x}_g^{S_{\mathrm{draft}}+S_{\mathrm{edit}}})$. During policy optimization, intermediate drafts receive no independent reward; instead, only the final post-edit trajectory $\tau_g = \mathrm{Detok}(\bm{x}_g^{S_{\mathrm{draft}}+S_{\mathrm{edit}}})$ is evaluated by the closed-loop simulator to compute the terminal driving score $R(\tau_g)$. Using group-relative advantage $A_g = R(\tau_g) - \frac{1}{G}\sum_j R(\tau_j)$, policy gradients are assigned across all transitions that execute concrete token changes:
$$
\delta_{g,p}^s = \mathbf{1}_{\{x_{g,p}^{s+1} \neq x_{g,p}^s\}}, \quad s = 0, \ldots, S_{\mathrm{draft}} + S_{\mathrm{edit}} - 1
$$
This unified credit assignment compels the drafter to produce flexible, revisable drafts whose downstream revisions yield high rewards, while guiding AutoEdit to execute edits that directly maximize closed-loop safety and progress.

**4. Efficient Reflective Decoding Stack and Temporal Alternating Step Decode**
To make reflective planning deployable on resource-constrained vehicle hardware, the authors co-design a dedicated runtime acceleration stack. First, because goal proposal, drafting, and AutoEdit share identical visual and navigation prompt prefixes, the system implements shared-prefix KV cache reuse, rewinding the cache pointer to the prefix boundary to recompute only the compact action block upon token updates. Second, a dedicated Action-Expert FFN slashes the action-branch hidden dimension from 4096 to 1024, paired with a fused on-device CUDA kernel for unmasking, token ranking, and state updates. Third, in streaming video, Alternating Step Decode (ASD) alternates between full-step frames ($1+3+3$ rounds of decision, drafting, and reflection) and lite-step frames ($1+1$ rounds), where the previous plan is transformed into the current ego frame via rigid-body kinematics and updated via a brief AutoEdit pass. This stack achieves a 30.2 ms average latency on NVIDIA Thor with negligible degradation.

### Loss & Training
The training pipeline consists of two stages:
In Stage 1 (Supervised Fine-Tuning, SFT), the overall objective integrates masked trajectory modeling, structure-aware error recovery, and a drivable-area constraint field:
$$
\mathcal{L}_{\mathrm{sup}} = \mathcal{L}_{\mathrm{DLM}} + \lambda_{\mathrm{SAP}} \mathcal{L}_{\mathrm{SAP}} + \lambda_{\mathrm{field}} \mathcal{L}_{\mathrm{field}}
$$
where $\mathcal{L}_{\mathrm{DLM}}$ supervises all action token positions, $\mathcal{L}_{\mathrm{SAP}}$ trains AutoEdit against longitudinal and lateral perturbations, and $\mathcal{L}_{\mathrm{field}}$ applies a log-barrier spatial penalty to probability mass placed outside drivable areas.
In Stage 2 (Reinforcement Fine-Tuning, RFT), the policy is optimized over the full draft-and-edit rollout using discrete-diffusion policy gradients with group-relative advantage and KL-divergence regularization against the supervised reference model.

## Key Experimental Results

### Main Results
On the NAVSIM closed-loop benchmark (navtest, 136 scenes), ReflectDrive-2 is compared against state-of-the-art end-to-end planners and camera-only VLA models under standard single-trajectory execution.

| Method | Modality | NC ↑ | DAC ↑ | TTC ↑ | Comf. ↑ | EP ↑ | PDMS ↑ |
|--------|----------|------|-------|-------|---------|------|--------|
| UniAD (CVPR 2023) | Camera | 97.8 | 91.9 | 92.9 | 100.0 | 78.8 | 83.4 |
| TransFuser (PAMI 2022) | Camera + LiDAR | 97.7 | 92.8 | 92.8 | 100.0 | 79.2 | 84.0 |
| Hydra-MDP (2024) | Camera + LiDAR | 98.3 | 96.0 | 94.6 | 100.0 | 78.7 | 86.5 |
| DiffusionDrive (CVPR 2025) | Camera + LiDAR | 98.2 | 96.2 | 94.7 | 100.0 | 82.2 | 88.1 |
| GoalFlow (CVPR 2025) | Camera + LiDAR | 98.4 | 98.3 | 94.6 | 100.0 | 85.0 | 90.3 |
| AutoVLA (NeurIPS 2025) | Camera | 98.4 | 95.6 | 98.0 | 99.9 | 81.9 | 89.1 |
| DriveVLA-W0 (2025) | Camera | 98.7 | 99.1 | 95.3 | 99.3 | 83.3 | 90.2 |
| ReCogDrive (2025) | Camera | 97.9 | 97.3 | 94.9 | 100.0 | 87.3 | 90.8 |
| **ReflectDrive-2 (Ours, Single)** | **Camera** | **97.3** | **98.1** | **92.5** | **100.0** | **89.4** | **91.0** |
| ReflectDrive-2 (Best-of-6 Oracle) | Camera | 98.5 | 99.2 | 95.5 | 99.8 | 93.8 | 94.8 |
| Human Driving Reference | Ground Truth | 100.0 | 100.0 | 100.0 | 99.9 | 87.5 | 94.8 |

### Ablation Study
Ablation experiments isolate the interaction between reinforcement learning and AutoEdit, the contribution of individual training losses, and the deployment latency optimizations.

**Table A: Effect of Inference-Time AutoEdit across Training Regimes (Table 3)**

| Training Setting | w/o AutoEdit (PDMS) | w/ AutoEdit (PDMS) | $\Delta$ PDMS Gain |
|------------------|---------------------|--------------------|--------------------|
| Baseline DLM | 84.8 | 85.0 | +0.2 |
| DLM + DACF Field Loss | 87.2 | 87.3 | +0.1 |
| DLM + DACF + AutoEdit Pretraining | 87.7 | 88.0 | +0.3 |
| **DLM + DACF + AutoEdit + Full-Rollout RL** | **89.1** | **91.0** | **+1.9** |

**Table B: Contribution of Supervised Training Components (without test-time AutoEdit, Table 6)**

| Training Objective | NC ↑ | DAC ↑ | TTC ↑ | Comf. ↑ | EP ↑ | PDMS ↑ |
|--------------------|------|-------|-------|---------|------|--------|
| DLM Baseline | 97.5 | 93.9 | 92.8 | 99.5 | 79.5 | 84.8 |
| + Drivable Area Field Loss ($\mathcal{L}_{\mathrm{field}}$) | 97.4 | 97.0 | 93.1 | 99.9 | 81.4 | 87.2 |
| + Structure-Aware Perturbation ($\mathcal{L}_{\mathrm{SAP}}$) | 97.8 | 96.7 | 93.6 | 99.9 | 82.2 | 87.7 |
| + Full-Rollout Reinforcement Learning (RFT) | 96.3 | 97.9 | 88.9 | 99.7 | 89.3 | 89.1 |

**Table C: End-to-End Latency Breakdown on NVIDIA Thor (Table 1)**

| Optimization Stage | Prefill + Decision (ms) | Decode (ms) | Total Latency (ms) |
|--------------------|-------------------------|-------------|--------------------|
| Baseline Stack | 14.4 | 56.8 | 71.2 |
| + Merged Infer | 13.8 | — | 70.6 |
| + Shared-Prefix KV Reuse | — | 42.2 | 56.0 |
| + Action-Expert FFN | — | 29.6 | 43.4 |
| + Fused CUDA Unmasking Kernel | — | 27.3 | 41.1 (full-step) |
| + Alternating Step Decode (ASD) | 9.8 | 9.5 | 19.3 (lite-step) |
| **Average End-to-End Latency** | **—** | **—** | **30.2 (average)** |

### Key Findings
- **RL unlocks the efficacy of in-place self-editing**: In purely supervised settings, inference-time AutoEdit yields at most +0.3 PDMS, regardless of perturbation pretraining. Coupling the full draft-and-edit rollout with closed-loop RL magnifies this improvement to +1.9 PDMS (reaching 91.0), demonstrating that drafter and editor must co-adapt under a unified reward.
- **Substantial ego-progress gains without safety degradation**: ReflectDrive-2 achieves an Ego Progress (EP) score of 89.4 (higher than all camera and LiDAR baselines), while maintaining 98.1 DAC and 100.0 comfort. The self-editing loop actively corrects overly conservative slow-downs and corner clipping.
- **High-fidelity multimodality in goal-point proposals**: Under Best-of-6 Oracle selection, ReflectDrive-2 reaches 94.8 PDMS, exactly matching human driver performance on NAVSIM and validating that the goal posterior captures genuinely diverse behavioral options.

## Highlights & Insights
- **Homogeneous token-space in-place reflection**: Rather than introducing external critic models or auxiliary regression heads, AutoEdit exploits the native rewritability of discrete masked diffusion, using identical model weights to refine low-confidence tokens in-place.
- **Full-rollout credit propagation**: Assigning terminal driving rewards across the combined drafting and reflection sequence resolves the multi-stage training misalignment inherent in conventional modular or cascade systems.
- **Dual spatial-temporal role of AutoEdit**: By incorporating coordinate frame shifts, the intra-frame token editor seamlessly doubles as an inter-frame temporal refiner in streaming execution, cutting inference overhead on lite frames to 19.3 ms.

## Limitations & Future Work
- **Spatial discretization boundaries**: Discretizing waypoints into discrete BEV coordinate bins provides robust token-space editability but naturally bounds spatial resolution by the bin size. Future extensions could incorporate continuous offset residual heads.
- **Simulation reward fidelity**: Post-training relies on NAVSIM's PDMS planning score, which serves as an efficient proxy but may not fully capture nuanced, highly reactive multi-agent interactive dynamics.
- **Perturbation diversity**: The current synthetic perturbations focus primarily on single-agent longitudinal and lateral dynamics; incorporating complex multi-agent interaction failures (e.g., cut-in yielding, gap negotiation) could further bolster safety in dense traffic.

## Related Work & Insights
- **vs DriveFine (Dang et al., 2026)**: DriveFine adds an external refinement module to masked diffusion driving VLAs but optimizes the refiner independently from the drafter; ReflectDrive-2 unifies drafting and AutoEdit into a single policy rollout under joint reinforcement learning, amplifying editing gains.
- **vs Continuous Diffusion Planners (DiffusionDrive, GoalFlow)**: Continuous planners require 20+ reverse denoising steps with high latency; ReflectDrive-2 generates trajectories in 3 unmasking steps and 1 AutoEdit step, achieving 30.2 ms runtime on NVIDIA Thor via prefix caching.
- **vs Autoregressive VLA Planners (AutoVLA, ReCogDrive)**: Autoregressive models decode waypoints sequentially and cannot perform local edits without full re-rollouts; ReflectDrive-2 enables direct, parallel in-place token updates.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of masked discrete diffusion in-place token rewriting with full-rollout RL for autonomous driving]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Exhaustive closed-loop evaluation on NAVSIM, rigorous component ablations, and real-time validation on edge hardware]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical formulation, structured progression from problem formulation to algorithmic co-design]
- Value: ⭐⭐⭐⭐⭐ [Provides a practical, deployable, and high-performance paradigm for real-time VLA planning in production vehicles]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] ReconDreamer-RL: Enhancing Reinforcement Learning via Diffusion-based Reconstruction](https://en.papernotes.org/ECCV2026/autonomous_driving/recondreamer-rl_enhancing_reinforcement_learning_via_diffusion-based_reconstruct/)
- [\[ICLR 2026\] Discrete Diffusion for Reflective Vision-Language-Action Models in Autonomous Driving](../../ICLR2026/autonomous_driving/discrete_diffusion_for_reflective_vision-language-action_models_in_autonomous_dr.md)
- [\[NeurIPS 2026\] PointForward: Feedforward Driving Reconstruction through Point-Aligned Representations](pointforward_feedforward_driving_reconstruction_through_point-aligned_representa.md)
- [\[NeurIPS 2026\] CRAFT: Counterfactual-to-Interactive Reinforcement Fine-Tuning for Driving Policies](craft_counterfactual-to-interactive_reinforcement_fine-tuning_for_driving_polici.md)
- [\[ECCV 2026\] HAD: Combining Hierarchical Diffusion with Metric-Decoupled RL for End-to-End Driving](https://en.papernotes.org/ECCV2026/autonomous_driving/had_combining_hierarchical_diffusion_with_metric-decoupled_rl_for_end-to-end_dri/)

</div>

<!-- RELATED:END -->
