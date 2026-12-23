---
title: >-
  [Paper Note] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning
description: >-
  [ICLR 2027][Robotics & Embodied AI][Robotic World Models] Diagnoses off-expert action-following failures in robotic world models via WorldEcho and aligns action-conditioned generation via WorldSync for downstream policy improvement.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Robotic World Models
  - Action-Conditioned Generation
  - Policy Learning
date: 2026-12-19
content_hash: ee7752f41b0df26f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con/) for clean math rendering, diagrams, and cross-venue search.

# Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning

**Conference**: ICLR 2027  
**arXiv**: [2608.24885](https://arxiv.org/abs/2608.24885)  
**OpenReview**: [https://openreview.net/forum?id=7J91hd103b](https://openreview.net/forum?id=7J91hd103b)  
**Area**: Robotics & Embodied AI  
**Keywords**: robotic world models, action-conditioned video generation, action-following evaluation, policy post-training, embodied AI  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con/](https://en.papernotes.org/ICLR2027/robotics/do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con/)  

## TL;DR
This paper introduces WorldEcho, a benchmark that evaluates visual integrity and $\mathrm{SE}(3)$ end-effector trajectory alignment across demonstrated and off-expert actions, and proposes WorldSync, an alignment framework that reduces integrity-gated error on RoboTwin and improves downstream policy success in simulation and across four real-robot tasks.

## Background & Motivation
Action-conditioned world models (AC-WMs) are increasingly deployed as learned simulators for evaluating and post-training Vision-Language-Action (VLA) policies, as in VLAW, WM-DAgger, and WoVR, reducing the cost of real-world interaction. Yet downstream policy gains do not verify that generated futures actually obey the queried numerical actions: synthetic rollouts can still benefit policy training purely as visual augmentation even when their action responses are inaccurate. Existing world-model benchmarks—including EWMBench, WorldArena, RoboWM-Bench, and MiraBench—focus largely on perceptual quality, semantic consistency, recovered-action executability, or task-level failure detection, leaving systematic comparison against action-specific ground truth across broad numerical actions underexplored.

The core tension is that a world model used for policy evaluation and improvement must faithfully simulate arbitrary feasible off-expert actions—including suboptimal or failure-inducing trajectories—yet standard AC-WMs are fine-tuned predominantly on expert demonstrations. When queried with off-expert actions, expert-trained models exhibit two distinct failure modes: visual collapse (distorted, blurred, or disappearing arms) and visually plausible but action-inconsistent motion (optimistically hallucinating expert success despite failing commands). Across six expert-trained world models, switching from demonstrated to off-expert queries increases integrity-gated error by 0.022–0.048 m, simultaneously degrading raw trajectory accuracy and visual pass rates.

To close the diagnose–improve–validate loop, the authors first establish a simulator-grounded diagnostic benchmark and then constrain action-conditioned video diffusion across data coverage, intermediate representations, and counterfactual action pairs. **Core idea: evaluate off-expert action following via visual-integrity-gated $\mathrm{SE}(3)$ trajectory alignment (WorldEcho), and align action-conditioned generation through expanded action coverage, a training-only Action-Forcing Expert (AFE) for kinematic feature grounding, and Intervention-Effect (IE) supervision across paired trajectories sharing observations and noise (WorldSync).**

## Method

### Overall Architecture
The paper follows a three-stage diagnose–improve–validate pipeline. WorldEcho generates multi-category action queries, replays each query in RoboTwin to obtain exact ground-truth futures, and scores rollouts via a visual integrity gate paired with pose-aware $\mathrm{SE}(3)$ trajectory alignment. Guided by these failures, WorldSync builds on the Wan2.2-TI2V-5B flow-matching video backbone with expanded off-expert action coverage, Action AdaLN conditioning, and two training-only auxiliary objectives—AFE and IE—that are discarded at inference. Finally, the aligned world model is plugged into a filtered iterative policy-improvement loop adapted from VLAW and validated in simulation and on three real-robot platforms.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-View Obs + Instruction + Action Chunk"] --> B["WorldEcho Evaluation Protocol<br/>5 Query Categories + Visual Gate + SE(3) NDTW"]
    B -->|Exposes Off-Expert Failures| C["Action Coverage & Action AdaLN<br/>Expert/Off-Expert Mix + Per-Block Modulation"]
    C --> D["Action-Forcing Expert (AFE)<br/>Temporally Aligned Cumulative State Grounding"]
    D --> E["Intervention-Effect (IE) Supervision<br/>Shared-Noise Paired Action Velocity Alignment"]
    E -->|Aux Branches Removed at Inference| F["Aligned World Model & Policy Improvement"]
```

### Key Designs

**1. WorldEcho Evaluation Protocol: Separating Visual Collapse from Action Mismatch**

To expose failures hidden by expert-only replay, WorldEcho constructs 1,750 queries across 50 RoboTwin tasks spanning five categories: Demonstrated Action (in-distribution baseline) plus four feasibility-filtered off-expert categories—Cross-State Replay (expert actions transferred to a different initial state), Local Perturbation (bounded variations around expert commands), Policy Rollout (actions from learned policies), and Feasible-Space Sampling (broad valid commands). Every query is replayed from the exact initial state in RoboTwin to produce ground-truth future videos, including unsuccessful outcomes.

Evaluation pairs a four-part visual integrity gate with $\mathrm{SE}(3)$ trajectory alignment. The binary gate $G_{\mathrm{vis}} = G_{\mathrm{quality}} \land G_{\mathrm{motion}} \land G_{\mathrm{EEF}} \land G_{\mathrm{arm}}$ checks MUSIQ image quality ($\tau_q = 0.33$), VFIMamba frame-interpolation motion smoothness ($\tau_m = 0.45$), SAM 3 tracking / text-prompted end-effector visibility, and Qwen3-VL arm integrity. For generated and reference videos, an inverse dynamics model (AnyPos, achieving 3.28 mm translation and $1.42^\circ$ rotation mean error on the 1,750 references) extracts dual-arm $\mathrm{SE}(3)$ poses, and pose-aware Normalized Dynamic Time Warping ($D_{\mathrm{NDTW}}$) computes translation-and-geodesic-rotation discrepancy normalized by warping-path length (not spatial extent, preserving absolute pose error). Visually invalid rollouts receive a fixed failure penalty $\kappa = 0.3$:

$$
S_n = \begin{cases} D_n^{\mathrm{NDTW}}, & G_n = 1, \\ \kappa, & G_n = 0. \end{cases}
$$

Scores are averaged within each task and then macro-averaged across tasks. A human evaluation (11 raters, 100 clips) confirms strong alignment between raw NDTW and human action-following judgments (Spearman $\rho = -0.826$).

**2. Action Coverage & Action AdaLN: Broadening Support with Lightweight Modulation**

Architectural changes alone cannot compensate for narrow expert training data, so WorldSync combines multi-task simulated expert trajectories with all four off-expert families while mixing in a small set of target-domain real-robot demonstrations to preserve visual fidelity. Both simulation and real-robot datasets share a unified 20-dimensional relative Cartesian end-effector action space in the robot base frame (3D translation delta, 6D relative rotation from the first two columns of $\Delta R_t = R_{t+1}R_t^\top$, and 1D gripper opening per arm; extended to 22-DoF joint targets per dexterous hand on TianJi). An optional robotic pretraining stage first optimizes the backbone with flow matching on 1,010.87 hours of interaction data from AgiBot-World-Alpha (511.62 h) and DROID (499.25 h).

To choose the conditioning pathway, the authors benchmark nine mechanisms (six numerical, three rendered RGB trajectory map-based) on the same Wan2.2-TI2V-5B backbone. Surprisingly, explicit image-aligned trajectory maps (Channel Concatenation, ControlNet-style Residual Injection, Sequence Concatenation) do not outperform simple modulation. **Action AdaLN**—which injects low-rank shift, scale, and gate offsets into each DiT block's attention and FFN sublayers—achieves the lowest raw NDTW (0.0137) and gated error (0.0176) at 40k steps while adding only 0.09 TFLOPs of inference compute (compared to 69.39 TFLOPs for Latent Frame and 520.90 TFLOPs for Sequence Concatenation).

**3. Action-Forcing Expert (AFE): Zero-Overhead Kinematic Feature Grounding**

Broader data coverage does not guarantee that intermediate video tokens encode action-induced robot dynamics rather than visual shortcuts. WorldSync therefore attaches a training-only Action-Forcing Expert (AFE) comprising 32 learnable future-step queries processed by eight sequential blocks that read middle DiT backbone layers ($\ell_i = 8 + 2i$, $0 \le i < 8$) across all three camera views, using global query self-attention, video-feature cross-attention, and a feed-forward network.

Two design choices drive AFE's gains: **temporal alignment**, which restricts step-$h$ query cross-attention to its corresponding future latent time slice $j = \lceil h/4 \rceil$, and predicting standardized **initial-relative cumulative state changes** $y_h = (\rho(s_h) - \rho(s_0))/\sigma_\Delta$ rather than absolute states or stepwise increments, supervised by masked MSE $\mathcal{L}_{\mathrm{AFE}}$. AFE never reads actions directly and never writes activations back to the video stream; gradients flow solely through intermediate video features, and the module is removed at inference for zero runtime overhead.

**4. Intervention-Effect (IE) Supervision: Counterfactual Alignment at the Noise Endpoint**

While AFE grounds single rollouts, it does not explicitly constrain how generated futures should change when the conditioned action changes. IE supervision provides this relational signal using paired trajectories that share the current observation $o_0$ and language instruction $c$ but execute different actions $a^A$ and $a^B$. To isolate the action intervention cleanly, both branches are evaluated at the flow-matching noise endpoint $t = 1$ with identical Gaussian noise $x_1^A = x_1^B = \epsilon$, leaving the action sequence as the sole difference.

Because the shared noise $\epsilon$ cancels between the two target flow velocities $(\epsilon - x_0^A)$ and $(\epsilon - x_0^B)$, the ground-truth intervention effect simplifies directly to the clean latent difference $\Delta^* = x_0^B - x_0^A$. Aligning the predicted velocity difference $\Delta_\theta = v_\theta^A - v_\theta^B$ against $\Delta^*$ via

$$
\mathcal{L}_{\mathrm{IE}} = \left\lVert \Delta_\theta - \Delta^* \right\rVert_2^2
$$

explicitly penalizes optimism bias and forces the video backbone to reflect counterfactual action differences in latent space.

### Loss & Training
WorldSync optimizes the sum of flow matching and the two auxiliary objectives:

$$
\mathcal{L} = \mathcal{L}_{\mathrm{FM}} + \lambda_{\mathrm{AFE}}\mathcal{L}_{\mathrm{AFE}} + \lambda_{\mathrm{IE}}\mathcal{L}_{\mathrm{IE}}.
$$

Initialized from Wan2.2-TI2V-5B with frozen VAE and text encoder, all models are fine-tuned for 40k steps on 3-view $320 \times 256$ clips (1 current frame + 32 future frames + 32 actions). For downstream policy improvement, reproducing vanilla VLAW on `rotate_qrcode` caused policy collapse (59% → 46% → 14%) due to visually plausible but action-mismatched hallucinations. The authors therefore introduce two-stage sequential filtering: Robo-Dopamine progress scoring ($s_{\mathcal{R}} > 0.8$) followed by AnyPos-based rotation consistency and gripper-closure proxy filtering ($q_k(z) \le \eta$), then fine-tune Qwen-OFT with L1 behavior cloning over a 1:1:1 mix of cumulative online successes, retained imagined rollouts, and expert demonstrations.

## Key Experimental Results

### Main Results
On 50 RoboTwin tasks (1,750 WorldEcho queries, 40k fine-tuning steps), both WorldSync variants achieve the two lowest integrity-gated errors and highest visual pass rates across all baselines (Table 1). In downstream policy improvement, WorldSync consistently outperforms expert-trained CtrlWorld in simulation and across four real-robot manipulation tasks on three platforms (Table 2).

| Model | Emb. PT | Training Regime | Gated Error ↓ | Raw NDTW ↓ | Visual Pass (%) ↑ | PSNR ↑ | FVD ↓ |
|-------|---------|-----------------|---------------|------------|-------------------|--------|-------|
| CtrlWorld | ✓ | Expert / Expanded | 0.0379 / 0.0293 | 0.0266 / 0.0210 | 95.83 / 96.97 | 19.41 / 20.83 | 113.58 / 69.58 |
| Cosmos-Predict2.5 | ✓ | Expert / Expanded | 0.0551 / 0.0445 | 0.0190 / **0.0127** | 87.09 / 88.80 | 21.10 / **22.95** | 95.69 / 51.89 |
| Cosmos3 | ✓ | Expert / Expanded | 0.0989 / 0.0799 | 0.0572 / 0.0419 | 82.51 / 85.09 | 14.45 / 15.10 | 122.58 / 86.36 |
| DreamDojo | ✓ | Expert / Expanded | 0.0313 / 0.0237 | 0.0210 / 0.0151 | 96.29 / 96.97 | 20.49 / 21.17 | 81.83 / **30.77** |
| Motus | ✓ | Expert / Expanded | 0.0708 / 0.0371 | 0.0548 / 0.0292 | 91.94 / 97.14 | 17.21 / 19.22 | 106.76 / 68.78 |
| LingBotVA | ✓ | Expert / Expanded | 0.0572 / 0.0446 | 0.0473 / 0.0340 | 95.60 / 96.06 | 16.54 / 17.60 | 128.21 / 81.16 |
| WorldSync (no PT) | – | Expanded | 0.0234 | 0.0176 | 97.94 | 21.42 | 46.97 |
| WorldSync (w/ PT) | ✓ | Expanded | **0.0228** | 0.0180 | **98.23** | 21.36 | 45.61 |

| Task (Platform / Rounds) | Initial Policy | CtrlWorld | WorldSync | Gain over CtrlWorld |
|--------------------------|----------------|-----------|-----------|---------------------|
| Bin Dumping (RoboTwin Sim, 100 seeds / 2 rounds) | 52% | 57% | **65%** | +8 pp |
| Cup Stacking (Dual TianJi + Sharpa Hands, 25 trials / 2 rounds) | 48% | 56% | **68%** | +12 pp |
| Box Packing (Dual Simplexity i7 Pro, 25 trials / 1 round) | 40% | 40% | **60%** | +20 pp |
| Bread Placement (Single Franka FR3, 25 trials / 1 round) | 76% | 84% | **96%** | +12 pp |
| Pen Collection (Single Franka FR3, 25 trials / 1 round) | 72% | 64% | **88%** | +24 pp |

### Ablation Study
Component ablation on 10 RoboTwin tasks (40k steps) demonstrates that expanded coverage, IE, and AFE each reduce error, and combining all three achieves the best trajectory alignment and video quality across every perceptual metric.

| Config | Gated Error ↓ | Raw NDTW ↓ | Visual Pass (%) ↑ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FVD ↓ |
|--------|---------------|------------|-------------------|--------|--------|---------|-------|
| Expert Base | 0.0352 | 0.0314 | **98.57** | 21.23 | 0.8585 | 0.1154 | 175.09 |
| Expanded Base | 0.0264 | 0.0204 | 97.86 | 20.66 | 0.8591 | 0.1087 | 141.10 |
| + IE | 0.0214 | 0.0176 | **98.57** | 21.05 | 0.8665 | 0.0963 | 125.92 |
| + AFE | 0.0232 | 0.0172 | 97.86 | 21.30 | 0.8683 | 0.0962 | 118.81 |
| **IE + AFE (Full WorldSync)** | **0.0193** | **0.0138** | 97.86 | **22.33** | **0.8821** | **0.0830** | **105.83** |

### Key Findings
- **Expanded coverage lifts every baseline, with Policy Rollout data contributing the largest marginal drop**: Training on Expanded Action Coverage improves gated error, raw NDTW, and visual pass rate across all six baselines. On the 10-task ablation, Expanded Base cuts gated error by 25.0% and raw NDTW by 35.0%, though PSNR dips slightly (21.23 → 20.66) until auxiliary supervision restores and surpasses it (22.33).
- **AFE and IE provide complementary gains**: Adding IE alone stabilizes visual pass rate (98.57%) and lowers gated error to 0.0214, whereas AFE alone yields lower raw NDTW (0.0172) and FVD (118.81). Combining both further reduces gated error by 9.57% and raw NDTW by 21.68% relative to IE alone; AFE design ablations confirm middle layers + temporal alignment + cumulative change ($s_h - s_0$) outperform absolute or stepwise targets.
- **Better action following yields more usable synthetic rollouts**: Under the same 3,000-rollout budget per round on Bin Dumping, WorldSync passes both progress and action-consistency filters 22.3% more often in Round 1 (553 vs. 452) and 13.0% more often in Round 2 (365 vs. 323), translating into +12–24 pp higher real-robot success than CtrlWorld (which stalled on Box Packing and regressed on Pen Collection).
- **Trajectory accuracy and visual validity trade off**: Expanded Cosmos-Predict2.5 achieves the lowest raw NDTW (0.0127) and highest PSNR (22.95), yet its 88.80% visual pass rate inflates its gated error to 0.0445—demonstrating why evaluating either axis alone is insufficient.

## Highlights & Insights
- **Exact noise cancellation at $t = 1$ for Intervention-Effect supervision**: Evaluating paired action branches at the pure-noise endpoint with shared $\epsilon$ cancels noise identically so the target difference reduces to $x_0^B - x_0^A$, turning counterfactual supervision into a clean, exact regression objective.
- **Zero-inference-overhead kinematic grounding via AFE**: Because AFE neither reads actions nor writes back to video tokens, it acts as a purely training-time probe that forces middle DiT layers to retain 3D robot kinematics; this temporally aligned cumulative-change supervision transfers naturally to camera-controlled video generation and autonomous driving world models.
- **Controlled 9-way action-conditioning benchmark**: Comparing six numerical and three map-based injection mechanisms on the same 5B backbone reveals that simple per-block Action AdaLN sits on the accuracy–compute frontier (+0.09 TFLOPs), outperforming heavy trajectory-map and sequence-concatenation schemes.
- **Candid diagnosis of VLAW collapse**: Rather than glossing over unstable closed-loop self-improvement, the authors document vanilla VLAW's collapse to 14% on `rotate_qrcode` and resolve it with a practical two-stage progress-plus-consistency filter.

## Limitations & Future Work
- **Short-horizon, single-simulator evaluation scope**: As noted by the authors, WorldEcho currently evaluates 32-frame chunks in RoboTwin bimanual tabletop simulation, leaving long-horizon multi-stage contact, diverse embodiments, and open-world scenes for future work.
- **Asymmetric baseline in downstream policy experiments**: Simulation and real-robot policy improvement compares WorldSync only against expert-trained CtrlWorld, without including Expanded-data CtrlWorld or Expanded DreamDojo in the policy loop, making it harder to isolate how much real-robot gain comes from data coverage versus AFE and IE.
- **Permissive visual gate and upstream pose-extractor dependence**: Human agreement analysis shows the four visual checks reject 50%–80% of human-labeled failures, and trajectory scoring relies on AnyPos (3.28 mm mean error) plus a fixed penalty $\kappa = 0.3$; incorporating object-contact physics checks and multi-chunk autoregressive rollout evaluation are promising next steps.

## Related Work & Insights
- **vs MiraBench / WorldArena / EWMBench**: Prior benchmarks focus on perceptual/semantic quality, recovered-action executability, or task-level failure judgments; WorldEcho replays broad numerical off-expert queries in simulation to jointly measure visual integrity and $\mathrm{SE}(3)$ end-effector trajectory alignment.
- **vs CtrlWorld / DreamDojo / Cosmos-Predict2.5**: These systems emphasize large-scale video/egocentric pretraining or alternative conditioning architectures; this paper shows neither conditioning design nor expert data alone fixes off-expert drift without expanded coverage, AFE feature grounding, and IE counterfactual alignment.
- **vs VLAW / WoVR / WM-DAgger**: Prior post-training frameworks demonstrate that world models can improve VLA policies; this work supplies the missing upstream action-following diagnosis and alignment, and shows that unfiltered imagined rollouts can amplify optimism bias and degrade policies.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Sharp problem framing with clean, principled training-only AFE grounding and noise-canceling $t=1$ IE counterfactual supervision.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 6-baseline evaluation, 9-way conditioning study, thorough ablations, human-agreement validation, and 4 real-robot tasks across 3 platforms.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear diagnose–improve–validate narrative with candid reporting of failure modes, VLAW reproduction collapse, and metric trade-offs.
- Value: ⭐⭐⭐⭐⭐ Provides a reusable diagnostic benchmark and alignment toolkit for turning video world models into trustworthy robotic policy simulators.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] CogWAM: Aligning Semantic Cognition with World Action Modeling via Event-Driven Interfaces](cogwam_aligning_semantic_cognition_with_world_action_modeling_via_event-driven_i.md)
- [\[ICLR 2027\] When Do Discrete Actions Make Good Continuous Controllers?](when_do_discrete_actions_make_good_continuous_controllers.md)
- [\[ICLR 2027\] Brain-Conditioned Action Policies for Neural Motor Decoding](brain-conditioned_action_policies_for_neural_motor_decoding.md)
- [\[ICLR 2027\] Long-WAM: Scaling the Context of World-Action Models](long-wam_scaling_the_context_of_world-action_models.md)
- [\[ICLR 2027\] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models](flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models.md)

</div>

<!-- RELATED:END -->
