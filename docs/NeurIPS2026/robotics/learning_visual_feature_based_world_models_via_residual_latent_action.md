---
title: >-
  [Paper Note] Learning Visual Feature-Based World Models via Residual Latent Action
description: >-
  [NeurIPS 2026][Robotics][Visual World Models] Addressing blurriness and collapse in direct feature regression alongside the curse of dimensionality in high-dimensional feature generation, this paper learns compact Residual Latent Actions (RLA) from DINO residuals and predicts them via flow matching, building an accurate, lightweight world model (RLA-WM) that enables actionless video imitation and visual RL entirely inside the world model.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "Visual World Models"
  - "Residual Latent Actions"
  - "Flow Matching"
  - "Robot Manipulation"
  - "Visual Reinforcement Learning"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/learning_visual_feature_based_world_models_via_residual_latent_action/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/learning_visual_feature_based_world_models_via_residual_latent_action/) for clean math rendering, diagrams, and cross-venue search.

# Learning Visual Feature-Based World Models via Residual Latent Action

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07079](https://arxiv.org/abs/2605.07079)  
**Code**: [https://github.com/mlzxy/rla-wm](https://github.com/mlzxy/rla-wm)  
**Area**: Robotics  
**Keywords**: Visual World Models, Residual Latent Actions, Flow Matching, Robot Manipulation, Visual Reinforcement Learning  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/learning_visual_feature_based_world_models_via_residual_latent_action/](https://en.papernotes.org/NeurIPS2026/robotics/learning_visual_feature_based_world_models_via_residual_latent_action/)  

## TL;DR
Addressing blurriness and collapse in direct feature regression alongside the curse of dimensionality in high-dimensional feature generation, this paper learns compact Residual Latent Actions (RLA) from DINO residuals and predicts them via flow matching, building an accurate, lightweight world model (RLA-WM) that enables actionless video imitation and visual RL entirely inside the world model.

## Background & Motivation
World models have emerged as an attractive foundation for robot policy learning, long-horizon planning, and physical reasoning by forecasting how environments transition into the future. Current dominant paradigms predominantly rely on video diffusion models, predicting future visual trajectories in pixel-aligned VAE latent spaces. However, these pixel-space generative models incur severe computational overhead and high inference latency while frequently suffering from physical hallucinations and spatial inconsistencies during fine-grained physical contact. Consequently, deploying them directly for closed-loop, high-frequency robot manipulation and interactive reinforcement learning remains computationally impractical.

To circumvent pixel-level computational bottlenecks and hallucinated dynamics, visual feature-based world models such as DINO-WM and V-JEPA propose predicting future visual representations directly in self-supervised feature spaces (e.g., DINO patch tokens). Visual foundation features naturally preserve spatial geometry and rich semantic information while discarding task-irrelevant high-frequency textures, thereby dampening visual hallucinations. Nevertheless, existing feature-based methods almost universally rely on direct deterministic regression. When handling multi-modal physical contact and complex 3D manipulation dynamics, regression-to-the-mean invariably produces blurred predictions or catastrophic latent collapse. Conversely, falling back onto generative frameworks like diffusion or flow matching directly in token space triggers the curse of dimensionality: a 512×512 image yields approximately 1M dimensions in DINOv3-Large tokens—nearly two orders of magnitude larger than standard Stable Diffusion VAE latents. Directly generating such massive token spaces is notoriously difficult to converge and completely erodes the core efficiency benefits of feature-space world modeling.

Reconciling high-dimensional visual feature representations with the intrinsically low-dimensional manifold of physical state transitions requires a fundamental shift: world models need not generate high-dimensional absolute future states from scratch, but rather model the relative dynamics governing state transitions. **Core idea: learn a compact, self-supervised Residual Latent Action (RLA) directly from DINO feature residuals between frames, predict these compact dynamics via lightweight flow matching, and decode future DINO tokens in a single feedforward pass to build an efficient, collapse-free feature-based world model.**

## Method

### Overall Architecture
The RLA World Model (RLA-WM) aims to accurately predict future visual tokens $s_{t+h}$ given the current DINO tokens $s_t$ and an action chunk $a_{t:t+h}$. The architecture consists of two primary stages: first, an offline self-supervised RLA Autoencoder is trained to compress DINO token residuals $s_{t+h}-s_t$ into a compact latent vector $z$, paired with a decoder that reconstructs future tokens $s_{t+h}$ given $s_t$ and $z$ in a single forward step. Second, a dynamics network integrates current state tokens $s_t$ with robot action embeddings via self-attention to form conditioning context, applies Flow Matching within the compact $z$ space to generate the future residual latent action, and finally decodes the predicted tokens $\hat{s}_{t+h}$.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Inputs: Current State $s_t$ and Action Chunk $a_{t:t+h}$"] --> B["Condition Network<br/>Concatenate Learnable Queries & Self-Attention"]
    B --> C["Residual Latent Action Generation: Flow Matching<br/>Solve ODE over Noise in Compact Latent Space"]
    C --> D["Single-Pass Forward Decoding: Self-Attention Reconstruction<br/>Reconstruct Future Tokens $\hat{s}_{t+h}$ Given $s_t$ and $z_1$"]
    D --> E["Downstream Policy Applications<br/>Minimalist WAM for Actionless Videos / In-Model Visual RL"]
```

### Key Designs

**1. Residual Latent Action Encoding: Capturing Dynamics Bottlenecks on Relative Feature Manifolds**
To resolve the fundamental dilemma between regression blurriness and the curse of dimensionality in full-feature generative modeling, this design shifts the modeling target from absolute future states to relative transitions. Inspired by the velocity field in Schrödinger bridges and relative mesh displacement in physics simulation, the RLA autoencoder takes the token residual $s_{t+h} - s_t$ as input into a 12-layer self-attention encoder $f_{\text{enc}}$. 32 learnable query tokens extract and project the residual into a compact latent vector $z \in \mathbb{R}^{32 \times 64}$ with a total dimensionality of only 2048. The decoder $f_{\text{dec}}$ also uses a 12-layer self-attention architecture, taking only $z$ and the current state $s_t$ to reconstruct $s_{t+h}$ using combined L1 and MSE losses:
$$\mathcal{L}_{\text{AE}} = \|f_{\text{dec}}(z, s_t) - s_{t+h}\|_1 + \|f_{\text{dec}}(z, s_t) - s_{t+h}\|_2^2$$
RLA exhibits three emergent properties: first, predictive sufficiency, where unlike prior latent action methods that serve solely as weak conditions for iterative diffusion, the RLA decoder reconstructs full future DINO tokens with high fidelity in a single forward pass; second, strong generalizability, transferring smoothly across unseen robot embodiments and novel object manipulations even when trained on task-agnostic play data; third, temporal topology, where linearly interpolating between normalized latent $\bar{z}$ and Gaussian noise $\epsilon$ naturally decodes into temporally consistent physical intermediate frames.

**2. Compact Flow-Matching Dynamics: Lightweight Generation Evading Dimensionality Traps**
Once the continuous dynamics manifold is embedded into RLA space, future state prediction is decomposed into conditioned latent generation followed by deterministic feature decoding. An MLP first embeds the action sequence $a_{t:t+h}$ padded to maximum horizon, which is concatenated with current tokens $s_t$ and 32 query tokens to extract conditioning features through an 8-layer self-attention condition network. During flow matching, the fixed condition context is concatenated with a noisy latent $z_\tau = \tau z + (1 - \tau)\epsilon$ where $\epsilon \sim \mathcal{N}(0, I)$ and $\tau \in [0, 1]$, totaling only 64 tokens. The flow network is supervised directly on the linear velocity field:
$$\mathcal{L}_{\text{FM}} = \|\hat{v}(z_\tau, \tau, \text{Cond}) - (z - \epsilon)\|_2^2$$
Because iterative flow matching is entirely confined to the 2048-dimensional RLA space, inference requires only 30 Euler ODE steps over 64 tokens, circumventing repetitive self-attention over millions of feature dimensions. This reduces inference cost to 3.5T FLOPs—orders of magnitude faster than video diffusion models at 1.1P FLOPs—while completely suppressing long-horizon hallucination and regression-to-the-mean collapse.

**3. Downstream Policy Empowerment: Minimalist WAM and Pure In-Model Visual RL**
To directly translate world model dynamics into tangible robotic policy improvements, two distinct application frameworks are introduced:
- **Learning from Actionless Videos (Minimalist WAM)**: Traditional world action models tightly couple action prediction with massive video generation backbones. Here, a standard BC-ResNet policy is extended with a single linear head predicting the RLA vector $\hat{z}$, supervised by the pre-trained RLA encoder. In realistic settings where 95% of training trajectories lack action and proprioceptive labels (only 5% labeled), masking action loss on unlabeled trajectories allows the shared backbone to learn forward-predictive representations without any additional inference runtime cost.
- **In-Model Visual Reinforcement Learning (WMRL)**: Equipping a pre-trained BC policy with LoRA adapters and a residual action head allows policy exploration and rollout to occur entirely inside RLA-WM. To eliminate reliance on simulators and handcrafted reward engineering, Video Aligned Reward (VAR) is formulated as:
$$r_t = - \|\hat{s}_t - s_t\|_1$$
Since simulated rollouts are time-synchronized with reference offline videos, the negative DINO L1 distance between generated tokens $\hat{s}_t$ and demonstration tokens $s_t$ provides a dense, unhackable reward signal optimized via PPO. Crucially, RLA-WM learns valid physical transitions from failed offline trajectories, enabling WMRL to exploit sub-optimal data that pure BC is forced to discard.

### Loss & Training
The RLA autoencoder is optimized via AdamW with learning rate $10^{-4}$, batch size 128 for 100k steps; sampling horizons are $h \in [1, 100]$ on ManiSkill and $h \in [1, 200]$ on IWS, with a 90% object movement sampling bias applied on ManiSkill. RLA-WM is trained for 100k steps with learning rate $10^{-4}$ and batch size 64, with a maximum action horizon of 15. In downstream WMRL, the residual action head is bounded by $b=0.1$ radians via $\tanh$ activation to prevent out-of-distribution model exploitation, using PPO discount factor $\gamma=0.9$ and GAE $\lambda=0.95$.

## Key Experimental Results

### Main Results
Future state forecasting is benchmarked on the ManiSkill simulation suite and the real-world bimanual IWS ALOHA dataset across multi-step autoregressive unrolls (30 steps on ManiSkill with chunk size 10; 60 steps on IWS with chunk size 15).

| Model | ManiSkill LPIPS ↓ | ManiSkill SSIM ↑ | ManiSkill DINO L1 ↓ | IWS LPIPS ↓ | IWS SSIM ↑ | IWS DINO L1 ↓ | Inference FLOPs ↓ |
|---|---|---|---|---|---|---|---|
| DINO-WM (Direct Regression) | 0.156 | 0.865 | 0.078 | 0.223 | 0.825 | 0.058 | 2.1T |
| RAE (Token Diffusion) | 0.324 | 0.717 | 0.143 | 0.550 | 0.625 | 0.159 | 14.3T |
| FM-WM (Full-Token Flow Matching) | 0.127 | 0.890 | 0.063 | 0.360 | 0.741 | 0.119 | 14.3T |
| Vid2World (1.1B Video Diffusion) | 0.199 | 0.705 | 0.084 | 0.388 | 0.710 | 0.139 | 1.1P |
| **RLA-WM (Ours)** | **0.071** | **0.931** | **0.030** | **0.196** | **0.847** | **0.053** | **3.5T** |

For policy learning from actionless videos (95% actionless demonstrations), policy success rates (%) across ManiSkill tasks are summarized below:

| Method | PushT | Roll Ball | Pull Cube | Pull Tool | Poke Cube | Avg Rank ↓ | Avg SR (%) ↑ |
|---|---|---|---|---|---|---|---|
| BC-ResNet Baseline | 3.6 | 42.0 | 33.6 | 7.6 | 49.2 | 3.8 | 27.2 |
| DINO CLS (Flare paradigm) | 7.6 | 39.6 | 40.4 | 4.4 | 44.8 | 4.0 | 27.4 |
| UniVLA (Spatio-Temporal VQ-VAE) | 6.0 | 37.6 | 42.8 | 7.2 | 50.0 | 3.8 | 28.7 |
| AdaWorld (Pixel VAE Latent Action) | 9.2 | 38.4 | **48.4** | 10.8 | 61.6 | 2.2 | 33.7 |
| **RLA (Ours)** | **15.2** | **43.8** | 43.6 | **12.0** | **63.6** | **1.2** | **35.6** |

### Ablation Study
Ablation experiments evaluate the temporal topology of RLA latent space, residual action bounds in WMRL, and policy gains from failure trajectories:

| Config / Experiment | Evaluation Setup | Metric | Note |
|---|---|---|---|
| Pixel Blend | Latent temporal interpolation ($h=15$) | Spearman 0.87 / Index Error 3.13 | Naive visual cross-fade; fails to capture nonlinear physics |
| DINO Feature Blend | Latent temporal interpolation ($h=15$) | Spearman 0.93 / Index Error 2.51 | Token interpolation lacks temporal action grounding |
| **RLA Latent Interpolation (Ours)** | Latent temporal interpolation ($h=15$) | **Spearman 0.97 / Index Error 1.88** | Emergent temporal progression closely tracking real intermediate frames |
| Residual Bound $b=0$ | WMRL PushT Task | Success Rate: 18.0% | Collapses to standard BC baseline |
| Residual Bound $b=0.05$ | WMRL PushT Task | Success Rate: 22.8% ± 1.8 | Tight bound constraining policy drift |
| **Residual Bound $b=0.1$** | WMRL PushT Task | **Success Rate: 22.0% ± 1.4** | Optimal trade-off between exploration and model accuracy (Default) |
| Residual Bound $b=0.25$ | WMRL PushT Task | Success Rate: 14.0% ± 3.7 | Loose bound permits policy to exploit world model hallucination errors |
| Unbounded ($b=\infty$, no $\tanh$) | WMRL PushT Task | Success Rate: 22.7% ± 2.3 | Higher variance due to unconstrained policy drift |
| BC-ResNet + 8k Failure Demos | Failure data utilization | SR drops from 15.1% to 13.6% | Imitating failed trajectories corrupts policy execution |
| **WMRL + 8k Failure Demos (Ours)** | Failure data utilization | **SR increases from 20.5% to 22.5%** | World model leverages failure data to learn broader physical dynamics |

### Key Findings
- **High compute does not guarantee physical grounding**: While Vid2World generates visually sharp textures, it frequently hallucinates object trajectories and violates physical contact constraints, yielding an L1 DINO feature error of 0.139 (2.6× worse than RLA-WM) while demanding nearly 300× higher FLOPs.
- **Residual bottleneck is essential for non-collapsing dynamics**: Full-token flow matching (FM-WM) struggles under excessive feature dimensions, whereas compressing dynamics into a 2048-dimensional RLA enables clean flow matching that eliminates both regression blur and feature collapse.
- **Pure in-model visual RL consistently outperforms behavior cloning**: Across 750 evaluation seeds without any online environment interactions, WMRL outperforms BC on all five manipulation tasks (+4.6% average gain). Furthermore, faster task completion times confirm that VAR does not artificially constrain policy execution speed to demonstration pacing.

## Highlights & Insights
- **Decoupled dynamics modeling via residual latent actions**: Sidestepping the million-dimensional generative trap by recognizing that state transitions lie on a much lower-dimensional manifold, RLA compresses DINO residuals into compact latent actions that decode in a single forward pass.
- **Plug-and-play minimalist World Action Models**: By appending a single linear head to predict RLA, conventional BC policies can absorb 95% actionless video data, enhancing visual representation without adding any inference compute, and boosting real SO-101 cup-stacking success from 15% to 40%.
- **Extracting policy gains from failed trajectories**: Overturning imitation learning's fundamental inability to handle failed data, WMRL utilizes failed demonstrations to regularize world model dynamics, turning discarded failures into performance gains.

## Limitations & Future Work
- **Interference from task-irrelevant background motion**: Because RLA is computed from frame-to-frame token differences, substantial camera motion (e.g., in humanoid locomotion or eye-in-hand cameras) consumes latent representation capacity. Lifting DINO tokens into 3D space to learn viewpoint-invariant 3D RLAs is an important future direction.
- **Susceptibility to severe occlusions without temporal memory**: The current RLA autoencoder operates strictly on frame pairs $(s_t, s_{t+h})$. When objects become temporarily occluded and reappear, the model must memorize rather than causally infer object presence. Extending RLA over multi-frame historical contexts is a logical enhancement.
- **Dependence on aligned reference trajectories**: WMRL relies on time-aligned reference videos to calculate VAR dense rewards. Developing conservative world models with self-contained uncertainty estimation will allow unaligned, open-ended visual RL.

## Related Work & Insights
- **vs DINO-WM**: DINO-WM directly regresses future DINO tokens, resulting in blurry predictions and feature collapse during complex 3D manipulation; RLA-WM models stochastic dynamics via flow matching over compact residual latents, slashing long-horizon feature prediction errors by more than half.
- **vs Vid2World / UniSim**: Video diffusion world models require extensive denoising iterations across pixel spaces, demanding petaFLOPs of computation and hallucinating non-physical transitions; RLA-WM operates directly in compact semantic token space, achieving superior physical fidelity at 3.5T FLOPs.
- **vs AdaWorld / UniVLA**: Prior latent action learners treat latent actions merely as weak conditioning labels for downstream video generation; RLA demonstrates complete predictive sufficiency, decoding high-dimensional future tokens in a single feedforward pass while preserving linear temporal topology.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant, highly original formulation of residual latent actions derived from DINO token differences paired with lightweight flow matching.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation spanning multi-arm simulations, real ALOHA teleoperations, physical SO-101 deployments, and large-scale 750-seed in-model RL evaluation.
- Writing Quality: ⭐⭐⭐⭐⭐ Outstanding clarity, thorough theoretical and physical grounding, and well-structured empirical ablations.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational, highly practical paradigm for computationally efficient, hallucination-free robotic world models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] RotVLA: Rotational Latent Action for Vision-Language-Action Model](rotvla_rotational_latent_action_for_vision-language-action_model.md)
- [\[NeurIPS 2026\] Point Tracking Improves World Action Models](point_tracking_improves_world_action_models.md)
- [\[NeurIPS 2026\] ROCKET: Residual-Oriented Multi-Layer Alignment for Spatially-Aware Vision-Language-Action Models](rocket_residual-oriented_multi-layer_alignment_for_spatially-aware_vision-langua.md)
- [\[NeurIPS 2026\] VLA-REPLICA: A Low-Cost, Reproducible Benchmark for Real-World Evaluation of Vision-Language-Action Models](vla-replica_a_low-cost_reproducible_benchmark_for_real-world_evaluation_of_visio.md)
- [\[ECCV 2026\] LEAP-VLA: Latent-Enhanced Action Prototyping via Continuous Residual Latent Spaces for Vision-Language-Action Models](https://en.papernotes.org/ECCV2026/robotics/leap-vla_latent-enhanced_action_prototyping_via_continuous_residual_latent_space/)

</div>

<!-- RELATED:END -->
