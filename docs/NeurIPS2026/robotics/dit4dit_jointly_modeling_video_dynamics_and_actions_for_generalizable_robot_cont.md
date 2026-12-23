---
title: >-
  [Paper Note] DiT4DiT: Jointly Modeling Video Dynamics and Actions for Generalizable Robot Control
description: >-
  [NeurIPS 2026][Robotics][robot control] DiT4DiT introduces an end-to-end dual Diffusion Transformer architecture that jointly optimizes video dynamics and continuous action prediction via an asymmetric tri-timestep dual flow-matching objective, achieving state-of-the-art success rates on LIBERO (98.6%) and RoboCasa-GR1 (50.8%) while delivering a 10x sample efficiency boost.
tags:
  - "NeurIPS 2026"
  - "Robotics"
  - "robot control"
  - "video diffusion models"
  - "flow matching"
  - "inverse dynamics"
  - "embodied AI"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/dit4dit_jointly_modeling_video_dynamics_and_actions_for_generalizable_robot_cont/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/dit4dit_jointly_modeling_video_dynamics_and_actions_for_generalizable_robot_cont/) for clean math rendering, diagrams, and cross-venue search.

# DiT4DiT: Jointly Modeling Video Dynamics and Actions for Generalizable Robot Control

**Conference**: NeurIPS 2026  
**arXiv**: [2603.10448](https://arxiv.org/abs/2603.10448)  
**OpenReview**: [https://openreview.net/forum?id=KG3sjtKCP6](https://openreview.net/forum?id=KG3sjtKCP6)  
**Code**: [https://dit4dit.github.io/](https://dit4dit.github.io/)  
**Area**: Robotics  
**Keywords**: robot control, video diffusion models, flow matching, inverse dynamics, embodied AI  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/dit4dit_jointly_modeling_video_dynamics_and_actions_for_generalizable_robot_cont/](https://en.papernotes.org/NeurIPS2026/robotics/dit4dit_jointly_modeling_video_dynamics_and_actions_for_generalizable_robot_cont/)  

## TL;DR
DiT4DiT introduces an end-to-end dual Diffusion Transformer architecture that jointly optimizes video dynamics and continuous action prediction via an asymmetric tri-timestep dual flow-matching objective, achieving state-of-the-art success rates on LIBERO (98.6%) and RoboCasa-GR1 (50.8%) while delivering a 10x sample efficiency boost.

## Background & Motivation
Vision-Language-Action (VLA) models have emerged as a dominant paradigm in generalist robot learning, allowing policies to inherit rich visual and semantic concepts from large-scale pretraining. However, the overwhelming majority of existing VLA architectures are built atop backbones trained almost exclusively on static image-text pairs. Because static imagery lacks any representation of physical temporal transitions and causal mechanics, the immense burden of acquiring low-level physical dynamics and temporal state transitions falls entirely onto downstream policy fine-tuning, demanding thousands of hours of expensive demonstration trajectories.

In parallel, generative video diffusion models have matured rapidly through self-supervised pretraining on internet-scale video datasets. By synthesizing temporally coherent and physically plausible future frames, these models naturally internalize rich motion priors, causal physics, and continuous real-world state transitions. Yet, prior attempts to harness video generation for robotics have remained predominantly fragmented: they typically rely on multi-stage pipelines that either generate pixel-level future video rollouts for visual foresight or train downstream inverse dynamics models on detached latent spaces. Crucially, multi-step pixel synthesis suffers from severe computational latency and easily over-commits to visual rendering artifacts rather than actionable control dynamics.

This work addresses whether video generation can serve directly as a scalable, high-efficiency proxy objective for robot policy learning, and how generative video representations should be tightly coupled with action prediction. **Core idea: construct DiT4DiT, an end-to-end Video-Action Model coupling a video DiT and an action DiT under an asymmetric tri-timestep dual flow-matching objective, extracting intermediate denoising hidden features from a single forward pass to directly condition continuous robot action synthesis.**

## Method

### Overall Architecture
The DiT4DiT framework accepts raw sensory inputs comprising current observation frames $\mathbf{o}_t$ (encoded into latent tokens $\mathbf{z}_t^0$ via a causal video VAE), a natural language goal $l$, and the robot's proprioceptive state vector $s$. It outputs both future visual dynamics and high-dimensional continuous control trajectories $\mathbf{a}_t$. The architecture consists of two cascaded components: a Video Diffusion Transformer (Video DiT, initialized from Cosmos-Predict2.5-2B) that models future spatiotemporal state transitions, and a dedicated Action Diffusion Transformer (Action DiT, based on DiT-B) that translates latent physical dynamics into continuous motor commands.

During closed-loop control execution, DiT4DiT completely bypasses the multi-step reverse ODE integration needed for full pixel synthesis. Instead, a hook operator intercepts the intermediate hidden activations $\mathbf{h}_t^{\tau_f}$ from layer 18 of the Video DiT at a fixed feature-extraction flow timestep $\tau_f$. The Action DiT ingests these temporally grounded features through cross-attention, fuses them with robot state tokens and noisy action sequences, and regresses the continuous action velocity field via numerical integration in just 4 steps, sustaining a 6Hz real-time physical control loop.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Visual Observations o_t + Goal l + State s"] --> Enc["Causal Video VAE Encoder<br/>Map frames to latent z_t^0"]
    Enc --> D1["1. Video Dynamics Feature Extraction<br/>Single-step forward hook at layer 18 (tau_f)"]
    D1 --> D2["2. Cross-Modal Action Denoising Generation<br/>Action DiT cross-attends features with state s"]
    D1 -.-> D3["3. Asymmetric Tri-Timestep Joint Optimization<br/>Decoupled sampling for tau_v, tau_f, and tau_a"]
    D2 --> Out["Synthesized Action Chunk a_t<br/>(Optional: render future video frame)"]
```

### Key Designs

**1. Video Dynamics Feature Extraction: Bypassing Pixel-Level Over-Commitment via Single-Step Interception**

Traditional visual-foresight methods run full multi-step video diffusion sampling to reconstruct complete future frames, incurring severe latency (often several seconds per step) and suffering from pixel-level hallucinations. DiT4DiT instead repurposes the video backbone as a generative dynamic feature extractor. Using an internal hook mechanism $\mathcal{H}$, it captures intermediate activations at a deterministic flow timestep $\tau_f$:

$$\mathbf{h}_t^{\tau_f} = \mathcal{H}\big[v_{\theta}^{\text{video}}\big]\big(\mathbf{z}_{t+1}^{\tau_f}, \tau_f \mid \mathbf{z}_t^0, l\big)$$

Layer ablations demonstrate an inverted U-shaped performance curve: shallow layers (2–8) capture only low-level texture boundaries lacking task semantics, while terminal layers (24–28) become overly specialized for pixel reconstruction loss, discarding abstract control-relevant physics. Middle-to-deep layer 18 strikes the optimal balance, preserving rich spatial reasoning and temporal progression. Crucially, evaluating feature extraction at a single denoising step ($\tau_f$) delivers the highest task performance; multi-step denoising (up to 32 steps) monotonically degrades policy success because it causes the representations to over-commit to specific pixel configurations rather than invariant physical affordances.

**2. Cross-Modal Action Denoising Generation: Trajectory Synthesis Grounded in Spatiotemporal Latents**

To decode continuous joint trajectories from high-dimensional visual latents, Action DiT employs a 16-layer DiT-B model. It uses Adaptive Layer Normalization (AdaLN) to inject action diffusion timestep information and interleaved cross-attention blocks to condition on the 2048-dimensional features $\mathbf{h}_t^{\tau_f}$. The input token sequence concatenates proprioceptive state embeddings, Gaussian noise-perturbed action chunks, and a set of learnable "future tokens" acting as planning queries.

The cross-attention layers enable the action head to query relevant motion affordances and spatial geometry from the video hidden states. The model concludes with a linear projection head that directly predicts the velocity vector field $v_{\phi}^{\text{action}}(\mathbf{a}_t^{\tau_a}, \tau_a \mid \mathbf{h}_t^{\tau_f}, s)$. At inference time, integrating this velocity field over $N_a=4$ first-order Euler discretization steps recovers a clean 16-step continuous action chunk, effectively handling multi-modal action distributions with high computational efficiency.

**3. Asymmetric Tri-Timestep Joint Optimization: Harmonizing Generative Dynamics and Stable Control Conditioning**

Jointly training video synthesis and policy learning poses a fundamental dilemma: the video generative module must encounter all noise scales $\tau \in [0, 1]$ to master the entire continuous velocity vector field, whereas the action policy requires stable, deterministic visual conditioning signals across training iterations. DiT4DiT resolves this via an asymmetric tri-timestep formulation that explicitly decouples the noise distributions across tasks:

- Video generation timestep: $\tau_v \sim \mathcal{U}[0, 1]$, sampled uniformly to expose the video model to all diffusion noise levels;
- Feature extraction timestep: $\tau_f \sim \mathcal{U}\{0/T, 1/T, \dots, T/T\}$, sampled deterministically to anchor the conditioning representations;
- Action flow-matching timestep: $\tau_a = 1 - \sigma$, where $\sigma \sim \text{Beta}(\alpha, \beta)$ with $\alpha=1.5, \beta=1.0$, allocating increased gradient budget to the most critical action-denoising intervals.

The unified objective optimizes both networks simultaneously under a weighted joint loss:

$$\mathcal{L}_t^{\text{total}} = \mathbb{E}_{\tau_a, \epsilon}\left[\frac{\left\|(v_{\phi}^{\text{action}}(\mathbf{a}_t^{\tau_a}, \tau_a \mid \mathbf{h}_t^{\tau_f}, s) - (\epsilon - \mathbf{a}_t^0)) \odot M\right\|^2}{\|M\|_1}\right] + \lambda \mathbb{E}_{\tau_v, z}\left[\left\|v_{\theta}^{\text{video}}(\mathbf{z}_{t+1}^{\tau_v}, \tau_v \mid \mathbf{z}_t^0, l) - (z - \mathbf{z}_{t+1}^0)\right\|^2\right]$$

Backpropagating through this combined loss allows the downstream action objective to actively shape and regularize the video backbone's representations, inducing smooth temporal phase transitions that yield nearly doubled silhouette cluster scores (0.17 vs. 0.09).

### Loss & Training
The framework is optimized end-to-end on 32 GPUs with a per-device batch size of 8 for 100,000 steps using AdamW. The text encoder and video VAE remain frozen. The Video DiT is fine-tuned at learning rate $1\times 10^{-5}$, while the Action DiT is updated at $1\times 10^{-4}$ using a cosine decay schedule with a 5,000-step warmup down to a minimum rate of $5\times 10^{-7}$. Action dimension is 32, action prediction horizon is 16 steps, and gradient clipping is applied at norm 1.0.

## Key Experimental Results

### Main Results

Evaluations were conducted on the LIBERO benchmark (Franka Panda arm, 7-DoF) and the RoboCasa-GR1 tabletop benchmark (Fourier GR1 humanoid, 29-DoF, 24 tasks) trained entirely from scratch without external action data, as well as real-world physical deployment on a 16-DoF Unitree G1 humanoid robot.

| Benchmark / Dataset | Metric / Task Suite | DiT4DiT (Ours, from scratch) | Prev. SOTA / Baseline | Gain |
|---|---|---|---|---|
| LIBERO Benchmark | Spatial Success Rate (%) | **98.4** | 98.8 ($\pi_{0.5}$) | -0.4 |
| LIBERO Benchmark | Object Success Rate (%) | **99.6** | 98.8 ($\pi_0$ / CogVLA) | +0.8 |
| LIBERO Benchmark | Goal Success Rate (%) | **98.6** | 98.0 ($\pi_{0.5}$) | +0.6 |
| LIBERO Benchmark | Long-horizon Success Rate (%) | **97.6** | 95.4 (CogVLA) | **+2.2** |
| LIBERO Benchmark | Overall Average (%) | **98.6** | 97.4 (CogVLA) | **+1.2** |
| RoboCasa-GR1 (24 tasks) | Tabletop Average Success Rate (%) | **50.8** | 41.8 (GR00T-N1.5) | **+9.0** |
| RoboCasa-GR1 (24 tasks) | vs. Parameter-Matched Baseline (%) | **50.8** | 36.2 (Qwen3DiT) | **+14.6** |
| Real-world Unitree G1 | 7 Precision Manipulation Tasks (%) | **Dominant** (e.g. 75% Flower) | 25% (GR00T-N1.5) | **+50.0** |

### Ablation Study

Ablations conducted across five representative RoboCasa-GR1 tasks examine feature extraction layer choice, conditioning denoising steps, and training paradigms:

| Config | Metric (5-Task Mean Success Rate %) | Note |
|---|---|---|
| Full model (Layer 18, 1-step denoising feature) | **56.8** | Optimal configuration across all benchmarks |
| Early feature extraction (Layers 2–8) | 28.0 – 38.0 | Lacks high-level semantic action affordances (>18% drop) |
| Terminal feature extraction (Layers 24–28) | 16.0 – 30.0 | Over-specialized on pixel-level reconstruction (>26% drop) |
| All-layer feature average ("all") | 52.4 | Strong baseline but diluted compared to Layer 18 (-4.4%) |
| Increased denoising steps (4 steps) | 48.0 | Features over-commit to specific generated futures (-8.8%) |
| Increased denoising steps (32 steps) | 36.0 | Severe loss of generalized action conditioning (-20.8%) |
| Decoupled training (Separate Video + Action) | 42.0 (Silhouette 0.09) | Entangled temporal cluster states; joint training reaches 0.17 |

### Key Findings
- **Inverted U-Curve in Feature Layer Utility**: Intermediate layer 18 of the Video DiT achieves peak performance. Early layers under-represent physical concepts, while terminal layers sacrifice abstract control signals in favor of high-frequency pixel rendering details.
- **Monotonic Degradation with Multi-Step Conditioning**: Single-step feature extraction performs best. Increasing conditioning steps from 1 to 32 produces a strict monotonic drop in success rate, proving that real-time robot control does not require and is actively hindered by excessive visual generation iterations.
- **Superior Representation Alignment via Joint Training**: End-to-end joint flow matching forces the video model to organize representations along clean temporal trajectories, doubling the cluster silhouette score from 0.09 to 0.17 and driving multi-stage task success.
- **Unprecedented Out-of-Distribution Physical Generalization**: On physical G1 zero-shot tests, DiT4DiT achieves a 70% success rate on novel flower arranging and 50% under object count variations, whereas the parameter-matched VLM baseline collapses to 0%.

## Highlights & Insights
- **Video Generation as an Efficient Scaling Proxy**: Rather than scaling policies through prohibitively expensive robotic teleoperation datasets, video dynamics pretraining provides a powerful self-supervised proxy, delivering $>10\times$ sample efficiency and $7\times$ faster training convergence over semantic-centric VLA baselines.
- **Asymmetric Tri-Timestep Flow Decoupling**: Solves the core trade-off between broad generative learning and stable downstream conditioning, unlocking end-to-end joint training without destabilizing the policy.
- **Single-Pass Inference for Real-Time Execution**: Achieves 6Hz closed-loop control on a physical bimanual humanoid using a 2.2B generative video model by extracting features in one forward step, dispelling the assumption that video foundation models are too slow for direct robotic actuation.

## Limitations & Future Work
- **Single Egocentric Camera Susceptibility**: Physical deployment depends entirely on a single head-mounted RealSense camera, making the policy vulnerable to line-of-sight occlusion caused by the robot's dual arms or bulky objects during close manipulation.
- **Inference Latency Trade-Off**: At 6Hz on an RTX 4090 / A100 GPU, the control loop is slower than lightweight pure-policy heads (13–50Hz); caching invariant prompt embeddings and distilling diffusion integration steps remain necessary for ultra-high-frequency contact control.
- **Cross-Embodiment Scaling**: Current pretraining utilizes only 15% of the data scale used by systems like GR00T-N1.5; scaling the joint video-action objective across diverse robotic morphologies and multi-view setups represents an exciting next step.

## Related Work & Insights
- **vs. Conventional VLAs (OpenVLA, GR00T, $\pi_0$)**: Traditional VLAs rely on static vision-language backbones, forcing low-level temporal mechanics to be learned from action data; DiT4DiT grounds control in dynamic video priors, slashing data requirements while excelling in long-horizon tasks.
- **vs. Mimic-video**: Mimic-video uses a frozen video backbone in a multi-stage pipeline; DiT4DiT performs end-to-end joint dual flow matching, allowing action gradients to actively shape video latent structure.
- **vs. Cosmos Policy**: Cosmos Policy outputs actions by framing them as continuous visual frame channels inside the video generation output; DiT4DiT cascades dedicated Video and Action DiTs, significantly reducing action decoding complexity and runtime overhead.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant dual-DiT architecture with an asymmetric tri-timestep scheme bridging generative video and continuous control.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Validated on LIBERO, RoboCasa-GR1 (24 tasks), and physical Unitree G1 humanoid deployments with extensive ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous mathematical formulation, seamless motivation, and comprehensive empirical presentation.
- Value: ⭐⭐⭐⭐⭐ Establishes video generation as an empirically validated, data-efficient foundation for next-generation generalist robot manipulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] ViPRA: Video Prediction for Robot Actions](../../ICLR2026/robotics/vipra_video_prediction_for_robot_actions.md)
- [\[NeurIPS 2026\] Masked Visual Actions for Unified World Modeling](masked_visual_actions_for_unified_world_modeling.md)
- [\[NeurIPS 2026\] Revisiting Embodied Chain-of-Thought for Generalizable Robot Manipulation](revisiting_embodied_chain-of-thought_for_generalizable_robot_manipulation.md)
- [\[ICML 2026\] From Imagined Futures to Executable Actions: Mixture of Latent Actions for Robot Manipulation](../../ICML2026/robotics/from_imagined_futures_to_executable_actions_mixture_of_latent_actions_for_robot_.md)
- [\[NeurIPS 2026\] DynaFLIP: Rethinking Robotics Perception via Tri-Modal-Dynamics Guided Representation](dynaflip_rethinking_robotics_perception_via_tri_modal_dynamics_guided_representa.md)

</div>

<!-- RELATED:END -->
