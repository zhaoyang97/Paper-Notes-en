---
title: >-
  [Paper Note] METIS: Multi-Source Egocentric Training for Integrated Dexterous Vision-Language-Action Model
description: >-
  [NeurIPS 2026][Robotics & Embodied AI][Dexterous Manipulation] To address data scarcity and action space fragmentation in dexterous manipulation, METIS builds the multi-source egocentric EgoAtlas dataset (343K trajectories, 89.72M pairs), extracts a compact 44-token motion-aware dynamics representation, and unifies reasoning and acting via adaptive token gating, achieving SOTA real-world success on dual dexterous hands.
tags:
  - NeurIPS 2026
  - Robotics & Embodied AI
  - Dexterous Manipulation
  - Vision-Language-Action Model
  - Multi-Source Egocentric Data
  - Motion-Aware Dynamics
  - Chain-of-Thought Reasoning
date: 2026-10-26
content_hash: 5dc3dcfd3c95f478
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/robotics/metis_multi-source_egocentric_training_for_integrated_dexterous_vision-language-/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/robotics/metis_multi-source_egocentric_training_for_integrated_dexterous_vision-language-/) for clean math rendering, diagrams, and cross-venue search.

# METIS: Multi-Source Egocentric Training for Integrated Dexterous Vision-Language-Action Model

**Conference**: NeurIPS 2026  
**arXiv**: [2511.17366](https://arxiv.org/abs/2511.17366)  
**Code**: [https://aureleopku.github.io/METIS](https://aureleopku.github.io/METIS)  
**Area**: Robotics & Embodied AI  
**Keywords**: Dexterous Manipulation, Vision-Language-Action (VLA), Multi-Source Egocentric Data, Motion-Aware Dynamics, Adaptive Reasoning  
**Web**: [https://en.papernotes.org/NeurIPS2026/robotics/metis_multi-source_egocentric_training_for_integrated_dexterous_vision-language-/](https://en.papernotes.org/NeurIPS2026/robotics/metis_multi-source_egocentric_training_for_integrated_dexterous_vision-language-/)  

## TL;DR

METIS builds EgoAtlas, a multi-source egocentric dexterous manipulation dataset comprising 343K trajectories, introduces a compact motion-aware dynamics representation (4 visual tokens + 40 motion tokens), and unifies chain-of-thought reasoning and low-level action generation via adaptive token gating in a single VLA model, achieving the highest average success rate on real-world dual dexterous humanoid robots.

## Background & Motivation

Empowering generalist embodied robots with human-like bimanual dexterous manipulation skills remains a foundational goal in robotics. However, current vision-language-action (VLA) models remain predominantly centered on coarse, parallel-jaw grippers or low-degree-of-freedom end-effectors, struggling when scaled to multi-finger dexterous hands. The core bottleneck lies in the extreme scarcity of action-annotated dexterous demonstrations: teleoperating multi-fingered hands is notoriously difficult, costly, and time-intensive. Conversely, the internet and daily human activities provide vast volumes of egocentric manipulation videos, offering rich priors regarding physical contact patterns, functional affordances, and sequential manipulation logic.

Yet, transferring human manipulation priors directly to robotic dexterous hands encounters severe physical and perceptual barriers. First, existing open-source human datasets are heavily biased toward limited tabletop or kitchen setups with constrained visual diversity. Second, a substantial embodiment gap separates human hands and robotic dexterous hands in morphology, kinematics, and visual appearance; naive visual representation learning captures extraneous background variations rather than the critical kinematics of hand-object interaction. Furthermore, if continuous high-dimensional actions are tokenized naively via uniform binning across action chunks, autoregressive generation suffers from explosive sequence lengths, resulting in unacceptable inference latency and high computational overhead.

To bridge the heterogeneous embodiment gap and eliminate autoregressive latency bottlenecks, this paper introduces METIS. The authors first construct EgoAtlas, a comprehensive multi-source egocentric benchmark incorporating wearable glove-tracker systems for occlusion-free human capture and kinematic retargeting across diverse hands into a unified state-action space. They subsequently devise a compact motion-aware dynamics discretization that condenses high-frequency continuous action chunks into a small set of discrete dynamics tokens. **The core idea is to aggregate multi-source egocentric manipulation priors within a unified state-action space via EgoAtlas, compress temporal interactions into compact motion-aware dynamics tokens, and seamlessly integrate chain-of-thought subtask reasoning and low-level control through adaptive token gating within a single autoregressive VLA model.**

## Method

### Overall Architecture

The METIS pipeline coordinates multi-source data unification, compact dynamics quantization, and autoregressive VLA execution. First, EgoAtlas standardizes demonstrations from eight heterogeneous sources into a shared state-action space composed of an 18-dimensional camera-frame wrist pose and a 30-dimensional wrist-centric fingertip pose. Next, a motion-aware dynamics module quantizes continuous interaction segments into 4 visual dynamics tokens and 40 motion dynamics tokens.

In terms of model architecture, METIS builds upon Prismatic-7B, fusing SigLIP and DINOv2 visual embeddings with a 7B LLaMA-2 backbone, expanding the tokenizer vocabulary with dedicated dynamics codebook tokens. METIS operates via an adaptive token-gated mechanism: at subtask transitions, the model emits a beginning-of-reasoning token and autoregressively generates subtask planning text; during ongoing execution, it emits a beginning-of-dynamics token and directly outputs the 44 dynamics tokens. A lightweight action decoder then decodes these dynamics tokens into a sequence of continuous wrist and fingertip poses covering 32 future steps (1 second) at high frequency.

The end-to-end operational pipeline flows through observation ingestion, unified mapping, discrete quantization, adaptive gating, and robot-specific execution:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multi-Source Egocentric Input<br/>Image Observation + Instruction + Proprioception"] --> B["Unified State-Action Space Mapping<br/>18D Wrist Pose + 30D Fingertip Pose"]
    B --> C["Motion-Aware Dynamics Quantization<br/>4 Visual Dynamics + 40 Motion Dynamics Tokens"]
    C --> D["Adaptive Token-Gated Dual Modes<br/>Predict BOR / BOD Tokens"]
    D -->|BOR: Subtask Transition| E["Chain-of-Thought Reasoning<br/>Update Language Context & Subtask Intent"]
    D -->|BOD: Continue Execution| F["Autoregressive Dynamics Generation<br/>Output Discrete Dynamics Tokens"]
    E --> F
    F --> G["Lightweight Action Decoder<br/>Attention Pooling + 32-Step Chunk Prediction"]
    G --> H["Dual-Arm Dexterous Robot Execution<br/>IK Solver to Joint Space Controls"]
```

### Key Designs

**1. Unified State-Action Space & EgoAtlas Construction: Overcoming Cross-Embodiment Discrepancies**

Addressing the severe divergence across video motion-capture (parametric MANO models), VR trackers (absolute 3D keypoints), and robot teleoperation (joint-space actuators), METIS establishes an embodiment-agnostic geometric state-action representation. The global movement of the hand is decoupled from local finger articulation: wrist pose is parameterized as a 3D position and a continuous 6D rotation vector per hand in the egocentric camera frame (18 dimensions in total for bimanual hands). Hand configuration is represented by the 3D coordinates of the five fingertips defined strictly within the wrist-local coordinate frame (15 dimensions per hand, 30 dimensions bimanual). For robot embodiments, Pinocchio computes forward kinematics (FK) to extract fingertip positions, while during execution, an iterative inverse kinematics (IK) solver with joint limits and temporal smoothness constraints translates predicted fingertip trajectories back into actuator commands. On top of this formulation, the authors assemble EgoAtlas, encompassing eight diverse sources including 10K self-collected high-fidelity in-the-wild demonstrations captured via Manus Metagloves and VIVE Trackers, reaching 343K trajectories and 89.72M image-action pairs.

**2. Motion-Aware Dynamics Decomposition: Joint Modeling of Visual Transitions and Fine-Grained Kinematics**

Standard VLA models discretize raw continuous action dimensions uniformly, resulting in thousands of action tokens for high-DoF bimanual trajectories and causing prohibitive autoregressive decoding latency. METIS bypasses this by decomposing interactive dynamics into complementary visual dynamics $D_{vis}$ and motion dynamics $D_{mot}$. Visual dynamics capture the environmental causal transformations induced by hand contact: an inverse dynamics encoder $\mathcal{I}(D_{vis} \mid I_t, I_{t+k}, P_{t:t+k})$ combines observations and motion, quantizing them via VQ-VAE into $V=4$ discrete tokens from codebook $|C_v|=16$, supervised by reconstructing DINOv2 semantic features rather than noisy raw pixels. Motion dynamics model high-frequency fingertip and wrist kinematics: a PoseNet encoder featuring multi-scale temporal convolutions and trajectory self-attention encodes joint trajectories, which are quantized via a two-layer Residual Quantization network (RQ-VAE) into $R=40$ tokens from codebook $|C_m|=512$, with reconstruction supervised by a Temporal Convolutional Network (TCN). Mapped into $N=44$ special tokens in the VLM vocabulary, this representation preserves fine-grained physical contact fidelity while keeping the token sequence exceptionally short.

**3. Adaptive Token-Gated Chain-of-Thought Reasoning: Harmonizing Task Planning and Low-Latency Control**

In complex long-horizon manipulation, lack of temporal subtask grounding causes open-loop policy drift; conversely, generating full natural language chains at every control step severely throttles policy throughput. METIS introduces an adaptive token-gated mechanism that seamlessly alternates between Reasoning Mode and Acting Mode within a single model. Two control tokens dictate the mode: beginning-of-reasoning `[BOR]` and beginning-of-dynamics `[BOD]`. During training, soft probability supervision is applied within a $[-10, +10]$ frame window around ground-truth subtask boundaries $\tau_k$:

$$p_{\mathrm{BOR}}(t) = 1 - \frac{|t - \tau_k|}{20}, \quad |t - \tau_k| \le 10$$

The probability peaks at 1.0 at the transition boundary and decreases linearly to 0.5 at window limits, while frames outside windows default to `[BOD]`. During execution, when a subtask boundary is detected, METIS generates `[BOR]` followed by a concise textual description of the active hand, target object, and atomic motion, appending it to the language prompt. When executing within a subtask, it emits `[BOD]` and directly generates the 44 dynamics tokens, sustaining closed-loop control at 23.58 Hz without sacrificing high-level planning.

### Loss & Training

METIS is trained across two phases: large-scale multi-source pretraining and downstream task post-training. The overall optimization objective linearly balances autoregressive token modeling and continuous action prediction:

$$\mathcal{L} = \mathcal{L}_{ar} + \lambda \mathcal{L}_{action}$$

The autoregressive loss $\mathcal{L}_{ar}$ minimizes the negative log-likelihood of reasoning tokens and dynamics tokens:

$$\mathcal{L}_{ar} = \mathbb{E}_{o_t, l, a_{d,<i}} \left[ -\sum_{i=1}^N \log \pi_\phi(\hat{a}_{d,i} \mid o_t, l, a_{d,<i}) \right]$$

During pretraining on EgoAtlas ($\lambda=1$), the vision encoder, LLaMA-2 backbone, and action decoder are jointly trained using Fully Sharded Data Parallel (FSDP) across 24 NVIDIA H100 GPUs with a global batch size of 768. Optimization uses AdamW with a learning rate of $2\times 10^{-5}$ for 60,000 steps (~72 hours).

During post-training on specific robot tasks, an 8-GPU setup is employed. LoRA (rank 32) is applied to the vision encoder and LLM backbone, while the action decoder undergoes full fine-tuning. Mixed precision is adopted (bfloat16 for LLM/vision, float32 for the action decoder). The model is optimized using AdamW with a base learning rate of $3.5\times 10^{-4}$ and weight decay of $1\times 10^{-3}$, using StepLR decaying by 0.1 after 80% of the total 80,000 steps.

## Key Experimental Results

### Main Results

Evaluations are conducted on a Unitree G1 humanoid robot equipped with dual 6-DoF Inspire dexterous hands and a head-mounted Intel RealSense D435 camera across six tasks (three short-horizon and three long-horizon bimanual tasks), with 20 real-world trials per task. Metrics include Task Success Rate (SR) and Progress Success Rate (PSR).

| Method | Pick & Place SR | Close Laptop SR | Open Drawer SR | Grasp Two Drinks SR / PSR | Put Cola in Basket SR / PSR | Open Drawer & Put Bread SR / PSR |
|---|---|---|---|---|---|---|
| ACT | 35.0% | 65.0% | 95.0% | 25.0% / 40.0% | 50.0% / 53.3% | 5.0% / 5.0% |
| OpenVLA-OFT | 50.0% | 80.0% | 10.0% | 40.0% / 57.5% | 55.0% / 56.7% | 0.0% / 1.0% |
| $\pi_{0.5}$ | 60.0% | 85.0% | 70.0% | 65.0% / 72.5% | 75.0% / 76.7% | 60.0% / 65.0% |
| GR00T N1.5 | 70.0% | 80.0% | 80.0% | 65.0% / 70.0% | 70.0% / 73.3% | 70.0% / 72.5% |
| **METIS (Ours)** | **85.0%** | **95.0%** | **90.0%** | **75.0% / 85.0%** | **70.0% / 76.7%** | **75.0% / 82.5%** |

On complex dexterous tool-use tasks (Pour Drinks and Water Flowers), METIS achieves 80.0% (PSR 83.3%) and 60.0% (PSR 63.3%) success rates respectively, markedly exceeding the gripper-oriented model $\pi_{0.5}$ (40.0% and 15.0%) and the humanoid baseline GR00T N1.5 (60.0% and 50.0%).

### Ablation Study

Ablation experiments dissect the dynamics tokenization format, pretraining data mixtures, and reasoning mechanisms:

**Table A: Action Tokenizer Ablation (Token Count, Throughput, and Success Rates)**

| Tokenizer Configuration | Token Count | Throughput (Hz) | Pick & Place SR | Open Drawer & Put Bread SR | Pour Drinks SR | Note |
|---|---|---|---|---|---|---|
| Naive Binning Tokenizer | 1440 | 0.93 | 15.0% | 10.0% | 0.0% | Sequence length causes prohibitive latency and poor convergence |
| FAST Tokenizer | 138 | 9.87 | 50.0% | 25.0% | 15.0% | Frequency compression still struggles with high-DoF hand motion |
| **Motion-Aware Dynamics (Ours)** | **44** | **28.30** | **60.0%** | **35.0%** | **30.0%** | Without pretraining baseline; dramatically boosts speed and accuracy |

**Table B: Reasoning Mechanism Ablation (Open Drawer & Put Bread vs. Pour Drinks)**

| Configuration | Open Drawer & Put Bread SR | Pour Drinks SR | Throughput (Hz) | Note |
|---|---|---|---|---|
| No-reasoning | 70.0% | 65.0% | 28.30 | Fast control rate but lacks multi-stage semantic alignment |
| Always-reasoning | 75.0% | 75.0% | 17.27 | Higher success but heavy per-step textual reasoning latency |
| **Adaptive-reasoning (Ours)** | **75.0%** | **80.0%** | **23.58** | Best performance by triggering CoT reasoning strictly at boundaries |

### Key Findings

- **Complementarity of Dual Dynamics**: Evaluating dynamics components individually on Open Drawer & Put Bread and Pour Drinks shows that Visual-only achieves 45.0% and 50.0%, Motion-only achieves 60.0% and 55.0%, whereas the combined Motion-aware dynamics reaches 75.0% and 80.0%. Visual tokens capture scene and object state evolution, while motion tokens enforce fine-grained fingertip trajectories.
- **Data Scaling across Heterogeneous Domains**: Advancing from no pretraining (60.0% / 35.0% on Pick & Place and Put Bread), to open-source human pretraining (70.0% / 60.0%), to open human + robot pretraining (80.0% / 65.0%), and finally full EgoAtlas pretraining (85.0% / 75.0%) yields monotonic gains, confirming the efficacy of unified wearable human data.
- **Cross-Embodiment Transferability**: Transferring the policy zero-shot to a Sharpa Beta robot with 22-DoF SharpaWave hands achieves 85.0% on Grasp Apple and 70.0% on Tool Use. On the long-horizon Box Packaging task, METIS attains a 15.0% success rate, whereas GR00T N1.5 fails completely (0% across 20 trials).

## Highlights & Insights

- **Embodiment-Agnostic Geometric Decoupling**: Modeling actions as 6D wrist poses plus local 3D fingertip positions instead of robot-specific joint angles provides a universal representation that enables effortless pretraining across diverse human capture setups and zero-shot transfer to 22-DoF dexterous hands.
- **Adaptive Token-Gated CoT**: Integrating high-level planning and low-level reactive execution into a single autoregressive VLM via `[BOR]` and `[BOD]` gating eliminates the latency overhead of multi-tier pipelines while retaining hierarchical reasoning.
- **Ultra-Compact Action Discretization**: Compressing a 32-step, 48-dimensional continuous action trajectory into only 44 discrete tokens via VQ-VAE and RQ-VAE resolves the sequence expansion dilemma that historically crippled autoregressive VLA models.

## Limitations & Future Work

- **Egocentric Occlusions**: Relying solely on a head-mounted camera leaves the policy susceptible to severe visual occlusions when the robot's hands or large manipulated items obstruct the line of sight. Incorporating wrist-mounted cameras or external views is a promising solution.
- **IK Singularities in High-DoF Hands**: Converting fingertip trajectories back into joint angles via geometric IK solvers occasionally encounters kinematic singularities or boundary oscillation on high-DoF hands, which could be addressed by learning direct end-to-end impedance or neural IK decoders.
- **Unexploited Third-Person Internet Videos**: EgoAtlas is currently restricted to egocentric perspectives; expanding pretraining to vast web-scale third-person human manipulation videos remains an open challenge.

## Related Work & Insights

- **vs GR00T N1.5**: While GR00T N1.5 trains humanoid policies on multi-modal data using implicit latent actions, it lacks explicit semantic reasoning and intermediate feedback correction, leading to lower progress completion on long-horizon tasks; METIS incorporates explicit motion-aware dynamics and adaptive CoT gating.
- **vs $\pi_0$ / $\pi_{0.5}$**: The $\pi$ family utilizes diffusion flow matching for continuous control but is primarily trained on low-DoF parallel gripper datasets; METIS focuses specifically on multi-finger dexterous manipulation, harnessing large-scale human hand priors via a unified geometric space.

## Rating

- Novelty: ⭐⭐⭐⭐⭐ Elegant unified state-action space bridging human-robot hands, paired with an ultra-compact 44-token dual dynamics formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous real-world evaluations on Unitree G1 humanoid robots, cross-embodiment testing on 22-DoF hands, and extensive OOD analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Structured, coherent exposition with exhaustive hardware and training implementation details in the appendix.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational, highly reproducible blueprint for scaling VLA models to multi-fingered dexterous manipulation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] RotVLA: Rotational Latent Action for Vision-Language-Action Model](rotvla_rotational_latent_action_for_vision-language-action_model.md)
- [\[NeurIPS 2026\] Evo-Depth: A Lightweight Depth-Enhanced Vision-Language-Action Model](evo_depth_a_lightweight_depth_enhanced_vision_language_action_model.md)
- [\[ICLR 2026\] Spatially Guided Training for Vision-Language-Action Model](../../ICLR2026/robotics/spatially_guided_training_for_vision-language-action_model.md)
- [\[NeurIPS 2026\] Continually Evolving Skill Knowledge in Vision Language Action Model](continually_evolving_skill_knowledge_in_vision_language_action_model.md)
- [\[NeurIPS 2026\] DynamicVLA: A Vision-Language-Action Model for Dynamic Object Manipulation](dynamicvla_a_vision_language_action_model_for_dynamic_object_manipulation.md)

</div>

<!-- RELATED:END -->
