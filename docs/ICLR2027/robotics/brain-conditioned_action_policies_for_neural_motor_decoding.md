---
title: >-
  [Paper Note] Brain-Conditioned Action Policies for Neural Motor Decoding
description: >-
  [ICLR 2027][Robotics & Embodied AI][Neural Motor Decoding] BrainVLA aligns spiking neural activity to language intent embeddings so neural representations can condition a LoRA-adapted OpenVLA-OFT policy, achieving 0.65 / 0.46 R^2 and 77% / 100% task success on 7-DoF human arm and 2-DoF primate finger causal rollouts.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - Neural Motor Decoding
  - Brain-Computer Interface
  - Vision-Language-Action Models
date: 2026-12-19
content_hash: ca89258d8f93ad5a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/brain-conditioned_action_policies_for_neural_motor_decoding/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/brain-conditioned_action_policies_for_neural_motor_decoding/) for clean math rendering, diagrams, and cross-venue search.

# Brain-Conditioned Action Policies for Neural Motor Decoding

**Conference**: ICLR 2027  
**arXiv**: [2609.34561](https://arxiv.org/abs/2609.34561)  
**OpenReview**: [https://openreview.net/forum?id=2rS4h4KlVA](https://openreview.net/forum?id=2rS4h4KlVA)  
**Area**: Robotics & Embodied AI  
**Keywords**: Neural Motor Decoding, Brain-Computer Interface, Vision-Language-Action Models, Neural-Language Alignment, Causal Rollout Decoding  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/brain-conditioned_action_policies_for_neural_motor_decoding/](https://en.papernotes.org/ICLR2027/robotics/brain-conditioned_action_policies_for_neural_motor_decoding/)  

## TL;DR
BrainVLA connects spiking neural activity to a task-adapted pretrained vision-language-action (VLA) policy (OpenVLA-OFT) through language-mediated contrastive alignment, reaching 0.65 / 0.46 $R^2$ and 77% / 100% task success rates in zero-shot cross-session causal rollouts on 7-DoF human robotic-arm (D1) and 2-DoF primate finger-control (D2) benchmarks, substantially outperforming POYO, NDT3, and NoMAD.

## Background & Motivation
Motor brain-computer interfaces (BCIs) seek to decode movement intent from neural recordings so that individuals with paralysis can control external devices. Prior neural motor decoding has progressed along two main axes: designing stronger neural-to-kinematics architectures (such as POYO, SPINT, NoMAD, and MANDT) to improve accuracy and handle cross-session nonstationarity, or pretraining across multiple neural corpora (such as NDT2, NDT3, and NEDS) to learn transferable neural representations. Both paradigms, however, treat behavioral variables merely as regression targets; because paired neural-action data are fundamentally scarce, learning robust, generalizable motor control policies from neural recordings alone remains severely data-limited.

Meanwhile, vision-language-action (VLA) models such as RT-2, OpenVLA, and OpenVLA-OFT acquire rich visuomotor action priors from large-scale robotic demonstrations and vision-language datasets, generating executable actions conditioned on visual observations and language instructions. Harnessing these robotic action priors for neural motor decoding is non-trivial: existing neural datasets contain only synchronized neural activity and kinematics without the visual or linguistic modalities expected by VLA policies, and neural population dynamics lack a native interface for steering a VLA policy's conditioning space.

Recent neuroscience findings showing geometric and hierarchical correspondence between brain representations and language-model embeddings suggest a clean bridge: use language as an intermediate semantic target. By first adapting a pretrained VLA to the target motor domain with reconstructed visual and language data, and then aligning a neural encoder to that same language-intent space, neural representations can directly replace language prompts at deployment while visual and proprioceptive feedback ground the evolving task state. **Core idea: BrainVLA aligns causal spiking activity to language intent representations so that neural embeddings can directly condition a task-adapted OpenVLA-OFT policy via its native language interface, bringing large-scale robotic action priors and visual state feedback into neural motor decoding without requiring language instructions at inference time.**

## Method

### Overall Architecture
BrainVLA reframes neural motor decoding as a brain-conditioned visuomotor policy: given a 1-second causal window of spiking activity, a current MuJoCo-rendered third-person RGB observation, and proprioceptive state, the policy outputs an 8-step action chunk. The framework proceeds in three sequential stages: constructing VLA-compatible multimodal datasets with task-level success metrics, adapting OpenVLA-OFT to the target motor action space with language conditioning via LoRA, and freezing the adapted policy while training a POYO-style neural encoder with joint neural-language alignment and action supervision so that language can be dropped entirely during closed-loop causal rollout inference.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Paired Neural-Action Data<br/>(D1 7-DoF / D2 2-DoF)"] --> B["VLA-Compatible Dataset Construction<br/>MuJoCo replay rendering + intent instructions"]
    B --> C["Task-Specific VLA Adaptation<br/>OpenVLA-OFT + LoRA + action/proprio heads"]
    C --> D["POYO Neural Encoder & Language Alignment<br/>38 neural prompt slots + symmetric multi-positive loss"]
    D --> E["Brain-Conditioned Causal Rollout<br/>No language + 8-step autoregressive closed loop"]
    E -->|Execute chunk to update vision & proprioception| E
```

### Key Designs

**1. VLA-Compatible Dataset Construction: Supplying Missing Visual and Language Modalities**

Standard motor BCI benchmarks (D1: human 7-DoF robotic-arm manipulation; D2: non-human primate 2-DoF index and middle-ring-small finger-group control) provide only synchronized neural recordings and kinematic signals. BrainVLA replays the recorded actions inside zero-gravity MuJoCo environments (0.02 s timestep) reconstructing the hand and workspace, renders third-person frontal RGB observations ($256\times 256$, center-cropped to 90% area and resized to $224\times 224$ for the policy), and pairs each trial with a structured language instruction describing its motor intent (18 instructions across 7 manipulation subtasks for D1; 17 instructions across initialization, outward, and return phases for D2). These synchronized tuples of neural activity, rendered images, language instructions, and action targets are packaged into RLDS datasets.

To complement trajectory-level $R^2$, the authors introduce kinematic-replay task success rate (SR) criteria. For D1, binary success thresholds are defined per subtask (Reach, Orient, Shape, Grasp, Carry, Orient2, Release) over object-to-hand distance, object-to-target distance, wrist roll error, and finger closure. For D2, predicted per-bin finger displacements are cumulatively integrated and clipped to $[0,1]^2$, counting a trial successful when the final Euclidean distance to the target is below 0.15. This behavior-level metric distinguishes policies that accomplish the intended goal with slightly different timing from regressors that match local velocities yet miss the target.

**2. Task-Specific VLA Adaptation: Establishing a Stable Language-Conditioned Reference Policy**

Pretrained OpenVLA-OFT policies are trained on robotic embodiments whose action spaces differ markedly from D1 and D2, and optimizing the policy backbone jointly with noisy neural inputs degrades consistency (confirmed by the staged-vs-joint ablation in Appendix D.4). BrainVLA therefore first adapts OpenVLA-7B using language instructions, rendered RGB frames, and normalized proprioception: the vision encoder, language tokenizer/embeddings, and main VLA backbone stay frozen, while LoRA adapters (rank $r=32$, $\alpha=16$), a parallel 8-step action head, and a proprioception projector are fine-tuned.

Updating only 278.76M trainable parameters for D1 and 194.79M for D2 produces a strong language-conditioned reference policy (reaching 97% SR on D1 and 100% SR on D2 in the oracle language setting). Beyond bridging the embodiment gap, this stage establishes a well-structured conditioning space that the subsequent neural encoder can target.

**3. POYO Neural Encoder & Language Alignment: Injecting Neural Intent via Fixed-Slot Soft Prompts**

To encode asynchronous, variable-length spike trains from the preceding 1-second causal window while supporting zero-shot cross-session transfer, BrainVLA adopts a POYO-style latent-query encoder. Each spike token sums a neural-unit identity embedding and a token-type embedding (distinguishing ordinary spikes from unit start/end boundary tokens), with relative event timing injected via rotary position embeddings (RoPE). Unlike standard POYO, unit IDs are shared directly across sessions, removing the need for test-session calibration. Thirty-eight learned latent queries uniformly spaced over the 1-second window cross-attend to the spike sequence, pass through four 8-head self-attention layers (model dimension 256), and are projected via LayerNorm and a linear map ($256 \to 4096$) into neural representations $\mathbf{Z}^N_t \in \mathbb{R}^{38 \times 4096}$.

To make these 38 neural tokens semantically compatible with the frozen OpenVLA backbone, BrainVLA applies symmetric multi-positive contrastive alignment in a pooled embedding space. The 38 neural latent tokens are mean-pooled into $\mathbf{z}^N_t$, while valid instruction tokens from the frozen OpenVLA token-embedding layer are masked-mean-pooled into $\mathbf{z}^L$; both are $\ell_2$-normalized before computing cosine similarity $S_{ij} = (\hat{\mathbf{z}}^N_i)^\top \hat{\mathbf{z}}^L_j$. Crucially, all minibatch samples sharing the same instruction ID are treated as positive pairs so that distinct neural trials expressing the same motor intent are not pushed apart. The contrastive loss is computed symmetrically across both directions:

$$\mathcal{L}_{\mathrm{align}} = \frac{1}{2}\left(\mathcal{L}_{N\rightarrow L} + \mathcal{L}_{L\rightarrow N}\right)$$

For conditioning, BrainVLA constructs a fixed 53-token soft prompt composed of 10 frozen text prefix tokens (`<s> In: What action should the robot take to`), 38 neural embedding slots populated directly by the neural encoder, and 5 frozen text suffix tokens (`?\n Out:`). Regardless of the original instruction length, the 38 neural slots replace the entire language instruction segment, allowing neural activity to drive the VLA through its native conditioning interface without any text input at inference.

**4. Brain-Conditioned Causal Rollout: Autoregressive Closed-Loop Evaluation**

Offline neural decoders are often evaluated step by step on ground-truth states, hiding compounding rollout errors. At deployment, BrainVLA removes language supervision completely and operates autoregressively: starting from zero-padded neural history and the initial observation $\mathbf{o}_0$, the policy is queried every 8 simulation steps (6.25 Hz) with the 1-second causal spike window, the current evolved MuJoCo image, and current proprioception:

$$\hat{\mathbf{A}}_t = g_\phi\left(\mathbf{o}_t, \mathbf{p}_t, f_\psi(\mathbf{N}_{[t-\tau, t]})\right)$$

Executing the predicted 8-step action chunk in MuJoCo advances the environment to produce the next visual observation $\mathbf{o}_{t+\Delta}$ and proprioceptive state $\mathbf{p}_{t+\Delta}$, while the neural window slides forward by the same interval. Prediction errors therefore propagate into subsequent visual and proprioceptive observations, testing whether the brain-conditioned policy can sustain coherent multi-step control.

### Loss & Training
BrainVLA uses a two-stage training pipeline (Appendix D.4 shows this outperforms end-to-end joint training across D1 dimensions and subtasks). In Stage 1 (VLA adaptation), LoRA ($r=32, \alpha=16$, dropout 0), the parallel action head, and the proprioception projector are trained for 50,000 steps using AdamW (constant learning rate $5\times 10^{-4}$, effective batch size 8, BF16) under an $\ell_1$ action-regression loss. In Stage 2 (neural encoder training), the adapted OpenVLA backbone, action head, and proprioception projector are kept frozen; using ground-truth trajectory observations from the dataset, the neural encoder is optimized (batch size 32, learnable logit scale initialized at $1/0.07$ and capped at 100) with a joint action and alignment objective:

$$\mathcal{L} = \mathcal{L}_{\mathrm{action}} + \lambda_{\mathrm{align}}\mathcal{L}_{\mathrm{align}}, \quad \lambda_{\mathrm{align}} = 0.01$$

Data splits are strictly session-level: official held-in sessions are partitioned roughly 80% / 20% for training and validation, and official held-out sessions are reserved solely for final zero-shot evaluation. On a single NVIDIA RTX PRO 6000 Blackwell GPU, predicting an 8-action chunk takes 0.064 s on D1 and 0.045 s on D2.

## Key Experimental Results

### Main Results
All baselines are reproduced under the identical session splits and causal rollout protocol (Table 1; note that CycleGAN, the NoMAD-inspired baseline, and SPINT additionally use unlabeled held-out neural data for transductive calibration, whereas BrainVLA transfers zero-shot):

| Method | D1 $R^2$ | D1 SR | D2 $R^2$ | D2 SR |
|--------|----------|-------|----------|-------|
| Wiener filter | 0.15 ± 0.11 | 0.13 ± 0.08 | 0.14 ± 0.11 | 0.19 ± 0.06 |
| RNN (LSTM) | 0.32 ± 0.16 | 0.21 ± 0.17 | 0.18 ± 0.21 | 0.26 ± 0.12 |
| CycleGAN+WF | -0.09 ± 0.15 | 0.07 ± 0.05 | -0.09 ± 0.10 | 0.12 ± 0.03 |
| POYO | 0.14 ± 0.22 | 0.34 ± 0.14 | 0.12 ± 0.18 | 0.24 ± 0.09 |
| NDT2 | 0.21 ± 0.18 | 0.16 ± 0.13 | 0.23 ± 0.14 | 0.24 ± 0.12 |
| NoMAD | 0.18 ± 0.21 | 0.30 ± 0.10 | 0.23 ± 0.16 | 0.36 ± 0.05 |
| SPINT | 0.19 ± 0.12 | 0.06 ± 0.06 | 0.05 ± 0.09 | 0.15 ± 0.06 |
| NDT3 | 0.25 ± 0.11 | 0.18 ± 0.08 | 0.29 ± 0.10 | 0.27 ± 0.09 |
| **BrainVLA (Ours)** | **0.65 ± 0.11** | **0.77 ± 0.10** | **0.46 ± 0.05** | **1.00 ± 0.00** |

In the oracle language-conditioned setting (Appendix Table 15), `OpenVLA-7B + LoRA + task heads` achieves $R^2=0.89\pm 0.02$ and SR=$0.97\pm 0.04$ on D1, and $R^2=0.49\pm 0.02$ and SR=$1.00\pm 0.00$ on D2. BrainVLA matches the oracle's 100% task success rate on D2 using neural conditioning alone and opens a wide margin over every pure neural decoder on D1.

### Ablation Study
The paper conducts two complementary ablations: retrained component ablations (Table 2) and inference-time modality ablations with fixed weights (Table 3):

| Config (Component Ablation, Retrained) | D1 $R^2$ | D1 SR | D2 $R^2$ | D2 SR | Note |
|----------------------------------------|----------|-------|----------|-------|------|
| **BrainVLA (Full)** | **0.65** | **0.77** | **0.46** | **1.00** | full model |
| w/o VLA adapt. | 0.39 | 0.43 | 0.34 | 0.75 | raw OpenVLA-7B backbone; D1 SR drops 34 pts |
| w/o language | 0.56 | 0.68 | 0.41 | 0.87 | action loss only, no contrastive alignment |
| w/o vision | 0.29 | 0.52 | 0.13 | 0.44 | constant white image removes visual state |
| w/o VLA (MLP) | 0.14 | 0.31 | 0.18 | 0.22 | lightweight MLP decoder reverts to baseline level |

| Config (Inference-Time Modality Ablation) | D1 $R^2$ | D1 SR | D2 $R^2$ | D2 SR | Note |
|-------------------------------------------|----------|-------|----------|-------|------|
| **Neural + Vision + Proprio** | **0.65** | **0.77** | **0.46** | **1.00** | all three modalities complement each other |
| Neural + Vision | 0.35 | 0.39 | 0.45 | 0.99 | proprioception critical on 7-DoF D1, minor on D2 |
| Neural + Proprio | 0.27 | 0.29 | -0.04 | 0.03 | removing vision collapses D2 rollout |
| Vision + Proprio | 0.24 | 0.25 | 0.17 | 0.87 | removing neural intent hurts D1 sharply; D2 retains visual cue |
| Neural only | 0.15 | 0.11 | -0.06 | 0.43 | intent alone lacks spatial state feedback |
| Vision only | 0.11 | 0.19 | 0.20 | 0.75 | visual context alone misses fine motor intent |
| Proprio only | -1.01 | 0.03 | -30.34 | 0.00 | instantaneous state alone cannot drive actions |

### Key Findings
- **The adapted VLA policy is the largest contributor, supported by staged training**: Replacing the adapted VLA with an MLP collapses D1 $R^2$ from 0.65 to 0.14 and D2 SR from 1.00 to 0.22, while skipping LoRA adaptation drops D1 SR from 0.77 to 0.43. Neural encoding and alignment alone are insufficient without a task-adapted visuomotor prior.
- **Clear functional division between vision and neural signals**: Both dimension-level analysis on D1 (Fig. 4B) and task-level analysis (Fig. 8) show that removing vision primarily degrades translational dimensions $(x, y, z)$ and spatially driven subtasks (Reach, Carry), whereas removing neural input most severely impairs wrist roll, finger-related dimensions (thumb, pinch, scoop), and intent-driven subtasks (Orient, Shape, Grasp, Release).
- **Strong data efficiency in low-data regimes**: Scaling the training fraction on both D1 (Fig. 4A) and D2 (Fig. 10), BrainVLA consistently outperforms POYO and LSTM across all data scales with lower cross-session variance, retaining strong $R^2$ and task success even under limited neural supervision.
- **Why D2 achieves 100% SR with moderate $R^2$ (0.46)**: Because visual observations expose the target markers directly, BrainVLA reaches the D2 target by around the third frame; differences in approach timing and subsequent fine motion reduce frame-wise trajectory $R^2$ without compromising endpoint task completion.

## Highlights & Insights
- **Shifting the bottleneck from neural scaling to robotic action priors**: Instead of only scaling neural architectures or neural datasets, BrainVLA imports pretrained visuomotor priors from OpenVLA-OFT and plugs spiking activity directly into a fixed 53-token soft-prompt interface, offering a practical route around scarce paired neural-action data.
- **Multi-positive neural-language alignment without test-time text**: Treating all trials sharing the same instruction ID as positives in a symmetric pooled contrastive loss ($\lambda_{\mathrm{align}}=0.01$) prevents false-negative repulsion across repeated motor intents and lets 38 neural tokens steer a frozen VLA policy with zero language input at inference.
- **Interpretable modality complementarity transferable to other biosignals**: The dimension-wise breakdown showing vision governing coarse spatial transport while neural signals control distal wrist and finger articulation generalizes naturally to other low-bandwidth biosignal interfaces (e.g., EMG prosthetics or eye-tracking-assisted robotic arms), where external visual state can offload coarse navigation from noisy biological channels.

## Limitations & Future Work
- **No real-time human-in-the-loop BCI validation**: All closed-loop rollouts are simulated kinematic replays in MuJoCo rather than live online BCI experiments where the user observes policy actions in real time and engages in neural co-adaptation.
- **Modality asymmetry against pure-neural baselines**: BrainVLA receives MuJoCo-rendered visual scenes with explicit colored targets and proprioception in addition to neural spikes, whereas the Table 1 baselines consume neural activity only. As Table 3 reveals, `Vision+Proprio` alone already reaches 0.87 SR on D2; comparing against multimodal baselines that also observe vision and proprioception would more cleanly isolate the VLA advantage.
- **Zero-shot assumption relies on consistent unit identities**: Sharing unit IDs directly across sessions eliminates calibration in the evaluated splits, but chronic intracortical implants suffer from electrode drift and unit turnover over longer horizons, likely requiring unsupervised latent alignment or dynamic unit embeddings for real clinical deployment.
- **Inference latency and deployment footprint**: Predicting an 8-step chunk takes 45–64 ms (6.25 Hz) on a high-end RTX PRO 6000 server GPU; distilling the policy into smaller VLA backbones or faster flow-matching heads will be needed for portable, low-latency assistive BCI hardware.

## Related Work & Insights
- **vs POYO / NDT3**: POYO and NDT3 advance spike-level tokenization and multi-session neural pretraining but still regress kinematics directly from neural recordings. BrainVLA adopts a POYO-style neural encoder yet offloads action generation to a task-adapted OpenVLA-OFT policy fused with vision and proprioception, trading heavier compute and visual-input requirements for large gains in cross-session success rate and low-data efficiency.
- **vs NoMAD / SPINT**: NoMAD aligns latent dynamics and SPINT uses permutation-invariant unit embeddings to address cross-session nonstationarity, typically relying on unlabeled target-session neural data for calibration. BrainVLA instead anchors neural representations in a language semantic space with shared unit IDs for zero-shot transfer, though it is more sensitive to cross-session channel correspondence.
- **vs DeWave / BIT**: DeWave and BIT align neural signals with pretrained language models for brain-to-text decoding. BrainVLA repurposes neural-language alignment for embodied motor control, using language embeddings as a semantic hub to condition a robotic VLA policy rather than as the final output modality.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First framework to bridge spiking neural activity and pretrained robotic VLA policies via language-mediated alignment, offering a fresh paradigm for motor BCIs.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thoroughly covers two distinct embodiments, component/modality/dimension/data-efficiency/staged-training ablations, though real online closed-loop BCI testing and vision-augmented traditional baselines are missing.
- Writing Quality: ⭐⭐⭐⭐☆ Clear problem formulation, fixed-slot prompt specification, and comprehensive appendices, with only minor typos (e.g., Appendix B.1 referring to D1 twice when referencing Table 11).
- Value: ⭐⭐⭐⭐☆ Opens a high-impact direction for combining scarce neural signals with large-scale robotic visuomotor priors in shared-autonomy neuroprosthetics.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Reactive Real-Time Flow Policies via Asynchronous Distribution Alignment](reactive_real-time_flow_policies_via_asynchronous_distribution_alignment.md)
- [\[ICLR 2027\] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con.md)
- [\[ICLR 2027\] TacForcing: Streaming Action Generation with Execution-Time Tactile Feedback](tacforcing_streaming_action_generation_with_execution-time_tactile_feedback.md)
- [\[ICLR 2027\] BeJEPA: A Goal-Conditioned Humanoid Behavior World Model via Unsupervised RL](bejepa_a_goal-conditioned_humanoid_behavior_world_model_via_unsupervised_rl.md)
- [\[ICLR 2027\] Uncertainty Quantification for Flow-Based Generalist Robot Policies](uncertainty_quantification_for_flow-based_generalist_robot_policies.md)

</div>

<!-- RELATED:END -->
