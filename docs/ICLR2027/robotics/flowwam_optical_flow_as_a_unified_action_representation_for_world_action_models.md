---
title: >-
  [Paper Note] FlowWAM: Optical Flow as a Unified Action Representation for World Action Models
description: >-
  [ICLR 2027][Robotics & Embodied AI][World Action Models] FlowWAM models HSV-encoded optical flow as a video-native action stream inside a shared dual-stream diffusion backbone, achieving 92.94%/92.14% on RoboTwin 2.0 and 63.71 EWMScore on WorldArena.
tags:
  - ICLR 2027
  - Robotics & Embodied AI
  - World Action Models
  - Optical Flow
  - Robot Manipulation
date: 2026-12-19
content_hash: c448b29890f972b5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/robotics/flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/robotics/flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models/) for clean math rendering, diagrams, and cross-venue search.

# FlowWAM: Optical Flow as a Unified Action Representation for World Action Models

**Conference**: ICLR 2027  
**arXiv**: [2607.13017](https://arxiv.org/abs/2607.13017)  
**OpenReview**: [https://openreview.net/forum?id=JH9BScjevX](https://openreview.net/forum?id=JH9BScjevX)  
**Paper**: [Project Page](https://flow-wam.github.io)  
**Area**: Robotics & Embodied AI  
**Keywords**: World Action Models, Optical Flow, Embodied AI, Dual-Stream Diffusion, Robot Manipulation  
**Web**: [https://en.papernotes.org/ICLR2027/robotics/flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models/](https://en.papernotes.org/ICLR2027/robotics/flowwam_optical_flow_as_a_unified_action_representation_for_world_action_models/)  

## TL;DR
FlowWAM establishes HSV-encoded dense optical flow as a unified, video-native action representation within a dual-stream diffusion transformer built on a pretrained video generator, enabling policy control, action-conditioned world modeling, and action-free human video pretraining with 92.94%/92.14% RoboTwin 2.0 success and 63.71 WorldArena EWMScore.

## Background & Motivation
World Action Models (WAMs) have emerged alongside Vision-Language-Action (VLA) models as a strong paradigm for robotic manipulation. Whereas VLAs primarily draw semantic grounding from image-language pretraining, WAMs tap into pretrained video generators that already internalize continuous temporal dynamics and physical motion. Yet turning a video generator into a controller hinges on an unresolved representation question: how should robot actions be encoded so that they match the visual format of pretrained video models while retaining dense cross-frame motion cues for precise control? Existing choices all leave a gap. Numerical action tokens (as in DreamZero or Fast-WAM) are exact but live in a separate symbolic space tied to a specific robot's degrees of freedom, impeding cross-embodiment transfer. Learned latent actions (such as Motus) relax embodiment dependence, but their abstract codes risk discarding spatially grounded motion details. Recent image-space cues—including action ray maps, embodiment masks, and multi-view action images—bring control closer to pixel space, yet remain largely static spatial indicators of *where* an action occurs rather than *how* each visible part moves across frames.

The underlying tension is that numerical control signals sit across a modality gap from pixel-space video priors, while existing visual substitutes struggle to simultaneously preserve temporally dense motion, decode cleanly into low-level joint commands, and scale to action-unlabeled human video corpora. Prior manipulation studies that did explore optical flow mostly relegated it to an auxiliary supervision target or an external intermediate between decoupled modules, keeping flow outside the generative latent space of the video backbone.

This paper starts from the observation that optical flow—once mapped from per-pixel displacement fields into standard RGB frames via an HSV color wheel—shares the exact image format of RGB video, preserves spatially grounded motion direction and magnitude across frames, and can be extracted directly from raw egocentric human videos without action labels. **Core idea: adopt HSV-encoded dense optical flow as a primary, video-native action modality inside a shared dual-stream diffusion transformer, generating future flow for policy decoding, conditioning on fixed target flow for controllable world modeling, and pretraining on action-unlabeled human manipulation videos with the same video objective.**

## Method

### Overall Architecture
FlowWAM builds on the pretrained 5B-parameter image-to-video diffusion transformer Wan2.2-TI2V-5B and models RGB observations and HSV-encoded optical flow as two coupled video streams. Given an initial reference frame and a language instruction, a single shared backbone serves both WAM roles without separate interfaces: in policy mode, both RGB and flow latents are jointly denoised from Gaussian noise, and an action expert cross-attends to the video DiT's per-layer hidden states together with robot proprioception to decode an executable action chunk; in world-model mode, clean flow latents representing a desired motion trajectory are held fixed as conditioning while only the RGB stream is denoised to render action-faithful future frames.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Reference Image + Instruction<br/>(Multi-View T-Shape Tile)"] --> B["HSV Flow Encoding & Shared Dual-Stream Backbone<br/>Frozen VAE + Joint Self-Attention DiT"]
    B --> C["Unified Dual-Mode Inference<br/>Clean First-Frame I2V Conditioning"]
    C -->|Policy Mode: Joint RGB & Flow Denoising| D["Action Expert with Stochastic Latent Conditioning<br/>Per-Layer Cross-Attention + Proprioception"]
    C -->|World-Model Mode: Fixed Clean Flow Stream| E["Action-Conditioned Future RGB Video"]
    D --> F["32-Step Executable Robot Action Chunk"]
    G["Motion-Aware Reweighting & Two-Stage Pretraining<br/>Stage 1 Human Video -> Stage 2 Joint Fine-Tuning"] -.->|Supervision & Motion Priors| B
```

### Key Designs

**1. HSV Flow Encoding & Shared Dual-Stream Backbone: Closing the modality gap between control and video priors**

To avoid grafting a heterogeneous action tokenizer onto a pretrained video model, FlowWAM converts each consecutive-frame optical flow field $\mathbf{f}_t \in \mathbb{R}^{H\times W\times 2}$ into a three-channel RGB frame $F_t$ using an invertible HSV color-wheel mapping, encoding motion direction in hue and normalized magnitude in saturation with value fixed to 1:

$$F_t = \phi(\mathbf{f}_t):\quad \text{H} = \frac{\operatorname{atan2}(v, u) + \pi}{2\pi},\quad \text{S} = \frac{\|\mathbf{f}_t\|}{m},\quad \text{V} = 1$$

Magnitudes are capped at $m = 25\,\text{px}$ before normalization to prevent color saturation on large displacements, and displacements below $0.5\,\text{px}$ are zeroed out to suppress static-region noise. Because the resulting flow video is format-identical to RGB video, both streams pass through the same frozen Wan2.2 causal VAE encoder and share every transformer block of the 5B DiT. Only the patch embedding layer and output head are stream-specific—initialized by deep-copying the RGB weights for faster convergence, with a learnable flow-token identity embedding added after patchification. Inside each self-attention block, RGB and flow tokens are concatenated for joint attention, given independent RoPE positional embeddings, and split back afterward, allowing deep spatiotemporal coupling without eroding the pretrained generative prior. For multi-camera setups, head ($320\times 256$) and downsampled left/right wrist views are tiled into a single $320\times 384$ T-shape frame so that one architecture handles single- and multi-view observations uniformly.

**2. Unified Dual-Mode Inference: Supporting policy control and world modeling in one generator**

Modeling flow as a parallel visual stream turns policy inference and world modeling into two conditioning patterns of the same generative process. Both modes fix the first latent frame of each stream to the clean VAE encoding of the reference observation (image-to-video conditioning) and iteratively denoise subsequent latent frames. In policy mode, all future RGB and flow frames start from Gaussian noise and are jointly denoised (25 steps at evaluation), producing a coherent visual rollout alongside a dense pixel-space motion plan. In world-model mode, the flow latents are set to the clean VAE encoding of a target trajectory and kept fixed throughout sampling while only the RGB latents are denoised. Compared with sparse numerical action vectors or static image masks, per-pixel flow pins down both motion direction and displacement magnitude at every spatial location and frame, curbing trajectory drift during long rollouts.

**3. Action Expert with Stochastic Latent Conditioning: Decoding dense flow plans into low-level robot control**

To translate the generated RGB-flow motion plan into continuous joint commands, FlowWAM attaches a ~780M-parameter AdaLN diffusion transformer as an action expert with 30 layers matching the depth of the video DiT (hidden size 1024, 16 heads, FFN 4096). Rather than re-patchifying VAE latents, each action-expert block cross-attends directly to the concatenated RGB and flow hidden states from its paired video-DiT layer, as well as to T5 instruction tokens augmented with a projected 14D normalized proprioceptive joint-state token. Under a flow-matching objective, the action expert decodes a 32-step continuous action chunk from each 9-frame pixel rollout (temporal stride 4), using 50 action denoising steps and a 25-step execute-and-replan window at evaluation.

A subtle train-test mismatch arises because the action expert can read hidden states computed from clean ground-truth VAE latents during training, whereas at inference it reads hidden states derived from generated latents that carry residual denoising error. FlowWAM resolves this via stochastic latent conditioning: on half of the training steps ($p=0.5$), independent Gaussian noise at level $\sigma \sim \mathcal{U}[0,1]$ is mixed into the RGB and flow latents fed to the video DiT, and $\sigma$ is passed to the action expert as an auxiliary embedding, while the remaining steps use clean latents. This exposes the action expert to imperfect visual features during training and prevents brittle closed-loop execution.

**4. Motion-Aware Reweighting & Two-Stage Pretraining: Focusing supervision on active motion and scaling to unlabeled human video**

Optical flow in manipulation scenes is spatially sparse, with most pixels belonging to static backgrounds. Applying uniform MSE to the flow stream lets static regions dominate gradients and under-fits fine arm-object motion. FlowWAM reweights the flow loss at every latent location using the channel-averaged deviation from the reference flow latent:

$$w_{\text{motion}} = 1 + \alpha \cdot \frac{\langle|\mathbf{z}^f - \mathbf{z}^f_{\text{ref}}|\rangle_c}{\max \langle|\mathbf{z}^f - \mathbf{z}^f_{\text{ref}}|\rangle_c}$$

with $\alpha = 2.0$, concentrating capacity on moving embodiment parts and contact regions. Moreover, because the video generation loss depends solely on RGB frames and RAFT-extracted optical flow, FlowWAM adopts a two-stage training pipeline: Stage 1 pretrains only the dual-stream DiT on EgoDex—an action-unlabeled egocentric human manipulation corpus—to acquire generalizable motion priors; Stage 2 attaches the action expert and jointly optimizes video and action losses on robot demonstrations. For RoboTwin Stage 2 preprocessing, the authors replay recorded joint trajectories in SAPIEN with the robot URDF against a static background to extract clean robot-only RAFT flow for the head view, while filling wrist-view flow slots with a constant placeholder.

### Loss & Training
The dual-stream DiT is trained with flow matching using a shared timestep $t \sim \mathcal{U}[0,1]$ across both streams, combining RGB and flow velocity MSE losses as $\mathcal{L}_{\text{video}} = (1-\lambda_f)\mathcal{L}_{\text{RGB}} + \lambda_f\mathcal{L}_{\text{flow}}$. The clean first conditioning frame is excluded from the loss and perturbed with mild Gaussian noise (strength 0.1) to mimic residual observation error during autoregressive rollouts. When action labels are available in Stage 2, the action expert is trained under an independent flow-matching schedule with loss $\mathcal{L}_{\text{action}}$, yielding the joint objective:

$$\mathcal{L} = \mathcal{L}_{\text{video}} + \lambda_a \mathcal{L}_{\text{action}}$$

Training runs on 32 NVIDIA H100 GPUs with AdamW (weight decay $10^{-2}$), keeping the Wan2.2 VAE and UMT5-XXL text encoder frozen in bf16. Stage 1 trains on EgoDex (15 fps, $320\times 256$, frame buckets $\{17,33,49,65,81\}$) with learning rate $5\times 10^{-5}$ and per-GPU batch size 1; Stage 2 trains on RoboTwin 2.0 (50 tasks combining 50 Clean and 500 Random demonstrations per task) with learning rate $1\times 10^{-4}$, per-GPU batch size 16, $\lambda_f = 0.1$, $\lambda_a = 1.0$, and $\alpha = 2.0$.

## Key Experimental Results

### Main Results
On RoboTwin 2.0 across all 50 bimanual manipulation tasks (100 evaluation rollouts per task), FlowWAM surpasses both direct-action VLA baselines and prior WAMs under both Clean and Random settings:

| Method | Paradigm | RoboTwin Clean (%) | RoboTwin Random (%) |
|--------|----------|-------------------:|--------------------:|
| $\pi_{0.5}$ | VLA | 42.98 | 43.84 |
| X-VLA | VLA | 72.88 | 72.84 |
| GigaWorld-Policy | WAM | 86.36 | 85.04 |
| Motus | WAM (latent action) | 88.66 | 87.02 |
| X-WAM | WAM (4D RGB-D) | 89.76 | 90.68 |
| Fast-WAM | WAM (numerical action) | 91.88 | 91.78 |
| FlowWAM (w/o PT) | WAM (flow, no pretraining) | 82.40 | 80.80 |
| **FlowWAM (w/ PT)** | **WAM (flow + EgoDex PT)** | **92.94** | **92.14** |

On the WorldArena action-conditioned world-modeling benchmark (121-frame rollouts at 24 fps), FlowWAM sets the top overall EWMScore while opening a large margin in Trajectory Accuracy (representative baselines shown):

| Method | Cond. | JEPA Sim. ↑ | Subj. Cons. ↑ | Bg. Cons. ↑ | Traj. Acc. ↑ | Depth Acc. ↑ | Sem. Align. ↑ | EWMScore ↑ |
|--------|-------|------------:|--------------:|------------:|-------------:|-------------:|--------------:|-----------:|
| CogVideoX | Text | 94.84 | 80.97 | 88.38 | 34.79 | 91.09 | 89.70 | 58.79 |
| Wan 2.6 | Text | 72.57 | 73.15 | 84.29 | 12.18 | 75.43 | 88.09 | 59.80 |
| ABot-PhysWorld | Text | 90.36 | 80.56 | 89.02 | 31.50 | 71.99 | 89.58 | 62.63 |
| IRASim | Action | 93.72 | 72.82 | 78.69 | 35.92 | 93.50 | 89.43 | 56.15 |
| Ctrl-World | Action | 92.77 | **83.56** | **90.30** | 48.20 | 93.25 | 88.68 | 59.98 |
| GigaWorld-1 | Img-Act | 96.77 | 80.97 | 86.43 | 54.27 | 98.44 | 89.42 | 62.34 |
| **FlowWAM (Ours)** | **Flow** | **97.14** | 82.46 | 89.97 | **64.26** | **98.97** | **89.93** | **63.71** |

In real-world deployment across seven manipulation tasks on a single-arm Franka Research 3 (4 tasks) and a bimanual ARX 5 (3 tasks)—trained on 100 teleoperated demonstrations per task and evaluated over 10 randomized trials—FlowWAM achieves the highest success rate on every task with a **75.7%** average, outperforming $\pi_{0.5}$ (61.4%) and Motus (57.1%), with the widest gains on longer-horizon bimanual ARX tasks.

### Ablation Study
The table below summarizes ablations for policy mode (RoboTwin) and world-model mode (a custom WorldArena validation split used because official evaluation requires remote submission without local ground-truth videos):

| Mode & Config | Metric | Delta vs. Full | Note |
|---------------|-------:|---------------:|------|
| Policy: FlowWAM (full) | 89.8% | — | Full policy configuration on RoboTwin ablation |
| Policy: w/o motion-aware reweighting | 83.9% | -5.9% | Static background dominates flow MSE |
| Policy: w/o stochastic AE conditioning | 82.1% | -7.7% | Action expert becomes brittle to denoising error |
| Policy: Raw $(u,v)$ flow tensor | 72.3% | -17.5% | Breaks RGB input format expected by VAE/DiT |
| Policy: Numerical actions | 69.8% | -20.0% | Largest drop; loses dense pixel-space motion plan |
| World: FlowWAM (full) | 65.23 | — | HSV flow conditioning (custom validation EWMScore) |
| World: Image actions (masks) | 57.84 | -7.39 | Static spatial cues lack cross-frame direction/magnitude |
| World: Raw $(u,v)$ flow | 56.72 | -8.51 | Dense motion but incompatible with video prior |
| World: Numerical actions | 54.18 | -11.05 | Unaligned with visual space |
| World: Text only | 49.31 | -15.92 | Leaves motion trajectory severely under-specified |

### Key Findings
- **Both dense flow and its video-native HSV format are essential**: Swapping flow for numerical actions drops RoboTwin success by 20.0 points, and even keeping optical flow as raw $(u,v)$ tensors drops 17.5 points. The exact same ranking holds on the world-model side, confirming that aligning motion with the pretrained VAE/DiT RGB format is as critical as having dense displacement itself.
- **Quantitative evidence of flow decodability**: Across all 50 RoboTwin tasks, the error between FlowWAM's predicted flow and RAFT pseudo-ground-truth flow strongly anti-correlates with policy success (Pearson $r = -0.81$), demonstrating that policy gains come from better predicted motion plans rather than a decoder shortcut.
- **Action-free human video pretraining amplifies robustness**: EgoDex pretraining lifts RoboTwin Clean/Random success from 82.40%/80.80% to 92.94%/92.14% (+10.54% / +11.34%), with a larger relative boost under randomized scenes where visual robustness matters most.
- **Strongest world-model gains appear in trajectory and geometry adherence**: On WorldArena, FlowWAM improves Trajectory Accuracy by 18.4% relative to the runner-up GigaWorld-1 (64.26 vs. 54.27) while also ranking first in Depth Accuracy (98.97) and JEPA Similarity (97.14) without degrading subject or background consistency.

## Highlights & Insights
- **Zero-tokenizer alignment with video foundation models**: Casting optical flow as standard RGB frames via invertible HSV encoding lets a 5B pretrained video generator absorb action dynamics through its frozen VAE and shared transformer blocks, avoiding the bottleneck of bespoke action tokenizers or abstract latent codes.
- **Clean duality between policy and world model**: Treating RGB and flow as symmetric streams means switching from policy execution to action-conditioned simulation requires only clamping the flow stream to clean latents, offering a natural interface for future imagine-and-verify planning loops.
- **Targeted engineering fixes for sparse motion and inference drift**: Motion-aware loss reweighting prevents static backgrounds from washing out manipulation gradients, while stochastic latent conditioning aligns clean training latents with noisy inference rollouts; both are lightweight, general tricks directly transferable to other video-latent WAMs.

## Limitations & Future Work
- **Pretraining scale and horizon length**: The authors note that action-free pretraining currently uses only EgoDex rather than internet-scale video datasets, and each chunk covers 9 pixel frames (32 action steps), leaving hierarchical long-horizon flow planning for future work.
- **Asymmetry between simulated robot-only flow and real-world supervision**: RoboTwin Stage 2 isolates embodiment motion by replaying URDF trajectories in SAPIEN for the head camera while filling wrist-view flow with constants. Raw RAFT on EgoDex or real-world videos inevitably mixes background and object motion and leaves close-up wrist flow unexploited.
- **Unreported inference latency and real-time overhead**: Policy inference requires 25 denoising steps of the 5B dual-stream DiT plus 50 steps of the 780M action expert, which is substantially heavier than test-time-imagination-free models like Fast-WAM; end-to-end control frequency is not benchmarked, so step distillation or asynchronous denoising will likely be needed for high-frequency control.
- **Visual quality trade-offs and flow clipping bounds**: In the full WorldArena breakdown, FlowWAM's per-frame Image Quality (48.87) trails pure video generators such as Wan 2.6 (67.36), and Action Following (3.50) remains modest across all robot world models; additionally, the 25 px magnitude cap and 0.5 px noise floor may clip very fast sweeps or sub-pixel contact adjustments.

## Related Work & Insights
- **vs Motus**: Both methods exploit optical flow cues and action-unlabeled human video pretraining, but Motus compresses flow into learned latent action tokens whereas FlowWAM models dense flow videos natively inside the diffusion generator. Preserving pixel-aligned motion yields consistent gains on RoboTwin (92.94% vs. 88.66%) and real-world tasks (75.7% vs. 57.1%).
- **vs Fast-WAM / X-WAM**: Fast-WAM encodes control with numerical tokens and skips test-time video imagination for speed, while X-WAM adds a depth branch for 4D RGB-D modeling with numerically projected actions. FlowWAM outperforms both in RoboTwin accuracy via explicit dense flow plans, at the trade-off of full dual-stream denoising at test time.
- **vs GigaWorld-1 / Ctrl-World**: For action-conditioned world modeling, Ctrl-World relies on numerical actions with pose-conditioned memory and GigaWorld-1 uses static image-space action cues. Conditioning on temporally dense flow gives FlowWAM nearly a 10-point advantage in WorldArena Trajectory Accuracy (64.26 vs. 54.27).

## Rating
- Novelty: ⭐⭐⭐⭐☆ Framing HSV optical flow as a unified video-native action modality for dual-mode WAMs is crisp and well-motivated, though built from established flow-matching and video-DiT components.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 50 RoboTwin tasks, 16 WorldArena metrics, 7 real-world tasks on two robot platforms, two-sided ablations, and quantitative decodability ($r=-0.81$), missing only inference latency benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative flow, disciplined notation, and unusually complete implementation and benchmark appendices.
- Value: ⭐⭐⭐⭐⭐ Provides a simple, high-performing bridge between action-free human video pretraining and embodied world action modeling.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Point Tracking Improves World Action Models](../../NeurIPS2026/robotics/point_tracking_improves_world_action_models.md)
- [\[ICLR 2027\] Perceive, Predict, and Plan: A Unified World Action Model for Egocentric Dexterous Manipulation](perceive_predict_and_plan_a_unified_world_action_model_for_egocentric_dexterous_.md)
- [\[ICLR 2027\] Long-WAM: Scaling the Context of World-Action Models](long-wam_scaling_the_context_of_world-action_models.md)
- [\[ICLR 2027\] World Action Modeling with Progressive Visual Planning](world_action_modeling_with_progressive_visual_planning.md)
- [\[ICLR 2027\] Do Robotic World Models Really Follow Actions? Diagnosing and Aligning Action-Conditioned Generation for Policy Learning](do_robotic_world_models_really_follow_actions_diagnosing_and_aligning_action-con.md)

</div>

<!-- RELATED:END -->
