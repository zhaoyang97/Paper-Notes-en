---
title: >-
  [Paper Note] LongScape: Advancing Long-Horizon Embodied World Models with Context-Aware MoE
description: >-
  [NeurIPS 2026][video_generation][Embodied World Model] Hybrid intra-chunk diffusion and inter-chunk autoregressive generation with action-guided variable-length chunking and Context-Aware MoE achieves stable long-horizon video synthesis over 15 rollouts.
tags:
  - NeurIPS 2026
  - video_generation
  - Embodied World Model
  - Video Generation
  - Mixture of Experts
  - Long Horizon
date: 2026-10-26
content_hash: 68b1f47792220ff3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/longscape_advancing_long-horizon_embodied_world_models_with_context-aware_moe/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/longscape_advancing_long-horizon_embodied_world_models_with_context-aware_moe/) for clean math rendering, diagrams, and cross-venue search.

# LongScape: Advancing Long-Horizon Embodied World Models with Context-Aware MoE

**Conference**: NeurIPS 2026  
**arXiv**: [2509.21790](https://arxiv.org/abs/2509.21790)  
**Code**: [https://github.com/tsinghua-fib-lab/Longscape](https://github.com/tsinghua-fib-lab/Longscape)  
**Area**: Video Generation  
**Keywords**: Embodied World Models / Long-Horizon Video Generation / Hybrid Diffusion-Autoregressive / Action-Guided Chunking / Context-Aware MoE (CMoE)  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/longscape_advancing_long-horizon_embodied_world_models_with_context-aware_moe/](https://en.papernotes.org/NeurIPS2026/video_generation/longscape_advancing_long-horizon_embodied_world_models_with_context-aware_moe/)  

## TL;DR
LongScape proposes an embodied world model combining intra-chunk diffusion denoising with inter-chunk causal autoregression, introducing an action-prior-guided variable-length chunking mechanism and a Context-Aware Mixture-of-Experts (CMoE) framework to achieve visually coherent long-horizon generation across 15 iterative rollouts.

## Background & Motivation
Video-based world models have emerged as a foundational frontier in embodied artificial intelligence. By learning environmental transition dynamics from physical interaction videos, these models serve as scalable synthetic data engines capable of generating diverse simulated experiences to train downstream Vision-Language-Action (VLA) policies, thereby alleviating real-world robotic demonstration scarcity. However, current video world models remain predominantly constrained to ultra-short horizons spanning only one or two seconds. When extended to realistic embodied manipulation tasks involving sequential pick-and-place, navigation, or cloth folding, existing models suffer catastrophic performance collapse, producing severe visual drift, ghosting artifacts, or missing objects over extended iterative rollouts.

The underlying failure modes stem from intrinsic architectural trade-offs in existing video generative paradigms. Pure diffusion models (such as CogVideoX) apply uniform noise injection and denoising across entire sequences; lacking explicit causal temporal induction, they accumulate severe prediction drift during multi-step rollouts, resulting in physically implausible deformations. Pure autoregressive models (such as Genie) discretize frames into visual tokens for next-token prediction, which guarantees strict temporal causality but inevitably compromises fine-grained visual details and spatial contact fidelity due to codebook quantization. Existing hybrid models (such as NOVA and MAGI-1) attempt to unite the best of both worlds by executing diffusion denoising within discrete temporal chunks while autoregressively conditioning on prior chunks. Nevertheless, all prior hybrid approaches enforce rigid, fixed-length chunk partitions (e.g., strictly 8 or 16 frames per segment). This mechanical partitioning frequently fragments semantically continuous actions right in the middle of a critical manipulation phase, or merges disparate motion dynamics (such as large-scale base locomotion and fine-grained millimeter-level gripper interaction) into a single chunk, inducing severe semantic ambiguity that derails subsequent next-chunk autoregressive predictions.

This work addresses this dilemma by drawing inspiration from the variable-length semantic tokenization principle of large language models: temporal units in physical world modeling should not be governed by arbitrary clock cycles, but rather dynamically defined by meaningful robotic action boundaries. **Core idea: exploit robot end-effector displacement magnitude and discrete gripper transitions as priors to partition video into variable-length, semantically coherent chunks, pairing them with a multi-granularity Context-Aware Mixture-of-Experts (CMoE) Diffusion Transformer architecture and a cross-modal dynamic router for stable long-horizon autoregressive rollout.**

## Method

### Overall Architecture
LongScape frames long-horizon embodied world modeling as a causal autoregressive sequence generation problem over semantically coherent video chunks. A full video sequence is segmented into a variable-length chunk sequence $\mathbf{V} = (\mathbf{S}_1, \mathbf{S}_2, \dots, \mathbf{S}_N)$, whose global probability factorizes into causal autoregressive conditionals: $p(\mathbf{V}) = p(\mathbf{S}_1) \prod_{t=1}^{N-1} p(\mathbf{S}_{t+1} \mid \mathbf{S}_1, \dots, \mathbf{S}_t)$. At each rollout step, given the previous visual context $\mathbf{S}_t$ and global language instruction $\mathbf{c}$, a lightweight cross-modal dynamic router selects the appropriate temporal granularity and activates a specialized DiT expert. The activated expert performs continuous conditional diffusion denoising in VAE latent space to yield the next clean video chunk $\mathbf{S}_{t+1}$, which subsequently conditions the next autoregressive rollout.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Stream<br/>Embodied Video Frames and Robotic Actions"] --> B["Action-Prior-Guided Chunk Partitioning<br/>Split into 8/16/24/32-frame chunks by motion and gripper state"]
    B --> C["Context-Aware Dynamic Router<br/>Predict granularity from text prompt and current frame"]
    C -->|Activate Top-1 Expert Index| D["Specialized DiT Expert Ensemble<br/>4 dedicated DiT experts execute conditional diffusion denoising"]
    D --> E["Long-Horizon Causal Autoregressive Rollout<br/>Intra-chunk diffusion fidelity + inter-chunk causal loop"]
    E --> F["Output Long-Horizon Embodied Video<br/>Sustained consistency across 15 rollout steps"]
```

### Key Designs

**1. Action-Prior-Guided Chunk Partitioning: grounding temporal causal units in dynamic semantic integrity**

The fundamental limitation of fixed-length chunking is the artificial disruption of manipulation semantics. In embodied tasks, coarse navigation exhibits low-frequency visual changes, while contact manipulation and gripper state transitions involve rapid topological changes and localized deformations. LongScape first divides the input video stream into uniform non-overlapping base chunks of 8 frames each. A valid candidate chunk is formed by aggregating 1 to 4 contiguous base chunks, yielding four selectable granularities: 8, 16, 24, and 32 frames.

During offline dataset preparation, the partitioner iterates through the robot end-effector trajectory $d \in \{x, y, z, \text{pitch}, \text{yaw}, \text{roll}\}$. Global motion amplitudes are computed per dimension to establish adaptive threshold gates $\theta_d = \alpha \cdot \text{Range}(A_d)$ with scaling ratio $\alpha \in (0, 1)$. Starting from candidate length $n=1$, the algorithm evaluates the trajectory:
- If the motion amplitude across any dimension within the candidate window exceeds threshold $\theta_d$, substantial motion is detected and the candidate chunk of $n$ base chunks is immediately finalized to undergo high-frequency denoising;
- If $n$ reaches the ceiling $n=4$ (32 frames), the chunk is finalized to prevent receptive field dilation beyond the DiT capacity;
- If the robotic gripper state undergoes a discrete transition (e.g., closing to grasp or opening to release) within the final base chunk $C_n$, a semantic boundary is enforced: the preceding $n-1$ base chunks form one completed chunk, and $C_n$ is isolated as an independent 8-frame chunk to preserve fine-grained contact dynamics;
- Otherwise, $n$ is incremented to merge further frames. This strategy ensures high-dynamic contacts are modeled in compact 8-frame windows, while smooth gross motions are processed in efficient 24- or 32-frame blocks.

**2. Specialized DiT Expert Ensemble: decoupling multi-granularity spatiotemporal dynamics**

Forcing a single monolithic model to simultaneously capture both high-frequency localized contacts and extended locomotion trajectories causes catastrophic gradient conflicts. LongScape deploys a Context-aware Mixture-of-Experts (CMoE) ensemble $\mathcal{E} = \{\mathcal{E}_1, \mathcal{E}_2, \mathcal{E}_3, \mathcal{E}_4\}$ containing $K=4$ specialized Diffusion Transformers (DiT), each fine-tuned exclusively on 8-, 16-, 24-, or 32-frame chunk subsets.

Each expert network is initialized from pre-trained CogVideoX 5B weights (5.57G parameters), featuring stacked 3D full spatiotemporal attention blocks and feed-forward networks modulated via Adaptive Layer Normalization (AdaLN). Each expert $\mathcal{E}_i$ optimizes a dedicated chunk-level diffusion denoising loss:

$$\mathcal{L}_{i}=\mathbb{E}_{\mathbf{z}_{0},\epsilon\sim\mathcal{N}(0,\mathbf{I}),\tau\sim[1,T]}\left[\left\|\epsilon-\mathcal{E}_{i}(\mathbf{z}_{\tau},\tau,\mathbf{c},\mathbf{S}_{t})\right\|^{2}\right]$$

where $\mathbf{z}_0$ is the latent representation of the target chunk $\mathbf{S}_{t+1}$, $\tau$ is the diffusion timestep, $\mathbf{c}$ denotes global task instructions, and $\mathbf{S}_t$ denotes the conditioning historical visual chunk. Because only one specialized expert is activated at any rollout iteration, model capacity expands fourfold to over 22B parameters while maintaining the runtime GPU memory and inference throughput of a single 5B model.

**3. Context-Aware Dynamic Router: inferring temporal granularity from cross-modal context**

During online inference, the world model lacks oracle future robot actions to determine chunk boundaries. LongScape introduces a compact cross-modal dynamic router $\mathcal{R}$ (71M parameters for LIBERO and 108M for AGIBOT-World) based on a cross-attention Transformer. At each rollout step, $\mathcal{R}$ ingests the global language instruction $\mathbf{c}$ and visual embeddings extracted from the concluding frame of the current chunk $\mathbf{S}_t$, predicting the categorical distribution over expert indices:

$$i^* = \underset{i \in \{1, \dots, K\}}{\arg\max} \left( \mathcal{R}(\mathbf{c}, \mathbf{S}_t)_i \right)$$

The designated expert $\mathcal{E}_{i^*}$ then generates the next video chunk of matching temporal length: $\mathbf{S}_{t+1} = \mathcal{E}_{i^*}(\mathbf{S}_t, \mathbf{c})$. When visual features indicate the end-effector is approaching an object handle, the router reliably switches to the 8-frame manipulation expert; once the interaction concludes and the base shifts, it invokes the 32-frame expert, optimizing both computational efficiency and physical accuracy.

### A Worked Example
Consider a representative multi-stage manipulation task from LIBERO: "put the chocolate pudding in the top drawer of the cabinet and close it":
1. **Approach Phase (frames 0–32)**: The robot arm traverses open space toward the table. Because end-effector velocity is steady and the gripper is stationary, the dynamic router $\mathcal{R}$ predicts expert index 4, activating $\mathcal{E}_4$ to synthesize a full 32-frame segment in a single forward pass.
2. **Grasp Phase (frames 33–40)**: As the gripper touches and pinches the pudding container, visual features exhibit contact occlusion. The router detects the imminent discrete interaction and selects the 8-frame expert $\mathcal{E}_1$, ensuring high-fidelity contact geometry without melting artifacts.
3. **Transport Phase (frames 41–72)**: The arm lifts the pudding and translates horizontally toward the drawer, where the router assigns 16-frame expert $\mathcal{E}_2$ to maintain consistent trajectory dynamics.
4. **Drawer Closing Phase (frames 73–104)**: The arm pushes the drawer slide shut until fully recessed, where the router smoothly hands generation back to coarser experts for long-range background stability.

The overall rollout spans 10 consecutive autoregressive iterations producing over 200 coherent frames (20 seconds at 10 Hz) with zero ghosting or structural collapse.

### Loss & Training
The framework is trained in two decoupled stages:
- **DiT Experts Training**: The 4 DiT experts are trained independently on their respective chunk distributions under the mean-squared-error objective $\mathcal{L}_i$. Training each expert requires 2 epochs on 4 NVIDIA H20 GPUs (approximately 24 hours).
- **Dynamic Router Training**: The router is trained on expert classification using ground-truth chunk labels generated by Algorithm 1, optimizing cross-entropy loss:

$$\mathcal{L}_{\text{router}} = \mathbb{E}_{(\mathbf{c}, \mathbf{S}_t, i)} \left[ -\log p(i \mid \mathbf{c}, \mathbf{S}_t) \right]$$

Training the router converges in roughly 24 hours on 4 NVIDIA H20 GPUs. On the held-out LIBERO test suite of 12,700 samples, the router achieves 91.4% top-1 accuracy (11,606 correct predictions), demonstrating robust cross-modal intentional reasoning.

## Key Experimental Results

### Main Results
Evaluation was conducted on LIBERO (130 multi-stage manipulation tasks) and the real-world dual-arm AGIBOT-World benchmark. Video sequences were sampled at 10 Hz for 20-second episodes, comparing LongScape against pure diffusion (CogVideoX), pure autoregression (Genie), and fixed-chunk hybrid autoregressive diffusion (NOVA).

| Dataset | Architectural Paradigm | Method | PSNR ↑ | LPIPS ↓ | SSIM ↑ | FVD ↓ |
|:---|:---|:---|:---:|:---:|:---:|:---:|
| **LIBERO** | Pure Diffusion | CogVideoX | 19.315 | 0.1402 | 0.7729 | 184.69 |
| | Hybrid AR-Diffusion | NOVA | 13.007 | 0.4488 | 0.4262 | 346.91 |
| | Pure Autoregressive | Genie | 19.300 | 0.2192 | 0.7267 | 383.82 |
| | **Hybrid CMoE (Ours)** | **LongScape** | **19.977** | **0.1231** | **0.7883** | **153.72** |
| **AGIBOT-World** | Pure Diffusion | CogVideoX | 15.800 | 0.4028 | 0.6733 | 267.39 |
| | Hybrid AR-Diffusion | NOVA | 16.043 | 0.4201 | 0.6998 | 273.60 |
| | Pure Autoregressive | Genie | 16.166 | 0.3620 | 0.6058 | 495.93 |
| | **Hybrid CMoE (Ours)** | **LongScape** | **16.493** | **0.3613** | **0.7015** | **256.16** |

### Ablation Study
To validate the necessity of the Context-aware MoE over uniform fixed-length chunks, the authors benchmarked single-expert baselines constrained to fixed lengths of 8, 16, 24, and 32 frames under identical parameter capacity and training protocols.

| Configuration | LIBERO: PSNR ↑ | LIBERO: LPIPS ↓ | LIBERO: SSIM ↑ | LIBERO: FVD ↓ | AGIBOT: PSNR ↑ | AGIBOT: LPIPS ↓ | AGIBOT: SSIM ↑ | AGIBOT: FVD ↓ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **LongScape (Full CMoE)** | **19.977** | **0.1231** | **0.7883** | **153.72** | **16.493** | **0.3613** | **0.7015** | **256.16** |
| Fixed 32-frame chunk | 19.755 | 0.1285 | 0.7845 | 180.31 | 15.641 | 0.4286 | 0.6702 | 282.38 |
| Fixed 24-frame chunk | 19.620 | 0.1314 | 0.7798 | 191.02 | 15.903 | 0.4034 | 0.6814 | 303.75 |
| Fixed 16-frame chunk | 19.640 | 0.1388 | 0.7783 | 176.55 | 15.894 | 0.3852 | 0.6917 | 373.50 |
| Fixed 8-frame chunk | 18.893 | 0.1629 | 0.7518 | 229.71 | 15.578 | 0.4052 | 0.6669 | 387.49 |

### Key Findings
- **CMoE surpasses all fixed-length counterparts**: LongScape achieves an average 8.6% relative improvement across metrics on LIBERO and 5.8% on AGIBOT-World over the strongest baseline. In particular, FVD drops sharply from 176.55 (best fixed chunk) to 153.72 on LIBERO, and from 282.38 to 256.16 on AGIBOT-World.
- **Short fixed chunks (8-frame) suffer severe degradation**: Forcing an 8-frame fixed partition triggers catastrophic degradation (FVD rises to 229.71 on LIBERO and 387.49 on AGIBOT-World), demonstrating that chopping continuous actions across frequent boundaries obscures long-term causal dynamics.
- **Superior stability across 15 rollouts**: While CogVideoX generates severe ghosting in late stages and NOVA causes grasped items to disappear, LongScape maintains crisp geometric structures, persistent object identities, and accurate physical contact across 15 consecutive rollout turns.

## Highlights & Insights
- **Reinterpreting NLP tokenization through physical dynamics**: Instead of treating video frames as uniform time-slice tokens, LongScape maps robotic motion extrema and gripper transitions into variable-length semantic action tokens, aligning video autoregression with physical causality.
- **Memory-efficient scaling via conditional execution**: The 4-expert MoE increases total model parameter capacity to 22.3B parameters, yet dynamic single-expert routing ensures test-time computation and GPU memory footprint remain strictly equivalent to a single 5B DiT.
- **Modular paradigm for interactive simulation**: The decoupling of routing and continuous diffusion denoising provides a clean, extensible architectural blueprint for embodied simulators and synthetic VLA policy generation.

## Limitations & Future Work
- **Heuristic thresholding for chunking**: Current partitioning relies on manual kinematic thresholds ($\theta_d$) and explicit gripper state flags, which may require manual tuning when adapting to new robotic morphologies or soft-body manipulation. Learning-based differentiable chunk boundary prediction represents a promising extension.
- **Single-view constraints and horizon bounds**: LongScape currently targets single-camera viewpoints over 20- to 30-second tasks. Scaling toward multi-view spatial consistency (e.g., wrist-mounted and exocentric cameras) and multi-minute trajectories remains an open frontier.

## Related Work & Insights
- **vs CogVideoX (Pure Diffusion)**: CogVideoX processes sequences via global 3D attention without an explicit causal autoregressive rollout framework, suffering severe cumulative error over long sequences; LongScape incorporates causal inter-chunk rollout, dropping LIBERO FVD from 184.69 to 153.72.
- **vs Genie (Pure Autoregressive)**: Genie operates on discrete VQ visual tokens, losing micro-textures and subtle contact surfaces; LongScape executes continuous diffusion denoising in latent space, achieving substantially higher PSNR and structural fidelity.
- **vs NOVA (Fixed-Chunk Hybrid)**: NOVA relies on rigid fixed chunking that slices through action boundaries and causes semantic drift; LongScape introduces action-guided variable chunking and CMoE routing, eliminating object vanishing and incorrect grasping artifacts.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Elegant fusion of action kinematics prior, variable-length chunking, and Context-Aware MoE for embodied world models]
- Experimental Thoroughness: ⭐⭐⭐⭐☆ [Comprehensive comparison on simulated LIBERO and real-world AGIBOT-World with multi-metric quantitative tables and systematic ablations]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear structural narrative, rigorous mathematical definitions, and lucid algorithmic explanations]
- Value: ⭐⭐⭐⭐⭐ [A foundational stepping stone toward robust, long-horizon interactive world models for embodied agent training]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] GameVerse: A Minute-Scale Gameplay Dataset for Long-Horizon Interactive World Modeling](https://en.papernotes.org/NeurIPS2026/video_generation/gameverse_a_minute_scale_gameplay_dataset_for_long_horizon_interactive_worl/)
- [\[NeurIPS 2026\] Advancing Narrative Long Video Generation via Training-Free Identity-Aware Memory](advancing_narrative_long_video_generation_via_training-free_identity-aware_memor.md)
- [\[ICCV 2025\] Long-Context State-Space Video World Models](../../ICCV2025/video_generation/long-context_state-space_video_world_models.md)
- [\[ECCV 2026\] MemLearner: Learning to Query Context Memory for Video World Models](https://en.papernotes.org/ECCV2026/video_generation/memlearner_learning_to_query_context_memory_for_video_world_models/)
- [\[NeurIPS 2026\] Persistent Planar Memory for Video World Models](persistent_planar_memory_for_video_world_models.md)

</div>

<!-- RELATED:END -->
