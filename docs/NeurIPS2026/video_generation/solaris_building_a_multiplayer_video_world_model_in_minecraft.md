---
title: >-
  [Paper Note] SOLARIS: Building a Multiplayer Video World Model in Minecraft
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][Video Generation][Video World Model] SOLARIS introduces a multiplayer video world model in Minecraft using an automated data engine SolarisEngine, visual interleaving DiT, and memory-efficient Checkpointed Self Forcing.
tags:
  - NeurIPS 2026
  - Video Generation
  - Video World Model
  - Multi-Agent Simulation
  - Minecraft
date: 2026-10-30
content_hash: 7d6c5e8f1b2a4c90
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/solaris_building_a_multiplayer_video_world_model_in_minecraft/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/solaris_building_a_multiplayer_video_world_model_in_minecraft/) for clean math rendering, diagrams, and cross-venue search.

# SOLARIS: Building a Multiplayer Video World Model in Minecraft

**Conference**: NeurIPS 2026  
**arXiv**: [2602.22208](https://arxiv.org/abs/2602.22208)  
**Code**: [https://github.com/solaris-wm/solaris](https://github.com/solaris-wm/solaris)  
**Area**: Video Generation  
**Keywords**: video world model, multi-agent simulation, video diffusion transformer, self-forcing, Minecraft  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/solaris_building_a_multiplayer_video_world_model_in_minecraft/](https://en.papernotes.org/NeurIPS2026/video_generation/solaris_building_a_multiplayer_video_world_model_in_minecraft/)  

## TL;DR
Solaris uses synchronized two-player data, interleaved self-attention, and Checkpointed Self Forcing to generate action-conditioned Minecraft video for two players, attaining lower FID than the tested baselines on all five tasks without leading on every semantic accuracy measure.

## Background & Motivation
In a single-player video world model, placing a block only needs to look right from the player's own view. In a two-player world, a second player looking at the same region should also see that block. The model must therefore keep each video coherent over time and make both views reflect the same change. Multiverse previously modeled two-player racing; Solaris tests this capability in Minecraft, where terrain can change, players can lose sight of one another, and the environment itself is dynamic.

The first obstacle is data: Malmo supports multiplayer and graphics but primarily provides low-level actions, while Mineflayer offers programmable high-level behavior without rendering first-person video. Training presents a separate bottleneck: when a long-context teacher supervises a short-window student on the student's own long rollouts, adjacent windows retain much of the same context. **Core idea: record synchronized video and actions, connect the views with shared self-attention, then separate the long autoregressive rollout from the recomputation that carries gradients.**

## Method

### Overall Architecture
Solaris takes the starting views and action streams of two players and jointly generates their future first-person videos one step at a time. The frozen Matrix Game 2.0 3D VAE encodes and decodes both views; prediction occurs in latent space and does not use a third-person video or an explicit world map. Shared self-attention exchanges visual information while actions are still encoded separately for each player.

Training starts by expanding action control on single-player VPT data, then uses SolarisEngine's paired data to train a DiT with **Interleaved Multiplayer Self-Attention**. The bidirectional multiplayer model branches midway to initialize a causal student, while the bidirectional branch continues training as the teacher. **Checkpointed Self Forcing** uses that long-context teacher to supervise the short-window student. Inference needs only the distilled student, not the engine or the teacher.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["SolarisEngine<br/>Synchronized paired video and actions"] --> B["Interleaved Multiplayer Self-Attention<br/>Bidirectional multiplayer fine-tuning"]
    V["Single-player action adaptation on VPT"] --> B
    B -->|Mid-training branch| C["Causal student<br/>Sliding window and Diffusion Forcing"]
    B -->|Continue training| T["Long-context bidirectional teacher"]
    C --> D["Checkpointed Self Forcing<br/>Detached rollout and parallel recomputation"]
    T -.->|Training supervision| D
    D -->|Deploy student only| E["Inference: starting views and actions<br/>Two future video streams"]
```

### Key Designs

**1. SolarisEngine: separate gameplay control from first-person rendering**

Mineflayer controllers compose skills such as navigation and building, communicating to complete scripted episodes. Each controller has a separate headless official Java client that serves as its camera. A server plugin mirrors state and animations to the camera; GPU rendering and NVENC capture video at 20 fps, and post-processing aligns the footage and low-level actions by timestamp. Independently containerized controllers, cameras, and servers can collect in parallel; a failed episode ends for the entire group before a new one starts.

The training set has 9,240 episodes and 12.64 million frames (6.32 million per player) across building, in-game combat, movement, and mining. The multiplayer recordings retain relative pitch and yaw, not raw mouse movement, and omit inventory opening and closing. They are therefore not equivalent to full VPT action logs (Fig. 3 and Appendix B.3).

**2. Interleaved Multiplayer Self-Attention: share visual information without merging player controls**

Folding the player axis into the batch lets the action module and first-frame conditioning cross-attention run independently for each player. The model expands and reinitializes the keyboard action module's input to handle the broader MineRL action space. Only shared self-attention interleaves the two players' visual latent tokens along the sequence axis. Each view gets its own 3D rotary positional encoding (3D RoPE), and a learned player ID embedding is added at the start of each multiplayer self-attention layer. Queries can draw information from the other view without reassigning its actions; the model learns cross-view relationships rather than enforcing explicit geometry.

**3. Checkpointed Self Forcing: recompute the final denoising step instead of retaining overlapping activations**

The student uses a sliding window of length $L_s$ to generate the $L_t$ steps required by the teacher ($L_t>L_s$). Retaining rolling-window graphs duplicates representations of the same history across windows. With other dimensions held fixed, the paper estimates $O(L_t L_s)$ memory for this overhead. Instead, the method first rolls out with gradients disabled, feeding the student's own predictions back in and saving the noisy state and clean estimate for each step at a randomly chosen noise cutoff.

It then concatenates the two caches and recomputes each step's denoising output at the cutoff in one parallel forward pass with gradients enabled. A noisy target can attend to noisy tokens at its own time and earlier clean history within its window, but not to future frames or noisy targets at other times. The clean branch uses causal sliding-window attention. The history is still student-generated, not ground truth; gradients can flow through recomputed key-value (KV) representations, but not through the first rollout. The paper's $O(L_t)$ describes memory scaling after eliminating overlapping-window duplication, not constant memory or a bound on total peak memory for arbitrary implementations. Fig. 7E measures peak memory on scaled-down models; it is not a general proof of that scaling.

### Loss & Training
The first three stages use conditional flow matching to fit the velocity $\boldsymbol\epsilon-\mathbf{x}$ from the data latent $\mathbf{x}$ to Gaussian noise $\boldsymbol\epsilon$. Bidirectional training shares the noise level across players and time; causal training uses Diffusion Forcing, sampling noise levels independently per player and frame and masking out the future.

Single-player adaptation starts from Matrix Game 2.0 and runs for 120K steps on VPT. The bidirectional multiplayer branch supplies the student's starting point at 60K steps and continues to 120K steps to become the teacher. The causal student fine-tunes for another 60K steps with a window of 6 latent frames (24 original video frames), which also caps its rolling inference KV cache. Finally, Distribution Matching Distillation (DMD) supervises the student's recomputed video sequence. Appendix C reports learning rates of $3\times10^{-6}$ for the generator and $3\times10^{-7}$ for the critic.

## Key Experimental Results

### Main Results
Evaluation uses episode types unseen in training. Movement tests translation and turning; Grounding has one player turn away and back, while Memory has both do so. Building asks whether the observer sees the completed structure, and Consistency asks whether the two views show the same scenery after turning to the same or opposite sides. The VLM answers questions about frames at designated times; an episode counts only if all its answers match the expected answers (e.g., 4 judgments for Memory and 1 joint judgment over two views for Consistency). Accuracy is a percentage; ± is 1 estimated standard deviation in percentage points over 3 VLM evaluation repeats, not independent training seeds. Appendix D shows that the judge also makes errors on real gameplay. FID (Fréchet Inception Distance) measures visual distribution discrepancy, lower is better, and is not a measure of per-video action or geometry correctness. Frame concat is the paper's implementation of channel concatenation following Multiverse, not a direct evaluation of the original racing model.

| Task | Metric | Solaris | Frame concat | Solaris w/o pretrain |
|---|---|---|---|---|
| Movement | VLM (%) ↑<br>FID ↓ | 68.2 ± 2.7<br>**38.5** | **77.1 ± 2.9**<br>68.9 | 69.3 ± 0.7<br>42.5 |
| Grounding | VLM (%) ↑<br>FID ↓ | **62.5 ± 0.0**<br>**38.0** | 53.1 ± 0.0<br>66.6 | 29.2 ± 1.5<br>49.9 |
| Memory | VLM (%) ↑<br>FID ↓ | **37.5 ± 2.6**<br>**55.1** | **37.5 ± 2.6**<br>74.4 | 18.8 ± 0.0<br>67.8 |
| Building | VLM (%) ↑<br>FID ↓ | **20.8 ± 1.5**<br>**83.6** | 0.0 ± 0.0<br>103.2 | 0.0 ± 0.0<br>86.6 |
| Consistency | VLM (%) ↑<br>FID ↓ | **71.4 ± 7.1**<br>**99.4** | 49.5 ± 5.3<br>129.4 | 49.5 ± 3.2<br>121.4 |

### Ablation Study
Table 3 compares the causal student's initialization (ODE regression or causal fine-tuning), prior few-step DMD distillation (Pre-DMD), and backpropagation through the recomputed KV representations (KV-BP). Entries give mean VLM accuracy (%) / FID; the original table reports uncertainty as in Table 2.

| Initialization | Pre-DMD | KV-BP | Movement | Grounding | Memory | Building | Consistency |
|---|---|---|---|---|---|---|---|
| ODE regression | No | Yes | 23.4 / 65.3 | 3.1 / 56.6 | 0.0 / 99.5 | 3.1 / 95.7 | 49.0 / 142.3 |
| Causal fine-tuning | Yes | Yes | 21.4 / 49.1 | 3.1 / 40.4 | 0.0 / 55.7 | 8.3 / 90.5 | 55.2 / 160.1 |
| Causal fine-tuning | No | No | **78.6** / 60.3 | **72.9** / 55.2 | **49.0** / 63.8 | 15.6 / 87.4 | 70.8 / 105.1 |
| Causal fine-tuning (full model) | No | Yes | 68.2 / **38.5** | 62.5 / **38.0** | 37.5 / **55.1** | **20.8** / **83.6** | **71.4** / **99.4** |

### Key Findings
- **Visual quality and task accuracy can diverge**: Solaris has lower FID on all five main tasks, but loses to channel concatenation on Movement accuracy (68.2% vs. 77.1%) and ties on Memory. Building improves from 0.0% for both baselines to 20.8%, still only about one in five episodes passing the evaluation.
- **Single-player adaptation helps here, but its necessity is not proven**: the variant without single-player pretraining scores lower on tasks including Grounding and Memory, and the 224-frame example in Fig. 9 shows artifacts such as duplicated characters. The figure is a qualitative comparison, not a success rate for long rollouts.
- **KV gradients improve FID here at a semantic cost**: enabling KV-BP alone lowers FID by 21.8, 17.2, 8.7, 3.8, and 5.7 points across the five tasks in table order. VLM accuracy falls on Movement, Grounding, and Memory, while the means rise on Building and Consistency. Consistency gains only 0.6 percentage points, which does not establish significance. Causal fine-tuning without ODE regression or Pre-DMD is supported by this experiment, not a universal result.

## Highlights & Insights
- **Data collection and modeling can be extended separately**: scripted two-player episodes require no learned policy, and the model does not duplicate its DiT for each player. Shared attention does lengthen the sequence, and the paper does not measure model costs beyond two players.
- **A long-context teacher does not require a long student window**: the teacher supervises a longer sequence during training, while inference uses only the short-window student. This removes duplicated context from training memory; it does not give the student a persistent world memory.

## Limitations & Future Work
- **Gaps in the multiplayer data distribution**: the paired corpus is scripted, with navigation biased toward fast turns, and does not cover inventory GUI manipulation or crafting. The single-player adaptation stage, in contrast, uses human VPT data.
- **No explicit persistent world state**: when the views separate for long periods, the trajectories can drift; distant terrain or earlier edits need not agree when players meet again. Only two players were evaluated, so extensibility of the collection framework is not evidence of generation quality with three or more players.

## Related Work & Insights
- **vs. Multiverse**: Multiverse used channel concatenation for two cars on a fixed track. Solaris uses sequence interleaving for two Minecraft views and tests a comparable concatenation design on this task.
- **vs. Matrix Game 2.0 / Oasis**: both focus on single-player generation. Solaris reuses the Matrix Game 2.0 backbone and adds visual information exchange between players.
- **vs. CausVid / RELIC**: the experiments support replacing the tested ODE initialization with causal fine-tuning. Unlike RELIC's rolling recomputation, Checkpointed Self Forcing uses masking to recompute in one parallel forward pass.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering multi-player video world model with elegant distributed data infrastructure and novel Checkpointed Self Forcing.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 5-task VLM-as-a-judge benchmark, granular ablations across all training phases, and rollouts up to 224 frames.
- Writing Quality: ⭐⭐⭐⭐⭐ Crystal-clear prose, rigorous mathematical definitions, and detailed algorithm pseudocode.
- Value: ⭐⭐⭐⭐⭐ Establishes an open-source milestone for embodied multi-agent simulation, multi-view generative dynamics, and neural game engines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] VerseCrafter: Dynamic Realistic Video World Model with 4D Geometric Control](../../CVPR2026/video_generation/versecrafter_dynamic_realistic_video_world_model_with_4d_geometric_control.md)
- [\[ECCV 2026\] SwiftWA: An Efficient Action-Centered World-Action Model](https://en.papernotes.org/ECCV2026/video_generation/swiftwa_an_efficient_action-centered_world-action_model/)
- [\[CVPR 2026\] Yume1.5: A Text-Controlled Interactive World Generation Model](../../CVPR2026/video_generation/yume15_a_text-controlled_interactive_world_generation_model.md)
- [\[CVPR 2026\] Physical Object Understanding with a Physically Controllable World Model](../../CVPR2026/video_generation/physical_object_understanding_with_a_physically_controllable_world_model.md)
- [\[CVPR 2026\] Stereo World Model: Camera-Guided Stereo Video Generation](../../CVPR2026/video_generation/stereo_world_model_camera-guided_stereo_video_generation.md)

</div>

<!-- RELATED:END -->
