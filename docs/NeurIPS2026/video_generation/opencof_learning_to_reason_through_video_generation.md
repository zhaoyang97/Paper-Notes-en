---
title: >-
  [Paper Note] OpenCoF: Learning to Reason Through Video Generation
description: >-
  [NeurIPS 2026][Video Generation][Chain-of-Frame (CoF) reasoning] Introduces OpenCoF-17K, a diverse 17K-video temporal reasoning dataset spanning 11 task families, alongside complementary Visual (vt) and Textual (tt) Reasoning Tokens that significantly enhance Chain-of-Frame reasoning in the Wan2.2-I2V-A14B video diffusion model.
tags:
  - "NeurIPS 2026"
  - "Video Generation"
  - "Chain-of-Frame (CoF) reasoning"
  - "visual reasoning tokens"
  - "textual reasoning tokens"
  - "Diffusion Transformer (DiT)"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/opencof_learning_to_reason_through_video_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/opencof_learning_to_reason_through_video_generation/) for clean math rendering, diagrams, and cross-venue search.

# OpenCoF: Learning to Reason Through Video Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2607.08763](https://arxiv.org/abs/2607.08763)  
**OpenReview**: [https://openreview.net/forum?id=txkEmHILO7](https://openreview.net/forum?id=txkEmHILO7)  
**Code**: [https://opencof.github.io/](https://opencof.github.io/)  
**Area**: Video Generation  
**Keywords**: video generation, Chain-of-Frame (CoF) reasoning, visual reasoning tokens, textual reasoning tokens, Diffusion Transformer (DiT)  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/opencof_learning_to_reason_through_video_generation/](https://en.papernotes.org/NeurIPS2026/video_generation/opencof_learning_to_reason_through_video_generation/)  

## TL;DR
Introduces OpenCoF-17K, a diverse 17K-video temporal reasoning dataset spanning 11 task families, alongside complementary Visual (vt) and Textual (tt) Reasoning Tokens that significantly enhance Chain-of-Frame reasoning in the Wan2.2-I2V-A14B video diffusion model.

## Background & Motivation
Enhancing reasoning capabilities in large multimodal models has emerged as a cornerstone for reliable visual and embodied decision-making. Conventional visual Chain-of-Thought (Visual CoT) frameworks remain primarily anchored to static visual observations, relying on extracting localized evidence, invoking external detection or cropping tools, or generating auxiliary static images. Because they operate across discrete, static snapshots, these approaches fundamentally struggle to model continuous dynamic transitions, fluid physical dynamics, and multi-step visual consequences.

The rapid progress of video diffusion models presents a compelling alternative: reasoning intrinsically through the temporal progression of frames, formalized as Chain-of-Frame (CoF) reasoning. Although modern video generators manifest rudimentary physical commonsense and causal understanding, they are predominantly trained on massive open-domain web video corpora lacking dense, structured temporal logic. In multi-step, reasoning-intensive tasks, current generators frequently fail to maintain long-horizon temporal coherence and physical plausibility; visually realistic textures do not guarantee reliable causal deductions. Furthermore, existing research has largely focused on diagnostic benchmarks or domain-restricted synthetic setups (such as maze navigation), leaving internal architecture mechanisms tailored for intermediate reasoning states uninvestigated.

The central objective is to determine whether diverse temporal supervision alone can elicit generalizable CoF behaviors, and whether dedicated reasoning tokens can explicitly organize intermediate reasoning states within Diffusion Transformers. **Core idea: construct the OpenCoF-17K dataset spanning 11 diverse task families to supply varied temporal supervision, and introduce complementary Visual Reasoning Tokens (vt) and Textual Reasoning Tokens (tt) into the DiT backbone to explicitly host localized spatiotemporal planning and global semantic priors.**

## Method

### Overall Architecture
The OpenCoF framework advances Chain-of-Frame (CoF) reasoning in video diffusion transformers through a two-stage methodology: first, empirical validation of diverse temporal supervision via LoRA fine-tuning on the curated OpenCoF-17K dataset (Wan-CoF); second, architectural enhancement via dedicated reasoning-token mechanisms (Wan-CoFvt and Wan-CoFtt).

During inference, given an initial conditioning image and a textual prompt, the diffusion model generates an 81-frame reasoning video across iterative denoising steps. Internally, Visual Reasoning Tokens interact bidirectionally with visual latent patches through self-attention, while Textual Reasoning Tokens augment prompt embeddings to provide high-level semantic priors via cross-attention.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Conditioning Image + Text Prompt"] --> B["OpenCoF-17K Curation Pipeline<br/>4 complementary pipelines covering 11 task families, 17,312 videos"]
    B --> C["Diffusion Denoising Backbone DiT (Wan2.2-I2V-A14B)<br/>Multi-scale spatiotemporal latent encoding & iterative denoising"]
    C --> D["Visual Reasoning Tokens (vt)<br/>Learnable latent tokens, bidirectional self-attention for spatiotemporal cues"]
    C --> E["Textual Reasoning Tokens (tt)<br/>Learnable prompt-level tokens, unidirectional cross-attention for semantic priors"]
    D --> F["Spatiotemporal Denoising Interaction & State Organization<br/>Early denoising steps & shallow layers anchor causal trajectories"]
    E --> F
    F --> G["Output: 81-Frame Logically Coherent Reasoning Video (CoF)"]
```

### Key Designs

**1. OpenCoF-17K Dataset Curation: Mitigating supervision scarcity and distribution coupling**

Prior video reasoning efforts largely rely on procedurally generated synthetic mazes or domain-restricted games, hindering transfer to independent evaluation suites. OpenCoF-17K addresses this by curating 17,312 video demonstrations across 11 diverse task families: Chess (checkmate in one), 4×4 Sudoku, 2D Geometry (auxiliary line construction), Dot-to-dot line drawing, Tangram puzzles, 2D-to-3D Cube Folding, 3D Polycube Rotation, Physics Motion (friction and slope dynamics), Maze navigation, Embodied Manipulation, and the 30-subtask cognitive suite VBVR.

The dataset integrates four complementary curation pipelines:
- **Instance-based Rendering**: Procedurally translates structured game states and puzzles (Chess, Sudoku) into video sequences via deterministic algorithmic rendering;
- **Expert-guided Rendering**: Leverages human geometry annotations (Geo170K) or LLM concept generation paired with T2I models (Dot-to-dot) before generating sequential animations via classical vision routines;
- **Procedural Scene Synthesis**: Uses physics engines and 3D graphics (Matplotlib 3D) to render dynamic topological folding, spatial rotations, and variable-friction sliding trajectories entirely from procedural primitives;
- **External Video Repurposing**: Strategically samples and standardizes high-quality demonstrations from VR-Bench, VBVR, and BridgeData V2 into a uniform video format (480p resolution, 15 fps, 81 frames / 5.4 seconds, mean prompt length of 53.2 words).

**2. Visual Reasoning Tokens (vt): Bidirectional self-attention hosting local spatiotemporal planning**

In standard video DiT architectures, visual latent tokens $x \in \mathbb{R}^{M \times d}$ (where $M = T \times H \times W$) carry the dual burden of rendering low-level pixel fidelity and maintaining high-level causal progressions, without dedicated computational slots for intermediate deduction states. To resolve this, learnable Visual Reasoning Tokens $r^v \in \mathbb{R}^{N_r \times d}$ are introduced and prepended to the visual latent sequence before entering the first DiT block:

$$z_0 = [r_1^v, r_2^v, \dots, r_{N_r}^v, x_1, x_2, \dots, x_M]$$

Within each DiT layer, full bidirectional self-attention allows visual tokens to attend to reasoning tokens for global state summaries, while reasoning tokens aggregate distributed spatiotemporal evidence across all patches and frames. Empirical attention analysis reveals that vt exhibits localized spatial attention focused on critical interaction regions (such as robotic grippers and manipulated objects) and primarily activates during initial input and final boundary frames. Upon exiting the final DiT layer, reasoning tokens are discarded, and only visual latents are decoded into video frames by the VAE.

**3. Textual Reasoning Tokens (tt): Unidirectional cross-attention injecting invariant semantic priors**

While visual tokens track localized dynamic evolution, abstract reasoning tasks demand global invariant priors (such as physical non-interpenetration and rules of chess) that are difficult to induce from individual prompts alone. To provide this top-down guidance, learnable Textual Reasoning Tokens $r^t \in \mathbb{R}^{N_t \times d}$ are prepended to the text conditioning sequence $c \in \mathbb{R}^{L \times d}$:

$$c_0 = [r_1^t, r_2^t, \dots, r_{N_t}^t, c_1, c_2, \dots, c_L]$$

During DiT cross-attention, visual tokens query $c_0$ as Key/Value pairs. Crucially, $r^t$ is not updated by the visual sequence and remains invariant across all spatial patches and temporal frames. Attention maps indicate that tt distributes smoothly across broad task areas and maintains peak attention during high-noise early denoising steps. It acts as an invariant task-level semantic prior, forming an orthogonal and complementary division of labor with the localized, bidirectional vt.

### Loss & Training
The architecture builds on Wan2.2-I2V-A14B, which features high/low noise Mixture-of-Experts diffusion denoisers, an umT5 text encoder, and Wan-VAE.
- The text encoder and VAE remain completely frozen;
- LoRA fine-tuning targets the attention projection layers $(q, k, v, o)$ and two FFN linear layers within the DiT blocks, using rank 32 and a learning rate of $2 \times 10^{-5}$;
- The data-only model Wan-CoF is fine-tuned on OpenCoF-17K for 22 epochs;
- The token-augmented models Wan-CoFvt and Wan-CoFtt ($N_r = 16, N_t = 16$) are trained for 55 epochs to ensure adequate convergence of the newly initialized token parameters. Ablation on token counts shows $n=16$ consistently outperforms $n=32$ while preserving parameter efficiency.

## Key Experimental Results

### Main Results
Evaluation is performed across four independent external video reasoning benchmarks using their official evaluation models: MME-CoF (0–4 scale), Gen-ViRe (0–1 scale), VIPER (POC@1.0, 0–100 scale), and RULER-Bench (filtered I2V setting, 0–100 scale).

| Model | Type | MME-CoF (Overall) | Gen-ViRe (Avg.) | VIPER (POC) | RULER-Bench (Overall) |
|---|---|---|---|---|---|
| Kling-v1 | Closed-source | 0.71 | 0.198 | - | - |
| Seedance-1.0-Pro / 1.5 | Closed-source | 1.48 | 0.301 | 9.5 | - |
| Veo-3.1 | Closed-source | 1.53 | 0.486 | 20.3 | - |
| Sora-2 | Closed-source | 1.80 | 0.560 | 23.3 | - |
| HunyuanVideo-I2V / 1.5 | Open-source | 0.98 | - | 8.1 | - |
| Wan2.2-I2V-A14B (Baseline) | Open-source | 1.00 | 0.304 | 3.3 | 55.8 |
| **Wan-CoF (Data-only)** | Ours | 1.30 (+0.30) | 0.391 (+0.087) | 7.5 (+4.2) | 56.8 (+1.0) |
| **Wan-CoFvt (Visual Tokens)** | Ours | 1.34 | **0.441** | 8.2 | **59.6** |
| **Wan-CoFtt (Textual Tokens)** | Ours | **1.35** | 0.406 | **8.8** | 57.7 |

### Ablation Study
Ablation on reasoning token counts $n \in \{16, 32\}$ across all four benchmarks (with Wan-CoF as the reference):

| Config | Token Count $n$ | MME-CoF (Overall) | Gen-ViRe (Avg.) | VIPER (POC) | RULER-Bench (Overall) | Note |
|---|---|---|---|---|---|---|
| Wan-CoF (Data-only) | 0 | 1.30 | 0.391 | 7.5 | 56.8 | Baseline without reasoning tokens |
| Wan-CoFvt (Visual) | 16 | 1.34 | **0.441** | 8.2 | **59.6** | Best trade-off in visual latent space |
| Wan-CoFvt (Visual) | 32 | 1.28 | 0.416 | 8.9 | 58.5 | Over-parameterization degrades general metrics |
| Wan-CoFtt (Textual) | 16 | **1.35** | 0.406 | **8.8** | 58.4 | Optimal semantic prior performance |
| Wan-CoFtt (Textual) | 32 | 1.34 | 0.412 | 6.8 | 57.7 | Performance drops sharply on VIPER |

### Key Findings
- **Broad External Transfer**: Pure supervision fine-tuning on OpenCoF-17K (Wan-CoF) lifts headline metrics across all four external benchmarks. Peak improvements occur in reasoning sub-dimensions such as Temporal Consistency (+0.33 on MME-CoF), Physics (+5.5 on VIPER), Spatial (+5.3 on VIPER), and Algorithmic & Logical reasoning (+0.147 on Gen-ViRe), proving that curated temporal supervision imparts transferable reasoning behaviors rather than surface-level memorization.
- **Specialized Division of Labor**: vt excels on tasks demanding continuous spatial consistency and visual action planning (Gen-ViRe Planning reaches 0.628, MME-CoF Visual Stability reaches 2.33). In contrast, tt dominates instruction following and structural constraints (MME-CoF Instruction Alignment reaches 0.34, VIPER Structural reaches 15.0).
- **Early-Stage and Boundary Frame Dominance**: Attention distributions reveal that reasoning tokens are predominantly active during high-noise (early denoising) stages and shallow-to-middle DiT blocks, establishing global trajectories before fine textures emerge. Spatially and temporally, vt anchors key boundary frames (initial state and final consequence), whereas tt provides sustained semantic guidance.

## Highlights & Insights
- **From Generative Synthesis to Explicit CoF Deductions**: Demonstrates that video diffusion models can function as physical and logical world simulators by structuring intermediate latent states, transcending purely aesthetic generation.
- **Minimally Invasive Architecture**: vt and tt integrate seamlessly into DiT self-attention and cross-attention without modifying VAE encoders or foundational operators, incurring negligible compute overhead (16 tokens).
- **Implications for Test-Time Compute**: The concentration of token attention in early high-noise steps indicates that test-time scaling or search in diffusion models should prioritize early trajectory planning rather than late-stage texture refinement.

## Limitations & Future Work
- **Uncombined Token Architectures**: vt and tt are investigated independently; developing unified cross-modal token routing remains an open direction.
- **Temporal Horizon Bounds**: Constrained by 81 frames at 480p, long-horizon multi-step reasoning over extended minutes still incurs gradual drift.
- **Absence of Reinforcement Learning**: Currently trained purely via LoRA SFT; incorporating process-level reinforcement learning (such as step-by-step verification rewards) could further bridge the gap to frontier proprietary models.

## Related Work & Insights
- **vs. VR-Bench & Thinking in Frames**: Prior works restrict training and evaluation to narrow domains like synthetic mazes; OpenCoF provides 11 diverse task families and evaluates out-of-distribution transfer on four independent benchmarks, accompanied by internal reasoning token designs.
- **vs. Static Visual CoT (e.g., DeepEyes, MINT)**: Static CoT alternates between text explanations and cropped images; OpenCoF directly grounds multi-step causal dynamics within continuous temporal frame sequences.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering dataset and explicit reasoning token architectures for Chain-of-Frame reasoning in video diffusion models.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across four external benchmarks, complemented by detailed depth, timestep, spatial, and temporal attention analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition, self-consistent data, and coherent motivation.
- Value: ⭐⭐⭐⭐⭐ Provides crucial open-source datasets, models, and architectural insights for reasoning-oriented video generation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PickMoment: Single-Image-to-Video via Learning Continuous-Time Reblurring](https://en.papernotes.org/NeurIPS2026/video_generation/pickmoment_continuous-time_single-image-to-video_via_learning_deblurring_and_blu/)
- [\[ICLR 2026\] EasyCreator: Empowering 4D Creation through Video Inpainting](https://en.papernotes.org/ICLR2026/video_generation/easycreator_empowering_4d_creation_through_video_inpainting/)
- [\[NeurIPS 2026\] Learning to Correct Geometry in Generated Videos](https://en.papernotes.org/NeurIPS2026/video_generation/learning_to_correct_geometry_in_generated_videos/)
- [\[CVPR 2025\] Through-The-Mask: Mask-based Motion Trajectories for Image-to-Video Generation](../../CVPR2025/video_generation/through-the-mask_mask-based_motion_trajectories_for_image-to-video_generation.md)
- [\[ECCV 2026\] Learning Zero-Shot Subject-Driven Video Generation Using 1% Compute](https://en.papernotes.org/ECCV2026/video_generation/learning_zero-shot_subject-driven_video_generation_using_1_compute/)

</div>

<!-- RELATED:END -->
