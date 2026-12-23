---
title: >-
  [Paper Note] Bernini: Latent Semantic Planning for Video Diffusion
description: >-
  [NeurIPS 2026][Video Generation][Semantic Planning] Unifying video generation and editing via an MLLM-based planner in ViT embedding space and a DiT renderer with SA-3D RoPE.
tags:
  - NeurIPS 2026
  - Video Generation
  - Semantic Planning
  - Diffusion Transformer
  - Video Editing
date: 2026-10-29
content_hash: 3c05741e16ee7723
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_generation/bernini_latent_semantic_planning_for_video_diffusion/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_generation/bernini_latent_semantic_planning_for_video_diffusion/) for clean math rendering, diagrams, and cross-venue search.

# Bernini: Latent Semantic Planning for Video Diffusion

**Conference**: NeurIPS 2026  
**arXiv**: [2605.22344](https://arxiv.org/abs/2605.22344)  
**OpenReview**: [https://openreview.net/forum?id=GDdIbzbPVF](https://openreview.net/forum?id=GDdIbzbPVF)  
**Code**: [https://bernini-ai.github.io](https://bernini-ai.github.io)  
**Area**: Video Generation  
**Keywords**: video generation and editing, multimodal LLM planning, Diffusion Transformer, ViT latent space, segment-aware 3D RoPE  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_generation/bernini_latent_semantic_planning_for_video_diffusion/](https://en.papernotes.org/NeurIPS2026/video_generation/bernini_latent_semantic_planning_for_video_diffusion/)  

## TL;DR
Bernini unifies video generation and editing by decoupling high-level semantic planning in the MLLM's native ViT embedding space from pixel rendering in a DiT, augmented by Segment-Aware 3D RoPE and Chain-of-Thought reasoning.

## Background & Motivation
Multimodal Large Language Models (MLLMs) and diffusion models have advanced rapidly along largely independent trajectories: MLLMs excel at complex multimodal context comprehension, long-instruction following, and high-level semantic grounding; meanwhile, Diffusion Transformers (DiTs) have established themselves as the premier paradigm for photorealistic, high-resolution, and temporally smooth video synthesis. However, bringing these two mature families together into a unified framework for both video generation and editing remains an open challenge. Existing works either attempt to train a single monolithic autoregressive or discrete diffusion backbone from scratch—incurring prohibitive computational costs and severe cross-modality interference—or directly inject the MLLM's final-layer textual hidden states or a few query tokens into diffusion models, leading to semantic-pixel mismatches, reference leakage, background drift, and subject identity degradation.

This difficulty stems from the distinct requirements of visual synthesis: semantic guidance versus detail preservation. High-level content intent is inherently compact and can be effectively expressed by a modest number of semantic tokens, whereas fine-grained textures and background consistency in editing strictly demand dense pixel-level representations such as VAE latents. Crucially, MLLMs already encode, perceive, and align visual concepts natively within continuous Vision Transformer (ViT) embedding spaces; forcing them through discrete tokenizers or foreign cross-attention adapters compromises their pretrained semantic priors.

This observation points to a clean division of labor: delegate high-level semantic planning to the MLLM within its native ViT latent space, while letting the DiT renderer focus purely on continuous denoising synthesis conditioned on this semantic plan and source VAE latents. **Core idea: use the MLLM's native continuous ViT embedding space as the semantic bridge to a DiT renderer via masked generative planning, paired with Segment-Aware 3D Rotary Positional Embedding (SA-3D RoPE) and Chain-of-Thought reasoning to directly translate multimodal understanding into controllable video generation and editing.**

## Method

### Overall Architecture
Bernini decomposes video generation and editing into two cooperative components: an MLLM-based semantic planner and a DiT-based pixel renderer. At the input stage, multimodal inputs—including text prompts, source visual ViT embeddings (from reference images or source videos), and target output tokens—are serialized into a single unified 1D token sequence. During inference, target visual tokens are initialized as fully masked; the MLLM planner progressively predicts their continuous representations in the ViT embedding space through iterative masked decoding. A lightweight MLP connector projects these contextualized states into conditioning representations for the DiT renderer. Guided by this semantic plan, text embeddings, and source VAE features, the DiT synthesizes target pixels via flow matching in VAE latent space.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Unified Multimodal Input Sequence<br/>Text Prompt + Multi-Source Visual Tokens + Target Mask Tokens"] --> B["Masked Generative Semantic Planning<br/>MLLM progressively unmasks tokens & reasons via CoT in ViT space"]
    B --> C["Segment-Aware 3D RoPE<br/>SA-3D RoPE decouples segment identities from spatiotemporal coordinates"]
    C --> D["Dual-Branch Guided Denoising Renderer<br/>DiT fuses semantic embeddings with source VAE features in latent space"]
    D --> E["High-Fidelity Output Video<br/>Unified generation & editing across T2V / R2V / V2V / RV2V"]
```

### Key Designs

**1. Masked Generative Semantic Planning: Aligning target intent directly within continuous ViT space**
Unlike conventional methods that inject textual hidden states into diffusion models, Bernini directly anchors its planning interface to the MLLM's native continuous ViT embedding space. During training, the sequence incorporates text embeddings $\mathbf{t}$, source visual ViT embeddings $\mathbf{v}^{\text{src}}_{i}$, and target embeddings $\mathbf{v}^{\text{tgt}}$. Target tokens are masked at random with a ratio drawn from a task-dependent Beta distribution $r \sim \text{Beta}(\alpha, \beta)$. For tasks with high input redundancy (such as video editing), $\alpha$ is increased and $\beta$ is decreased to shift the distribution toward 1.0, compelling the model to infer target semantics from multimodal context rather than relying on visible target shortcuts. A lightweight decoder consisting of an MLP and ResNet head reconstructs masked ground-truth ViT embeddings using a continuous flow-matching objective:
$$\mathcal{L}_{\text{visual}} = \mathbb{E}_{t, x_0, x_1} \left\| v_{\theta}(x_t, t) - (x_1 - x_0) \right\|^2$$
During inference, target visual tokens are initialized as fully masked, and refined over $K=25$ progressive unmasking steps following a cosine schedule $\text{mask\_ratio}(k, K) = \cos\left(\frac{\pi}{2} \cdot \frac{k+1}{K}\right)$. This multi-step semantic planning incurs virtually negligible compute compared to DiT rendering while providing robust semantic scaffolding.

**2. Segment-Aware 3D RoPE: Eliminating cross-segment visual identity confusion**
When multiple visual references, source video clips, and target frames coexist in a unified sequence, tokens from different segments often share identical local coordinates $(t, h, w)$. Standard 3D RoPE cannot distinguish segment boundaries, leading to severe reference leakage where reference background textures bleed into target scenes. SA-3D RoPE assigns a global index $i$ to each segment ($i=0$ for target, $i=1, 2, \dots$ for input references), builds a full-dimensional rotary frequency vector $\mathbf{r}^{\text{seg}}_{i}$, and modulates the spatiotemporal phase via element-wise complex multiplication:
$$\tilde{\mathbf{r}}_{t, h, w, i} = \mathbf{r}_{t, h, w} \odot \mathbf{r}^{\text{seg}}_{i}$$
This continuous modulation preserves 3D spatiotemporal continuity while providing sharp segment disambiguation. Furthermore, because segment phase is a smooth function of index $i$, when the number of conditioning segments $n$ exceeds the trained maximum $i_{\max}$, indices are linearly interpolated across the trained range:
$$i_k = 1 + \frac{(k-1)(i_{\max}-1)}{n-1}, \quad k=1, \dots, n$$
This positional interpolation prevents out-of-distribution phase extrapolation, enabling zero-shot extension to up to 10 reference inputs without ghosting or transparency artifacts.

**3. Dual-Branch Guided Denoising Renderer: Balancing motion adaptation and source preservation**
A central challenge in video editing is preserving non-edited backgrounds while synthesizing plausible physical interactions. To train motion-aware editing, Bernini designs a dual-branch pipeline combining image-to-video (for dynamic action adaptation) and video-to-video (for temporal motion consistency) branches. At DiT inference, it introduces an incremental classifier-free guidance formulation:
$$\hat{\epsilon} = \epsilon_{\varnothing,\varnothing,\varnothing,\varnothing} + \omega_{\text{vid}}\Delta_{\text{vid}} + \omega_{\text{img}}\Delta_{\text{img}} + \omega_{\text{txt}}\Delta_{\text{txt}} + \omega_{\text{tgt}}\Delta_{\text{tgt}}$$
where $\Delta_{\text{vid}}$, $\Delta_{\text{img}}$, $\Delta_{\text{txt}}$, and $\Delta_{\text{tgt}}$ capture incremental velocity updates from source video VAE latents, reference image VAE latents, text prompts, and planned ViT semantic embeddings, respectively. By assigning tailored guidance scales across tasks (e.g., higher video guidance for V2V, higher reference image guidance for RV2V), the model ensures immaculate background consistency alongside expressive foreground transformations.

### Loss & Training
Bernini employs a four-stage training curriculum:
- **Stage I (MLLM Pretraining)**: Optimizes joint objectives $\mathcal{L}_{\text{Stage I}} = \lambda_{\text{text}}\mathcal{L}_{\text{ntp}} + \lambda_{\text{visual}}\mathcal{L}_{\text{visual}}$ with weights 0.2 and 1.0 at 256p, utilizing 20M video pairs, 30M image pairs, and multimodal understanding data.
- **Stage II (DiT Pretraining)**: Freezes MLLM and trains the DiT renderer under $\mathcal{L}_{\text{dit}}$ at 480p/16fps, employing decayed pair-data sampling and task-specific noise schedulers (Mode for video, Logit-Normal for images).
- **Stage III (Connector Training)**: Freezes both backbones and trains the MLP connector on generation and editing data to align representations.
- **Stage IV (Joint Training)**: Jointly co-trains all components with $\mathcal{L} = 0.2\mathcal{L}_{\text{ntp}} + \mathcal{L}_{\text{visual}} + \mathcal{L}_{\text{dit}}$ at 480p, introducing self-text and self-vision-text Chain-of-Thought (CoT) supervision.

## Key Experimental Results

### Main Results
Evaluation spans video editing benchmarks (Bernini-Bench, OpenVE-Bench, EditVerse, FiVE) and video generation benchmarks (VBench, OpenS2V-Eval). The primary instantiation uses Qwen2.5-VL-7B as the planner and Wan2.2-A14B as the renderer.

Quantitative evaluation on **Bernini-Bench** under GPT-5.4 assessment (scores range 1–5):

| Method | V2V Overall (OS) | V2V Instruction (IF) | V2V Video Consist. (VC) | V2V Quality (GQ) | RV2V Overall (OS) | RV2V Ref Consist. (IC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UniVideo | 2.44 | 2.58 | 3.30 | 3.16 | 2.36 | 2.87 |
| VINO | 2.85 | 3.08 | 3.14 | 3.26 | 2.25 | 3.51 |
| Kling O3 | 3.05 | 3.25 | 3.09 | 3.44 | 3.14 | 3.61 |
| Wan2.7 | 3.30 | 3.57 | 3.11 | 3.56 | **3.58** | 3.62 |
| **Bernini (Ours)** | **3.49** | **3.60** | **3.65** | 3.52 | 3.55 | **3.67** |

Quantitative evaluation on **OpenS2V-Eval** for multi-reference video generation:

| Method | Total Score ↑ | Aesthetic Quality ↑ | Motion Smoothness ↑ | FaceSim ↑ | Naturalness Score ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pika 2.1 | 51.88 | 46.88 | 87.06 | 30.38 | 63.32 |
| Kling 1.6 | 56.23 | 44.59 | 86.93 | 40.10 | 74.59 |
| Kling O3 | 59.19 | 48.05 | 92.94 | 57.20 | 70.51 |
| SkyReels-A2 | 52.25 | 39.41 | 87.93 | 45.95 | 60.32 |
| RefAlign-14B | 60.42 | 46.84 | **97.61** | 55.23 | 73.63 |
| **Bernini (Ours)** | **63.83** | 44.54 | 94.39 | **77.34** | **73.94** |

### Ablation Study
Ablation of reasoning variants on the Bernini-V2V benchmark:

| Config | Overall (OS) | Instruction (IF) | Video Consist. (VC) | Generation Quality (GQ) | Note |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Ours (Baseline) | 3.12 | 3.36 | 3.18 | 3.37 | base multimodal planning framework |
| + PE (Qwen2.5-VL-7B) | 3.20 | 3.43 | 3.21 | 3.39 | input prompt enhancer |
| + Self-text CoT | 3.33 | 3.55 | 3.31 | 3.44 | internal textual CoT planning |
| + PE (GPT-5.4) | 3.49 | **3.66** | 3.51 | **3.49** | external strong prompt enhancer |
| **+ PE (GPT-5.4) + Self-vision-text** | **3.52** | 3.65 | **3.54** | **3.49** | first-frame visual intermediate reasoning |

### Key Findings
- **Superior Video Consistency (VC)**: In V2V editing, Bernini scores 3.65 in video consistency, substantially exceeding Wan2.7 (3.11) and Kling O3 (3.09). Injecting unedited source VAE latents alongside masked semantic planning prevents background distortion and identity drifting.
- **Unprecedented Face Identity Preservation**: On OpenS2V-Eval, Bernini achieves a FaceSim score of 77.34, surpassing Kling O3 (57.20) by over 20 points, demonstrating the power of real-video identity mining and SA-3D RoPE.
- **SA-3D RoPE Completely Stops Feature Leakage**: Ablation confirms that standard 3D RoPE with additive segment embeddings still leaks reference background patterns into target scenes; SA-3D RoPE cleanly isolates representations through phase decoupling.

## Highlights & Insights
- **ViT Latent Space as the Optimal Interface**: Bridging the MLLM and DiT directly in the continuous ViT embedding space avoids discrete tokenization bottlenecks while allowing native multimodal understanding priors to transfer directly into diffusion rendering.
- **Segment Index Positional Interpolation**: Applying positional interpolation across segment indices provides an elegant solution for zero-shot multi-reference scaling (up to 10 references) without phase extrapolation degradation.
- **Systems Co-Design for Massive Scale**: Kernel-level optimizations (FlashAttention-4, FlexAttention, Ulysses SP, direct memory scattering) reduce per-GPU memory from 72GB to 40GB and unlock 440K-token sequence training.

## Limitations & Future Work
- **Reliance on External Prompt Enhancers**: For highly complex, multi-turn reasoning edits, the native reasoning ability of the 7B MLLM is not fully autonomous, relying on external LLMs (e.g., GPT-5.4) for prompt restructuring.
- **Renderer Resolution Ceiling**: Native generation is evaluated at 480p/16fps due to the underlying Wan2.2-A14B base model, lagging behind closed-source commercial engines operating natively at 720p/24fps.
- **Future Directions**: Exploring end-to-end reasoning-centric MLLM architectures coupled with native high-resolution DiT renderers.

## Related Work & Insights
- **vs UniVideo / VINO**: These models connect MLLMs to video diffusion via final text hidden states or learnable query tokens; Bernini instead performs dense generative planning directly in the continuous ViT embedding space, preserving visual grounding.
- **vs Emu3 / Show-o**: Monolithic autoregressive models incur severe quantization loss and exorbitant pretraining costs; Bernini's decoupled "semantic planning + continuous diffusion rendering" framework enables efficient, modular co-training with higher visual fidelity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Anchoring the semantic interface in native ViT latent space combined with SA-3D RoPE is both elegant and highly effective.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across Bernini-Bench, 4 public editing benchmarks, and multi-reference generation benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear exposition of motivation, mathematical formulations, and systems infrastructure.
- Value: ⭐⭐⭐⭐⭐ Delivers an open-source video generation and editing framework that approaches leading closed-source systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] DriveLaW: Unifying Planning and Video Generation in a Latent Driving World](../../CVPR2026/video_generation/drivelaw_unifying_planning_and_video_generation_in_a_latent_driving_world.md)
- [\[ECCV 2026\] Target-Bench: Can Video World Models Achieve Mapless Path Planning with Semantic Targets?](https://en.papernotes.org/ECCV2026/video_generation/target-bench_can_video_world_models_achieve_mapless_path_planning_with_semantic_/)
- [\[NeurIPS 2026\] SPIRAL: Self-Evolving Action-Conditioned Video Generation via Reflective Planning](https://en.papernotes.org/NeurIPS2026/video_generation/spiral_self-evolving_action-conditioned_video_generation_via_reflective_planning/)
- [\[NeurIPS 2026\] Physics-Informed Video Generation via Mixture-of-Experts Latent Alignment](https://en.papernotes.org/NeurIPS2026/video_generation/physics-informed_video_generation_via_mixture-of-experts_latent_alignment/)
- [\[NeurIPS 2026\] LaMo: Self-Supervised Latent Motion Priors for Physical Realism in Video Generation](https://en.papernotes.org/NeurIPS2026/video_generation/lamo_self_supervised_latent_motion_priors_for_physical_realism_in_video_generati/)

</div>

<!-- RELATED:END -->
