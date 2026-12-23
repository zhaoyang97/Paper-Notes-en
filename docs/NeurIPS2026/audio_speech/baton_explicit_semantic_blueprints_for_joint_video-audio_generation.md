---
title: >-
  [Paper Note] Baton: Explicit Semantic Blueprints for Joint Video-Audio Generation
description: >-
  [NeurIPS 2026][Audio & Speech][Joint Video-Audio Generation] Baton introduces explicit semantic planning to joint video-audio generation by utilizing an MLLM planner (VA-Planner) to synthesize mutually aligned, keyframe-level perceptual blueprints prior to denoising, combined with Relative Semantic RoPE to bridge asymmetric spatio-temporal grids and prevent cross-modal trajectory drift.
tags:
  - "NeurIPS 2026"
  - "Audio & Speech"
  - "Joint Video-Audio Generation"
  - "Semantic Blueprint Planning"
  - "Multimodal Language Model"
  - "Diffusion Transformer"
  - "Relative Semantic RoPE"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/audio_speech/baton_explicit_semantic_blueprints_for_joint_video-audio_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/audio_speech/baton_explicit_semantic_blueprints_for_joint_video-audio_generation/) for clean math rendering, diagrams, and cross-venue search.

# Baton: Explicit Semantic Blueprints for Joint Video-Audio Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2605.25195](https://arxiv.org/abs/2605.25195)  
**OpenReview**: [https://openreview.net/forum?id=JMIXvPCjrz](https://openreview.net/forum?id=JMIXvPCjrz)  
**Code**: [https://francis-rings.github.io/Baton](https://francis-rings.github.io/Baton)  
**Area**: Audio & Speech
**Keywords**: Joint Video-Audio Generation, Semantic Blueprint Planning, Multimodal Language Model, Diffusion Transformer, Relative Semantic RoPE  
**Web**: [https://en.papernotes.org/NeurIPS2026/audio_speech/baton_explicit_semantic_blueprints_for_joint_video-audio_generation/](https://en.papernotes.org/NeurIPS2026/audio_speech/baton_explicit_semantic_blueprints_for_joint_video-audio_generation/)  

## TL;DR
Baton introduces explicit semantic planning to joint video-audio generation by utilizing an MLLM planner (VA-Planner) to synthesize mutually aligned, keyframe-level perceptual blueprints prior to denoising, combined with Relative Semantic RoPE to bridge asymmetric spatio-temporal grids and prevent cross-modal trajectory drift.

## Background & Motivation
With the rapid maturation of generative diffusion transformers, jointly synthesizing video frames alongside synchronized audio tracks has emerged as the frontier in generative media. Compared to legacy two-stage pipelines that dub videos post-hoc, native joint generation inherently possesses stronger cross-modal temporal coupling and perceptual realism. However, current leading open-source models—including Ovi, LTX-2, MOVA, and UniAVGen—struggle severely when deployed in semantically complex, long-horizon scenarios, such as compositional prompts involving sequential multi-stage actions, intricate human-object interactions, or alternating multi-speaker conversations.

The core vulnerability stems from the universal reliance on coarse global text embeddings extracted by off-the-shelf frozen encoders (e.g., T5 or Qwen) to condition dual-branch diffusion backbones (DiTs). A static text embedding collapses complex sequential narratives into an undifferentiated vector, completely lacking fine-grained spatio-temporal grounding and failing to capture how visual movements and acoustic events ought to co-evolve over time. During iterative joint denoising, the video and audio branches independently interpret this ambiguous global conditioning, causing their respective generative trajectories to drift apart into conflicting, adversarial dynamics. In practice, this manifests as grotesque human body distortions, vanishing or shapeshifting objects (such as a dribbled basketball abruptly disappearing), and severe audio desynchronization or speaker identity confusion. Simply employing LLMs to elaborate text prompts does not solve the root problem, as the resulting expanded text still collapses into a static, uncoordinated global vector.

To overcome this fundamental dilemma, Baton explicitly disentangles high-level semantic planning from low-level perceptual synthesis. Rather than forcing the diffusion backbone to blindly discover temporal correspondences under ambiguous cues, an MLLM is first tasked with formulating an explicit, cross-modally coordinated plan. **Core idea: Baton introduces the first explicit semantic planning framework for joint video-audio generation, where an MLLM-based VA-Planner autoregressively produces mutually aligned video and audio planned tokens as keyframe-level perceptual blueprints, while Relative Semantic RoPE aligns asymmetric spatio-temporal coordinate grids to ground joint diffusion denoising trajectories.**

## Method

### Overall Architecture
Baton structures the generative process into two decoupled stages: semantic blueprint planning and blueprint-guided diffusion synthesis. Given structured prompts containing video instruction $T_v$ and audio instruction $T_a$, the VA-Planner first conducts causal autoregressive reasoning over multimodal placeholders to generate video and audio hidden states. These representations are subsequently processed by dual semantic alignment towers with learnable queries and bidirectional cross-modal attention, distilling them into continuous planned tokens aligned with pretrained perceptual feature spaces (SigLip2 for video and WavTokenizer for audio). Finally, these planned tokens serve as temporally structured blueprints injected into a dual-branch DiT via cross-attention, where Relative Semantic RoPE (RS-RoPE) bridges the grid resolution mismatch, steering the flow matching denoising trajectories to produce synchronized audio-visual streams.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Structured Multimodal Prompt<br/>[Tsys; Tv; Ta; Tv_tag; Ta_tag]"] --> B["VA-Planner Autoregressive Reasoning<br/>Causal attention encodes visual-audio dependency"]
    B --> C["Dual Semantic Alignment Towers<br/>Learnable queries distillation + Timestamp RoPE"]
    C --> D["Relative Semantic RoPE (RS-RoPE)<br/>3D/1D asymmetric coordinate rescaling"]
    D --> E["Dual-Branch DiT Cascaded Cross-Attention<br/>Global text prior + Local blueprint guidance"]
    E --> F["High-Fidelity Synchronized Output<br/>24 FPS video + 44.1kHz audio"]
```

### Key Designs

**1. VA-Planner: Autoregressive Planning with Structured Multimodal Prompting**
Existing text-guided diffusion models lack long-horizon temporal reasoning capabilities to decompose compositional events into coordinated milestones. The VA-Planner leverages a trainable multimodal language model (initialized from Qwen3-8B) with a structured prompt layout:
$$T_{\text{user}} = [T_{\text{sys}};\; T_{v};\; T_{a};\; T^{tag}_{v};\; T^{tag}_{a}]$$
Here, $T^{tag}_{v} = \texttt{<|v\_start|>}; \texttt{<|img\_pad|>}\dots\texttt{<|img\_pad|>}; \texttt{<|v\_end|>}$ defines placeholders for $N$ keyframes (sampled at $\text{FPS}=6$, with $n_v$ spatial patch tokens per keyframe, totaling $L_v = N \times n_v$ visual tokens); $T^{tag}_{a} = \texttt{<|a\_start|>}; \texttt{<|aud\_pad|>}\dots\texttt{<|aud\_pad|>}; \texttt{<|a\_end|>}$ corresponds to $M$ 1-second audio chunks (with $n_a$ tokens per chunk, totaling $L_a = M \times n_a$ audio tokens). The MLLM employs multimodal RoPE to jointly handle text and audiovisual positions. Crucially, placing $T^{tag}_{v}$ before $T^{tag}_{a}$ exploits standard causal attention masking: visual hidden states $\bm{H}_v$ attend purely to the prompt context, while the subsequent audio hidden states $\bm{H}_a$ can directly attend to the preceding visual plan $\bm{H}_v$. This layout natively mirrors the physical causality of the real world where sounds emerge as consequences of visual actions.

**2. Dual Semantic Alignment Towers: Continuous Perceptual Alignment and Timestamp RoPE**
The hidden states from the MLLM reside in a linguistic feature space and suffer from unidirectional causality (the visual plan cannot attend forward to the audio plan). To address this, Baton incorporates dual semantic alignment towers with learnable queries $\bm{Q}_v \in \mathbb{R}^{L_v \times D}$ and $\bm{Q}_a \in \mathbb{R}^{L_a \times D}$, projecting hidden states into the continuous representation domains of frozen perceptual encoders (SigLip2 for video and WavTokenizer for audio):
$$\bm{H}^{sem}_{v} = \mathtt{SMLP}_{v}(\mathtt{CMAttn}_{a\rightarrow v}(\mathtt{CAttn}_{v}(\bm{Q}_{v},\bm{H}_{v}),\bm{H}_{a}))$$
$$\bm{H}^{sem}_{a} = \mathtt{SMLP}_{a}(\mathtt{CMAttn}_{v\rightarrow a}(\mathtt{CAttn}_{a}(\bm{Q}_{a},\bm{H}_{a}),\bm{H}_{v}))$$
Intra-modal cross-attention first extracts modality-specific details, followed by bidirectional cross-modal attention ($\mathtt{CMAttn}$) to exchange complementary cues. Because video keyframes ($\text{FPS}=6$, spatial tokens share a temporal slice) and audio tokens (dense sequence across time) have vastly different temporal densities, physical continuous timestamps are assigned to tokens:
$$\tau_{v}^{(i,j)} = \frac{i \cdot M}{N}, \quad \tau_{a}^{(m,j)} = m + \frac{j}{n_a}$$
Rotary position embeddings based on these continuous timestamps are applied to queries and keys during $\mathtt{CMAttn}$, ensuring that cross-modal token fusion respects physical temporal proximity on a continuous time axis.

**3. Relative Semantic RoPE: Bridging Asymmetric Spatio-Temporal Coordinate Grids**
During diffusion denoising, planned tokens must guide the DiT latents via cross-attention. However, video latents $\bm{z}_v$ compressed by a 3D VAE reside on a $(T_v^l, H_v^l, W_v^l)$ grid, whereas planned tokens $\bm{H}^{dit}_v$ occupy an $(N, h_s, w_s)$ semantic grid. These two representations differ in compression ratios across time, height, and width. Standard RoPE would assign disparate indices to identical physical coordinates, causing spatial-temporal dislocation, while omitting positional encoding degrades attention into orderless bag-of-words matching. RS-RoPE rescales discrete grid coordinates into a unified relative coordinate frame:
$$\bm{p}_{v}^{q} = (i_t,\; i_h,\; i_w), \quad \bm{p}_{v}^{k} = \left(j_t \cdot \frac{T_v^l}{N},\; j_h \cdot \frac{H_v^l}{h_s},\; j_w \cdot \frac{W_v^l}{w_s}\right)$$
Decomposed 3D RoPE is applied head-wise:
$$\mathtt{RoPE}_{3D}(\bm{h},\bm{p}) = [\mathtt{RoPE}(\bm{h}^{(t)}, p_t);\; \mathtt{RoPE}(\bm{h}^{(h)}, p_h);\; \mathtt{RoPE}(\bm{h}^{(w)}, p_w)]$$
For audio latents and audio planned tokens, 1D linear temporal rescaling is applied symmetrically. RS-RoPE injects a soft localized spatio-temporal prior into cross-attention, allowing diffusion latents to precisely query positionally corresponding semantic cues.

**4. Cascaded Cross-Attention Injection and Three-Stage Curriculum Training**
To combine coarse global context with fine-grained blueprints without signal dilution, Baton cascades attention layers within each DiT block: text cross-attention first establishes the global semantic prior, followed by visual/audio cross-attention ($\mathtt{VCAttn}/\mathtt{ACAttn}$) injecting localized planned blueprints. Furthermore, to eliminate exposure bias caused by noisy planner outputs during early training, Baton implements a three-stage curriculum:
- **Stage 1 (VA-Planner Pretraining)**: With frozen perceptual encoders, the MLLM and alignment towers are trained via L2 regression against ground-truth continuous features ($\mathcal{L}_{plan}$);
- **Stage 2 (DiT Adaptation)**: The DiT cross-attention layers are trained using ground-truth SigLip2 and WavTokenizer features under the Flow Matching objective to establish a clean semantic interface;
- **Stage 3 (Joint Fine-Tuning)**: The VA-Planner is frozen and connected to DiT, training the DiT on actual predicted planned tokens to robustly adapt to realistic prediction noise.

### A Worked Example
Consider synthesizing a complex scene: "A chef slices an onion rapidly on a wooden board, scrapes the pieces into a hot frying pan, accompanied by sharp chopping sounds followed by loud oil sizzling, then turns around to talk to an assistant."
1. **Planning**: VA-Planner processes the 10-second request ($N=60$ keyframes, $M=10$ audio chunks). For $t \in [0s, 4s]$, visual planned tokens encode high-frequency knife chopping motions on the board, while audio tokens encode sharp transient impact sounds; at $t \approx 5s$, visual tokens transition to hand-pan interaction, and audio tokens transition abruptly to continuous white-noise sizzling acoustics; for $t \in [6s, 10s]$, visual tokens plan the chef's head turn and facial expressions, while audio tokens synthesize speech phoneme trajectories.
2. **Denoising with RS-RoPE**: At denoising step $t$, a video latent query located at temporal coordinate $t=5s$ on the pan region receives continuous guidance from RS-RoPE, matching exclusively with the $t=5s$ planned keyframe tokens.
3. **Synchronized Co-evolution**: Because the audio and video diffusion branches are guided by mutually aligned blueprints, the onset of oil sizzling perfectly aligns with the exact video frame where the onion contacts the skillet, avoiding any delayed dubbing or physical hallucinations.

### Loss & Training
In Stage 1, the VA-Planner optimizes continuous MSE loss against ground-truth perceptual features:
$$\mathcal{L}_{plan} = \sum_{t=1}^{N}\sum_{i=1}^{n_{v}}\|\bm{H}^{sem}_{v,(t,i)}-\bm{F}^{gt}_{v,(t,i)}\|_{2}^{2} + \sum_{m=1}^{M}\sum_{j=1}^{n_{a}}\|\bm{H}^{sem}_{a,(m,j)}-\bm{F}^{gt}_{a,(m,j)}\|_{2}^{2}$$
In Stage 2 and Stage 3, the DiT velocity fields $\hat{\bm{v}}_\theta$ are trained using the flow matching objective:
$$\mathcal{L}_{FM} = \mathbb{E}_{\bm{z}_{0}^{v/a},\,\bm{z}_{1}^{v/a},\,t}\left[\|\hat{\bm{v}}_{\theta}^{v}(\bm{z}_{t}^{v},\bm{z}_{t}^{a},t,\bm{c},\bm{F}_{v})-(\bm{z}_{1}^{v}-\bm{z}_{0}^{v})\|_{2}^{2} + \|\hat{\bm{v}}_{\theta}^{a}(\bm{z}_{t}^{v},\bm{z}_{t}^{a},t,\bm{c},\bm{F}_{a})-(\bm{z}_{1}^{a}-\bm{z}_{0}^{a})\|_{2}^{2}\right]$$
The model is trained across 1.5 million curated video-audio pairs using bf16 precision and DeepSpeed Stage-3. The learning rate is maintained at $1\times 10^{-5}$ across all three stages, training for 10 epochs each.

## Key Experimental Results

### Main Results
Quantitative evaluations are conducted on Verse-Bench and Sem100 (a newly curated benchmark consisting of 100 complex, unseen 10-second scenarios requiring sequential causal reasoning). Metrics cover visual quality (AQ, IQ, DD, ID), audio quality (PQ, CU, M-WER), audio-visual synchronization (Sync-C, Sync-D, DeSync), and prompt following accuracy (P-Acc).

| Model | AQ↑ | IQ↑ | DD↑ | ID↑ | PQ↑ | CU↑ | M-WER↓ | Sync-C↑ | Sync-D↓ | DeSync↓ | P-Acc↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Ovi (2025) | 0.56/0.42 | 0.67/0.65 | 0.49/0.36 | 0.90/0.88 | 6.30/6.74 | 5.91/6.23 | 0.75/0.66 | 3.34/5.07 | 8.78/8.25 | 0.54/1.06 | 0.74/0.46 |
| JavisGPT (2025) | 0.34/0.28 | 0.45/0.38 | 0.30/0.32 | 0.32/0.45 | 5.37/5.12 | 4.77/5.06 | 4.76/3.96 | 0.65/0.69 | 11.27/12.34 | 1.16/1.18 | 0.43/0.25 |
| UniAVGen (2025) | 0.55/0.31 | 0.67/0.58 | 0.47/0.32 | 0.86/0.82 | 4.94/6.68 | 6.11/5.83 | 1.05/0.72 | 1.95/4.80 | 9.57/9.83 | 0.87/1.14 | 0.76/0.44 |
| LTX-2 (2026) | 0.53/0.48 | 0.66/0.65 | 0.71/0.38 | 0.92/0.91 | 6.54/7.14 | 6.01/6.91 | 0.64/0.58 | 3.77/6.26 | 8.16/7.72 | 0.27/0.97 | 0.85/0.62 |
| MOVA (2026) | 0.54/0.44 | 0.64/0.68 | 0.56/0.40 | 0.90/0.87 | 6.71/6.95 | 6.19/6.94 | 1.49/0.86 | 3.52/5.78 | 10.58/8.90 | 0.64/1.05 | 0.79/0.55 |
| **Baton (Ours)** | **0.58/0.54** | **0.68/0.73** | **0.64/0.48** | **0.93/0.94** | **6.79/7.53** | **6.24/7.16** | **0.18/0.14** | **4.26/8.14** | **7.68/6.85** | **0.57/0.68** | **0.88/0.82** |

*(Note: Data formatted as a/b indicates results on Verse-Bench / Sem100)*

### Ablation Study
Ablations on Sem100 analyze each component of the VA-Planner, alignment representations, positional encodings, and curriculum stages:

| Config | AQ↑ | PQ↑ | CU↑ | M-WER↓ | DeSync↓ | P-Acc↑ | Note |
|---|---|---|---|---|---|---|---|
| **Baton (Full model)** | **0.54** | **7.53** | **7.16** | **0.14** | **0.68** | **0.82** | Qwen3-8B + Dual Towers + RS-RoPE |
| w/o VA-Planner (Ovi baseline) | 0.44 | 6.88 | 6.45 | 0.62 | 0.98 | 0.51 | Baseline without planner; global text only |
| Only Planned Tokens | 0.53 | 7.38 | 7.04 | 0.17 | 0.73 | 0.78 | Omit global text embeddings |
| w/ Prompt Enhancement | 0.51 | 6.97 | 6.64 | 0.56 | 0.93 | 0.62 | Qwen3-235B rewritten text injected to DiT |
| w/ Frozen LLM | 0.52 | 7.27 | 6.68 | 0.48 | 0.86 | 0.67 | Frozen Qwen3-8B hidden states injected to DiT |
| w/o Alignment Tower | 0.48 | 6.92 | 6.53 | 0.45 | 0.78 | 0.69 | Remove dual towers; video plan blind to audio |
| w/o Timestamp RoPE in Tower | 0.42 | 6.57 | 6.24 | 0.68 | 1.05 | 0.44 | Remove continuous timestamp encoding in towers |
| Discrete (TA-Tok + WavTokenizer) | 0.47 | 7.16 | 6.85 | 0.32 | 0.81 | 0.68 | Discrete token target classification |
| Unified Tokens (JavisGPT-style) | 0.44 | 7.12 | 6.73 | 0.41 | 0.85 | 0.65 | Interleaved single-stream token sequence |
| w/o RS-RoPE | 0.40 | 6.42 | 6.15 | 0.65 | 1.08 | 0.46 | Cross-attention without spatial-temporal rescaling |
| Temporal RoPE only | 0.51 | 7.39 | 6.92 | 0.41 | 0.75 | 0.73 | 1D temporal scaling only; spatial mismatch ignored |
| Skip Stage-2 | 0.49 | 7.26 | 6.73 | 0.40 | 0.82 | 0.75 | Direct joint fine-tuning; misses clean interface |

### Key Findings
- **Dominance in Semantically Complex Scenarios**: While competing open-source models remain competitive on single-event prompts in Verse-Bench, Baton exhibits massive superiority on Sem100, outperforming LTX-2 by 32% in P-Acc (0.82 vs 0.62), 76% in M-WER (0.14 vs 0.58), and 30% in DeSync (0.68 vs 0.97). The substantial M-WER improvement validates that localized blueprints effectively resolve speaker assignment and dialogue sequencing.
- **Blueprint Guidance as the Primary Semantic Engine**: The "Only Planned Tokens" variant already scores 0.78 P-Acc, proving that keyframe-level blueprints drive semantic execution. Global text embeddings provide complementary macro-level stylistic priors, pushing P-Acc to 0.82.
- **Continuous vs Discrete Target Superiority**: Substituting continuous perceptual regression targets with discrete codebook tokens (TA-Tok + discrete WavTokenizer) drops P-Acc by 14% and doubles M-WER (0.32 vs 0.14), demonstrating that continuous representations preserve critical perceptual nuances needed for diffusion grounding.
- **Necessity of Full 3D Coordinate Rescaling**: Removing RS-RoPE precipitates a catastrophic collapse to 0.46 P-Acc (worse than the no-planner baseline), as cross-attention degrades into orderless matching. Applying temporal-only RoPE recovers performance partially (0.73 P-Acc) but still loses 9 percentage points due to unresolved spatial grid asymmetry.

## Highlights & Insights
- **Decoupled Planning and Synthesis Paradigm**: By offloading long-range causal reasoning to an MLLM, the diffusion transformer is freed from the burden of implicit planning, focusing entirely on high-frequency perceptual synthesis.
- **Causal Conditioning via Sequential Prompt Structuring**: Placing video placeholders ahead of audio placeholders in the autoregressive sequence leverages causal attention masking to enforce natural physical causality—sound naturally follows visual dynamics.
- **Analytic Asymmetric Coordinate Rescaling**: RS-RoPE provides an elegant, parameter-free geometric formulation to align heterogeneous 3D VAE latent grids with 2D/3D semantic planning grids.

## Limitations & Future Work
- **Inference Latency and Memory Footprint**: Introducing the Qwen3-8B planner increases per-GPU inference memory by 28% (from 53.6GB to 68.4GB on an 80GB GPU) and adds 10-15 seconds of planning overhead.
- **Fixed Generation Horizon and Scalability**: Blueprints are currently fixed to 10 seconds at $\text{FPS}=6$. Scaling to minute-long video generation will require hierarchical or sliding-window autoregressive planning to prevent memory exhaustion (as $\text{FPS}=12$ triggers OOM).
- **1D Audio Spatialization**: Audio planning is presently restricted to 1D temporal structures, leaving binaural audio, room acoustics, and 3D trajectory-aware sound rendering for future exploration.

## Related Work & Insights
- **vs Ovi / LTX-2 / MOVA**: While prior joint DiTs coordinate modalities via internal cross-attention layers, their conditioning remains confined to static, global text embeddings. Baton constructs explicit, pre-aligned temporal blueprints before denoising begins, preventing cross-modal adversarial drift.
- **vs JavisGPT**: JavisGPT forces video and audio into an interleaved single token sequence, creating an artificial bottleneck between structurally dissimilar modalities. Baton preserves modality-specific branches while coordinating them via dual alignment towers.
- **vs Commercial Models (Veo 3.1 / Seedance 2.0)**: While closed-source commercial models exhibit superior texture fidelity and audio aesthetics, Baton achieves competitive prompt-following accuracy in complex multi-event reasoning, proving the efficacy of explicit semantic planning.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering framework disentangling explicit semantic planning from joint video-audio diffusion synthesis, with novel RS-RoPE.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across standard and complex semantic benchmarks, detailed ablations, and commercial model comparisons.
- Writing Quality: ⭐⭐⭐⭐⭐ Exceptionally clear exposition, rigorous formulation, and compelling architectural diagrams.
- Value: ⭐⭐⭐⭐⭐ Provides a foundational blueprint for solving complex multimodal temporal reasoning in open-source generative media.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2026\] JoVA: Unified Multimodal Learning for Joint Video-Audio Generation and Editing](https://en.papernotes.org/ECCV2026/audio_speech/jova_unified_multimodal_learning_for_joint_video-audio_generation_and_editing/)
- [\[CVPR 2026\] Hear What You See: Video-to-Audio Generation with Diffusion Transformer and Semantic-Temporal Alignment-Ranked Direct Preference Optimization](../../CVPR2026/audio_speech/hear_what_you_see_video-to-audio_generation_with_diffusion_transformer_and_seman.md)
- [\[CVPR 2025\] VinTAGe: Joint Video and Text Conditioning for Holistic Audio Generation](../../CVPR2025/audio_speech/vintage_joint_video_and_text_conditioning_for_holistic_audio_generation.md)
- [\[AAAI 2026\] Diff-V2M: A Hierarchical Conditional Diffusion Model with Explicit Rhythmic Modeling for Video-to-Music Generation](../../AAAI2026/audio_speech/diff-v2m_a_hierarchical_conditional_diffusion_model_with_explicit_rhythmic_model.md)
- [\[CVPR 2026\] OmniSonic: Towards Universal and Holistic Audio Generation from Video and Text](../../CVPR2026/audio_speech/omnisonic_towards_universal_and_holistic_audio_generation_from_video_and_text.md)

</div>

<!-- RELATED:END -->
