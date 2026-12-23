---
title: >-
  [Paper Note] Memento: Reconstruct to Remember for Consistent Long Video Generation
description: >-
  [ICLR 2027][Video Generation][Long Video Generation] Memento pairs memory-based subject reconstruction with a dual-query disentangled memory bank and pronoun-free cinematic captions to achieve state-of-the-art cross-shot and inter-scene subject consistency in autoregressive long video generation.
tags:
  - ICLR 2027
  - Video Generation
  - Long Video Generation
  - Subject Consistency
  - Autoregressive Diffusion
date: 2026-12-19
content_hash: c46fcff7d7a1f1f3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/memento_reconstruct_to_remember_for_consistent_long_video_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/memento_reconstruct_to_remember_for_consistent_long_video_generation/) for clean math rendering, diagrams, and cross-venue search.

# Memento: Reconstruct to Remember for Consistent Long Video Generation

**Conference**: ICLR 2027  
**arXiv**: [2606.14667](https://arxiv.org/abs/2606.14667)  
**OpenReview**: [https://openreview.net/forum?id=rW0pCo2qvE](https://openreview.net/forum?id=rW0pCo2qvE)  
**Area**: Video Generation  
**Keywords**: long video generation, multi-shot storytelling, subject consistency, memory mechanism, autoregressive diffusion model  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/memento_reconstruct_to_remember_for_consistent_long_video_generation/](https://en.papernotes.org/ICLR2027/video_generation/memento_reconstruct_to_remember_for_consistent_long_video_generation/)  

## TL;DR
Memento introduces an auxiliary memory-based subject reconstruction objective alongside a dual-query disentangled memory bank and a pronoun-free subject-aware data curation pipeline, substantially improving cross-shot and inter-scene subject consistency on a Wan2.2 14B autoregressive backbone and scaling to 5-minute narrative videos.

## Background & Motivation
Recent diffusion and Diffusion Transformer (DiT) video models—including Wan, HunyuanVideo, CogVideoX, Sora 2, and Veo 3—synthesize short single-shot clips with high visual fidelity and natural motion, yet generating long-form, story-driven videos remains difficult. A narrative video requires recurring subjects to preserve their identity (face, clothing, body structure, and object appearance) across shots, viewpoints, large motions, and scene cuts. Existing multi-shot paradigms each hit a structural ceiling: storyboard-based pipelines (e.g., StoryDiffusion + Wan2.2-I2V) animate sparse keyframes independently, resulting in weakly coupled clips, rigid transitions, and detail drift; joint multi-shot generators (e.g., LCT, HoloCine) attend across multiple shots inside one diffusion pass, but remain bounded by context length and rapidly escalating attention cost; and memory-conditioned autoregressive approaches (e.g., StoryMem, OneStory) scale across shots with a compact memory bank, yet select historical frames via generic relevance, visual saliency, or short-term compression without explicit identity preservation.

Two deeper tensions explain why recurring subjects still dilute or vanish in autoregressive memory models. First, training solely for next-shot continuation rewards locally plausible visual continuity, allowing the model to exploit memory for rough scene layout while offering no guarantee that fine-grained subject identity cues remain intact across distant shots. Second, long-term identity preservation and next-shot continuation pull a fixed-size memory in opposite directions: identity grounding requires stable, long-range appearance cues that survive scene transitions, whereas next-shot synthesis leans heavily on recent spatial layouts, motion trajectories, and camera continuity. When both tasks share one entangled retrieval policy, visually salient recent context easily crowds out sparse identity-critical tokens.

This paper reframes long-term subject consistency as an explicit identity grounding problem: if a memory bank truly remembers a subject, the generator should be able to reconstruct that subject's appearance from memory and the global story caption alone. **Core idea: jointly train autoregressive next-shot video generation with an auxiliary memory-based text-and-memory-to-image (TM2I) subject reconstruction objective, while decoupling long-context subject retrieval from short-context visual retrieval via a dual-query memory bank supervised by pronoun-free cinematic annotations.**

## Method

### Overall Architecture
Given a global story caption $C_{\mathrm{story}}$ and a sequence of per-shot captions $\{C_{\mathrm{shot}}^{t}\}_{t=1}^{N}$, Memento autoregressively synthesizes a multi-shot video $V = \{S_1, \dots, S_N\}$. The first shot $S_1$ is generated via standard text-to-video (T2V) synthesis. For every subsequent shot $t \ge 2$, the model builds a candidate memory pool from the previous memory bank and the VAE latent features of the last generated shot, then retrieves complementary long-context identity tokens and short-context visual tokens through separate story- and shot-conditioned queries to form a fixed-length memory bank $M_t$. Within a shared DiT backbone using split self-attention over overlapping local groups (enabling reconstruction–memory and memory–target interactions without full global attention) and split cross-attention for global/local text injection, Memento performs next-shot video denoising—optionally conditioning on the last frame of $S_{t-1}$ within the same scene (TMI2V) or switching to pure text-and-memory generation across scene cuts (TM2V)—while jointly optimizing memory-based subject reconstruction during training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Cinematic Footage<br/>(30-65s Multi-Shot Sequences)"] --> B["Subject-Aware Data Curation Pipeline<br/>Qwen3-VL 3-Stage Pronoun-Free Captions + ByteTrack Targets"]
    B --> C["Inputs: Story Caption + Shot Caption<br/>Candidate Pool = Prev. Memory Bank + Last Shot VAE Latents"]
    C --> D["Dual-Path Disentangled Memory Bank<br/>Story Query Top-K (Identity) + Shot Query Top-K (Local Context)"]
    D --> E["Subject-Anchored Multi-Task Training<br/>Shared DiT (Split Self- & Cross-Attention)"]
    E -->|Primary Branch: Next-Shot Denoising| F["Generate Shot St<br/>Feed Into Next Candidate Pool"]
    E -->|Training Auxiliary Branch: TM2I Denoising| G["Reconstruct Target Subject Isub<br/>From Memory & Story Caption Only"]
```

### Key Designs

**1. Subject-Aware Data Curation Pipeline: Grounding Cross-Shot Supervision with Pronoun-Free Subject Inventories**

Conventional video captions rely on ambiguous pronouns and generic nouns such as "he", "she", or "the man", which break subject association across viewpoint changes and multi-character scenes and leave reconstruction supervision poorly specified. To eliminate this ambiguity, the authors slice full movies, documentaries, and animations into continuous 30–65 second multi-shot sequences (6–16 shots per sequence, each shot >5 seconds), apply quality filtering and subtitle cropping (using PaddleOCR), and run a three-stage annotation pipeline with Qwen3-VL-8B.

In Stage 1 (Story Captioning), Qwen3-VL-8B produces a global narrative caption and defines a shared inventory of recurring subjects with fixed, pronoun-free textual descriptions; in parallel, ByteTrack tracks the primary subject and selects the two frames where the subject occupies the largest visual area as high-clarity reconstruction targets. In Stages 2 and 3, Qwen3-VL-8B generates per-shot captions and reconstruction-target captions constrained to reuse the exact subject descriptions from Stage 1. The resulting corpus comprises 2,033 sequences, 20,227 clips (averaging 9.95 clips and 45.9 seconds per sequence), and 3,992 reconstruction captions, supplying clean subject-level alignment for both generation and reconstruction.

**2. Dual-Path Disentangled Memory Bank: Separating Long-Range Identity Retrieval from Short-Range Context Retrieval**

Maintaining a fixed-length memory bank is essential for open-ended autoregressive generation, so at step $t$ Memento concatenates the previous memory bank $M_{t-1}$ with pretrained VAE latent features of the most recent shot $\mathcal{E}(S_{t-1})$ to form a shared candidate pool $M_t^{\mathrm{cand}} = [M_{t-1}; \mathcal{E}(S_{t-1})]$. However, querying this pool with a single policy allows visually dominant recent frames to overwrite sparse identity cues from earlier shots.

Memento resolves this competition by introducing two learnable query sets: story queries $Q_{\mathrm{story}}$ conditioned on the global story caption via cross-attention, and shot queries $Q_{\mathrm{shot}}$ conditioned on the current shot caption. Each query set independently scores every candidate token in $M_t^{\mathrm{cand}}$ and selects its Top-$K$ tokens, which are concatenated to form the updated memory bank:

$$M_t = \left[\operatorname{TopK}\!\left(M_t^{\mathrm{cand}},\, s_{\mathrm{story}}\right)\;;\;\operatorname{TopK}\!\left(M_t^{\mathrm{cand}},\, s_{\mathrm{shot}}\right)\right]$$

Here $s_{\mathrm{story}}$ retrieves persistent subject appearance cues that stay valid across distant shots and scene transitions, while $s_{\mathrm{shot}}$ captures recent layout, lighting, and motion cues for smooth local continuation. Decoupling the two retrieval paths preserves constant memory complexity while preventing short-term context from suppressing long-term identity.

**3. Subject-Anchored Multi-Task Training: Enforcing Verifiable Identity Preservation via Visual-Prompt-Free Reconstruction**

Disentangled retrieval alone does not guarantee that the memory bank encodes recognizable subject details if training only rewards plausible next-shot continuation. Memento therefore pairs standard conditional video denoising $\mathcal{L}_{\mathrm{diff}}$ (predicting noise on noisy shot latent $S_t^\tau$ given $M_t$, $C_{\mathrm{story}}$, and $C_{\mathrm{shot}}^t$) with an auxiliary Text-and-Memory-to-Image (TM2I) subject reconstruction branch. Given a noisy target subject frame $I_{\mathrm{sub}}^\tau$, the same generator must denoise it using only the memory bank $M_t$ and the global story caption $C_{\mathrm{story}}$, with no direct visual prompt:

$$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{diff}} + \lambda\,\mathbb{E}\!\left[\,\bigl\|\epsilon - \epsilon_\theta\!\left(I_{\mathrm{sub}}^\tau, \tau, M_t, C_{\mathrm{story}}\right)\bigr\|^2\,\right]$$

Because the reconstruction branch cannot see the target image except through its noisy latent, minimizing this loss forces the memory bank to store and retrieve fine-grained identity attributes such as facial features, clothing, and body proportions. Sharing parameters across both tasks requires no extra training stages and incurs zero inference-time overhead, as the reconstruction branch is simply omitted at test time.

### Loss & Training
- **Backbone & Data**: Built on Wan2.2 14B and trained on 20K curated cinematic clips at $480 \times 832$ resolution.
- **Optimization**: AdamW optimizer with a base learning rate of $1 \times 10^{-5}$ across 16 NVIDIA H100 GPUs; reconstruction loss weight $\lambda = 0.5$. Both global story captions $C_{\mathrm{story}}$ and local shot captions $C_{\mathrm{shot}}$ are randomly dropped with 10% probability during training to support classifier-free guidance (CFG).
- **Inference Protocol**: Evaluated under the STBench autoregressive protocol with StoryMem's scene-transition policy—Shot 1 uses standard T2V; subsequent shots within the same scene use TMI2V (injecting the previous shot's last frame for pixel-level continuity); cross-scene shots switch to TM2V (relying on text prompts and $M_t$). Both generation and reconstruction use the UniPC sampler for 40 denoising steps with CFG scale 3.5 for global and local text conditions.

## Key Experimental Results

### Main Results
Memento is evaluated on STBench against representative methods from all three multi-shot paradigms—storyboard-based (StoryDiffusion + Wan2.2-I2V), memory-conditioned autoregressive (StoryMem), and joint multi-shot generation (HoloCine)—across aesthetic quality (LAION Aesthetic), story/shot semantic consistency (ViCLIP), background consistency (CLIP ViT-B/32), and three granularities of subject consistency (DINOv2 / ViCLIP):

| Method | Aesthetic | Semantic (Story) | Semantic (Shot) | Background Consistency | Subject (Inter-shot) | Subject (Intra-shot) | Subject (Inter-scene) |
|--------|-----------|------------------|-----------------|------------------------|----------------------|----------------------|-----------------------|
| StoryDiffusion + Wan2.2-I2V | **0.5310** | 0.2671 | 0.2689 | 0.9767 | 0.5525 | 0.8448 | 0.6732 |
| StoryMem | 0.4937 | 0.2793 | 0.2681 | 0.9732 | 0.6606 | 0.8146 | 0.6692 |
| HoloCine | 0.4568 | 0.2720 | 0.2854 | 0.9770 | 0.5791 | 0.8128 | 0.6594 |
| **Memento (Ours)** | 0.4977 | **0.3063** | **0.2893** | **0.9805** | **0.7338** | **0.8578** | **0.7268** |

In a pairwise user study (10 participants × 30 cases = 300 comparisons per baseline), Memento is consistently preferred across all criteria: win rates of **57.3%** vs. StoryMem and **69.0%** vs. HoloCine on cross-shot consistency; **60.3%** and **63.0%** on prompt following; and **45.3%** and **56.7%** on aesthetic quality (with substantial tie rates).

### Ablation Study
Cumulatively adding each proposed component on top of the autoregressive baseline isolates their individual effects:

| Config | Aesthetic | Semantic (Story) | Semantic (Shot) | Background Consistency | Subject (Inter-shot) | Subject (Intra-shot) | Subject (Inter-scene) |
|--------|-----------|------------------|-----------------|------------------------|----------------------|----------------------|-----------------------|
| Baseline | 0.4937 | 0.2793 | 0.2681 | 0.9744 | 0.6606 | 0.8146 | 0.6692 |
| + learnable query | 0.4975 | 0.2793 | 0.2622 | 0.9752 | 0.7227 | 0.7616 | 0.7177 |
| + recon. task | 0.4901 | 0.2799 | 0.2679 | 0.9723 | **0.7489** | 0.7243 | 0.7082 |
| **+ disentangled memory (Full)** | **0.4977** | **0.3063** | **0.2893** | **0.9805** | 0.7338 | **0.8578** | **0.7268** |

### Key Findings
- **Entangled memory exposes a clear local-vs-global trade-off**: Adding learnable queries and subject reconstruction drives inter-shot subject consistency from 0.6606 up to 0.7489, but intra-shot consistency drops from 0.8146 to 0.7243 and aesthetic quality dips to 0.4901. Forcing a single memory pool to serve both identity reconstruction and immediate continuation disrupts within-shot temporal stability.
- **Disentangled memory unlocks balanced global gains**: Separating story and shot retrieval slightly lowers adjacent inter-shot similarity to 0.7338 (as memory now retains cues for other recurring subjects beyond the immediate next shot), while boosting intra-shot consistency by +0.1335 to 0.8578 and pushing story semantics (0.3063), shot semantics (0.2893), background consistency (0.9805), and inter-scene subject consistency (0.7268) to their highest values.
- **Age-consistent identity and 5-minute scalability**: Qualitative demonstrations show that Memento preserves recognizable facial structure and hairstyle tendencies across age-progression narratives—indicating it separates persistent identity from temporal variation rather than copying a static frame—and scales autoregressively to 5-minute continuous multi-shot videos without architectural changes.

## Highlights & Insights
- **Turning memory retention into a verifiable objective**: Instead of hoping next-shot denoising implicitly preserves subject identity, Memento makes identity retention directly testable via visual-prompt-free TM2I reconstruction. Sharing the diffusion generator keeps the design clean and adds zero inference overhead.
- **Principled memory disentanglement over heuristic keyframe selection**: Conditioning separate learnable queries on global story captions versus local shot captions directly addresses the timescale mismatch between long-term identity grounding and short-term shot continuity, outperforming hand-crafted saliency or aesthetic filtering.
- **Pronoun-free subject inventories as a transferable data recipe**: Enforcing consistent, pronoun-free character labels across story, shot, and target captions removes coreference noise at minimal annotation cost. This pipeline transfers cleanly to multi-character comic synthesis, long-video editing, and embodied episodic memory modeling.

## Limitations & Future Work
- **Autoregressive error propagation**: As acknowledged by the authors, degraded shots written into the memory bank can compound errors across subsequent generations; robust memory quality filtering or self-correction mechanisms remain open directions.
- **Backbone-limited physical plausibility**: Physical realism is bounded by the underlying Wan2.2 backbone, which lacks explicit modeling of gravity, object permanence, and rigid-body dynamics.
- **Multi-character supervision and aesthetic trade-offs**: Tracking only the primary subject with ByteTrack and extracting two target frames per sequence may under-supervise secondary characters in crowded narratives. In addition, inference assumes well-structured pronoun-free captions, and frame-level aesthetic quality (0.4977) still trails keyframe-driven storyboard generation (0.5310 for StoryDiffusion + Wan2.2-I2V).

## Related Work & Insights
- **vs StoryMem**: StoryMem selects historical keyframes using semantic and aesthetic heuristics, which preserve early shots but drift over longer horizons; Memento replaces heuristic selection with dual-query retrieval and explicit reconstruction supervision, lifting inter-shot consistency from 0.6606 to 0.7338 and inter-scene consistency from 0.6692 to 0.7268.
- **vs HoloCine**: HoloCine attends jointly across shots within one diffusion context, giving solid within-scene coherence but hitting context limits and losing subject identity across scene cuts; Memento removes the context-length ceiling via fixed-length autoregressive memory and outperforms HoloCine on inter-scene subject consistency (0.7268 vs. 0.6594) and human preference (69.0% win rate).
- **vs StoryDiffusion + Wan2.2-I2V**: Storyboard animation achieves the top aesthetic score (0.5310) thanks to strong image keyframe generators, but weakly coupled I2V clips suffer poor inter-shot subject consistency (0.5525); Memento trades a small aesthetic gap for large gains across every semantic and subject-consistency metric.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Formulating long-term subject consistency as memory-based reconstruction paired with dual-query disentanglement is crisp, well-motivated, and tightly aligned with the core failure mode.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across automatic metrics, cumulative ablations, 300-pair human evaluation, and 5-minute/age-variation showcases, though sensitivity studies on $\lambda$, Top-$K$, and multi-character scenes are missing.
- Writing Quality: ⭐⭐⭐⭐☆ Clear narrative structure and thorough appendix documentation of dataset statistics and evaluation metrics, though architectural details on split attention and the scoring function $\mathcal{S}$ are relatively brief.
- Value: ⭐⭐⭐⭐☆ Zero-overhead auxiliary reconstruction training and pronoun-free multi-shot data curation are immediately reusable across long-form video and world-model pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] StreamingT2V: Consistent, Dynamic, and Extendable Long Video Generation from Text](../../CVPR2025/video_generation/streamingt2v_consistent_dynamic_and_extendable_long_video_generation_from_text.md)
- [\[ICML 2026\] Enhancing Train-Free Infinite-Frame Generation for Consistent Long Videos](../../ICML2026/video_generation/enhancing_train-free_infinite-frame_generation_for_consistent_long_videos.md)
- [\[ICLR 2027\] Orbia: Do Generated Videos Form a Consistent 3D World?](orbia_do_generated_videos_form_a_consistent_3d_world.md)
- [\[ICLR 2027\] Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation](geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c.md)
- [\[ICLR 2027\] MoviEdit: Long-form Multi-Shot Video Editing Made Easy](moviedit_long-form_multi-shot_video_editing_made_easy.md)

</div>

<!-- RELATED:END -->
