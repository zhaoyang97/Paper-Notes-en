---
title: >-
  [Paper Note] A Unified Reasoning Framework for World Knowledge-Aligned Image Generation and Editing
description: >-
  [ICLR 2027][Image Generation][Unified Reasoning] UniReason unifies text-to-image generation and image editing via world knowledge-enhanced textual reasoning and editing-like visual refinement, achieving 0.78 on WISE, 68.23 on KrisBench, and 70.06 on UniREditBench.
tags:
  - ICLR 2027
  - Image Generation
  - Unified Multimodal Models
  - Image Editing
  - World Knowledge Reasoning
date: 2026-12-19
content_hash: 830e916f9598e8c0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/a_unified_reasoning_framework_for_world_knowledge-aligned_image_generation_and_e/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/a_unified_reasoning_framework_for_world_knowledge-aligned_image_generation_and_e/) for clean math rendering, diagrams, and cross-venue search.

# A Unified Reasoning Framework for World Knowledge-Aligned Image Generation and Editing

**Conference**: ICLR 2027  
**arXiv**: [2602.02437](https://arxiv.org/abs/2602.02437)  
**OpenReview**: [https://openreview.net/forum?id=IlAkJHa45w](https://openreview.net/forum?id=IlAkJHa45w)  
**Code**: [https://github.com/AlenjandroWang/UniReason](https://github.com/AlenjandroWang/UniReason)  
**Area**: Image Generation  
**Keywords**: Unified Multimodal Models, Image Generation, Image Editing, World Knowledge Reasoning, Visual Refinement  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/a_unified_reasoning_framework_for_world_knowledge-aligned_image_generation_and_e/](https://en.papernotes.org/ICLR2027/image_generation/a_unified_reasoning_framework_for_world_knowledge-aligned_image_generation_and_e/)  

## TL;DR
This paper introduces UniReason, a unified multimodal reasoning framework that jointly trains text-to-image generation and image editing through pre-synthesis world knowledge textual reasoning and post-synthesis editing-like visual refinement, setting new open-source records on WISE (0.78), KrisBench (68.23), and UniREditBench (70.06) while preserving top general synthesis performance.

## Background & Motivation
Unified multimodal models integrate visual perception and image synthesis within a single backbone, offering a promising path toward complex text-to-image (T2I) generation and image editing. Yet real-world synthesis prompts frequently go beyond explicit pixel-level instructions, demanding implicit world knowledge such as cultural commonsense, physical laws, and spatial-temporal logic. Recent works attempt to inject reasoning via pre-generation chain-of-thought (CoT) prompt expansion (e.g., GoT, MindOmni, T2I-R1) or interleaved "reason-generate-reflect" loops (e.g., IRG, UniCoT) that inspect an initial draft and revise it.

Despite steady progress, existing approaches face two structural bottlenecks. First, their textual reasoning mostly amounts to surface-level semantic reorganization—expanding prompts into finer object descriptions or spatial layouts—without inferring unstated world knowledge that must be deduced rather than parsed. Second, prior frameworks treat T2I generation and image editing as isolated tasks, leaving their natural synergy untapped. Post-generation critique and visual correction in interleaved reasoning is structurally identical to instruction-guided image editing; decoupling the two tasks causes redundant learning and leaves visual refinement without strong controllable editing capability.

This paper bridges both gaps by harmonizing generation and editing inside one interleaved reasoning loop that mirrors human conceptual planning followed by targeted revision. **Core idea: jointly train text-to-image generation and image editing in a shared unified multimodal architecture, pairing pre-synthesis world knowledge-enhanced textual reasoning with post-synthesis editing-like visual refinement, supported by ~300k domain-grounded reasoning and agent-curated refinement samples under a two-stage SFT recipe.**

## Method

### Overall Architecture
UniReason builds on BAGEL, a Mixture-of-Transformers (MoT) unified foundation model equipped with a SigLIP 2 ViT encoder for multimodal understanding (autoregressive next-token prediction) and a generation expert that synthesizes images via rectified flow in a VAE latent space. Given either a T2I prompt or an image editing request, the model runs two coupled phases: it first infers implicit world knowledge in text to guide an initial visual draft, then inspects the draft alongside prior reasoning to verbalize discrepancies and apply an editing-like visual refinement pass.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["User Instruction (T2I / Editing)"] --> B["World Knowledge-Enhanced Textual Reasoning<br/>Infer cultural, scientific, spatial-temporal & logical knowledge"]
    B --> C["Initial Visual Draft<br/>Latent rectified-flow synthesis"]
    C --> D["Editing-Like Visual Refinement<br/>Reflect on draft + prior reasoning, apply targeted edits"]
    D --> E["Refined Final Image"]
```

### Key Designs

**1. Unified Interleaved Reasoning Paradigm: Exploiting the Isomorphism Between Refinement and Editing**

Previous interleaved reasoning pipelines are typically engineered for T2I alone, separating post-generation visual correction from general image editing and thus limiting fine-grained controllability. UniReason formulates both T2I generation and image editing as a single iterative interleaved process, where the unified model $\mathcal{F}$ predicts the next reasoning trace and image conditioned on multimodal context $C$ and all prior iterations:

$$(I^{k+1}, T^{k+1}) = \mathcal{F}(I^{\le k}, T^{\le k}, C)$$

In practice, the framework sets $k=1$ (one initial synthesis turn followed by one reflection-and-refinement turn). Because each refinement step takes a draft image plus textual critique to produce a corrected image, it is formally equivalent to an image editing operation. Jointly learning T2I and editing within this shared loop allows strong editing precision to directly elevate post-generation refinement, while world knowledge reasoning transfers seamlessly to knowledge-intensive editing.

**2. World Knowledge-Enhanced Textual Reasoning: Pre-Synthesis Inference Across Five Knowledge Domains**

To move beyond surface prompt rewriting, UniReason equips the initial synthesis phase with explicit textual CoT traces that infer implicit world knowledge across five structured categories: Cultural Commonsense (historical events, iconic figures, customs, idioms), Natural Science (physics, biology, medicine, chemistry), Spatial Reasoning (relative positions, orientations, camera viewpoints), Temporal Reasoning (event sequences, state transitions, causal chronology), and Logical Reasoning (maze solving, constraint satisfaction).

For T2I data construction, the authors manually curate Wikipedia-grounded seed prompts with explicit category definitions, prompt Gemini-2.5 Pro to expand them and author textual CoT traces, render paired images with Qwen-Image, and filter out hallucinations using Gemini-2.5 Pro across three criteria (instruction alignment, visual fidelity, and reasoning correctness), yielding 150k verified single-turn T2I samples. For image editing, triplets from UniREdit-Data-100K are similarly augmented with Gemini-2.5 Pro reasoning traces and filtered to produce 100k knowledge-grounded editing samples.

**3. Fine-Grained Editing-Like Visual Refinement: Four-Step Agent Pipeline for Reflection Supervision**

Even with accurate conceptual planning, initial drafts frequently suffer from local artifacts, attribute mismatches, or missing details. UniReason therefore re-evaluates the draft image conditioned on the prior reasoning trace, articulates concrete defects, and generates a polished image in an editing-like pass. To ensure that refinement supervision provides genuine net gains rather than noisy re-generations, the authors build a four-stage agent pipeline: (i) the base model acts as an initial generator producing drafts and reasoning from ShareGPT-4o-Image long captions, Midjourney short prompts (T2I), and UniREdit-Data-100K pairs (editing); (ii) a verifier (Gemini-2.5 Pro) diagnoses mismatches across five dimensions—object presence, attribute accuracy, style consistency, realism, and aesthetic quality—and emits actionable edit directives; (iii) a refinement teacher (Qwen-Image-Edit) executes the feedback to produce an improved image; and (iv) a comparative judge (Gemini-2.5 Pro) retains a sample only if the refined image measurably outperforms the draft and faithfully follows the critique. This yields 36k T2I and 10k editing refinement trajectories.

### Loss & Training
UniReason is trained with a two-stage supervised fine-tuning (SFT) recipe that decouples foundational visual synthesis from interleaved reasoning:

- **Stage 1 (Foundational Generation Strengthening)**: The understanding branch is frozen while only the generation branch is trained on ~7M T2I samples and 500k editing samples aggregated from open-source corpora (BLIP-3o, ShareGPT-4o-Image, Echo-4o-Image, OpenGPT4o-Image, Nano-banana-consist, Pico-banana) without textual reasoning. Training runs for 30,000 iterations using Adam with a cosine schedule (3,000 warmup steps, learning rate from $5\times 10^{-5}$ to $1\times 10^{-5}$).
- **Stage 2 (Interleaved Reasoning Tuning)**: All parameters are unfrozen to jointly train both branches on the ~300k curated reasoning corpus (150k T2I single-turn reasoning, 100k editing reasoning, 36k T2I refinement, and 10k editing refinement). Single-turn samples supervise both textual CoT and synthesized images; refinement samples supervise only the textual reflection and refined image while leaving the initial reasoning and draft unsupervised. The joint objective balances next-token prediction loss and latent flow-matching loss:

$$\mathcal{L} = \lambda_{\text{text}}\mathcal{L}_{\text{text}} + \lambda_{\text{img}}\mathcal{L}_{\text{img}}$$

with $\lambda_{\text{text}}=2$, $\lambda_{\text{img}}=1$, a packed sequence length of 50k tokens, and 10,000 iterations (1,000 warmup steps, learning rate from $2\times 10^{-5}$ to $1\times 10^{-6}$).

## Key Experimental Results

### Main Results
On world knowledge-intensive benchmarks, UniReason achieves the highest overall scores among open-source unified multimodal models across both T2I generation (WISE) and image editing (KrisBench, UniREditBench), matching or surpassing leading closed-source systems on several metrics (Tables 1–2):

| Benchmark & Task | Metric | UniReason (Ours) | Best Open-Source Baseline | Closed-Source Reference |
|------------------|--------|------------------|---------------------------|-------------------------|
| WISE (Knowledge T2I) | Overall | **0.78** | 0.77 (IRG†) / 0.75 (UniCoT†) | 0.80 (GPT-4o) / 0.78 (Seedream 4.0) |
| KrisBench (Knowledge Editing) | Overall | **68.23** | 68.00 (UniCoT†) / 61.85 (LightFusion-World) | 80.09 (GPT-4o) / 62.41 (Gemini 2.0) |
| UniREditBench (Knowledge Editing) | Overall | **70.06** | 56.52 (Qwen-Image-Edit) / 50.96 (BAGEL*) | 73.39 (GPT-4o) / 55.77 (Seedream 4.0) |

On general generation and editing benchmarks, UniReason retains strong foundational capabilities without trade-offs, leading GenEval overall and outperforming all open-source reasoning-enabled unified models across all four suites (Table 3):

| Benchmark & Task | UniReason (Ours) | BAGEL | Qwen-Image / Edit | GPT-4o | Seedream 4.0 |
|------------------|------------------|-------|-------------------|--------|--------------|
| GenEval (General T2I) | **0.90** | 0.88 | 0.87 | 0.84 | 0.84 |
| DPGBench (Long-Prompt T2I) | **86.21** | 85.07 | 88.32 | 85.15 | 88.25 |
| ImgEdit (General Editing) | **4.06** | 3.20 | 4.27 | 4.20 | 4.18 |
| GEdit-EN (General Editing) | **6.94** | 6.52 | 7.56 | 7.53 | 7.68 |

### Ablation Study
Starting from the BAGEL base model, incrementally adding two-stage training, pre-synthesis textual reasoning, and post-synthesis visual refinement yields consistent monotonic gains across all three knowledge-intensive benchmarks (Table 4):

| Config | WISE | KrisBench | UniREditBench | Note |
|--------|------|-----------|---------------|------|
| Base Model (BAGEL) | 0.52 | 56.21 | 50.96 | original base checkpoint |
| + Two-Stage Training | 0.58 (+0.06) | 61.53 (+5.32) | 63.37 (+12.41) | direct synthesis without explicit reasoning |
| + Reasoning | 0.73 (+0.21) | 64.12 (+7.91) | 67.30 (+16.34) | adds pre-synthesis world knowledge CoT |
| + Refinement | **0.78 (+0.26)** | **68.23 (+12.02)** | **70.06 (+19.10)** | adds post-synthesis reflection & editing-like refinement |

### Key Findings
- **Complementary strengths of pre-synthesis reasoning and post-synthesis refinement**: Textual world knowledge reasoning drives the largest single jump on WISE (+0.15, from 0.58 to 0.73), with standout scores in Cultural (0.80), Physics (0.83), and Chemistry (0.81). Visual refinement adds a crucial +4.11 points on KrisBench (64.12 to 68.23), showing that localized self-correction is vital for complex editing instructions.
- **Editing proficiency directly governs refinement effectiveness**: By taking Stage-1 checkpoints with different ImgEdit scores and applying identical Stage-2 tuning, the authors observe that refinement gains on WISE, KrisBench, and UniREditBench grow monotonically with ImgEdit performance (Fig. 3). This empirically validates the core claim that editing capability underpins reasoning-guided refinement.
- **Strong general synthesis without external LLM rewriting**: Reaching 0.90 on GenEval (including 0.88 on Position and 0.82 on Attribution) confirms that spatial and compositional planning is internalized within the unified model rather than offloaded to an external prompt rewriter.

## Highlights & Insights
- **Formalizing visual refinement as image editing and proving the coupling empirically**: Rather than treating post-generation reflection as an ad hoc multi-turn trick, UniReason leverages its structural equivalence to image editing and verifies via controlled checkpoint ablations that stronger editing directly unlocks larger refinement gains.
- **Closed-loop agent curation with selective loss masking**: The four-step agent pipeline (generate, 5-axis verify, teacher edit, pairwise judge) guarantees that every refinement trajectory represents a verified improvement, while masking out loss on the initial draft prevents the model from overfitting to flawed intermediate generations.
- **Transferable paradigm**: Pairing explicit domain-knowledge planning with an isomorphic editing-based self-reflection loop can be naturally extended to video synthesis (correcting physical or temporal inconsistencies across frames) and 3D asset generation (localized multi-view geometry and texture repair).

## Limitations & Future Work
- **Heavy reliance on proprietary teachers for data curation**: CoT generation, three-dimensional filtering, five-axis verification, and final pairwise judging all rely on Gemini-2.5 Pro, while rendering and refinement rely on the Qwen-Image family. This raises data creation cost and bounds knowledge coverage by the teacher models.
- **Fixed single-turn refinement ($k=1$) and unreported inference latency**: The current system only executes one refinement round; neither multi-round scaling ($k>1$) nor the wall-clock latency overhead of generating CoT traces plus two rectified-flow image passes is analyzed.
- **Remaining headroom on temporal and procedural reasoning**: UniReason still trails some peers on WISE-Time (0.68 vs. IRG† 0.72 and UniCoT† 0.70) and KrisBench Extract/Procedural (56.89 vs. UniCoT† 63.68). Incorporating verifiable visual reward RL (e.g., GRPO) or adaptive multi-turn refinement could further close these gaps.

## Related Work & Insights
- **vs GoT / MindOmni / T2I-R1**: These "reason-then-generate" systems expand prompts into descriptions or spatial coordinates before synthesis but lack visual feedback to catch and fix output errors; UniReason both deepens pre-synthesis reasoning into implicit world knowledge and closes the loop with post-synthesis visual refinement.
- **vs IRG / UniCoT**: Both also adopt interleaved "reason-generate-reflect" loops, yet IRG focuses primarily on T2I without joint editing synergy and UniCoT emphasizes semantic reorganization. By jointly training T2I and editing with teacher-edited refinement data, UniReason surpasses both on WISE (0.78 vs. 0.77/0.75) and KrisBench (68.23 vs. 68.00) while posting a large lead on UniREditBench.
- **vs BAGEL (base backbone)**: While BAGEL establishes the unified MoT backbone, its native reasoning variant lags substantially on knowledge-intensive tasks (WISE 0.70, KrisBench 60.18, UniREditBench 50.96); UniReason's two-stage SFT and dual-paradigm data unlock much stronger cross-task reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐ Turning the structural isomorphism between visual refinement and image editing into a unified training paradigm with world knowledge CoT is clear and well-motivated.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 7 knowledge-intensive and general benchmarks, backed by clean ablations and the editing-refinement correlation study (adding latency and multi-turn $k$ ablations would make it even stronger).
- Writing Quality: ⭐⭐⭐⭐ Well-structured and easy to follow, with transparent data construction and training details.
- Value: ⭐⭐⭐⭐ Open-source code and weights provide a practical, reproducible blueprint for building world knowledge-aligned unified generation and editing models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] UniBioTransfer: A Unified Framework for Multiple Biometrics Transfer](unibiotransfer_a_unified_framework_for_multiple_biometrics_transfer.md)
- [\[ICLR 2027\] VibeEdit: Image Editing with Canvas Instructions](vibeedit_image_editing_with_canvas_instructions.md)
- [\[CVPR 2026\] UniVerse: Empower Unified Generation with Reasoning and Knowledge](../../CVPR2026/image_generation/universe_empower_unified_generation_with_reasoning_and_knowledge.md)
- [\[ICLR 2026\] ChronoEdit: Towards Temporal Reasoning for In-Context Image Editing and World Simulation](../../ICLR2026/image_generation/chronoedit_towards_temporal_reasoning_for_in-context_image_editing_and_world_sim.md)
- [\[ICCV 2025\] A Unified Framework for Motion Reasoning and Generation in Human Interaction](../../ICCV2025/image_generation/a_unified_framework_for_motion_reasoning_and_generation_in_human_interaction.md)

</div>

<!-- RELATED:END -->
