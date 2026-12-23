---
title: >-
  [Paper Note] MTEdit: Packed Trajectories Beat Rollouts for Multi-Turn Image Editing
description: >-
  [ICLR 2027][Image Generation][Multi-Turn Image Editing] Introduces a packed trajectory canvas pipeline to build the 500K-trajectory MTEdit dataset and MTEdit-Bench, enabling Qwen-Image-MTEdit to lead open-source models with strong resistance to visual drift.
tags:
  - ICLR 2027
  - Image Generation
  - Multi-Turn Image Editing
  - Packed Trajectory Canvas
  - Visual Quality Drift
date: 2026-12-19
content_hash: 3a688b67243dcfb3
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/mtedit_packed_trajectories_beat_rollouts_for_multi-turn_image_editing/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/mtedit_packed_trajectories_beat_rollouts_for_multi-turn_image_editing/) for clean math rendering, diagrams, and cross-venue search.

# MTEdit: Packed Trajectories Beat Rollouts for Multi-Turn Image Editing

**Conference**: ICLR 2027  
**arXiv**: [2610.23751](https://arxiv.org/abs/2610.23751)  
**OpenReview**: [https://openreview.net/forum?id=qd37WgGvOq](https://openreview.net/forum?id=qd37WgGvOq)  
**Area**: Image Generation  
**Keywords**: Multi-Turn Image Editing, Packed Trajectory Canvas, Visual Quality Drift, Context-Aware Editing, Multi-Turn Benchmark  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/mtedit_packed_trajectories_beat_rollouts_for_multi-turn_image_editing/](https://en.papernotes.org/ICLR2027/image_generation/mtedit_packed_trajectories_beat_rollouts_for_multi-turn_image_editing/)  

## TL;DR
This paper introduces a packed trajectory canvas (PTC) data synthesis pipeline that jointly generates multiple editing states in one pass, producing the 500K-trajectory MTEdit dataset (up to 8 turns), MTEdit-Bench, and Qwen-Image-MTEdit, which achieves the best performance among evaluated open-source multi-turn image editing models.

## Background & Motivation
Multi-turn image editing modifies an image through a sequence of natural language instructions, aligning more closely with real-world iterative creation than single-turn editing. Existing settings fall into two categories: step-wise editing, where each turn conditions only on the previous output image and the current prompt, and context-aware editing, where the model must exploit earlier prompts and historical images (covering persistent constraints, textual references, and short incremental instructions). While frontier closed-source editors (such as GPT Image 2 and Nano Banana 2) and open-source models (such as Qwen-Image-Edit and FLUX.2) excel at single-turn edits, large-scale, high-quality training data and long-horizon benchmarks for multi-turn editing remain scarce.

The standard way to synthesize multi-turn editing data is sequential rollout with a strong closed-source editor, feeding each turn's output back as the next turn's input. This creates a fundamental tension: repeated re-encoding and redrawing accumulate subtle artifacts and texture degradation, causing noticeable visual-quality drift and subject distortion beyond four turns. Existing datasets are also short (typically at most 3 turns in MagicBrush and ImgEdit), small in scale, or restricted to only one of the two editing regimes, while existing benchmarks rarely go beyond three turns or explicitly measure visual-quality drift.

This paper shifts the synthesis paradigm from sequential rollout to joint spatial generation, asking a frontier image editor to render multiple consecutive editing states of the same source image simultaneously as a $2 \times 2$ grid on a single high-resolution canvas. **Core idea: generate multi-turn editing states jointly within a unified visual context via a packed trajectory canvas (PTC) to suppress visual-quality drift at the data source, paired with the MTEdit dataset, MTEdit-Bench, and Qwen-Image-MTEdit.**

## Method

### Overall Architecture
The work follows a three-stage arc: drift-resistant multi-turn data construction, comprehensive multi-turn benchmarking, and trajectory-level model fine-tuning. In the data pipeline, high-resolution, high-aesthetic seed images are curated and passed to a vision-language model (VLM) that plans four cumulative edits and synthesizes a PTC prompt; a closed-source image editor renders a single 4K $2 \times 2$ packed trajectory canvas in one pass. Gemini 3.1 Pro then filters out failed canvases with cross-panel interference and recovers turn-level user prompts from the source image and retained canvas, after which the panels are split and pixel-aligned via SIFT matching and warping (with 8-turn trajectories formed by feeding the Turn-4 panel back as a new source image). On the modeling side, Qwen-Image-Edit-Causal is adapted with block causal attention and 3D interleaved RoPE and fine-tuned on MTEdit via teacher forcing to obtain Qwen-Image-MTEdit.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Public Image Pools<br/>LAION / Open Images / DenseFusion"] --> B["Seed Image Curation<br/>Short side >= 1024 & Aesthetic >= 8"]
    B --> C["Packed Trajectory Canvas Generation<br/>VLM Planning -> 1-Pass 4K 2x2 Canvas"]
    C --> D["PTC to Multi-Turn Conversion<br/>Filter -> Recover Prompts -> Split + SIFT Warp"]
    D -->|Turn-4 panel as new source| C
    D --> E["MTEdit Dataset<br/>500K Trajectories / 2.69M Edit Pairs"]
    E --> F["Qwen-Image-MTEdit<br/>Block Causal Attn + 3D Interleaved RoPE"]
    F --> G["MTEdit-Bench Evaluation<br/>IF / CC / DRS + Failure Propagation"]
```

### Key Designs

**1. Packed Trajectory Canvas Generation: Replacing Sequential Rollout with Unified Visual Context**

To counter the speckling, texture degradation, and content drift that emerge after four turns of sequential rollout, the pipeline generates four cumulative editing states in a single 4K square canvas arranged in a fixed $2 \times 2$ order (top-left to bottom-right for Turns 1–4). Seed images are first curated from LAION, Open Images, and DenseFusion with a shorter side of at least 1024 pixels and a Gemini 3.1 Pro aesthetic score of at least 8 out of 10. A VLM then designs four coherent, progressive edits tailored to the target task (step-wise, persistent-constraint, textual-reference, or short-instruction) and writes a detailed PTC prompt, which is passed together with the source image to GPT Image 2 or Nano Banana 2 to render the entire canvas in one pass.

Because all four panels are denoised jointly in a shared visual context, unedited regions, lighting, and subject identity anchor one another across turns instead of degrading through repeated autoregressive resampling. Each panel retains roughly 2K resolution, providing crisp supervision; preliminary tests showed that denser $3 \times 3$ layouts substantially raise generation difficulty and harm both per-panel quality and cross-turn consistency, making $2 \times 2$ the default choice. Longer sequences such as 8-turn trajectories are constructed by taking the Turn-4 output as the new source image for a second PTC pass.

**2. PTC to Multi-Turn Conversion: Filtering, Joint Prompt Recovery, and Pixel-Level Alignment**

Splitting a generated PTC and reusing the planning prompt directly risks two failure modes: occasional cross-panel visual interference, and mismatches or sub-pixel shifts between the intended plan and the rendered panels. The conversion stage therefore runs four steps: Gemini 3.1 Pro first discards failed canvases exhibiting cross-panel leakage; next, given the source image and each retained canvas, Gemini 3.1 Pro compares adjacent states in sequence and recovers all four turn-level user prompts in a single call (naturally producing pronouns for textual-reference turns or concise phrases like "A little brighter" for short-instruction turns); the canvas is then split into four target images; finally, SIFT feature matching and image warping align each edit pair at the pixel level.

Recovering all four instructions in a single VLM call lowers API cost compared with per-panel querying while keeping prompts grounded strictly in visible changes without repeating prior edits. The resulting MTEdit dataset contains 500K trajectories and 2.69M edit pairs (4–8 turns, averaging 5.38 turns) spanning 5 coarse and 23 leaf edit categories, split into 56% step-wise and 44% context-aware trajectories (25% textual-reference, 12% short-instruction, and 7% persistent-constraint).

**3. MTEdit-Bench & Failure-Propagation Protocol: Jointly Measuring Long-Chain Fidelity and Visual Drift**

Because prior benchmarks typically stop around three turns and omit visual-quality drift, MTEdit-Bench evaluates 100 manually crafted 8-turn step-wise trajectories alongside three context-aware sub-benches (persistent-constraint, textual-reference, and short-instruction), each with 50 4-turn trajectories. Using Qwen 3.5 Plus as the VLM judge, the benchmark scores Instruction Following ($\mathrm{IF}$) and Content Consistency ($\mathrm{CC}$) on a 0–10 scale, providing the full image-text history in context-aware tasks to compute $\mathrm{IF}^{\ast}$ and $\mathrm{CC}^{\ast}$.

To reflect the causal dependency of multi-turn editing, MTEdit-Bench enforces failure propagation: once either $\mathrm{IF}$ or $\mathrm{CC}$ drops below 6 at any turn, both scores are set to 0 for all subsequent turns. To track visual-quality degradation independently, the benchmark introduces the Drift Robustness Score ($\mathrm{DRS}$, range 0–5), defined as the average of two drift-sensitive no-reference quality metrics, VisualQuality-R1 and RALI:

$$\mathrm{DRS} = \frac{\mathrm{VisualQuality\text{-}R1} + \mathrm{RALI}}{2}$$

Unlike $\mathrm{IF}$ and $\mathrm{CC}$, $\mathrm{DRS}$ is never zeroed after a failure so that quality decay remains observable across all turns. Human evaluation confirms strong ranking alignment across all four sub-benches, with Spearman's $\rho$ ranging from 0.82 to 0.92 (reaching 0.92 for step-wise $\mathrm{DRS}$ and textual-reference $\mathrm{IF}^{\ast}$).

**4. Qwen-Image-MTEdit: Block Causal Attention and 3D Interleaved RoPE for Multi-Turn Modeling**

To validate MTEdit for training and equip a single-turn editor with native multi-turn context handling, the authors modify Qwen-Image-Edit-Causal in two ways. First, block causal attention allows each turn to attend to all prior image states and text instructions while masking future turns, preventing leakage, enabling parallel teacher-forcing loss computation across all turns in one forward pass, and supporting KV-cache reuse at inference time. Second, replacing the original 3D RoPE with 3D interleaved RoPE organizes tokens along the temporal editing order `[Image] - [Text] - [Image] - ...`, helping the model separate turn states, align each instruction with its corresponding image, and generalize to longer editing chains.

### Loss & Training
Qwen-Image-MTEdit is obtained by supervised fine-tuning of Qwen-Image-Edit-Causal on MTEdit using a teacher-forcing strategy that trains multiple turns of a trajectory jointly rather than via sequential rollout. Optimization uses AdamW with a fixed learning rate of $5 \times 10^{-5}$, weight decay $10^{-2}$, and $(\beta_1, \beta_2) = (0.9, 0.999)$, trained for 20,000 steps on 32 H100 GPUs with a per-GPU batch size of 1 in bfloat16 mixed precision.

## Key Experimental Results

### Main Results
On the 8-turn step-wise sub-bench of MTEdit-Bench, Qwen-Image-MTEdit outperforms all evaluated open-source models across turns and achieves the highest $\mathrm{DRS}$ among all models (including closed-source systems) from Turn 4 through Turn 8 (selected turns from Table 2):

| Model | Type | Turn 1 (IF / CC / DRS) | Turn 4 (IF / CC / DRS) | Turn 8 (IF / CC / DRS) |
|-------|------|------------------------|------------------------|------------------------|
| Nano Banana Pro | Closed | 9.75 / 9.79 / 4.17 | 9.53 / 9.06 / 4.19 | 8.83 / 7.51 / 4.05 |
| Nano Banana 2 | Closed | 9.65 / 9.58 / 4.19 | 9.31 / 8.53 / 4.20 | 7.99 / 6.80 / 4.20 |
| GPT Image 2 | Closed | 9.02 / 8.72 / 4.22 | 8.62 / 7.82 / 4.20 | 7.11 / 5.81 / 4.17 |
| Qwen-Image-Edit-2511 | Open | 9.30 / 9.43 / 4.12 | 8.31 / 7.51 / 4.16 | 6.87 / 5.56 / 4.05 |
| FLUX.2-klein-9B | Open | 9.09 / 9.19 / 4.15 | 8.06 / 7.53 / 4.20 | 6.07 / 5.43 / 4.12 |
| Qwen-Image-Edit-Causal (Base) | Open | 8.89 / 9.21 / 4.18 | 7.75 / 6.38 / 4.17 | 3.17 / 2.41 / 4.06 |
| **Qwen-Image-MTEdit (Ours)** | **Open** | **9.74 / 9.54 / 4.23** | **9.35 / 8.82 / 4.33** | **7.45 / 6.42 / 4.33** |

Across the three 4-turn context-aware sub-benches (Appendix Tables 5–7), Qwen-Image-MTEdit also leads all open-source models at Turn 4 and rivals closed-source editors: persistent-constraint reaches 8.20 / 8.32 / 4.27 in $\mathrm{IF}^{\ast}/\mathrm{CC}^{\ast}/\mathrm{DRS}$ (next-best open-source SenseNova-U1: 5.82 / 5.68 / 3.96); textual-reference reaches 8.24 / 8.12 / 4.17 (SenseNova-U1: 6.94 / 6.92 / 3.82); and short-instruction reaches 7.48 / 8.12 / 4.25 (SenseNova-U1: 6.50 / 6.52 / 3.89).

### Ablation Study
Under matched budgets—using Nano Banana 2 to synthesize 10,000 8-turn step-wise trajectories from identical source images and prompts, and fine-tuning Qwen-Image-Edit-Causal for 5,000 steps with identical hyperparameters—PTC data clearly outperforms sequential rollout data (Table 3):

| Data Construction | Turn 1 (IF / CC / DRS) | Turn 4 (IF / CC / DRS) | Turn 6 (IF / CC / DRS) | Turn 8 (IF / CC / DRS) |
|-------------------|------------------------|------------------------|------------------------|------------------------|
| **PTC Generation (Ours)** | 9.64 / **9.61** / 4.17 | **8.67 / 7.67 / 4.22** | **7.63 / 6.47 / 4.21** | **5.06 / 4.44 / 4.22** |
| Sequential Rollout | **9.66** / 9.50 / **4.19** | 7.95 / 7.58 / 4.19 | 4.21 / 6.16 / 4.03 | 4.26 / 3.84 / 3.96 |

Directly measuring synthetic data quality on 5,000 8-turn cases (Appendix Table 4) further shows that sequential rollout degrades steadily from Turn 1 to Turn 8 in $\mathrm{DRS}$ (Seedream 5.0 Lite 4.30→3.51, Nano Banana 2 4.32→3.70, GPT Image 2 4.28→3.83), whereas PTC stays flat between 4.27 and 4.30 across all eight turns.

### Key Findings
- **Data synthesis quality directly governs long-horizon robustness**: Under controlled budgets, PTC-trained models beat rollout-trained models in $\mathrm{IF}$ from Turn 2 onward, in $\mathrm{CC}$ at every turn, and by +0.26 $\mathrm{DRS}$ at Turn 8 (4.22 vs. 3.96), with visibly cleaner fine textures.
- **Massive gains over the base model on long chains**: Fine-tuning on MTEdit lifts Qwen-Image-Edit-Causal at Turn 8 from 3.17 / 2.41 to 7.45 / 6.42 in $\mathrm{IF}/\mathrm{CC}$ while keeping $\mathrm{DRS}$ at 4.33, demonstrating that clean multi-turn supervision mitigates error accumulation.
- **Persistent constraints remain challenging**: Even for Qwen-Image-MTEdit, $\mathrm{IF}^{\ast}$ on the persistent-constraint sub-bench drops from 9.70 at Turn 1 to 8.20 at Turn 4, indicating room for stronger long-range constraint enforcement.

## Highlights & Insights
- **Turning temporal drift into joint spatial generation**: Packing four editing turns into a single $2 \times 2$ canvas simultaneously eliminates multi-step resampling drift and cuts expensive image-model API calls by a factor of four.
- **Render-first, prompt-recovery-second loop**: Recovering turn-level user prompts from the source image and the actual rendered PTC in one VLM call prevents instruction-image mismatch and naturally produces realistic pronouns and terse follow-up phrasing.
- **Transferable synthesis recipe**: The PTC strategy of trading spatial canvas layout for temporal consistency can transfer directly to multi-step video keyframe editing, iterative UI state synthesis, and progressive 3D multi-view editing where rollout drift is a bottleneck.

## Limitations & Future Work
- **Dependence on frontier closed-source models**: Both PTC rendering (GPT Image 2 / Nano Banana 2) and filtering/prompt recovery (Gemini 3.1 Pro) rely on proprietary APIs, tying data production cost and licensing boundaries to closed providers.
- **Cross-panel interference and ultra-long horizons**: Panels can occasionally bleed into one another, requiring VLM filtering; moreover, each PTC covers four turns, so chaining many passes for much longer sequences (e.g., 24 turns) may still reintroduce visual drift.
- **Lightweight modeling extensions**: Qwen-Image-MTEdit focuses on SFT to verify dataset utility; combining MTEdit with context-aware RL post-training or explicit memory compression could further narrow the gap to top closed-source models on 8-turn instruction following.

## Related Work & Insights
- **vs Pico-Banana-400K**: Pico-Banana-400K uses sequential rollout with Nano Banana to build 77K step-wise trajectories (up to 6 turns), accumulating visual drift and omitting context-aware tasks; MTEdit replaces rollout with PTC to scale to 500K trajectories (up to 8 turns) across both regimes with far better quality stability.
- **vs ImgEdit / MagicBrush**: ImgEdit explores context-aware editing but caps trajectories at 3 turns and lacks step-wise data, while MagicBrush relies on human annotation for only 3K 3-turn samples; MTEdit provides an automated, large-scale corpus covering both settings plus a drift-aware benchmark.
- **vs VINCIE**: VINCIE harvests interleaved sequences from videos for in-context editing, but natural video transitions cover only a narrow slice of user editing intents; MTEdit explicitly plans trajectories across 23 diverse edit categories.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Recasting sequential multi-turn data rollout as single-pass spatial canvas generation is a clean, well-motivated solution to visual drift.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 15 closed- and open-source models across four sub-benches, backed by a tightly controlled PTC-vs-rollout ablation and human-alignment study.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation, thorough pipeline and protocol specification, and full system prompts released in the appendix.
- Value: ⭐⭐⭐⭐⭐ Delivers a 500K long-horizon multi-turn dataset, a drift-aware benchmark, and a practical synthesis paradigm with immediate utility for multi-turn image editing.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Edit-R2: Context-Aware Reinforcement Learning for Multi-Turn Image Editing](../../NeurIPS2026/image_generation/edit-r2_context-aware_reinforcement_learning_for_multi-turn_image_editing.md)
- [\[ICCV 2025\] Multi-turn Consistent Image Editing](../../ICCV2025/image_generation/multi-turn_consistent_image_editing.md)
- [\[CVPR 2026\] FreqEdit: Preserving High-Frequency Features for Robust Multi-Turn Image Editing](../../CVPR2026/image_generation/freqedit_preserving_high-frequency_features_for_robust_multi-turn_image_editing.md)
- [\[ICLR 2027\] VibeEdit: Image Editing with Canvas Instructions](vibeedit_image_editing_with_canvas_instructions.md)
- [\[ICLR 2026\] EdiVal-Agent: An Object-Centric Framework for Automated, Fine-Grained Evaluation of Multi-Turn Editing](../../ICLR2026/image_generation/edival-agent_an_object-centric_framework_for_automated_fine-grained_evaluation_o.md)

</div>

<!-- RELATED:END -->
