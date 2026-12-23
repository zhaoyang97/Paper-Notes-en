---
title: >-
  [Paper Note] VibeEdit: Image Editing with Canvas Instructions
description: >-
  [ICLR 2027][Image Generation][Canvas Instructions] VibeEdit introduces on-image canvas instructions with layer-decoupled conditioning, region-weighted SFT, and rubric-guided diffusion RL, reaching 79.9% VLM rubric score and 32.8 dB outside-region PSNR without external text prompts.
tags:
  - ICLR 2027
  - Image Generation
  - Image Editing
  - Canvas Instructions
  - Layer-Decoupled Conditioning
  - Diffusion RL
date: 2026-12-19
content_hash: 9a1febbd00153acc
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/vibeedit_image_editing_with_canvas_instructions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/vibeedit_image_editing_with_canvas_instructions/) for clean math rendering, diagrams, and cross-venue search.

# VibeEdit: Image Editing with Canvas Instructions

**Conference**: ICLR 2027  
**arXiv**: [2610.12229](https://arxiv.org/abs/2610.12229)  
**OpenReview**: [https://openreview.net/forum?id=mqfod2aQXG](https://openreview.net/forum?id=mqfod2aQXG)  
**Paper**: [Project Page](https://zhaojingjing713.github.io/VibeEdit/)  
**Area**: Image Generation  
**Keywords**: Image Editing, Canvas Instructions, Layer-Decoupled Conditioning, Diffusion RL, Multi-Instance Grounding  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/vibeedit_image_editing_with_canvas_instructions/](https://en.papernotes.org/ICLR2027/image_generation/vibeedit_image_editing_with_canvas_instructions/)  

## TL;DR
VibeEdit introduces a canvas-instruction interface that overlays spatial marks and optional short notes directly onto an image, adapting Qwen-Image-Edit with layer-decoupled conditioning, region-weighted SFT, and rubric-guided diffusion RL to achieve a 79.9% VLM rubric score and 32.8 dB outside-region PSNR on a 419-case multi-object benchmark without any separate text prompt.

## Background & Motivation
In instruction-based local image editing (such as InstructPix2Pix, Qwen-Image-Edit, FLUX.2, and FireRed-Image-Edit), users must specify both what to change and where to apply it. Describing the requested modification is usually straightforward, yet identifying a specific target instance becomes tedious when multiple visually similar objects appear in the same scene (for example, a row of identical chairs or several mugs). Existing interactive editors such as DragGAN, MagicQuill, and FineEdit introduce points, bounding boxes, or scribbles for spatial localization, but most still rely on a separate external text prompt or restricted brush modes to convey open-vocabulary semantics.

Unifying spatial marks and short notes directly on the image creates two concrete technical tensions. First, the editor must interpret the annotations in the full visual context of the scene while ensuring that none of the drawn marks leak into the output or corrupt the underlying pixels: feeding the composited annotated image alone into the generative pathway pollutes the clean source reference, whereas relying solely on vision-language tokens sacrifices fine-grained spatial alignment. Second, because most pixels remain unchanged in localized edits, a spatially uniform training loss dilutes supervision on small edit regions and mark removal, and supervised fine-tuning alone struggles to jointly satisfy target accuracy, natural local blending, and strict preservation of unedited areas.

This paper brings both spatial grounding and semantic intent onto the canvas itself across five editing operations, redesigning data synthesis, conditioning, and post-training around that interface. **Core idea: synthesize a 1.55M-pair corpus with online randomized canvas rendering, adapt Qwen-Image-Edit with layer-decoupled conditioning (a VLM encoding the composited image while the VAE separately encodes the clean source and a neutral-gray annotation layer), and train via dilated region-weighted SFT followed by DiffusionNFT reinforcement learning guided by three-group binary rubrics and an outside-region PSNR penalty.**

## Method

### Overall Architecture
Given a clean source image $I$ and a canvas instruction $C$, VibeEdit generates an edited image $\hat{I}=f_\theta(I,C)$ with no separate text prompt. The pipeline consists of offline edit-pair synthesis with online canvas rendering, layer-decoupled conditioning, region-weighted supervised fine-tuning, and rubric-guided diffusion RL. During training, spatial marks and short notes are rendered onto the source image to form the composited image $A=I\oplus C$ and onto a neutral gray canvas to form $\bar{C}$. A frozen Qwen2.5-VL encoder extracts scene-grounded semantic tokens from $A$, while the frozen VAE separately encodes $I$ and $\bar{C}$ to supply an uncorrupted source reference and an explicit annotation layout to a DiT equipped with rank-128 LoRA adapters. The model is first trained with a dilated region-weighted flow-matching loss and then refined using DiffusionNFT on high-variance conditions scored by a VLM rubric judge plus an outside-region PSNR penalty.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["Source Image I + Edit Record<br/>Masks & Structured Fields"] --> D1["Canvas Instruction & Online Rendering<br/>Bidirectional Sampling → Composite A & Gray Layer"]
    D1 --> D2["Layer-Decoupled Conditioning<br/>VLM on A + Separate VAE on I & Annotation Layer"]
    D2 --> D3["Region-Weighted Supervised Fine-Tuning<br/>Dilated-Mask Flow Matching + DiT LoRA"]
    D3 --> D4["Rubric-Guided Diffusion RL<br/>High-Variance Selection + Rubric/PSNR Reward + DiffusionNFT"]
    D4 --> OUT["Clean Edited Image<br/>No Residual Marks"]
```

### Key Designs

**1. Canvas Instruction & Online Rendering: Unifying five edit operations with a 1.55M decoupled corpus**

To eliminate external text prompts, VibeEdit defines a compact on-canvas grammar covering addition, removal, attribute modification, object replacement, and object movement. Addition, attribute modification, and replacement pair a loose circle around the target region with a nearby short note (`add {object}`, `change {attribute} to {value}`, `replace to {description}`). Removal combines a circled scribble with `remove it`, while movement uses a red source circle, a green destination circle, and a directed arrow with no text.

Rather than baking fixed annotations into training images, the authors construct 1,554,062 offline source-target pairs storing clean images, object masks, and structured edit metadata. Florence-2 proposes open-vocabulary object boxes, GPT-5.6-sol selects clean, separable objects and writes synthesis prompts, and SAM 3 extracts object masks. Task-specific generators then synthesize targets—ObjectClear removes objects (and reversing the pair yields addition), Qwen-Image-Edit performs attribute modification and movement, and FLUX.1 Fill executes replacement within an expanded mask—followed by GPT-5.6-sol quality filtering. At training time, the data loader samples valid editing directions bidirectionally and renders annotations online with randomized circle margins (0.25–0.45x equivalent radius), stroke widths, opacities (0.82–1.0), shapes, and handwriting/print typefaces, exposing the model to diverse user-like marks for the same underlying edit.

**2. Layer-Decoupled Conditioning: Interpreting annotations in context while keeping a clean source reference**

Canvas instructions must guide localized generation without appearing in the output. Feeding only the clean source $I$ into the VAE forces the DiT to rely entirely on semantic VLM tokens for localization, causing severe spatial drift; conversely, encoding the composited image $A$ through the VAE overlays stroke pixels onto the source texture, making clean mark removal and background fidelity difficult.

VibeEdit decouples semantic interpretation from generative conditioning inside Qwen-Image-Edit. The frozen Qwen2.5-VL encoder processes the composited image $A$ to produce semantic tokens $h$ that link each mark and note to its visual referent. In parallel, the instruction $C$ is rasterized onto an RGB $(128,128,128)$ neutral-gray background to obtain $\bar{C}$, and the frozen VAE encodes $I$ and $\bar{C}$ separately into source tokens $z_I$ and canvas tokens $z_C$. The DiT attends over noisy target tokens (at timestep $t$), clean source tokens $z_I$ (at timestep $0$), canvas layout tokens $z_C$ (at timestep $0$), and semantic tokens $h$, training rank-128 LoRA adapters only on DiT attention projections and modulation layers (707.8M trainable parameters).

**3. Region-Weighted Supervised Fine-Tuning: Focusing flow-matching supervision on edit boundaries and mark erasure**

In localized image editing, most target pixels are identical to the source image, so a spatially uniform flow-matching velocity loss lets unchanged background pixels dominate gradients and weakens both edit execution and annotation erasure.

VibeEdit builds a binary supervision mask by taking the union of the edited object mask (source and destination masks combined for movement) and the rendered stroke/text alpha mask, then dilating it by 50 pixels before downsampling to latent resolution to obtain $\widetilde{M}$. Dilation is essential because hand-drawn circles only approximate object boundaries, edit side effects such as shadows spill outside tight masks, and VAE downsampling introduces boundary misalignment. The training objective keeps unit weight across the full image and amplifies the dilated edit-and-annotation region by $\lambda=1.5$:

$$\mathcal{L}_{\mathrm{SFT}}=\mathbb{E}_{t,\epsilon}\left[\left\|\sqrt{\mathbf{1}+\lambda\widetilde{M}}\odot\left(v_{\theta}(z_{t};h,z_{I},z_{C},t)-v^{*}\right)\right\|_{2}^{2}\right]$$

This mask is used solely to weight the training loss and is never required at inference time.

**4. Rubric-Guided Diffusion RL: Aligning completion, local quality, and preservation via high-variance DiffusionNFT**

Residual noise in synthetic SFT pairs still leaves the base model prone to occasional instance confusion, local artifacts, or unintended background shifts. VibeEdit applies DiffusionNFT for forward-process online RL without storing full denoising trajectories. To build the RL pool, the SFT model generates offline rollouts per candidate condition and scores them; within each edit type, the authors retain the 704 conditions with the highest rollout reward standard deviation $\sigma(c)$ (3,520 conditions total), prioritizing informative within-condition contrast over uniformly low-scoring hard cases.

A fixed VLM judge (GPT-5.4-mini during RL training, GPT-5.6-sol for benchmark evaluation) inspects the source image, edited output, and aligned before/after edit-region crops (both source and destination crops for movement) to answer binary rubric questions grouped into Edit Success, Outside Preservation, and Local Edit Quality. Because binary VLM decisions can miss subtle global color or texture drift outside the edit box, the paper adds a low-level pixel preservation penalty ($\gamma_{\mathrm{p}}=0.3$, $\tau_{\mathrm{p}}=25\text{ dB}$):

$$R_{k}^{\mathrm{rub}}=\frac{1}{|\mathcal{Q}|}\sum_{j\in\mathcal{Q}}q_{k,j},\qquad R_{k}=R_{k}^{\mathrm{rub}}-\gamma_{\mathrm{p}}\mathbf{1}[\operatorname{PSNR}_{\mathrm{out}}<\tau_{\mathrm{p}}]$$

Rewards are centered across the $K$ rollouts of each condition, normalized by the online per-operation reward standard deviation $s_\tau$ across workers, and clipped into $[0,1]$ weights $\rho_k$ that balance the implicit positive and negative self-normalized reconstruction branches of DiffusionNFT.

### Loss & Training
- **SFT Stage**: Initialized from Qwen-Image-Edit with frozen VAE, Qwen2.5-VL, and DiT backbone; rank-128 LoRA on DiT attention projections and modulation layers trained for 12,000 steps at aspect-ratio buckets around $1024^2$ pixels, global batch size 128, 500-step warmup, and constant learning rate $5\times 10^{-5}$ on 32 NVIDIA A100 GPUs.
- **RL Stage**: Starts from the 12,000-step SFT checkpoint with a fresh rank-128 LoRA adapter (softly updating $\pi_{\mathrm{old}}$ while keeping $v_{\mathrm{ref}}$ fixed) trained for 220 steps at $512^2$ resolution with the same learning rate. Each condition draws $K=12$ rollouts (8 denoising steps, CFG=1), using DiffusionNFT hyperparameters $a_{\max}=5$, $\beta=1$, $\eta=10^{-4}$, and $\delta=10^{-4}$.
- **Inference**: Evaluated at $H\times W \approx 1024^2$ with one output per case; the SFT base model uses 30 denoising steps with CFG=4, whereas the RL-refined VibeEdit runs in 16 steps with CFG=1.

## Key Experimental Results

### Main Results
Evaluation uses an independently constructed, human-curated 419-case VibeEdit Benchmark (96 addition, 80 removal, 83 attribute modification, 78 replacement, 82 movement) emphasizing scenes with multiple visually similar objects. A fixed GPT-5.6-sol judge computes per-type pass rates averaged equally across the five operations as the overall VLM rubric score (V, %), alongside source-output PSNR outside a padded edit region (P, dB). Visual-only baselines receive the annotated image $A$; text-instructed baselines receive the clean source $I$ plus a detailed human-written text prompt (21.3 words on average); VibeEdit takes $(I, C)$ with no separate text prompt.

| Method | Input Setting | Add (V / P) | Remove (V / P) | Attribute (V / P) | Replace (V / P) | Move (V / P) | Overall (V / P) |
|--------|---------------|-------------|----------------|-------------------|-----------------|--------------|-----------------|
| Qwen-Image-Edit-2511 | Visual-only ($A$) | 17.7 / 17.0 | 22.1 / 14.3 | 28.1 / 17.4 | 21.1 / 16.5 | 10.0 / 16.1 | 19.8 / 16.3 |
| JoyAI-Image-Edit | Visual-only ($A$) | 69.1 / 23.9 | 38.1 / 27.8 | 49.9 / 24.1 | 63.0 / 26.0 | 12.0 / 20.9 | 46.4 / 24.5 |
| GPT-Image-1 | Visual-only ($A$) | 50.0 / 14.4 | 52.8 / 12.9 | 43.7 / 13.1 | 50.6 / 13.2 | 16.3 / 13.1 | 42.7 / 13.4 |
| Qwen-Image-Edit-2511 | Text-instructed | 63.7 / 18.9 | 71.8 / 19.7 | 54.7 / 19.9 | 67.8 / 20.0 | 54.4 / 18.9 | 62.5 / 19.4 |
| FLUX.2-klein-9B | Text-instructed | 57.3 / 25.0 | 70.8 / 23.5 | 57.4 / 24.1 | 59.8 / 24.4 | 32.4 / 26.0 | 55.5 / 24.6 |
| JoyAI-Image-Edit | Text-instructed | 66.0 / 21.9 | 72.3 / 23.3 | 61.5 / 26.2 | 72.9 / 24.7 | 54.6 / 20.8 | 65.4 / 23.3 |
| FireRed-Image-Edit-1.0 | Text-instructed | 69.9 / 23.4 | 69.8 / 22.8 | 65.4 / 26.4 | 78.9 / 25.8 | 53.0 / 21.8 | 67.4 / 24.0 |
| VibeEdit-base (SFT only) | Canvas $(I,C)$ | 67.6 / 32.7 | 73.3 / 27.5 | 66.0 / 22.1 | 72.9 / 31.5 | 59.1 / 20.7 | 67.8 / 27.0 |
| **VibeEdit (SFT + RL)** | **Canvas $(I,C)$** | **80.3 / 34.7** | **85.4 / 35.8** | **77.4 / 31.2** | **79.9 / 34.9** | **76.4 / 27.1** | **79.9 / 32.8** |

### Ablation Study

| Ablation Axis | Config | VLM Rubric (%) | Outside PSNR (dB) | Note |
|---------------|--------|----------------|-------------------|------|
| VAE Input (VLM fixed to $A$) | Source $I$ only | 24.7 | 21.3 | Semantic tokens alone lose spatial grounding |
| VAE Input (VLM fixed to $A$) | Composite $A$ | 58.6 | 24.2 | Rendered marks corrupt source reference |
| VAE Input (VLM fixed to $A$) | $I$ + gray layer $\bar{C}$ | **67.8** | **27.0** | Layer decoupling boosts both accuracy and fidelity |
| SFT Weighting | None / no dilation | 66.2 | – | Uniform flow-matching baseline |
| SFT Weighting | Weighted, no dilation | 64.2 | – | Tight masks miss rough strokes & boundary effects |
| SFT Weighting | Weighted + 50px dilation | **67.8** | – | Full region-weighted SFT (+1.6 points) |
| RL Reward Groups | Edit Success only | 69.2 | 28.6 | Weak local quality and background preservation |
| RL Reward Groups | Edit Success + Local Quality | 72.4 | 28.0 | Higher rubric score but -0.6 dB PSNR |
| RL Reward Groups | Edit Success + Preservation | 74.9 | 29.4 | Improves both metrics jointly |
| RL Reward Groups | All three rubric groups | **79.9** | **32.8** | Complementary gains across all criteria |

### Key Findings
- **Layer decoupling and rubric RL drive the largest gains**: Switching VAE conditioning from $I$ alone to decoupled $(I, \bar{C})$ raises the base rubric score by 43.1 points (24.7 to 67.8) and PSNR by 5.7 dB. Running just 220 steps of DiffusionNFT on 3,520 high-variance conditions adds another +12.1 rubric points (67.8 to 79.9) and +5.8 dB PSNR (27.0 to 32.8 dB), while halving inference steps from 30 (CFG=4) to 16 (CFG=1).
- **Mask dilation and balanced rewards are both critical**: Region weighting without dilation actually hurts performance (66.2 to 64.2) because approximate hand-drawn circles and VAE downsampling require a 50-pixel buffer; in RL, adding local quality alone degrades outside-region PSNR (28.6 to 28.0 dB), confirming that all three rubric dimensions are needed together.
- **Joint training, font diversity, and explicit removal cues provide consistent improvements**: Five-task joint SFT (67.8) outperforms single-task models on addition, attribute modification, and movement; multi-font rendering lifts human preference Elo on 200 user-handwritten comparisons from 1382.9 to 1617.1; adding `remove it` beside a circled scribble raises removal rubric score from 55.4 to 81.4 (and PSNR from 27.6 to 36.1 dB).
- **Strong stroke-color robustness and high human-judge agreement**: Although trained only with red primary strokes, switching to blue, yellow, or random stroke colors at test time shifts the rubric score by at most 0.6 points and PSNR by at most 0.2 dB. On 100 random outputs (947 binary questions), GPT-5.6-sol closely matches majority-vote humans (77.0% vs. 76.6% pass rate, 93.0% accuracy, 95.5% F1, Cohen's $\kappa=0.805$).
- **LoRA placement matters**: Adapting DiT Attention + Modulation (707.8M params) achieves 67.8 / 27.0 dB, beating Attention-only (64.1 / 26.6 dB), whereas also adapting MLP layers (943.7M params) drops performance to 60.3 / 22.7 dB.

## Highlights & Insights
- **Clean "merge for semantics, split for pixels" conditioning**: The VLM needs the composited image $A$ to understand which object a mark refers to, while the VAE needs separate clean $I$ and neutral-gray $\bar{C}$ layers to keep unedited pixels intact. This pattern transfers directly to any visual-overlay generation task such as UI screenshot editing, medical image annotation editing, or video scribble editing.
- **Decoupling offline edit pairs from online annotation rendering**: Storing 1.55M clean pairs with masks and structured descriptions lets the loader dynamically flip edit directions and randomize strokes and fonts at training time, effectively multiplying supervision while preventing overfitting to one annotation style.
- **Variance-based RL condition selection targets group-relative optimization**: Selecting RL prompts by rollout reward standard deviation (79.9 vs. 76.6 for low-variance) avoids wasting updates on uniformly failing or trivially solved examples and is readily reusable for DiffusionNFT or GRPO post-training.
- **Hybrid VLM rubric + PSNR penalty reward**: Combining fine-grained binary VLM criteria with a 25 dB pixel-level preservation threshold and per-task online standard deviation normalization neatly addresses VLM blindness to subtle global pixel drift and cross-task reward scale differences.

## Limitations & Future Work
- **Requires separated source and annotation layers at inference**: VibeEdit assumes the editing UI provides both the clean source image $I$ and the separate annotation layer $C$ to rasterize $\bar{C}$; if a user only has a flattened annotated screenshot $A$, performance degrades toward the composite-VAE ablation (58.6 vs. 67.8).
- **Scoped to five single-turn local operations**: The current canvas grammar covers single-object addition, removal, attribute modification, replacement, and rigid movement, leaving out global style transfer, multi-object coordinated edits, non-rigid deformation, and multi-turn iterative canvas editing.
- **Heavy reliance on proprietary models for data, rewards, and evaluation**: Object selection, quality filtering, RL scoring (GPT-5.4-mini), and benchmark judging (GPT-5.6-sol) depend on closed frontier models alongside multiple external generators, raising reproduction cost; moreover, the 419-case main benchmark renders marks from human masks rather than evaluating raw freehand user drawings across all baselines.
- **Future directions**: Adding an annotation-layer separation front end for flattened screenshots, extending the grammar to multi-object and non-rigid edits, and replacing closed VLM judges with open-weight evaluators are natural next steps.

## Related Work & Insights
- **vs Qwen-Image-Edit / FireRed-Image-Edit (text-instructed editors)**: Text-only editors rely on verbose referring expressions to disambiguate similar objects; VibeEdit grounds edits directly on the canvas and surpasses the strongest text-instructed baseline FireRed (79.9 vs. 67.4 rubric score, 32.8 vs. 24.0 dB PSNR) without any external text prompt.
- **vs MagicQuill / FineEdit / Inter-Edit (interactive spatial-control editors)**: Prior interactive systems mostly use boxes or scribbles strictly for localization while keeping open-vocabulary instructions in a separate text box or fixed brush modes; VibeEdit places both geometric marks and open-vocabulary handwritten/printed notes directly on the canvas across five operations.
- **vs Flow-GRPO / DanceGRPO (trajectory-based diffusion RL)**: Standard diffusion RL stores full denoising trajectories for reverse-process policy updates at high memory cost; VibeEdit adapts DiffusionNFT's forward-process weighted reconstruction with RubricRL-style three-group binary rubrics and a PSNR penalty, achieving large gains in 220 steps while cutting inference steps in half.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Unifies spatial marks and on-image short notes into a clean canvas-instruction paradigm, pairing VLM/VAE layer decoupling with variance-selected rubric RL.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong dual-paradigm comparison against 7 baselines plus thorough ablations on VAE inputs, mask dilation, RL selection, reward composition, LoRA modules, color/font robustness, and human-judge agreement, with only limited end-to-end freehand benchmark coverage.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, self-contained method presentation, and comprehensive appendices detailing grammar, statistics, and rubric prompts.
- Value: ⭐⭐⭐⭐⭐ Provides a practical blueprint for point-and-annotate multimodal image editing whose layer-decoupled conditioning and hybrid rubric RL transfer broadly to visual editing systems.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] A Unified Reasoning Framework for World Knowledge-Aligned Image Generation and Editing](a_unified_reasoning_framework_for_world_knowledge-aligned_image_generation_and_e.md)
- [\[NeurIPS 2025\] SAO-Instruct: Free-form Audio Editing using Natural Language Instructions](../../NeurIPS2025/image_generation/sao-instruct_free-form_audio_editing_using_natural_language_instructions.md)
- [\[CVPR 2026\] Harmonic Canvas: Inversion-Free Editing for Visually-Guided Music Style Transfer](../../CVPR2026/image_generation/harmonic_canvas_inversion-free_editing_for_visually-guided_music_style_transfer.md)
- [\[ICLR 2027\] MTEdit: Packed Trajectories Beat Rollouts for Multi-Turn Image Editing](mtedit_packed_trajectories_beat_rollouts_for_multi-turn_image_editing.md)
- [\[ICLR 2027\] WeAgent-MMGenEdit: A Full-Stack Recipe for Multimodal Agentic Image Generation and Editing](weagent-mmgenedit_a_full-stack_recipe_for_multimodal_agentic_image_generation_an.md)

</div>

<!-- RELATED:END -->
