---
title: >-
  [Paper Note] LensErase: A Foundation Model for Erase Anything
description: >-
  [ICLR 2027][Image Generation][Object Removal] LensErase combines a 101M-triplet dataset, 3D Mask-Aware RoPE, contract-guided RL, and TraceFusion to set SOTA across seven image erasing benchmarks (82.80% HiFi Removal).
tags:
  - ICLR 2027
  - Image Generation
  - Object Removal
  - Image Inpainting
  - Flow Matching
  - Reinforcement Learning
date: 2026-12-19
content_hash: 931de437e1bab57b
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/lenserase_a_foundation_model_for_erase_anything/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/lenserase_a_foundation_model_for_erase_anything/) for clean math rendering, diagrams, and cross-venue search.

# LensErase: A Foundation Model for Erase Anything

**Conference**: ICLR 2027  
**arXiv**: [2610.18072](https://arxiv.org/abs/2610.18072)  
**OpenReview**: [https://openreview.net/forum?id=LqgBCd5zmO](https://openreview.net/forum?id=LqgBCd5zmO)  
**Area**: Image Generation  
**Keywords**: Image Erasing, Object Removal, Mask-Aware RoPE, Diffusion Reinforcement Learning, Flow Matching  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/lenserase_a_foundation_model_for_erase_anything/](https://en.papernotes.org/ICLR2027/image_generation/lenserase_a_foundation_model_for_erase_anything/)  

## TL;DR
This paper introduces LensErase, a general-purpose mask-based "Erase Anything" foundation model built on the 101.07M-triplet LensErase-100M dataset, a dual-visual-branch flow-matching MMDiT with zero-overhead Mask-Aware RoPE, contract-guided reinforcement learning, and TraceFusion post-processing, achieving substantial SOTA gains across six public benchmarks and LensErase-Bench (82.80% HiFi Removal vs. 42.80% for the strongest baseline).

## Background & Motivation
Object erasing is a core capability in photography retouching, graphic design, and automated visual production: given a source image and a user-specified binary mask, a model must understand the removal intent, eliminate the target together with its coupled visual effects, and plausibly reconstruct geometrically and semantically coherent content while keeping the rest of the image untouched. Real-world erase requests span an enormous spectrum of scales and target types—from tiny blemishes under 1% of the frame to dominant foreground subjects covering nearly half the scene, fine-stroke text and logos, translucent blended watermarks, spatially separated multi-object selections, and shadows or reflections extending beyond the mask boundary. Existing open-source models (such as SmartEraser, ObjectClear, OSOR, OmniPaint, and RORem) are typically trained on 100K–1M examples and skew toward single natural objects, frequently leaving target remnants, artifacts, or altered backgrounds under complex cross-domain requests.

Building a single foundation model that handles all these scenarios faces three coupled bottlenecks. First is a data and prior bottleneck: synthesizing removal pairs by prompting an editing model to erase often bakes remnants and blur into the supervision, while adapting a strong text-to-image backbone via channel or token concatenation adds overhead or degrades the pretrained prior, and zeroing out masked pixels discards cues needed to locate cast shadows or recover background beneath semi-transparent watermarks. Second is stochastic sampling variance: even after large-scale supervised training, different random seeds for the same input vary between clean removals and partial failures, and pixel-level losses fail to enforce a "complete removal first" semantic priority. Third is background fidelity: VAE encoding and decoding introduce subtle color shifts or texture drift in unchanged regions, whereas naive mask-based paste-back cuts off legitimate shadow or reflection removals outside the input mask.

LensErase tackles these bottlenecks end to end across data distribution alignment, minimally invasive visual-prior adaptation, semantic reward alignment, and residual-aware inference blending. **Core idea: construct the 101M-scale LensErase-100M dataset via reversed "add-then-invert" real-target supervision and domain-specific pipelines, adapt a pretrained text-to-image MMDiT by initializing both branches from its image stream and injecting the mask via 3D Mask-Aware RoPE on the intact source image, and finish with source-grounded contract-guided RL and residual-driven TraceFusion blending.**

## Method

### Overall Architecture
Conditioned solely on a source image and a binary selection mask, LensErase generates an edited image that cleanly removes selected targets and associated visual effects while preserving non-target regions. The pipeline comprises five tightly coupled components: first, constructing the five-domain LensErase-100M pretraining corpus (101.07M triplets) alongside curated SFT (140K) and RL (19K) sets; second, initializing both the image and condition branches of the Lens MMDiT backbone from its pretrained image branch and encoding the mask directly into intact source-image tokens via Mask-Aware RoPE; third, training with a two-stage freeze–unfreeze schedule under a region-weighted flow-matching objective followed by LoRA SFT; fourth, optimizing the SFT policy with DiffusionNFT using candidate-independent erase contracts and removal-gated five-component rewards; and finally, running 20-step deterministic Euler sampling with TraceFusion to restore source pixels outside the residual-estimated effective edit region.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Source Image + Binary Mask"] --> B["LensErase-100M Domain-Specific Data<br/>5 domains, 101.07M triplets + SFT/RL sets"]
    B --> C["Dual-Visual Init & Mask-Aware RoPE<br/>Intact source stream + 3D RoPE mask axis"]
    C --> D["Two-Stage Region-Weighted FM & LoRA SFT<br/>Freeze-then-unfreeze, 5x mask weighting"]
    D --> E["Contract-Guided & Removal-Gated RL<br/>Erase contract + 5 rewards + 0.5^n0 gate"]
    E --> F["TraceFusion Residual-Adaptive Blending<br/>Multi-threshold + Gamma dark pass + linear RGB"]
    F --> G["Output: Clean, Background-Faithful Image"]
```

### Key Designs

**1. LensErase-100M Domain-Specific Data: Grounding supervision in real target distributions across five scenarios**

Prior object-removal datasets contain roughly 100K–1M samples, and generating pseudo-targets by directly prompting an editing model to remove objects introduces remnants and blurry fills into ground truth. Observing that general image editors perform object addition much more reliably than removal, the authors construct the 77.6M General Data subset in reverse: using a 15-category hierarchical taxonomy with dynamic balancing, GPT-4.1 proposes a scene-compatible object absent from a real image, an editing model inserts it to create the erase input, and the untouched real image serves as the clean target. Low-frequency DCT and DINOv3 feature differences between input and target yield positive and negative point prompts for SAM2 to extract accurate masks, preserving realistic targets and naturally induced shadows.

To cover long-tail erase domains poorly represented by natural object insertion, four specialized pipelines are added: Watermark Data (9.99M) programmatically alpha-composites randomized fonts, opacities, rotations, and tiled layouts with exact rendered masks; Large-Mask Data (4.02M) generates white-background foregrounds, extracts alphas via BiRefNet, and pastes them into YOLOE-cleared background regions; Visual Text Data (1.44M) diffs PaddleOCR detections before and after teacher editing, filters by SSIM, and applies Poisson blending to prevent color seams around unselected text; and Poster Data (8.02M) renders layered canvases with explicit z-order and exports masks strictly from the visible pixels of deleted layers. For SFT (140K), synthetic large-mask data is excluded, real designer posters replace synthetic ones, and GPT-5.6 Sol screens all triplets; for RL (19K), failure analysis of LensErase-SFT guides mining of Hard/Extreme cases.

**2. Dual-Visual Initialization & Mask-Aware RoPE: Preserving the intact source image with zero extra mask tokens**

When repurposing the text-to-image MMDiT backbone (Lens) for mask-based erasing, both the target and condition streams are purely visual. Retaining the pretrained text-Transformer weights for the condition branch causes reconstruction to collapse completely (0.00% HiFi Removal in ablations), while masking out the target region in the source image destroys visual cues needed to detect cast shadows or recover background underneath translucent watermarks. LensErase therefore discards the text weights, initializes both the image and condition branches from the pretrained Lens image branch, and feeds the complete, unmasked source latent into the condition stream alongside the noisy target latent in the image stream.

To inject the binary mask without appending a separate mask token sequence or altering latent channels, Mask-Aware RoPE extends 2D spatial RoPE into 3D (allocating 64 head channels as 8, 28, and 28 across modality, height, and width). The binary mask is adaptively max-pooled to the source-token grid and thresholded at 0.5 to serve directly as the modality coordinate $m_i \in \{0, 1\}$ for each source token, while noisy target tokens receive a proxy modality coordinate of 2:

$$\mathbf{p}^{\mathrm{cond}}_{i}=(m_{i},h_{i},w_{i}), \qquad \mathbf{p}^{\mathrm{img}}_{i}=(2,h_{i},w_{i})$$

Applied only to queries and keys in every MMDiT block with values untouched, this lets attention cleanly separate masked source regions, unmasked source context, and target generation at negligible computational cost.

**3. Two-Stage Region-Weighted Flow Matching & LoRA SFT: Protecting generative priors while focusing on small edits**

Jointly updating both streams from the start injects noisy gradients from the newly repurposed condition branch into the image backbone and degrades the pretrained generative prior. LensErase instead follows a two-stage pretraining schedule: Stage 1 freezes all image-specific backbone parameters and trains only the condition stream, shared timestep embeddings, and output projection; Stage 2 unfreezes the image backbone for joint adaptation. Because erased objects often occupy a small fraction of the image, uniform flow-matching loss is dominated by unchanged background. The loss therefore applies a 31×31 pixel-space dilation to the mask, downsamples it to the token grid, assigns weight $\lambda = 5$ to tokens inside the dilated edit region, and normalizes by the total weight to keep gradient scale invariant to mask area:

$$\mathcal{L}_{\mathrm{FM}}=\mathbb{E}_{I_{\text{input}},I_{\text{output}},M,t,\epsilon}\!\left[\frac{\sum_{i=1}^{N}\omega_{i}\lVert v_{\theta,i}(z_{t},t,z_{\text{src}};M)-v_{i}^{\star}\rVert_{2}^{2}}{\sum_{i=1}^{N}\omega_{i}}\right], \qquad \omega_i = 1 + (\lambda - 1)\tilde{M}_i$$

After pretraining, SFT attaches rank-64 LoRA adapters to the joint attention projections of both streams while keeping the backbone and VAE frozen, refining high-resolution quality on the 140K curated set under the same region-weighted objective.

**4. Contract-Guided & Removal-Gated RL: Reducing sampling variance and preventing high-preservation reward hacking**

Even a strong SFT model exhibits seed-to-seed variance, and naive weighted-sum rewards allow a policy to earn high scores by barely editing the image to maximize background preservation. Before inspecting any candidate rollout, GPT-5.6 Sol analyzes the source image, mask, and zoomed context views to establish a candidate-independent **erase contract** $\mathcal{K}=(\mathcal{T},\mathcal{E},\mathcal{O})$, enumerating target bodies and parts $\mathcal{T}$, attributable visual effects $\mathcal{E}$ (shadows, reflections, wakes), and nearby protected objects $\mathcal{O}$. All 16 stochastic rollouts for a given input share this fixed contract for consistent scoring.

Each candidate receives five reward components: four VLM-judged semantic scores (Removal, Reconstruction, Preservation, Cleanliness) plus Outside Fidelity computed from source–candidate PSNR over expected unchanged pixels (blending a 20–40 dB smoothstep anchor with within-group relative PSNR), supplemented by clean or weak reference scores for Poster, Watermark, and Visual Text. Crucially, **removal-aware gating** counts how many applicable Removal subcriteria receive a zero score ($n_0$) and multiplicatively discounts the weighted base reward by $0.5^{n_0}$:

$$r = 0.5^{\,n_0} \sum_{p \in \mathcal{P}} \lambda_p P_p$$

This progressive penalty prevents strong preservation or cleanliness from masking incomplete removal without hard-zeroing gradients on a single failure. Group-relative advantages (scaled by within-group reward spread) then drive DiffusionNFT updates on fresh rank-64 LoRA adapters regularized toward the fixed SFT reference.

**5. TraceFusion Residual-Adaptive Blending: Eliminating VAE drift while keeping out-of-mask effect removals**

VAE reconstruction inevitably introduces minor unintended shifts in untouched background pixels, yet pasting back everything outside the input mask would restore removed shadows or reflections that extend beyond the mask. TraceFusion estimates the true effective edit region directly from source–output residuals: it Gaussian-smooths the signed pixel difference, subtracts the per-channel median outside a dilated input mask to remove global reconstruction bias, and extracts connected components above a low threshold of 4 (on 0–255 sRGB) that meet area criteria and contain sufficient high-confidence pixels above 10.

Because shadow removals in dark regions yield weak linear-intensity residuals, TraceFusion runs a second pass after applying a shared $\gamma = 0.75$ transform to both images, accepting supplemental components only when they connect to the primary support and lie predominantly in dark areas (at least half of their pixels with luma $\le 96$). The combined support boundary is feathered via normalized Euclidean distance transform into a blending mask $\alpha$ and composited in **linear RGB** space:

$$\hat{I}_{\text{output}}^{\mathrm{TF}}=\mathcal{C}^{-1}\!\left[\alpha\odot\mathcal{C}(\hat{I}_{\text{output}})+(1-\alpha)\odot\mathcal{C}(I_{\text{input}})\right]$$

### Loss & Training
- **Pretraining**: 48-block MMDiT (24 heads × 64 channels, stride 16) initialized dual-visually from Lens; trained for ~2 weeks on 96 NVIDIA A100 GPUs across resolution buckets 512–1440 and 9 aspect ratios (1:2 to 2:1).
- **SFT**: ~3 days on 16 GPUs; rank-64 LoRA ($\alpha=64$, zero dropout) on Q/K/V/O attention projections of both streams for 5,000 steps, cosine LR $2\times 10^{-5}$, resolution buckets expanded to 512–1792.
- **RL (DiffusionNFT)**: SFT adapters merged as fixed base/reference, fresh rank-64 LoRA trained ~5 days on 16 GPUs with AdamW (LR $5\times 10^{-5}$, grad clip 1.0), 16 rollouts per condition (requiring $\ge 12$ valid rewards), single-domain collections, $\beta=0.5, A_{\max}=5, \lambda_{\mathrm{ref}}=10^{-4}$, 100 policy updates, and EMA rollout policy update $\eta_k=\min(0.001k, 0.5)$.
- **Inference**: 20-step deterministic Euler sampler with resolution-dependent timestep shift, padding to multiples of 16, and fixed TraceFusion parameters across all benchmarks.

## Key Experimental Results

### Main Results
LensErase is evaluated against 12 open-source baselines across six paired public benchmarks (table shows the strongest baseline per metric/benchmark) and the 500-case reference-free LensErase-Bench.

| Dataset | Metric | Ours (LensErase) | Prev. SOTA | Gain |
|---------|--------|------------------|------------|------|
| OBER-Test | PSNR↑ / LPIPS↓ / FID↓ | **34.96** / **0.0256** / **16.97** | 33.05 / 0.0338 / 19.16 (ObjectClear) | +1.91 dB / -0.0082 / -2.19 |
| RORD-Val-343 | PSNR↑ / LPIPS↓ / FID↓ | **28.23** / **0.0601** / **20.53** | 26.21 / 0.1037 / 25.42 (ObjectClear/OSOR) | +2.02 dB / -0.0436 / -4.89 |
| RemovalBench | PSNR↑ / LPIPS↓ / FID↓ | **28.16** / **0.1125** / **33.67** | 25.99 / 0.1935 / 43.25 (ObjectClear/OSOR/OmniPaint) | +2.17 dB / -0.0810 / -9.58 |
| OmniPaint-Bench (captured) | PSNR↑ / LPIPS↓ / FID↓ | **26.22** / **0.1257** / **33.29** | 26.02 / 0.1336 / 37.52 (OSOR) | +0.20 dB / -0.0079 / -4.23 |
| AnimeEraseBench | PSNR↑ / LPIPS↓ / FID↓ | **30.50** / **0.0527** / **17.20** | 27.96 / 0.0967 / 24.45 (OSOR) | +2.54 dB / -0.0440 / -7.25 |
| TextEraseBench | PSNR↑ / LPIPS↓ / FID↓ | **36.88** / **0.0339** / **13.51** | 32.04 / 0.0728 / 18.52 (OSOR) | +4.84 dB / -0.0389 / -5.01 |
| LensErase-Bench | Overall↑ / HiFi Removal(%)↑ | **95.22** / **82.80%** | 73.59 / 42.80% (OmniPaint) | +21.63 / +40.00 pp |

On LensErase-Bench sub-dimensions, LensErase scores **95.15** Removal, **92.40** Inpainting, **96.35** Preservation, and **97.05** Cleanliness, outperforming OSOR (73.85 / 60.45 / 75.55 / 73.55) and OmniPaint (69.20 / 66.15 / 80.20 / 83.20) by wide margins.

### Ablation Study

**Stage-wise ablation (Table 3; Public Benchmarks are 6-benchmark means):**

| Config | Removal↑ | Inpainting↑ | Preservation↑ | Overall↑ | HiFi Removal(%)↑ | Public PSNR↑ | Public LPIPS↓ |
|--------|----------|-------------|---------------|----------|------------------|--------------|---------------|
| Pre-Training | 82.35 | 84.65 | 91.05 | 86.51 | 65.80 | 28.03 | 0.0855 |
| +SFT | 88.65 | 87.15 | 92.05 | 89.91 | 70.80 | 28.14 | 0.0826 |
| +RL | 94.95 | **92.65** | 93.35 | 94.41 | 81.60 | 28.70 | 0.0816 |
| +TraceFusion (Full) | **95.15** | 92.40 | **96.35** | **95.22** | **82.80** | **30.82** | **0.0684** |

**Pretraining conditioning, initialization, and schedule ablations (Tables 4 & 7, raw outputs):**

| Config | Overall↑ | HiFi Removal(%)↑ | Public PSNR↑ | Public LPIPS↓ | Note |
|--------|----------|------------------|--------------|---------------|------|
| Mask-Aware RoPE (Stage 2) | **86.51** | **65.80** | **28.03** | **0.0855** | full pretraining recipe |
| Channel Concat | 84.32 | 58.80 | 27.84 | 0.0869 | Preservation drops to 82.90 |
| Token Concat | 80.78 | 51.40 | 27.41 | 0.0965 | extra tokens, large quality drop |
| Text initialization | 36.42 | 0.00 | 10.71 | 0.7420 | text-branch init collapses inpainting |
| No freeze | 81.27 | 55.80 | 26.76 | 0.1020 | early gradients harm prior (-10 pp) |
| Always freeze | 83.59 | 58.60 | 27.66 | 0.0864 | limited joint adaptation (-7.2 pp) |

### Key Findings
- **RL drives the largest semantic jump, while TraceFusion drives the largest pixel-fidelity jump**: RL lifts HiFi Removal from 70.80% to 81.60% (+10.80 pp) and Removal from 88.65 to 94.95; TraceFusion then raises 6-benchmark mean PSNR from 28.70 to 30.82 dB (+2.12 dB) and cuts LPIPS from 0.0816 to 0.0684 while nudging HiFi Removal to 82.80%.
- **Removal reward and gating are essential against reward hacking**: In Appendix Table 17, dropping the Removal component and its gate lets Preservation climb to 98.70 while Removal collapses from 94.95 to 43.35 and HiFi Removal falls to 38.80%; dropping Outside Fidelity causes the steepest PSNR drop (28.70 to 26.69 dB).
- **Visual initialization and two-stage unfreezing are critical**: Keeping text-branch weights yields 1.30 Inpainting and 0.00% HiFi Removal; training both streams jointly from step 0 loses 10.0 pp HiFi Removal relative to freeze–unfreeze.
- **Strong cross-domain generalization**: Large PSNR gains on AnimeEraseBench (+2.54 dB) and TextEraseBench (+4.84 dB) confirm the benefit of balanced multi-domain pretraining.

## Highlights & Insights
- **Reversed "add-then-invert" data paradigm**: Exploiting the asymmetry that image editors add objects more cleanly than they erase them anchors supervision in the true real-image distribution while naturally capturing shadows and contact cues; this paradigm transfers directly to video object removal and de-occlusion.
- **Zero-overhead 3D Mask-Aware RoPE**: Encoding binary masks as a third RoPE modality coordinate adds no tokens or latent channels yet beats channel and token concatenation by 7.0–14.4 pp HiFi Removal, offering a clean blueprint for spatial-region conditioning in any multimodal DiT.
- **Candidate-independent erase contract + exponential gating**: Locking down removal targets, coupled effects, and protected objects before viewing rollouts stabilizes VLM judging, while the $0.5^{n_0}$ gate cleanly prevents preservation scores from compensating for incomplete removal.
- **TraceFusion's residual + dark-region gamma blending**: Moving beyond hard mask paste-back recovers untouched background fidelity against VAE drift without re-introducing out-of-mask shadows or reflections—a training-free trick portable to any latent-diffusion editor.

## Limitations & Future Work
- **Ultra-high-resolution (e.g., 4K) data scalability**: As the authors note, large-scale General Data relies on existing general-purpose image editing models that remain unreliable at 4K resolution, making consistent 4K-scale training pair construction difficult.
- **Heavy reliance on closed-source frontier models**: Data generation, SFT screening, RL erase contracts, online RL rewards, and LensErase-Bench evaluation all depend heavily on GPT-4.1 and GPT-5.6 Sol; sharing the same VLM family between RL rewards and benchmark judging also introduces potential evaluator-alignment bias.
- **Compute cost and static-image scope**: Pretraining requires 96 A100 GPUs for two weeks and currently handles only single images. Future directions include distilling open-weight reward models, local high-frequency synthesis for 4K editing, and extending Mask-Aware RoPE and TraceFusion to temporally consistent video erasing.

## Related Work & Insights
- **vs ObjectClear / SmartEraser**: Both focus on natural-image object and effect removal with 100K–1M training pairs and specialized attention/mask guidance; LensErase scales data by two orders of magnitude across five domains and unifies conditioning, RL alignment, and post-processing to outperform them substantially on OBER-Test and LensErase-Bench.
- **vs OmniPaint / OSOR**: OmniPaint jointly models removal and insertion with paired/unpaired data while OSOR targets efficient erasing and introduces AnimeEraseBench and TextEraseBench, yet their LensErase-Bench HiFi Removal remains at 42.80% and 32.60% versus LensErase's 82.80%.
- **vs BrushNet / classical inpainting**: Classical inpainting zeroes out the masked hole before completion, discarding appearance cues needed to erase out-of-mask shadows or recover background under translucent watermarks; LensErase preserves the intact source image and separates regions via 3D RoPE.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Mask-Aware RoPE, contract-guided gated RL, and TraceFusion each target a real bottleneck in image erasing with high system cohesion.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Six public benchmarks (12 baselines) plus a 500-case reference-free benchmark, backed by comprehensive stage, architecture, schedule, and reward ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, well-structured exposition with unusually thorough appendix details on hyperparameters, data filtering, and reward design.
- Value: ⭐⭐⭐⭐⭐ Establishes a complete data–architecture–RL–inference blueprint for general-purpose "Erase Anything" foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning](normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear.md)
- [\[CVPR 2026\] You Only Erase Once: Erasing Anything without Bringing Unexpected Content](../../CVPR2026/image_generation/you_only_erase_once_erasing_anything_without_bringing_unexpected_content.md)
- [\[ICLR 2027\] Trajectory Replay: Continuous-Time Mixture Transport for Lifelong Generative Models](trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode.md)
- [\[ICLR 2027\] SALD: Self-Referenced Advantage Learning for Diffusion Models](sald_self-referenced_advantage_learning_for_diffusion_models.md)
- [\[ICLR 2027\] WeAgent-MMGenEdit: A Full-Stack Recipe for Multimodal Agentic Image Generation and Editing](weagent-mmgenedit_a_full-stack_recipe_for_multimodal_agentic_image_generation_an.md)

</div>

<!-- RELATED:END -->
