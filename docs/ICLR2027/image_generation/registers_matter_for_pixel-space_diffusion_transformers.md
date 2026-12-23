---
title: >-
  [Paper Note] Registers Matter for Pixel-Space Diffusion Transformers
description: >-
  [ICLR 2027][Image Generation][Register Guidance] Shows that pixel-space DiTs benefit strongly from late-injected register tokens despite lacking patch outliers, and introduces Register Guidance to achieve 1.80 FID on ImageNet 256x256 with JiT-H/16.
tags:
  - ICLR 2027
  - Image Generation
  - Pixel-Space Diffusion
  - Diffusion Transformer
  - Register Guidance
date: 2026-12-19
content_hash: f1692aa960461901
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/registers_matter_for_pixel-space_diffusion_transformers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/registers_matter_for_pixel-space_diffusion_transformers/) for clean math rendering, diagrams, and cross-venue search.

# Registers Matter for Pixel-Space Diffusion Transformers

**Conference**: ICLR 2027  
**arXiv**: [2605.16147](https://arxiv.org/abs/2605.16147)  
**OpenReview**: [https://openreview.net/forum?id=D4LqhTwVzh](https://openreview.net/forum?id=D4LqhTwVzh)  
**Area**: Image Generation  
**Keywords**: pixel-space diffusion, Diffusion Transformer, register tokens, Register Guidance, feature smoothness  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/registers_matter_for_pixel-space_diffusion_transformers/](https://en.papernotes.org/ICLR2027/image_generation/registers_matter_for_pixel-space_diffusion_transformers/)  

## TL;DR
This paper reveals that pixel-space Diffusion Transformers (DiTs) do not suffer from ViT-style patch-token norm outliers yet still gain substantially from late-injected register tokens—which act as norm sinks and global semantic carriers to smooth high-noise features—and introduces Register Guidance (RG) to consistently beat CFG baselines on ImageNet 256×256 and 512×512 (reaching 1.80 FID with JiT-H/16, outperforming the 2B-parameter JiT-G/16).

## Background & Motivation
In Vision Transformers (ViTs) such as DINOv2, intermediate feature maps frequently develop high-norm patch-token outliers in low-information background regions, corrupting attention maps and hurting dense prediction. Appending extra learnable register tokens excluded from the training loss resolves these artifacts by absorbing the outliers. As image diffusion models adopt transformer backbones (DiT, SiT) and revisit end-to-end pixel-space training without pretrained autoencoders (JiT, PixelDiT, pMF), pixel-space DiTs increasingly resemble ViTs in form, raising two natural questions: do DiTs also develop high-norm patch outliers, and do register tokens help diffusion generation?

A systematic empirical study yields a counterintuitive finding: across both pixel and latent spaces, standard DiTs exhibit uniform patch-token norms and artifact-free attention maps without registers. Unlike discriminative ViTs that aggregate global features, every patch token in a DiT contributes directly to the denoising loss, leaving no slack to sustain high-norm outliers. Yet once register tokens are appended, high-norm outliers emerge spontaneously inside the registers themselves, yielding large FID improvements in pixel-space models while offering only modest gains in VAE latent space and actually hurting DINOv2-based RAE models. Further analysis shows that pixel-space denoising faces noisier, higher-dimensional targets with much larger patch-token norms and higher intermediate Total Variation (TV); registers act as a regularizer that lowers patch norms and smooths feature maps at high noise levels. Moreover, the strong empirical gains of in-context class-conditioning tokens in recent pixel-space DiTs (e.g., JiT) stem largely from this implicit register behavior rather than from extra class information alone.

Observing that register tokens sharpen object structure and visual coherence while preserving overall scene content, the authors draw inspiration from AutoGuidance and treat the same model evaluated without registers as a concrete, well-aligned weak counterpart. **Core idea: randomly drop all register tokens with a small probability during training or fine-tuning so a single pixel-space DiT supports both with-register and without-register inference, then use the difference between those two predictions as Register Guidance (RG) alongside CFG to amplify structural and visual-detail improvements.**

## Method

### Overall Architecture
The method builds on pixel-space flow-matching Diffusion Transformers (primarily JiT with $x$-prediction and linear interpolation $x_t = t x + (1-t)\epsilon$, where $t=1$ is clean data and $t=0$ is pure noise). Noisy pixel images are patchified and processed by standard single-stream transformer blocks in the early layers (blocks 0–3). Starting at block 4, 32 register tokens—initialized either as learnable parameters or duplicated class embeddings as in JiT, and excluded from the denoising loss—are appended to the patch sequence for joint self-attention, producing cleaner high-noise internal representations. During training or fine-tuning, register tokens are dropped for entire batches with probability $p$ to align both operating regimes within one network; at inference time, Register Guidance is combined with CFG to steer the velocity field. The authors also explore a parameter-efficient compact dual-stream extension in the appendix that decouples register and patch processing in deeper layers with zero extra GFLOPs.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Noisy pixel image z_t + class label y<br/>Early blocks 0-3 process patch tokens only"] --> B["Late Register Injection & Dual-Role Specialization<br/>Append 32 registers at blocks 4-11<br/>Split into norm sinks & global semantic carriers"]
    B -.->|optional extension| F["Compact Dual-Stream Register Processing<br/>Decouple RMSNorm / MLP / LoRA-adaLN<br/>Share Self-Attention (+0 GFLOPs)"]
    B --> C["Unified Register-Dropout Training<br/>Drop all registers per batch with prob p<br/>Align with- and without-register predictions"]
    C --> D["Register Guidance & Joint CFG Sampling<br/>Use no-register pass as weak counterpart<br/>Combine RG and CFG velocity updates"]
    D --> E["Generated pixel-space image"]
```

### Key Designs

**1. Late Register Injection & Dual-Role Specialization: avoiding early low-level interference while smoothing high-noise pixel features**

Unlike ViTs, which benefit from 4 registers starting at layer 0, pixel-space DiTs (such as 12-block pDiT-B/16) have not yet formed coherent semantic structure in their earliest layers. Introducing registers from block 0 causes many non-sink registers to carry weak, uninformative signals (confirmed via linear probing) that degrade downstream layers to no-register baseline performance. Consequently, registers are injected only in deeper blocks (blocks 4–11) and scaled up to 32 tokens, while remaining excluded from the loss.

Once active in deeper blocks, register tokens amplify primarily after the MLP sub-layer (up to $\times 499$ norm growth in block 5) and spontaneously specialize into two functional groups. High-norm registers exhibit near-zero linear probing accuracy ($\approx 0.02$) and act purely as norm sinks absorbing magnitude from patch tokens, whereas moderate- and low-norm registers achieve high probing accuracy (up to $\approx 0.9$) and attend to distinct foreground parts and background regions, serving as global semantic carriers. Together, they uniformly reduce patch-token feature norms across timesteps and lower intermediate Total Variation (TV) most strongly at high noise levels ($t \in [0, 0.2]$)—precisely where flow-matching models establish global image layout. Initializing these deep tokens from duplicated class embeddings (as in JiT) preserves this dual behavior while providing slightly stronger initial representations.

**2. Unified Register-Dropout Training: eliminating dual-model mismatch artifacts under strong guidance**

Applying guidance using two separately trained models (one with registers, one without) improves sample sharpness at low scales but introduces visible artifacts as guidance strength grows, because the two networks are imperfectly aligned. To remove this mismatch, a single model is trained to operate both with and without registers by dropping all register tokens with probability $p$ on separate training batches (equivalently achievable via attention masking).

Sharing a single backbone forces the with-register and without-register velocity fields into tight alignment, eliminating guidance artifacts even at high scales. When training from scratch (600 epochs), a small dropout probability ($p=0.03$) unlocks strong RG without hurting the baseline CFG quality (3.71 → 3.69 FID). Crucially, the same recipe works as lightweight post-hoc fine-tuning on pretrained JiT checkpoints—requiring only 50 epochs at a learning rate of $2\times 10^{-5}$ with $p=0.3$—making RG practical for existing pixel-space models.

**3. Register Guidance & Joint CFG Sampling: turning the no-register pass into a built-in weak model**

AutoGuidance improves generation by guiding a diffusion model with a weaker counterpart, yet selecting an effective weak model is non-trivial and standard AutoGuidance fails to improve JiT. Because removing registers preserves global scene content while weakening object structure and fine coherence, the no-register forward pass provides a ready-made weak model. At each sampling step, $x$-predictions with and without registers are converted to velocities $v_r = (x_r - z)/(1-t)$ and $v_{nr} = (x_{nr} - z)/(1-t)$, yielding standalone Register Guidance $v_{\text{rg}} = v_{nr} + w_{\text{rg}}(v_r - v_{nr})$.

Because registers encode structural and global visual information orthogonal to class conditioning, RG complements CFG directly. Joint sampling adds a single unconditional pass $v_u$ (null class $y_0$, with registers) and combines both guidance terms linearly:

$$v = v_u + w_{\text{cfg}}(v_r - v_u) + w_{\text{rg}}(v_r - v_{nr})$$

Both standalone RG and RG+CFG employ interval guidance ($t \in [0.03, 0.9]$ for RG alone; $t \in [0.1, 1.0]$ for RG+CFG), tuning $(w_{\text{rg}}, w_{\text{cfg}})$ per model scale for optimal FID.

**4. Compact Dual-Stream Register Processing: parameter-efficient decoupling for heterogeneous token roles (appendix extension)**

Because register and patch tokens exhibit starkly different norm scales and roles, fully sharing single-stream parameters across both token types is suboptimal, yet naive dual-stream duplication inflates JiT-B/16 parameters by ~77% (131M → 230M). Component-wise ablations show that decoupling MLP and adaLN yields the largest FID gains, while decoupling Self-Attention is unnecessary and slightly worse than sharing it.

The compact dual-stream architecture therefore keeps blocks 0–3 single-stream and applies selective dualization only in blocks 4–11: separate RMSNorm layers (negligible cost), a shared SwiGLU hidden projection with split output projections for registers and patches, a shared adaLN modulation augmented by a rank-128 LoRA branch for registers, and fully shared Self-Attention. This adds only ~14% parameters (131M → 149M) with **zero extra GFLOPs** (23.8 GFLOPs), consistently improving JiT-B/L across 256×256 and 512×512 and stacking cleanly with PixelREPA.

### Loss & Training
- **Objective**: Follows JiT pixel-space flow matching with $x$-prediction, forward process $z = t x + (1-t)\epsilon$, target velocity $v = (x - z)/(1-t)$, predicted velocity $v_{\text{pred}} = (x_{\text{pred}} - z)/(1-t)$, and MSE loss $\mathcal{L} = \|v - v_{\text{pred}}\|_2^2$; register tokens are excluded from the loss.
- **From-scratch setup**: ImageNet 256×256 (patch size 16) and 512×512 (patch size 32) trained for 600 epochs with batch size 1024 for B/L (512 for H at 512×512 due to compute limits) and register-drop probability $p=0.03$.
- **Fine-tuning setup (headline results)**: Starts from official pretrained JiT checkpoints and fine-tunes for 50 epochs with learning rate $2\times 10^{-5}$ and register-drop probability $p=0.3$.
- **Inference hyperparameters**: RG+CFG applied on $t \in [0.1, 1.0]$ with $(w_{\text{rg}}, w_{\text{cfg}}) = (1.8, 2.0)$ for B/16 & B/32, $(1.4, 1.6)$ for L/16 & L/32, and $(1.1, 1.4)$ for H/16 & H/32.

## Key Experimental Results

### Main Results
Fine-tuning pretrained JiT checkpoints for 50 epochs with register dropout ($p=0.3$) and evaluating with CFG+RG consistently improves FID across all model scales on ImageNet 256×256 and 512×512 (Tables 6 and 7):

| Resolution | Model | Params | Baseline JiT (FID↓ / IS↑) | Ours CFG+RG (FID↓ / IS↑) | FID Gain |
|---|---|---|---|---|---|
| ImageNet 256×256 | JiT-B/16 | 131M | 3.66 / 275.1 | **2.96** / 251.1 | -0.70 |
| ImageNet 256×256 | JiT-L/16 | 459M | 2.36 / 298.5 | **2.00** / 274.5 | -0.36 |
| ImageNet 256×256 | JiT-H/16 | 953M | 1.86 / 303.4 | **1.80** / 270.1 | -0.06 (beats 2B JiT-G/16 at 1.82) |
| ImageNet 512×512 | JiT-B/32 | 133M | 4.02 / 271.0 | **3.34** / 255.9 | -0.68 |
| ImageNet 512×512 | JiT-L/32 | 462M | 2.53 / 299.9 | **2.23** / 283.5 | -0.30 |
| ImageNet 512×512 | JiT-H/32 | 956M | 1.94 / 309.1 | **1.87** / 286.9 | -0.07 |

Impact of register tokens across training spaces on ImageNet 256×256 (Table 2, FID↓):

| Training Space | Backbone | Base (w/o → w/ reg) | Large (w/o → w/ reg) | Takeaway |
|---|---|---|---|---|
| RAE space (DINOv2) | DiT$^{\text{DH}}$ | 6.58 → 7.48 (+0.90) | 3.91 → 4.44 (+0.53) | Degrades quality |
| VAE space | SiT | 10.40 → 9.40 (-1.00) | 2.53 → 2.38 (-0.15) | Modest gain |
| Pixel space | pDiT | 7.39 → **5.30** (-2.09) | 3.52 → **2.69** (-0.83) | Largest gain |

### Ablation Study
Ablation of register count and injection layers on 12-block pDiT-B/16 (Table 3, ImageNet 256×256 FID↓):

| Config (Count / Layers) | Epoch 40 | Epoch 80 | Epoch 120 | Note |
|---|---|---|---|---|
| 32 / layers 4–11 | 37.7 | **9.59** | **6.45** | Best config; late injection + sufficient registers |
| 32 / layers 4–9 | **36.9** | 9.95 | 6.65 | Final two blocks contribute little |
| 16 / layers 4–11 | 40.4 | 10.2 | 6.80 | Fewer tokens slightly hurt FID |
| 4 / layers 4–11 | 46.3 | 12.8 | 8.37 | ViT-default 4 tokens are insufficient |
| 32 / layers 0–11 | 59.7 | 19.3 | 11.9 | Early injection matches or trails no-register baseline |
| 32 / layers 0–4 | 62.4 | 19.6 | 12.3 | Early-only registers are ineffective |
| w/o registers | 60.6 | 18.4 | 11.1 | Baseline |

Ablation of register-drop probability $p$ on JiT-B/16 trained from scratch for 600 epochs (Table 4, ImageNet 256×256 FID↓):

| Drop Prob $p$ | CFG | RG | RG+CFG | Note |
|---|---|---|---|---|
| 0.0 | 3.71 | 13.13 | 8.02 | Original JiT; cannot generate without registers |
| 0.1 | 3.96 | 4.55 | 3.85 | Too high; degrades CFG baseline |
| 0.05 | 3.80 | 3.60 | 3.47 | Standalone RG already beats baseline CFG |
| **0.03** | **3.69** | **3.46** | **3.32** | Optimal trade-off; preserves CFG and minimizes RG+CFG FID |
| 0.01 | 3.86 | 3.77 | 3.64 | Under-trained no-register branch |

### Key Findings
- **Late injection is decisive for pixel-space DiTs**: Moving 32 registers from block 4 back to block 0 degrades 120-epoch FID from 6.45 to 11.9 (worse than the 11.1 no-register baseline), reversing standard ViT practice.
- **Pure register behavior accounts for most of JiT's in-context conditioning gain**: On 600-epoch pDiT-H/16, FID drops from 2.35 (no registers) to 2.02 (pure learnable registers) and 1.90 (in-context class tokens); on PixelDiT-XL/16 at 120 epochs, pure registers and in-context tokens tie at 2.12 vs. 2.25 without registers.
- **Backbone independence and orthogonality**: Re-evaluating RAE, VAE, and pixel spaces with the exact same pDiT backbone preserves the same ordering (Table 10). Meanwhile, the compact dual-stream design (+14% params, +0 GFLOPs) lowers JiT-B/16 FID from 3.71 to 3.41 and JiT-L/16 from 2.47 to 2.32, and further stacks with PixelREPA (3.40 → 3.23 on JiT-B/16).
- **RG/CFG complementarity and IS trade-off**: Standalone RG outperforms CFG across all from-scratch model scales (e.g., 2.18 vs. 2.47 on L/16), and RG+CFG consistently yields the lowest FID. In fine-tuned headline runs, however, CFG+RG lowers Inception Score (e.g., 303.4 → 270.1 on JiT-H/16), reflecting a classic diversity-versus-sharpness trade-off.

## Highlights & Insights
- **Challenging ViT-to-DiT assumptions**: Rather than dismissing registers because DiTs lack patch-token outliers, the paper explains *why* outliers cannot form in loss-constrained patches and proves that registers still help pixel-space DiTs by lowering patch norms and smoothing noisy intermediate representations.
- **Unifying seemingly separate architectural tricks**: Through norm and linear-probing analyses on JiT in-context tokens and pretrained text-to-image DiTs (SD3.5, FLUX, Qwen-Image, Z-Image), the work shows that auxiliary tokens excluded from the denoising loss routinely act as implicit registers.
- **Zero-search weak model construction for guidance**: Register Guidance turns register dropout into an aligned, architecture-native AutoGuidance weak branch that can be retrofitted onto pretrained checkpoints in 50 epochs—a mechanism that could readily extend to text-to-image models with auxiliary text/padding tokens or video DiTs with sink frames.

## Limitations & Future Work
- **Evaluation scope limited to class-conditional ImageNet**: Although the appendix inspects pretrained text-to-image DiTs for text-token outliers, Register Guidance itself is not yet trained or evaluated end-to-end on text-to-image or video generation benchmarks.
- **Extra sampling compute and hyperparameter tuning**: Within the guidance interval, RG+CFG requires three forward passes per step (with-register conditional, no-register conditional, and with-register unconditional), increasing NFE by roughly 50% over standard CFG, alongside additional tuning of $p$, $w_{\text{rg}}$, and guidance intervals.
- **Open theoretical questions and IS drop**: A rigorous theoretical explanation of why high-norm sinks regularize pixel-space features—and why registers actively degrade RAE-space models—remains open, as does mitigating the Inception Score reduction under CFG+RG.

## Related Work & Insights
- **vs ViT Registers (Darcet et al., 2023)**: ViTs add ~4 registers from layer 0 to absorb pre-existing background patch outliers without reducing regular patch norms; pixel-space DiTs lack patch outliers, require late injection (block 4+) and more tokens (32), and rely on registers to reduce patch norms and smooth high-noise features.
- **vs AutoGuidance (Karras et al., 2024)**: AutoGuidance guides sampling with a smaller or under-trained weak model, which requires careful manual selection and fails to improve JiT; Register Guidance derives an aligned weak counterpart directly from the same network via register dropout, eliminating dual-model mismatch artifacts.
- **vs JiT (Li & He, 2025) & Channel-Outlier Guidance (Gan et al., 2025)**: JiT introduces late in-context class tokens whose gains this paper attributes largely to implicit register behavior; compared with concurrent guidance that suppresses channel-level outliers mainly to sharpen local details, dropping entire register tokens yields a stronger weak-model contrast that improves global object structure as well as visual details.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Uncovers a counterintuitive mechanism for registers in pixel-space DiTs, explains in-context token gains, and turns the insight into Register Guidance.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Thorough across spaces, scales, resolutions, from-scratch/fine-tuning, dual-stream ablations, and REPA; lacks end-to-end text-to-image RG tests.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean narrative progression from diagnostic findings to mechanistic attribution and practical method, backed by crisp ablations.
- Value: ⭐⭐⭐⭐⭐ Offers directly actionable guidance on register placement, count, dual-stream decoupling, and inference guidance for pixel-space diffusion models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] DiP: Taming Diffusion Models in Pixel Space](../../CVPR2026/image_generation/dip_taming_diffusion_models_in_pixel_space.md)
- [\[NeurIPS 2026\] PixelDiT2: Representation-Grounded Pixel Diffusion Transformers](../../NeurIPS2026/image_generation/pixeldit2_representation-grounded_pixel_diffusion_transformers.md)
- [\[ICLR 2026\] PixNerd: Pixel Neural Field Diffusion](../../ICLR2026/image_generation/pixnerd_pixel_neural_field_diffusion.md)
- [\[ICLR 2027\] From Modes to Memories: Characterizing the Scale-Space Dynamics of Diffusion Models](from_modes_to_memories_characterizing_the_scale-space_dynamics_of_diffusion_mode.md)
- [\[ICLR 2027\] GeoShrink: Accelerating Diffusion Transformers with Two Lines of Code](geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code.md)

</div>

<!-- RELATED:END -->
