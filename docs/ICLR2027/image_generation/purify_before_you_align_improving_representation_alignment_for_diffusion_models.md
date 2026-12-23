---
title: >-
  [Paper Note] Purify Before You Align: Improving Representation Alignment for Diffusion Models
description: >-
  [ICLR 2027][Image Generation][Representation Alignment] Introduces Local Appearance Purification (LAP) to subtract locally predictable content from visual teacher features before diffusion alignment, cutting MAE-based SiT-B/2 FID on ImageNet-256 from 53.1 to 42.3 and deriving a pre-training constant-readout diagnostic C0.
tags:
  - ICLR 2027
  - Image Generation
  - Representation Alignment
  - Diffusion Models
  - Local Appearance Purification
date: 2026-12-19
content_hash: b996b472dcea37bc
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/purify_before_you_align_improving_representation_alignment_for_diffusion_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/purify_before_you_align_improving_representation_alignment_for_diffusion_models/) for clean math rendering, diagrams, and cross-venue search.

# Purify Before You Align: Improving Representation Alignment for Diffusion Models

**Conference**: ICLR 2027  
**arXiv**: [2610.20761](https://arxiv.org/abs/2610.20761)  
**OpenReview**: [https://openreview.net/forum?id=xOhoguIa2K](https://openreview.net/forum?id=xOhoguIa2K)  
**Code**: [https://github.com/yingheng-wang/LAP](https://github.com/yingheng-wang/LAP)  
**Area**: Image Generation  
**Keywords**: diffusion models, representation alignment, local appearance purification, variational information bound, constant-readout diagnostic  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/purify_before_you_align_improving_representation_alignment_for_diffusion_models/](https://en.papernotes.org/ICLR2027/image_generation/purify_before_you_align_improving_representation_alignment_for_diffusion_models/)  

## TL;DR
This paper introduces Local Appearance Purification (LAP), which removes locally predictable content from frozen teacher features and aligns diffusion hidden states only to the residual, reducing MAE-based SiT-B/2 FID on ImageNet-256 from 53.1 to 42.3 while providing a closed-form constant-readout score $C_0$ that predicts purification gains before diffusion training.

## Background & Motivation
Representation alignment—popularized by REPA—accelerates diffusion and flow-matching training and improves sample quality by matching intermediate denoiser features to those of a frozen visual encoder such as DINOv2. Yet deciding which pretrained encoder makes a good alignment teacher remains largely empirical. The puzzle is sharpest for MAE: because diffusion models learn to reconstruct clean images from noise, reconstructive features that retain fine-grained image content might seem ideal. Indeed, MAE tokens predict clean latent patches far better than DINOv2 (linear probe $R^2$ of 0.72 vs. 0.33), yet MAE delivers almost no generation gain under standard REPA, barely moving past an unaligned baseline.

Cross-encoder comparisons confound architecture, pretraining data, and objective, so the authors hold DINOv2 fixed and perform two controlled interventions to uncover the underlying tension. Because the denoising loss already supplies a strong reconstruction signal, alignment helps most when it constrains intermediate states beyond what local reconstruction encourages. Forcing the aligned representation to predict the denoising velocity target via an auxiliary head raises held-out velocity $R^2$ from 0.11 to 0.53 but degrades ImageNet-256 FID-50K from 41.75 to 46.79. Conversely, decomposing DINOv2 features into an affine clean-latent-predictable component and its residual shows opposite effects: aligning solely to the locally predictable part hurts generation below no alignment (56.71 vs. 53.92 FID), whereas aligning to the residual retains the full REPA gain (41.47 FID). Targets dominated by locally predictable appearance or shared directional bias are easy for the projector to match without forcing the denoiser hidden state to encode richer non-local structure.

Rather than replacing the teacher encoder or altering the generative backbone, this paper modifies only the alignment target to strip out locally predictable content. **Core idea: Local Appearance Purification (LAP) subtracts target content predictable from local clean-latent appearance using a linear or nonlinear predictor and aligns the denoiser to the stop-gradient residual, paired with a variational information analysis and a closed-form constant-readout diagnostic $C_0$ that identifies teachers likely to benefit before diffusion training begins.**

## Method

### Overall Architecture
LAP keeps the latent flow-matching and REPA training pipeline intact: a frozen VAE encodes input images into clean latents, a SiT denoiser predicts velocity from noised latents, and a trainable projector maps block-$l$ hidden states to match the teacher representation via token-wise cosine similarity. The sole change lies in target construction: a local predictor estimates the locally predictable portion of the frozen teacher features from patchified clean latents, and its stop-gradient output is subtracted from the raw teacher features to yield the purified residual target. The purifier receives no gradients from diffusion training and is discarded at inference, adding zero sampling overhead.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Input image I"] --> VAE["Frozen VAE encoder<br/>clean latent X"]
    I --> T["Frozen visual encoder f<br/>raw features z"]
    VAE --> Noise["Add noise to x_t<br/>SiT denoiser predicts velocity"]
    VAE --> LP["Local Appearance Purification<br/>linear LAP-L or conv LAP-N"]
    T --> Sub["Subtract with stop-gradient<br/>residual target y_pure"]
    LP --> Sub
    Noise --> Proj["Block-l hidden state via projector<br/>aligned readout a_t"]
    Proj --> Loss["Flow-matching loss + residual alignment<br/>variational conditional MI bound"]
    Sub --> Loss
    T -.pre-training diagnostic.-> C0["Constant-Readout Test C_0<br/>shared direction & purification gain"]
```

### Key Designs

**1. Local Appearance Purification: strip locally predictable content and align to the residual**

Raw features from reconstructive or autoregressive encoders such as MAE and AIMv2 are heavily shaped by local appearance and shared directional offsets, allowing the alignment projector to score high cosine similarity without extracting complementary semantic structure. LAP operationalizes locally predictable content as whatever a predictor $d_\phi$ can recover from patchified clean latents $X_p$, then replaces the raw teacher target $z$ in the REPA cosine loss with the stop-gradient residual:

$$
\mathcal{L}_{\mathrm{pred}} = \mathbb{E}\left\|z - d_{\phi}(X_p)\right\|^2, \qquad y^{\mathrm{pure}} = \mathrm{sg}\!\left[z - d_{\phi}(X_p)\right]
$$

Two variants trade off simplicity against capacity. Linear purification (LAP-L) solves an in-batch ordinary least-squares affine fit (with intercept) from each clean-latent patch to its co-located teacher token and subtracts the prediction, requiring no pre-training while automatically removing the batch mean and low-rank linear appearance components. Nonlinear purification (LAP-N) pre-trains a lightweight 3-layer convolutional predictor on the $16\times 16$ latent patch grid (a $k\times k$ convolution followed by two $1\times 1$ convolutions with GELU, taking roughly 2 A100-hours) and freezes it during diffusion training. Its receptive field $k\in\{1,3,5\}$ is chosen via a held-out linear class-probe feasibility rule, removing substantially more local variance (35% of held-out MAE variance) while preserving or improving semantic decodability (pooled 200-class probe accuracy rises from 66.1% for raw MAE to 68.7% for LAP-N).

**2. Variational Information View: cast purified cosine alignment as a conditional mutual information bound**

To clarify how target purification alters what the denoiser hidden state is rewarded for encoding, the authors interpret cosine alignment through a von Mises–Fisher (vMF) directional decoder on the unit hypersphere that predicts normalized teacher token directions from the hidden state. For a fixed concentration parameter $\kappa > 0$, minimizing the cosine alignment loss is strictly equivalent up to constants and scaling to maximizing the decoder's expected log-likelihood. Applying the Barber–Agakov variational lower bound shows that standard REPA maximizes a lower bound on the mutual information $\mathcal{I}(h; z)$ between hidden state and raw teacher features, whereas LAP-N with a fixed local predictor maximizes a lower bound on the sum of token-wise mutual information terms conditioned on each token's clean-latent local neighborhood $S_i$:

$$
\sum_{i=1}^{N} \mathcal{I}\big(h;\, z^{(i)} \mid S_i\big) \;\ge\; c'_{\sigma} - \kappa N\,\mathcal{L}_{\mathrm{align}}^{(t)}\!\left(y^{\mathrm{pure}}\right)
$$

Conditioning each token on its local appearance neighborhood prevents the denoiser from inflating the alignment score merely by echoing local patch content, instead steering the global hidden state toward non-local context and semantic structure that local appearance alone cannot explain.

**3. Constant-Readout Test: diagnose purification benefit before diffusion training**

A high alignment cosine does not guarantee an informative hidden state: if teacher tokens cluster around a common direction, a constant readout that ignores the hidden state and outputs a single fixed unit vector $\mu$ for every image and token can still obtain a high cosine score. Maximizing this expected cosine over all unit vectors yields a closed-form baseline:

$$
C_0(y) = \max_{\|\mu\|=1} \mu^{\top} m_y = \|m_y\|, \qquad m_y = \mathbb{E}\!\left[\frac{1}{N}\sum_{i=1}^{N} \hat{y}^{(i)}\right]
$$

where $\hat{y}^{(i)}$ denotes unit-normalized target tokens. Because $C_0$ depends solely on the target distribution, it can be computed cheaply before any diffusion training by normalizing target tokens, averaging across images and positions, and taking the norm. Raw MAE exhibits $C_0 = 0.93$, nearly matching the 0.957 cosine achieved by a trained projector and revealing that most of its raw alignment score is attainable without consulting the hidden state; both LAP-L and LAP-N collapse MAE's $C_0$ to 0.01–0.02. Under the same vMF decoder, the gain of a learned readout over $C_0$ corresponds to predictive $\mathcal{V}$-information, grounding why high-$C_0$ teachers benefit most from linear purification.

### Loss & Training
Training follows the latent flow-matching objective of SiT with a cosine alignment term weighted by $\lambda_a = 0.5$ applied at an intermediate block (block 8 by default for SiT-B/2, with block 4 also evaluated): $\mathcal{L} = \mathcal{L}_{\mathrm{flow}} + \lambda_a \mathcal{L}_{\mathrm{align}}(a_t, y^{\mathrm{pure}})$. The base benchmark trains class-conditional SiT-B/2 on ImageNet-1k ($256\times 256$) with SD-VAE, batch size 64, and 400K steps, extended to 800K steps, batch size 256, SiT-L/2, and SiT-XL/2. Each LAP-N predictor is trained beforehand for 20K steps with MSE loss, batch size 256, and AdamW (learning rate $10^{-3}$, cosine schedule, 500 warmup steps), then frozen and evaluated once per diffusion batch in FP32 without gradients.

## Key Experimental Results

### Main Results
On ImageNet-256 (SiT-B/2, batch 64, 400K steps, unguided SDE-250 sampling under the ADM protocol, mean $\pm$ sample SD over two seeds), LAP improves generation across all five teachers, with gains tracking raw $C_0$ (Table 1).

| Teacher | Raw $C_0$ | Method | FID-50K $\downarrow$ | IS $\uparrow$ | Precision $\uparrow$ | Recall $\uparrow$ |
|---------|-----------|--------|---------------------|--------------|----------------------|-------------------|
| None | — | No alignment | $53.92 \pm 0.03$ | $25.34 \pm 0.16$ | $0.435 \pm 0.002$ | $0.602 \pm 0.006$ |
| MAE ViT-L | 0.93 | REPA | $53.05 \pm 0.90$ | $26.30 \pm 0.45$ | $0.438 \pm 0.004$ | $0.599 \pm 0.001$ |
| MAE ViT-L | 0.93 | +LAP-L | $45.15 \pm 0.48$ | $31.44 \pm 0.25$ | $0.480 \pm 0.005$ | $0.617 \pm 0.003$ |
| MAE ViT-L | 0.93 | **+LAP-N** | **$42.30 \pm 1.08$** | **$33.85 \pm 0.44$** | **$0.496 \pm 0.006$** | **$0.622 \pm 0.010$** |
| AIMv2 ViT-L | 0.66 | REPA | $47.97 \pm 0.15$ | $29.88 \pm 0.01$ | $0.464 \pm 0.000$ | $0.615 \pm 0.007$ |
| AIMv2 ViT-L | 0.66 | **+LAP-L** | **$44.31 \pm 0.13$** | **$32.67 \pm 0.32$** | **$0.484 \pm 0.000$** | **$0.622 \pm 0.006$** |
| CLIP ViT-L | 0.61 | REPA | $44.74 \pm 0.01$ | $32.21 \pm 0.13$ | $0.481 \pm 0.003$ | $0.615 \pm 0.007$ |
| CLIP ViT-L | 0.61 | **+LAP-N** | **$42.21 \pm 0.16$** | **$34.38 \pm 0.23$** | **$0.495 \pm 0.001$** | **$0.624 \pm 0.009$** |
| DINOv3 ViT-B | 0.52 | REPA | $42.73 \pm 0.86$ | $34.25 \pm 1.01$ | $0.486 \pm 0.004$ | $0.623 \pm 0.003$ |
| DINOv3 ViT-B | 0.52 | **+LAP-L** | **$42.07 \pm 1.63$** | **$34.91 \pm 1.14$** | **$0.490 \pm 0.011$** | **$0.633 \pm 0.000$** |
| DINOv2 ViT-B | 0.22 | REPA | $41.75 \pm 0.56$ | $35.50 \pm 0.62$ | $0.492 \pm 0.001$ | $0.630 \pm 0.005$ |
| DINOv2 ViT-B | 0.22 | **+LAP-L** | **$41.47 \pm 1.21$** | **$35.53 \pm 1.07$** | **$0.495 \pm 0.010$** | $0.621 \pm 0.002$ |

### Ablation Study
The table below summarizes the fixed-encoder interventions (DINOv2), compositions with stronger REPA-family recipes and frozen tokenizers (MAE), and scaling to SiT-XL/2 (all unguided ImageNet-256 FID-50K, two-seed means).

| Config | Teacher / Tokenizer | FID-50K $\downarrow$ | IS $\uparrow$ | Note |
|--------|---------------------|---------------------|--------------|------|
| REPA (raw target) | DINOv2 / SD-VAE | 41.75 | 35.50 | standard baseline |
| REPA + auxiliary velocity loss | DINOv2 / SD-VAE | 46.79 | 29.99 | velocity $R^2$ rises to 0.53, FID worsens by 5.04 |
| Predictable-only target | DINOv2 / SD-VAE | 56.71 | 24.37 | worse than unaligned (53.92), hurting generation |
| iREPA $\rightarrow$ iREPA + LAP-N | MAE / SD-VAE | 43.06 $\rightarrow$ **41.32** | 33.23 $\rightarrow$ **34.70** | complements spatial norm & conv head |
| REG $\rightarrow$ REG + LAP-N | MAE / SD-VAE | 52.92 $\rightarrow$ **41.65** | 26.33 $\rightarrow$ **34.31** | -11.27 FID improvement |
| sREPA $\rightarrow$ sREPA + LAP-N | MAE / SD-VAE | 50.43 $\rightarrow$ **38.46** | 27.41 $\rightarrow$ **36.89** | -11.97 FID, surpassing baseline DINOv2 REPA |
| REPA $\rightarrow$ LAP-N (EQ-VAE) | MAE / EQ-VAE | 52.41 $\rightarrow$ **40.01** | 26.31 $\rightarrow$ **35.24** | raw MAE stalls; LAP cuts 12.40 FID |
| REPA $\rightarrow$ LAP-N (REPA-E VAE) | MAE / REPA-E VAE | 33.74 $\rightarrow$ **27.56** | 39.32 $\rightarrow$ **47.43** | raw MAE hurts vs. unaligned (32.30); LAP reverses it |
| SiT-XL/2 (batch 256, 400K) | MAE Raw / LAP-N / DINOv2 | 13.65 / **9.67** / 8.10 | — | recovers ~84% of REPA gain (unaligned 17.86) |

### Key Findings
- **$C_0$ strongly predicts linear purification gains**: Across 13 encoders under matched protocols, raw $C_0$ correlates with LAP-L FID reduction at Spearman $\rho = 0.94$ at 100K steps ($p \approx 3.0\times 10^{-6}$) and $0.79$ at 400K steps ($p = 0.0010$), with partial rank correlations of 0.83 and 0.69 after controlling for raw FID. As an off-diagonal check, PE-Core-L has poor raw FID (82.0) but low $C_0$ (0.40) and gains 0.0 FID from LAP-L.
- **Nonlinear local removal adds value beyond suppressing $C_0$**: For MAE, both LAP-L and LAP-N lower $C_0$ to 0.01–0.02, yet LAP-N beats LAP-L by 2.85 FID (42.30 vs. 45.15) and beats per-position mean subtraction LAP-P (44.32), confirming that removing image-dependent nonlinear local content provides additional benefit.
- **Gains persist across alignment depth, CFG, and off-domain datasets**: Aligning at block 4 amplifies LAP gains for MAE, AIMv2, and CLIP (-11.7, -4.6, and -3.7 FID). With CFG=1.5, MAE LAP-N reaches 17.90 FID, nearly matching DINOv2 REPA (17.82). On aerial-scene datasets RESISC45 and AID, purified ImageNet MAE outperforms both unaligned training and off-domain DINOv2 REPA (61.47 on RESISC45; 60.13 on AID).
- **Purification decouples velocity prediction while boosting semantic readability**: Without ever seeing DINOv2 during training, a model aligned to LAP-N (MAE) raises held-out DINOv2 linear-probe $R^2$ from 0.130 (unaligned) to 0.178—closing 63% of the gap to explicit DINOv2 REPA (0.207)—while reducing linear velocity $R^2$ and subspace ablation reliance.

## Highlights & Insights
- **Controlled fixed-encoder interventions**: Rather than relying on confounded cross-encoder correlations, intervening inside a fixed DINOv2 target cleanly refutes the intuition that higher reconstruction predictability produces better alignment teachers.
- **Zero-training constant-readout diagnostic $C_0$**: Taking the norm of the mean normalized teacher token immediately exposes shortcut-prone teachers like MAE ($C_0 = 0.93$) before spending diffusion compute, while connecting cleanly to $\mathcal{V}$-information under a vMF decoder.
- **Unlocking reconstructive teachers for specialized domains**: In medical, scientific, or remote-sensing imaging where strong discriminative teachers like DINOv2 are unavailable or domain-mismatched, LAP turns easily trained masked autoencoders into effective alignment targets with zero inference overhead.
- **Orthogonal composability**: Because LAP alters only the alignment target, it stacks cleanly onto spatial operations (iREPA), variance-aware schedules (VA-REPA), entangled CLS tokens (REG), structural losses (sREPA), and stronger tokenizers (EQ-VAE, REPA-E VAE).

## Limitations & Future Work
- **Scope of evaluation and seed count**: Experiments focus on ImageNet-256 and SiT backbones with two seeds per main configuration, and the cross-domain aerial-scene runs are short (50K steps), making the out-of-domain evidence suggestive rather than definitive.
- **No guarantee of pure semantic residuals and remaining scale gap**: Local patches can carry semantic cues and a small convolutional purifier cannot capture all locally predictable appearance; on larger SiT-L/2 and SiT-XL/2 models, LAP-N (MAE) recovers 76%–84% of DINOv2 REPA's FID gain but still trails on both FID and IS.
- **Diagnostic and compute accounting caveats**: $C_0$ ranks LAP-L gains well but does not produce calibrated FID predictions or explain LAP-N's extra margin over LAP-L; moreover, LAP-N requires ~2 A100-hours of purifier pre-training and one gradient-free forward pass per batch, and matched wall-clock compute comparisons are not reported.
- **Future directions**: Extending target purification to video, multimodal, or scientific domains—and developing pre-training diagnostics that capture image-dependent nonlinear local predictability beyond $C_0$—are natural next steps.

## Related Work & Insights
- **vs REPA / VA-REPA / REG / sREPA**: Prior work modifies alignment schedules, injects entangled CLS tokens, or adds pairwise structural losses while leaving the raw teacher features untouched; LAP is orthogonal and improves all four recipes when composed with MAE or DINOv2.
- **vs iREPA**: iREPA highlights spatial structure across 27 encoders and introduces per-image spatial normalization plus a convolutional projector. While both methods suppress easy-to-match shared directions in MAE, combining iREPA-style operations with LAP-N at full ImageNet scale still lowers MAE FID from 43.06 to 41.32.
- **vs Linear Concept Erasure (LEACE / INLP) and Distillation**: Like concept erasure, LAP selectively removes unwanted predictable subspaces, but replaces labeled protected attributes with operational local-appearance predictors fitted on clean latents and extends removal to nonlinear local neighborhoods.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Crisp problem framing, simple and effective local purification, and a theoretically grounded pre-training diagnostic $C_0$.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 5 main teachers, a pre-specified 13-encoder sweep, 4 REPA-family recipes, 3 tokenizers, SiT-B/L/XL scaling, CFG, and aerial datasets.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative with unusually candid reporting of two-seed variance, non-significant controls, and theoretical scope.
- Value: ⭐⭐⭐⭐☆ High practical value for understanding representation alignment and repurposing reconstructive encoders in domains without strong discriminative teachers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Align Images Before You Generate](../../CVPR2026/image_generation/align_images_before_you_generate.md)
- [\[ICLR 2027\] From Modes to Memories: Characterizing the Scale-Space Dynamics of Diffusion Models](from_modes_to_memories_characterizing_the_scale-space_dynamics_of_diffusion_mode.md)
- [\[ICLR 2027\] Scaling Transformer Energy-Based Models for High Quality Image Synthesis](scaling_transformer_energy-based_models_for_high_quality_image_synthesis.md)
- [\[ICLR 2027\] A Latent Distribution Perspective on Evaluating and Improving Latent Generative Models](a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_.md)
- [\[ICLR 2027\] Simplifying and Improving On-Policy Distillation for Few-Step Diffusion](simplifying_and_improving_on-policy_distillation_for_few-step_diffusion.md)

</div>

<!-- RELATED:END -->
