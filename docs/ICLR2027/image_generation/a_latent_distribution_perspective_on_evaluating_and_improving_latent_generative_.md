---
title: >-
  [Paper Note] A Latent Distribution Perspective on Evaluating and Improving Latent Generative Models
description: >-
  [ICLR 2027][Image Generation][Latent Distribution Mismatch] Explains the rFID-gFID misalignment via encoder-generator latent distribution shift, introduces GAR-FID for trajectory diagnosis, and improves 1-NFE generation through paired decoder adaptation.
tags:
  - ICLR 2027
  - Image Generation
  - Latent Generative Models
  - Visual Tokenizer
  - Decoder Adaptation
date: 2026-12-19
content_hash: 97c0fdb5b30a1280
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_/) for clean math rendering, diagrams, and cross-venue search.

# A Latent Distribution Perspective on Evaluating and Improving Latent Generative Models

**Conference**: ICLR 2027  
**arXiv**: [2609.24088](https://arxiv.org/abs/2609.24088)  
**Area**: Image Generation  
**Keywords**: Latent Generative Models, Latent Distribution Mismatch, Generation-Aware Reconstruction, Decoder Adaptation, Visual Tokenizer  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_/](https://en.papernotes.org/ICLR2027/image_generation/a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_/)  

## TL;DR
This paper explains why reconstruction FID (rFID) diverges from generation FID (gFID) through encoder-versus-generator latent distribution mismatch, introduces generation-aware reconstruction (GAR) to produce a strongly correlated diagnostic proxy (GAR-FID, achieving 0.94–0.99 SRCC with gFID across 13 VAEs and mixed SiT-B/XL models), and fine-tunes only the decoder on intermediate GAR latents to improve 1-NFE iMF-XL/2 ImageNet 256×256 gFID from 1.72 to 1.50 with zero inference overhead.

## Background & Motivation
Latent generative models such as LDM, DiT, SiT, and MeanFlow pair a continuous visual tokenizer (VAE) with a separately trained diffusion or flow-matching generator in latent space. Reconstruction quality (rFID) has long been used to evaluate visual tokenizers under the implicit assumption that a decoder achieving higher reconstruction fidelity will also synthesize better images during generation. Yet recent empirical studies—including VA-VAE, EQ-VAE, DM-VAE, MAE-TOK, and iFID—repeatedly show that rFID correlates weakly or even negatively with generation FID (gFID), with Spearman rank correlation reaching $\rho = -0.34$ in this paper's benchmark.

The underlying tension is a structural latent distribution mismatch: reconstruction evaluates the decoder on encoder-induced latents $z_e \sim \mathcal{P}_e$, whereas generation feeds the exact same frozen decoder with generator-produced latents $z_g \sim \mathcal{P}_g$. Worse still, the authors uncover a decoder amplification effect in which moderate latent discrepancies become nearly linearly separable in deeper decoder layers (reaching 0.999 LDA AUC at SD-VAE Up Block 0). Comparing only the two endpoints leaves the transition between $\mathcal{P}_e$ and $\mathcal{P}_g$ opaque, and most prior work improves only the generator while leaving the decoder trained exclusively on $\mathcal{P}_e$. Conversely, adapting the decoder directly on fully generated latents $z_g$ is blocked by the absence of paired ground-truth target images.

This paper bridges the two endpoints by noising encoder latents and denoising them through the frozen generator, constructing a controllable trajectory that smoothly transitions from encoder latents toward generation-time latents. **Core idea: introduce generation-aware reconstruction (GAR) to probe decoder behavior along this trajectory—yielding GAR-FID as a reliable generation-aligned diagnostic at high noise levels, and enabling paired, generation-aware Decoder Adaptation (DA) at intermediate noise levels to directly improve generative quality without altering inference cost.**

## Method

### Overall Architecture
Given an input image and its latent code $z_e \sim \mathcal{P}_e$ from a frozen encoder, the framework applies generation-aware reconstruction (GAR) by perturbing $z_e$ with noise level $\eta_t$ and denoising it via the frozen generator to form intermediate latent distributions $\mathcal{P}_g^t$ bridging $\mathcal{P}_e$ and $\mathcal{P}_g$. This single trajectory supports both evaluation and adaptation: on the diagnostic branch, high-noise GAR outputs are paired with latent distribution mismatch analysis to compute GAR-FID as a proxy for gFID; on the adaptation branch, intermediate-noise GAR latents retain source-image correspondence and serve as paired inputs to fine-tune only the decoder parameters $\phi$, yielding an adapted decoder with zero added inference cost.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input image x<br/>Frozen encoder yields z_e ~ P_e"] --> B["Generation-Aware Reconstruction (GAR)<br/>Add noise η_t + frozen generator denoise → z_g^t ~ P_g^t"]
    B -->|High noise η_t ≈ 0.8| C["Latent Mismatch & GAR-FID Diagnosis<br/>Latent-FD analysis + decode for GAR-FID"]
    B -->|Intermediate noise η_t ∈ [0.25, 0.45]| D["Decoder Adaptation (DA)<br/>Freeze encoder & generator; fine-tune decoder with paired x"]
    C --> E["Predict downstream gFID ranking"]
    D --> F["Adapted decoder D_φ*<br/>Drop-in generation (zero inference overhead)"]
```

### Key Designs

**1. Generation-Aware Reconstruction (GAR): building a continuous trajectory from reconstruction to generation**

To make the shift between reconstruction and generation observable rather than comparing two isolated endpoints, GAR perturbs an encoder latent $z_e = \mathcal{E}_\theta(x)$ with Gaussian noise as $z_{\mathrm{noisy}}^t = a_t z_e + b_t \varepsilon$, denoises it from timestep $t$ using the frozen generative model to obtain $z_g^t = \mathcal{G}_\varphi(z_{\mathrm{noisy}}^t, t) \sim \mathcal{P}_g^t$, and decodes it as $\bar{x} = \mathcal{D}_\phi(z_g^t)$.

The trajectory is parameterized by the relative noise level $\eta_t = b_t / (a_t + b_t)$. At $\eta_t = 0$, no perturbation or denoising occurs ($\mathcal{P}_g^t = \mathcal{P}_e$), recovering standard reconstruction; at $\eta_t = 1$, the encoder latent is completely replaced by Gaussian noise ($\mathcal{P}_g^t = \mathcal{P}_g$), recovering full generation. As $\eta_t$ increases, $\mathcal{P}_g^t$ moves monotonically away from $\mathcal{P}_e$ toward $\mathcal{P}_g$ while source-image correspondence gradually fades, turning the reconstruction-generation gap into a controlled, inspectable continuum.

**2. Latent Mismatch & GAR-FID Diagnosis: explaining the discrepancy and proxying gFID**

To quantify the discrepancy between $\mathcal{P}_e$ and $\mathcal{P}_g$, the authors measure the Gaussian Fréchet distance directly in latent space (Latent-FD) and track separability across decoder layers using one-dimensional Linear Discriminant Analysis (LDA). In a controlled SD-VAE + iMF study, the larger iMF-XL/2 exhibits a smaller Latent-FD than iMF-B/2 (91.55 vs. 103.64), and latent discrepancies are sharply magnified inside the decoder (LDA AUC reaches 0.999 at Decoder Up Block 0). Under Gaussian latent assumptions and Lipschitz constants $L_\mathcal{D}$ and $L_\psi$ for the decoder $\mathcal{D}_\phi$ and Inception extractor $\psi$, Proposition 1 links Latent-FD to generative error:

$$\sqrt{\mathrm{gFID}} \le \sqrt{\mathrm{rFID}} + L_\psi L_\mathcal{D} \sqrt{\mathrm{Latent\text{-}FD}(\mathcal{P}_e, \mathcal{P}_g)}$$

This bound shows how latent mismatch, amplified by the decoder, widens the gap between rFID and gFID. Defining GAR-FID as the FID between source images and their GAR reconstructions $\bar{x}$ at noise level $\eta_t$, the authors establish an empirical association chain under a fixed tokenizer: GAR-FID tracks intermediate latent shift $\mathrm{Latent\text{-}FD}(\mathcal{P}_g^t, \mathcal{P}_e)$ with near-perfect rank correlation (Spearman $\rho = 1.0, p < 10^{-8}$), intermediate mismatch preserves model ordering for endpoint mismatch $\mathrm{Latent\text{-}FD}(\mathcal{P}_g, \mathcal{P}_e)$, and endpoint mismatch tracks gFID. Consequently, at high noise levels such as $\eta_t = 0.8$, GAR-FID reliably ranks heterogeneous tokenizer-generator pairs.

**3. Decoder Adaptation (DA): aligning the decoder using paired intermediate GAR latents**

Even as generators scale and improve, a standard decoder is trained exclusively on encoder latents $\mathcal{P}_e$ yet deployed on generator latents $\mathcal{P}_g$ whose discrepancies it amplifies. Training directly on fully generated latents $z_g$ is impractical because no paired target images exist. Intermediate GAR latents ($\eta_t \in [0.25, 0.45]$) occupy the sweet spot between these regimes: they reflect generation-relevant latent distributions while preserving sufficient structural and semantic correspondence with the source image $x$.

DA keeps both $\mathcal{E}_\theta$ and $\mathcal{G}_\varphi$ frozen and updates only the decoder $\mathcal{D}_\phi$ by replacing encoder latents with intermediate GAR latents under standard tokenizer reconstruction losses. Because alignment is achieved through the input distribution rather than explicit distribution-matching regularizers, inference architecture and sampling steps remain completely unchanged. Moreover, generating GAR latents with classifier-free guidance (CFG-aware DA) aligns the decoder directly with the guided inference regime in just a single epoch.

### Loss & Training
Decoder adaptation optimizes standard visual-tokenizer objectives combining pixel-level L2, perceptual LPIPS, adversarial hinge loss, and Gram-matrix feature statistics:

$$\mathcal{L}_{\text{DA}}(\phi) = \lambda_1 \|\bar{x}(\phi) - x\|_2^2 + \lambda_2 \mathcal{L}_{\text{LPIPS}} + \lambda_3 \mathcal{L}_{\text{GAN}} + \lambda_4 \mathcal{L}_{\text{Gram}}$$

Loss weights are fixed across all experiments at $\lambda_1 = 1.0$, $\lambda_2 = 1.0$, $\lambda_3 = 0.7$, and $\lambda_4 = 10.0$. The adversarial branch uses a frozen DINO-S discriminator with DiffAug, consistency regularization, and LeCAM regularization. During training, noise levels are sampled as $\eta_t \sim \mathrm{Uniform}[0.25, 0.45]$ on ImageNet-1k ($256\times 256$) using 8 NVIDIA H100 GPUs, AdamW ($\mathrm{lr}=10^{-5}$, $\beta_1=0.9$, $\beta_2=0.95$, weight decay $10^{-4}$), and batch size 32 per GPU. Standard DA without CFG trains for 10 epochs (~12 hours for iMF-B/2, ~14 hours for iMF-XL/2), whereas CFG-aware DA trains for only 1 epoch.

## Key Experimental Results

### Main Results

**Metric correlation with gFID (13 pretrained VAEs × SiT-B / SiT-XL, ImageNet 256×256)**: Pearson (PCC) and Spearman rank (SRCC) correlations against gFID (`⋆` denotes authors' reproduction).

| Metric | SiT-B w/o CFG (PCC / SRCC) | SiT-B w/ CFG (PCC / SRCC) | SiT-XL w/o CFG (PCC / SRCC) | SiT-XL w/ CFG (PCC / SRCC) | Mixed SiT-B/XL w/o CFG (PCC / SRCC) | Mixed SiT-B/XL w/ CFG (PCC / SRCC) |
|---|---|---|---|---|---|---|
| rFID⋆ | -0.11 / -0.36 | -0.11 / -0.30 | -0.13 / -0.34 | -0.15 / -0.39 | -0.10 / -0.30 | -0.10 / -0.28 |
| iFID⋆ | 0.86 / 0.83 | 0.80 / 0.79 | 0.90 / 0.88 | 0.88 / 0.90 | 0.72 / 0.77 | 0.64 / 0.70 |
| GAR-FID ($\eta_t=0.6$) | 0.81 / 0.79 | 0.77 / 0.78 | 0.79 / 0.84 | 0.80 / 0.79 | 0.86 / 0.89 | 0.84 / 0.85 |
| GAR-FID ($\eta_t=0.7$) | 0.93 / 0.90 | 0.89 / 0.87 | 0.91 / 0.90 | 0.91 / 0.86 | 0.95 / 0.96 | 0.93 / 0.91 |
| GAR-FID ($\eta_t=0.8$) | 0.98 / 0.96 | 0.96 / 0.94 | 0.98 / 0.99 | 0.97 / 0.96 | 0.99 / 0.99 | 0.97 / 0.95 |
| GAR-FID ($\eta_t=0.9$) | **1.00 / 0.99** | **0.98 / 0.98** | **1.00 / 1.00** | **0.98 / 0.96** | **1.00 / 1.00** | **0.98 / 0.97** |

**Decoder Adaptation performance (ImageNet 256×256, 1-NFE, official iMF protocol)**: gFID (lower is better) across four iMF scales sharing SD-VAE, plus cross-generator generalization.

| Setting | iMF-B/2 (w/o CFG / w/ CFG) | iMF-M/2 (w/o CFG / w/ CFG) | iMF-L/2 (w/o CFG / w/ CFG) | iMF-XL/2 (w/o CFG / w/ CFG) |
|---|---|---|---|---|
| Baseline (w/o DA) | 16.58 / 3.37 | 11.92 / 2.27 | 9.28 / 1.86 | 9.78 / 1.73 |
| DA w/o CFG (10 ep.) | **12.21** / 2.90 | **9.52** / 2.12 | **7.34** / 1.65 | **7.47** / 1.56 |
| CFG-aware DA (1 ep.) | - / **2.81** | - / **1.98** | - / **1.58** | - / **1.50** |

Applying the same 1-epoch CFG-aware DA to other generator families improves 1-NFE **MeanFlow-XL/2** (trained from scratch) from 3.43 to **2.96** gFID and distillation-based 1-NFE **DMF-XL/2+** from 2.16 to **1.90** gFID. Across all evaluated 1-NFE models, iMF-XL/2 + DA achieves the lowest gFID (1.50), with consistent gains under the OpenAI evaluation protocol as well (e.g., iMF-XL/2 w/ CFG improves from 1.80 to 1.61).

### Ablation Study

**Adaptation noise-level sensitivity (OpenAI protocol, fixed $\eta_t$, w/o CFG)**: effect of fixed GAR noise levels during decoder adaptation on gFID and standard rFID (`η_t=0.0‡` is the unadapted baseline).

| Adaptation Noise $\eta_t$ | iMF-B/2 gFID (↓) | iMF-XL/2 gFID (↓) | iMF-B/2 rFID (↓) | iMF-XL/2 rFID (↓) | Note |
|---|---|---|---|---|---|
| Unadapted ($\eta_t=0.0^\ddagger$) | 16.41 | 9.41 | 0.73 | 0.73 | Frozen pretrained SD-VAE decoder |
| $\eta_t=0.0$ (encoder-only) | 15.27 | 8.82 | **0.58** | 0.62 | Improves rFID most; limited generation gain |
| $\eta_t=0.2$ | 13.50 | 8.03 | 0.71 | 0.64 | Exposes decoder to generative shift; clear gFID drop |
| $\eta_t=0.4$ | 12.08 | 7.24 | 0.94 | 0.74 | Strong balance of generation awareness & pairing |
| $\eta_t=0.5$ | **11.58** | **7.19** | 1.20 | 0.89 | Best fixed-noise unguided gFID across all 4 scales |
| $\eta_t=0.6$ | 11.88 | 7.40 | 1.81 | 1.21 | Weakened source pairing degrades gFID and rFID |

### Key Findings
- **Clear trade-off between generation awareness and source correspondence**: Small $\eta_t$ keeps inputs close to $\mathcal{P}_e$ and yields modest gFID gains, while $\eta_t > 0.5$ erodes paired alignment with the source image so pixel/LPIPS supervision becomes noisy. Fixed $\eta_t = 0.5$ minimizes unguided gFID across all four iMF scales, while uniform sampling in $[0.25, 0.45]$ works reliably across scales and CFG settings.
- **One-epoch CFG-aware DA outperforms 10-epoch unguided DA**: Constructing GAR latents with CFG matches the inference distribution closely enough that a single epoch surpasses 10-epoch unguided DA on every iMF scale, with tight multi-seed stability (e.g., iMF-XL/2 w/ CFG: $1.73 \pm 0.03$ vs. $1.81 \pm 0.03$ baseline over 3 seeds).
- **Cross-tokenizer robustness and compute profile**: In leave-one-out tests across 14 tokenizers (including RAE), GAR-FID at $\eta_t = 0.8$ maintains SRCC = 0.99 without CFG and 0.96–0.97 with CFG regardless of which tokenizer is omitted, whereas iFID drops to 0.70–0.77 in mixed SiT-B/XL evaluation. On 250-step REPAE-VAE, GAR-FID at $\eta_t = 0.8$ takes 4.545 hours (~82% of full gFID's 5.570 hours).
- **Explicit reconstruction-generation trade-off**: On iMF-B/2 (Table 14), DA slightly degrades standard reconstruction at $\eta_t = 0$ (PSNR 27.64→26.72, rFID 0.73→0.85) while substantially improving perceptual quality in generation-consistent regimes ($\eta_t \ge 0.3$; e.g., GAR-FID at $\eta_t = 0.5$ drops from 4.38 to 3.10), and post-adaptation rFID becomes aligned with gFID across scales.

## Highlights & Insights
- **A crisp, unified diagnosis of the rFID-gFID paradox**: Rather than treating the mismatch as an empirical quirk, the paper combines Latent-FD, layer-wise decoder LDA (0.999 AUC), and a Lipschitz upper bound to pinpoint why encoder-trained decoders underperform on generated latents.
- **One trajectory serves both evaluation and training**: The key conceptual elegance is realizing that different segments of the GAR trajectory solve two distinct problems—high noise ($\eta_t \approx 0.8$) proxies gFID accurately, while intermediate noise ($\eta_t \in [0.25, 0.45]$) supplies paired, generation-aware supervision without bespoke distribution-matching losses.
- **Zero-overhead post-training recipe with broad transferability**: Updating only the decoder weights yields consistent gains on strong 1-NFE generators in a single CFG-aware epoch; the exact same paradigm can transfer to video VAE decoders, audio diffusion vocoders, and high-resolution text-to-image post-training.

## Limitations & Future Work
- **Scope limited to continuous diffusion and flow-matching models**: Empirical validation covers continuous-latent diffusion/flow models (SiT, iMF, MeanFlow, DMF) and does not test autoregressive or discrete masked latent generators.
- **Cross-tokenizer latent comparisons and theoretical assumptions**: Latent-FD can only be compared directly within a shared tokenizer latent space, and Proposition 1 relies on Gaussian latent assumptions and global Lipschitz constants, leaving the cross-tokenizer link primarily empirical.
- **Generator-dependent evaluation cost**: Unlike generator-free rFID or iFID, GAR-FID requires running partial generator denoising (~82% of gFID cost at $\eta_t = 0.8$ for 250-step models) and therefore cannot screen tokenizers before a generator is trained; lightweight proxy generators or few-step distilled models could reduce this cost.
- **Reconstruction trade-off and noise-range tuning**: Generation-oriented DA slightly sacrifices standard rFID and relies on tuning the intermediate noise interval for a given noise schedule; mixing $\eta_t = 0$ samples or using adaptive noise curricula could better preserve reconstruction fidelity.

## Related Work & Insights
- **vs iFID (Xu et al., 2026)**: iFID also seeks a better proxy for gFID than rFID, but its correlation degrades when mixing generator scales (SRCC 0.70–0.77 on mixed SiT-B/XL); GAR-FID explicitly couples evaluation with the target generator's denoising trajectory, sustaining 0.95–0.99 SRCC across heterogeneous systems at the cost of requiring generator forward passes.
- **vs Representation-aligned tokenizers (VA-VAE, REPA-E, EQ-VAE, DM-VAE, MAE-TOK)**: These methods reshape the latent space during tokenizer pretraining using DINO alignment, equivariance, or distribution matching to make latents easier to model; DA takes a complementary post-training route on the decoder side without altering the encoder or latent space, making the two directions composable.
- **vs Generator-side scaling and distillation (MeanFlow, iMF, DMF)**: Generator improvements narrow the gap between $\mathcal{P}_g$ and $\mathcal{P}_e$, yet this paper demonstrates that decoder mismatch remains a measurable bottleneck even on state-of-the-art 1-NFE models, where 1-epoch DA yields further gains at zero inference cost.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Framing rFID-gFID misalignment around latent distribution shift and decoder amplification, and unifying diagnosis with paired decoder adaptation via GAR, is clean and insightful.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 14 VAEs, mixed SiT-B/XL and leave-one-out checks, four iMF scales, MeanFlow/DMF generalization, two FID protocols, and detailed ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured progression from empirical diagnosis and theoretical intuition to method design, with clear figures and candid discussion of limitations.
- Value: ⭐⭐⭐⭐⭐ Unlocks a practical, zero-inference-overhead post-training lever that measurably improves strong 1-NFE latent generative models in a single epoch.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Toward Diffusible High-Dimensional Latent Spaces: A Frequency Perspective](../../CVPR2026/image_generation/toward_diffusible_high-dimensional_latent_spaces_a_frequency_perspective.md)
- [\[ICLR 2027\] Purify Before You Align: Improving Representation Alignment for Diffusion Models](purify_before_you_align_improving_representation_alignment_for_diffusion_models.md)
- [\[ICML 2025\] Hessian Geometry of Latent Space in Generative Models](../../ICML2025/image_generation/hessian_geometry_of_latent_space_in_generative_models.md)
- [\[ICLR 2027\] Simplifying and Improving On-Policy Distillation for Few-Step Diffusion](simplifying_and_improving_on-policy_distillation_for_few-step_diffusion.md)
- [\[ICLR 2026\] SpikeGen: Decoupling "Rod-Cone" Visual Representations with a Latent Generative Framework](../../ICLR2026/image_generation/spikegen_decoupled_rods_and_cones_visual_representation_processing_with_latent_g.md)

</div>

<!-- RELATED:END -->
