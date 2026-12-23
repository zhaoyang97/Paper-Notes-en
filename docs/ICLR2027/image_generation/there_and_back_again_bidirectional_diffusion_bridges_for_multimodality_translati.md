---
title: >-
  [Paper Note] There and Back Again: Bidirectional Diffusion Bridges for Multimodality Translation
description: >-
  [ICLR 2027][Image Generation][Diffusion Bridge] BIT formulates bidirectional text-image translation as forward and reverse SDE diffusion bridges between continuous token embeddings and VAE image latents, unifying T2I, I2T, and semantic round-trip editing.
tags:
  - ICLR 2027
  - Image Generation
  - Diffusion Bridge
  - Text-to-Image
  - Image-to-Text
date: 2026-12-19
content_hash: b44f4489b8996df8
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/there_and_back_again_bidirectional_diffusion_bridges_for_multimodality_translati/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/there_and_back_again_bidirectional_diffusion_bridges_for_multimodality_translati/) for clean math rendering, diagrams, and cross-venue search.

# There and Back Again: Bidirectional Diffusion Bridges for Multimodality Translation

**Conference**: ICLR 2027  
**arXiv**: [2608.27885](https://arxiv.org/abs/2608.27885)  
**Code**: [https://github.com/gabeguo/bit_diffusion](https://github.com/gabeguo/bit_diffusion)  
**Area**: Image Generation  
**Keywords**: diffusion bridge, bidirectional cross-modality translation, text-to-image, image-to-text, stochastic differential equations  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/there_and_back_again_bidirectional_diffusion_bridges_for_multimodality_translati/](https://en.papernotes.org/ICLR2027/image_generation/there_and_back_again_bidirectional_diffusion_bridges_for_multimodality_translati/)  

## TL;DR
This paper introduces BIT (Bidirectional Image-Text Diffusion Bridges), a unified stochastic differential equation (SDE) framework that interpolates directly between continuous text token embeddings and image VAE latents in both directions, enabling text-to-image generation, image-to-text captioning, semantic round-trip variations, and structure-preserving image editing on par with or ahead of noise-to-data diffusion baselines.

## Background & Motivation
Continuous-space diffusion and flow models such as Stable Diffusion and FLUX dominate text-to-image (T2I) generation, yet their translation mechanism is fundamentally indirect: they transport isotropic Gaussian noise—which shares zero mutual information with the target image—into image latents while injecting text only as sidecar conditioning via cross-attention. This creates two structural bottlenecks. First, intermediate states along the generative path do not represent the source modality; during trajectory-reversal editing algorithms like SDEdit, injecting noise rapidly destroys reference semantics when no sidecar prompt is available. Second, because text is merely an auxiliary condition, T2I diffusion models are inherently unidirectional and cannot be inverted to recover captions from images, forcing practitioners to rely on separate autoregressive vision-language models (such as Qwen-VL or LLaVA) trained with discrete token objectives.

Directly transporting one modality to another resolves these issues in principle, but exposes a sharp tension. Cross-modality translation is intrinsically stochastic and multimodal (one caption corresponds to many plausible images and vice versa), which renders deterministic data-to-data mappings such as CycleGAN or bare flow-matching ODEs incapable of representing multi-peaked conditional distributions without domain-specific noise-injection workarounds. Meanwhile, text is discrete whereas images inhabit continuous latent spaces, and prior diffusion bridge models (e.g., DDBM, BDBM) either focus on single-modality image-to-image tasks or lack unconditional marginal drifts needed for classifier-free guidance (CFG) and unconditioned restoration.

The authors bridge this gap by mapping discrete text tokens into a fixed, near-invertible continuous representation with the exact tensor geometry of image latents, then deriving paired forward and reverse SDEs governed by the same endpoint-pinned path measure. **Core idea: formulate bidirectional image-text translation as a continuous-space diffusion bridge (BIT) between static text token embeddings and image latents, learning forward, reverse, and state-only marginal drifts via Girsanov's theorem and Doob's $h$-transform to unify T2I, I2T, and source-aware round-trip editing in one stochastic framework.**

## Method

### Overall Architecture
BIT defines a continuous-time stochastic process over $t \in [0, 1]$ whose left endpoint $X_0$ represents text and whose right endpoint $X_1$ represents an image (or early vs. differentiated cell states in scientific applications). Integrating the forward SDE transports text embeddings into image latents for T2I generation, whereas integrating the analytic time-reversed SDE transports image latents back into text embeddings, which a lightweight shared token decoder maps to discrete text. A Diffusion Transformer (DiT) backbone is trained to predict both endpoint-conditioned drifts and state-only (unconditioned) marginal drifts, supporting bidirectional CFG as well as source-aware round-trip stochastic variation and noise-backsolving image editing.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Discrete Text + Image"] --> B["Unified Continuous Endpoint Representation<br/>Qwen3 Token Lookup + SD-VAE → 4×32×32"]
    B --> C["Bidirectional Endpoint-Conditioned Diffusion Bridge SDEs<br/>Shared Gaussian Bridge Measure for Forward T2I & Reverse I2T"]
    C --> D["State-Only Marginal Projection and Bidirectional CFG<br/>Joint Conditional/Unconditional Drifts & Guidance"]
    D -->|Conditional Generation| E["Forward SDE → VAE Image<br/>Reverse SDE → MLP Text"]
    D -->|Round-Trip Editing & Variations| F["Source-Aware Round-Trip Sampling and Noise-Backsolving Editing<br/>Partial Cross-Modal Corruption / SLERP Replay"]
```

### Key Designs

**1. Unified Continuous Endpoint Representation: aligning discrete text and image latents in one tensor geometry**

Diffusion bridge SDEs require both endpoints to live in the same Euclidean space, yet discrete text tokens have no natural continuous geometry, and contextualized LLM hidden states would produce infinitely many embeddings per vocabulary item, making decoding intractable. BIT circumvents this by passing each item of the Qwen3-Embedding-8B vocabulary independently through the model to build a fixed, context-independent lookup table. Leveraging Qwen3's Matryoshka representation property, each token vector is truncated to its first 64 dimensions and captions are truncated or zero-padded to 64 tokens, yielding $64 \times 64 = 4096$ scalars—matching the $4 \times 32 \times 32 = 4096$ Stable Diffusion VAE latent of a $256 \times 256$ image.

To let a single DiT backbone process both modalities without modality-specific projections, every non-padding token vector is $\ell_2$-normalized and scaled by $\sqrt{64} = 8$ (bringing per-coordinate variance close to image latents while maintaining a sharp norm gap against exact-zero padding). Each 64-dimensional token is then split into four 16-dimensional chunks and packed in row-major order into four consecutive $2 \times 2 \times 4$ patches across the $16 \times 16$ patch grid, preserving token order through standard 2D positional encodings without information loss. At decoding time, a position-shared MLP ($64 \to 128 \to 128 \to |\mathcal{V}|$) trained under small Gaussian perturbations recovers tokens at $>99\%$ accuracy, terminating sequences at the first position whose unscaled norm drops below $0.1$.

**2. Bidirectional Endpoint-Conditioned Diffusion Bridge SDEs: deriving simulatable forward and reverse transport from one path measure**

Noise-to-data diffusion is inherently one-way, while bare data-to-data flow matching is deterministic and collapses on multi-peaked conditionals. BIT begins with a driftless scaled Brownian base process $dX_t = \sigma(t)dB_t$ and defines the target path measure $\mathbb{Q}$ as a mixture of endpoint-pinned Gaussian bridge kernels weighted by the joint data law $p_{\text{data}}(X_0, X_1)$. Applying finite-horizon Girsanov's theorem and Doob's $h$-transform—with terminal endpoints obtained by almost-sure continuous path extension—yields paired forward (Theorem 1, T2I) and time-reversed (Theorem 2, I2T) SDEs:

$$
d\overrightarrow{X}_t = \sigma(t)^2 \mathbf{f}^\star(\overrightarrow{X}_t, t; \overrightarrow{X}_0)\,dt + \sigma(t)\,dB_t, \qquad
d\overleftarrow{X}_u = \sigma(1-u)^2 \mathbf{r}^\star(\overleftarrow{X}_u, 1-u; \overleftarrow{X}_0)\,du + \sigma(1-u)\,dB_u
$$

Both oracle drifts are exact minimizers of tractable weighted-$L^2$ score-matching objectives over analytically sampled bridge states $x_t \sim p_{\text{base}}(x_t \mid x_0, x_1)$. With $a(t) = \int_0^t \sigma(s)^2 ds$, the closed-form regression targets are $\frac{x_1 - x_t}{a(1) - a(t)}$ for the forward drift and $\frac{x_0 - x_t}{a(t)}$ for the reverse drift. At the population optimum, the two SDEs traverse the exact same stochastic process in opposite time directions, natively injecting stochasticity to capture multi-peaked conditional distributions while matching the paired endpoint law.

**3. State-Only Marginal Projection and Bidirectional CFG: enabling guidance and unconditioned restoration**

Endpoint-conditioned drifts alone cannot support classifier-free guidance or state-only restoration when the source endpoint is unavailable. Corollaries 1 and 2 establish that dropping endpoint conditioning ($\varnothing$) produces state-only projected drifts $\bar{\mathbf{f}}(x_t, t)$ and $\bar{\mathbf{r}}(x_t, t)$ that admit weak solutions sharing the exact one-time marginals $q_t$ of the bridge law $\mathbb{Q}$ for all $t \in [0, 1]$.

During training, BIT randomly drops endpoint conditioning so the same architecture learns both conditional and unconditional drifts. At inference, this enables a CFG-inspired drift extrapolation in both directions, $\mathbf{f}_\theta(x_t, t, x_0, \omega) = (1+\omega)\mathbf{f}_\theta(x_t, t; x_0) - \omega \mathbf{f}_\theta(x_t, t; \varnothing)$ (and analogously for $\mathbf{r}_\theta$), which substantially improves both image FID and caption perplexity, while the state-only drift powers unconditioned restoration in round-trip sampling.

**4. Source-Aware Round-Trip Sampling and Noise-Backsolving Editing: retaining semantics directly in the evolving state**

Theorem 3 proves a local information-theoretic advantage: because paired text and image endpoints have positive mutual information $I(T; Y) > 0$, a data-to-data bridge retains strictly higher mutual information with the target than an unconditioned noise-to-data bridge over an interval $[0, \tau)$ near the source endpoint (and Appendix E shows that for positively correlated scalar jointly Gaussian endpoints under BIT's coefficients, strict dominance holds across the entire interval $[0, 1)$, i.e., $\tau = 1$).

This source-aware trajectory unlocks two native sampling algorithms. First, **cross-modal round-trip stochastic variation** (Algorithm 1) partially corrupts an image (or text) toward the opposite modality via the endpoint-conditioned SDE up to $t_\rho = 1 - \rho$, then restores it via the state-only SDE, preserving semantic fidelity far better than noise-to-data diffusion at high corruption levels while producing diverse variants. Second, **noise-backsolving image editing** (Algorithm 2) inverts an uncaptioned image into a pseudo-caption via the reverse bridge, edits select words with an LLM, interpolates original and edited token embeddings via spherical linear interpolation (SLERP), and replays backsolved driving residuals $\widehat{\Delta B}_i$ extracted from a reference bridge path between the original text and source latent—producing continuous semantic edits that preserve spatial layout.

### Loss & Training
Controlled ablations use a DiTXA-L/2 backbone (716M parameters, 24 blocks, hidden size 1024, 16 heads, cross-attention to the conditioning endpoint, adaLN-Zero time modulation, QK-norm) trained on ~99M filtered GPIC image-caption pairs for 200,000 steps at global batch size 512 (AdamW, lr $1.5 \times 10^{-4}$, EMA 0.9995, periodic SDE volatility $\alpha=0.95, k=1.0, \epsilon_{\text{SDE}}=0.05$, 30% unconditional dropout) with an auxiliary layer-8 DINOv2 image REPA loss (weight 0.5, applied to the 15% of samples with precomputed features). Controlled runs train separate per-direction networks for fair capacity comparison, whereas the large-scale run uses a single shared bidirectional DiTXA-XL/2 (1.05B parameters, 28 blocks, hidden size 1152) jointly summing both directional losses for 122,500 steps at batch size 1792 (lr $2.5 \times 10^{-4}$, 10% unconditional dropout, logit-normal time sampling, REPA weight 0.75, 64 A100 80GB GPUs). The token decoder is trained concurrently with cross-entropy on Gaussian-perturbed text embeddings.

## Key Experimental Results

### Main Results
Evaluated on the GPIC held-out test split (50K samples for T2I, 10K for I2T, 500 Euler-Maruyama steps), Table 1 compares BIT against controlled ablations with identical DiTXA-L/2 capacity and schedules, while Table 2 evaluates the 1.05B shared bidirectional model with CFG alongside external foundation-model anchors:

| Method (Controlled, DiTXA-L/2, $\omega=0$) | FID ($\downarrow$) | CLIP T2I ($\uparrow$) | Gen PPL ($\downarrow$) | CLIP I2T ($\uparrow$) |
|---|---|---|---|---|
| **BIT (Ours)** | 6.23 | 27.10 | **123.4** | 26.99 |
| Diffusion (ablate data endpoint) | **5.73** | **27.13** | 178.2 | 26.42 |
| Flow (ablate stochasticity) | 279.13 | 20.13 | 169.2 | **27.25** |

| Method (1.05B Shared DiTXA-XL/2 & External Anchors) | FID ($\downarrow$) | CLIP T2I ($\uparrow$) | Gen PPL ($\downarrow$) | CLIP I2T ($\uparrow$) |
|---|---|---|---|---|
| BIT ($\omega=0.0$) | 4.39 | 27.75 | 78.1 | 29.4 |
| **BIT ($\omega=0.5$)** | **2.54** | 28.80 | 61.1 | 29.5 |
| Stable Diffusion 1.5 (external anchor, 50 steps, CFG 7.5) | 9.92 | **33.15** | n/a | n/a |
| Qwen-3-VL-4B-Instruct (external anchor, GPIC teacher) | n/a | n/a | **37.7** | **31.9** |

On the scientific LARRY cell-fate lineage-tracing benchmark (day-2 progenitors $\leftrightarrow$ day-6 descendants, 31,840 train / 3,968 eval clone-paired endpoints, 64-d TruncatedSVD latent, 12-block vector DiT):

| Method | Fwd MSE ($\downarrow$) | Rev MSE ($\downarrow$) | Fwd MMD ($\downarrow$) | Fate kNN ($\uparrow$) | Clone kNN ($\uparrow$) | Cycle MSE ($\downarrow$) | Avg. Rank ($\downarrow$) |
|---|---|---|---|---|---|---|---|
| **BIT, cosine shared** | 1.388 | 1.262 | 0.0431 | **0.445** | 0.160 | 1.042 / 1.136 | **2.67** |
| BIT, uniform shared | 1.388 | 1.365 | 0.0446 | 0.404 | 0.182 | 1.307 / 1.418 | 3.33 |
| BIT, uniform separate | 1.415 | 1.394 | **0.0352** | 0.377 | **0.209** | 1.230 / 1.217 | 3.42 |
| Endpoint regression | **1.195** | **1.176** | 0.0847 | 0.336 | 0.047 | 1.076 / 1.102 | 3.75 |
| Rectified flow | 2.444 | 1.694 | 0.0406 | 0.398 | 0.141 | **0.621 / 1.020** | 3.83 |
| Noise-to-data diffusion | 1.329 | 1.381 | 0.0517 | 0.377 | 0.176 | 1.270 / 1.474 | 4.00 |

### Ablation Study
Ablating the auxiliary image-feature REPA objective on Image-to-Text generation with DiTXA-L/2 (Appendix S, Table 4):

| Config (Image-to-Text) | Gen PPL ($\downarrow$) | CLIP I2T ($\uparrow$) | Note |
|---|---|---|---|
| BIT (without REPA) | **112.7** | 22.7 | Slightly better fluency but weaker image-text alignment |
| BIT (REPA $\lambda=0.5$) | 123.4 | **27.0** | +4.3 CLIP gain for a modest perplexity increase |

### Key Findings
- **Stochasticity is essential for multimodal translation**: Replacing the bridge SDE with a deterministic data-to-data flow ODE collapses T2I FID from 6.23 to 279.13, confirming that bare deterministic transport cannot model one-to-many text-to-image conditionals.
- **Gaussian noise is not uniquely required as a T2I source**: In controlled runs, BIT nearly matches noise-to-data diffusion on T2I (FID 6.23 vs. 5.73) while decisively winning on I2T generative perplexity (123.4 vs. 178.2); scaling to a 1.05B shared model with $\omega=0.5$ CFG further drives FID down to 2.54 and Gen PPL to 61.1.
- **Graceful semantic retention under high corruption**: In cross-modal round-trip variation (500 test samples, $dt=0.004$), BIT's semantic fidelity (DINOv2-L for images, Qwen3-Embedding for text) degrades much more slowly than noise-to-data diffusion at high corruption fractions in both directions while maintaining bona fide sample diversity, corroborating Theorem 3.
- **Image REPA surprisingly improves captioning**: Even though REPA aligns only intermediate features to DINOv2 image representations, it boosts I2T CLIP score from 22.7 to 27.0 inside BIT's shared bridge space, indicating strong cross-modal semantic coupling.
- **Strong transfer to scientific state-fate modeling**: On LARRY, cosine-volatility shared BIT achieves the best average rank (2.67) and highest Fate kNN (0.445), whereas endpoint regression minimizes MSE at the cost of collapsing biological population structure (MMD 0.0847, Clone kNN 0.047).

## Highlights & Insights
- **Lossless discrete-continuous unification without modality-specific VAEs**: Combining a static Qwen3 token lookup table, Matryoshka truncation to 64 dimensions, and row-major patch packing maps text directly into the $4 \times 32 \times 32$ SD-VAE latent geometry, allowing an unmodified DiT backbone to operate identically on both modalities.
- **Unusually transparent mathematical hygiene**: The authors explicitly scope Girsanov/$h$-transform absolute continuity to finite horizons $[0, T]$, note that state-only weak solutions lack uniqueness guarantees, label bidirectional CFG as an empirical heuristic, and clarify that finite Euler-Maruyama discretization is an approximation rather than an exact endpoint draw.
- **Transferable counterfactual editing via residual backsolving**: Algorithm 2's noise-backsolving replay generalizes beyond vision-language editing to any bidirectional continuous bridge (e.g., speech-text, cellular perturbation, or molecular conformation trajectories), enabling structure-preserving edits by replaying inferred driving residuals from a modified source endpoint.

## Limitations & Future Work
- **High sampling cost and boundary extrapolation**: Generating samples requires 400–500 Euler-Maruyama steps, and boundary evaluations at $t=0, 1$ extrapolate slightly outside the truncated training interval; distilling few-step bridge samplers or higher-order SDE solvers is a clear next step.
- **Fixed caption length and gap to specialized foundation models**: Matching the $4 \times 32 \times 32$ latent caps captions at 64 tokens, limiting long-form text; moreover, the 1.05B BIT model still trails the 4B autoregressive Qwen-3-VL-4B-Instruct on I2T (Gen PPL 61.1 vs. 37.7) and Stable Diffusion 1.5 on T2I CLIP (28.80 vs. 33.15).
- **Endpoint geometry and multi-way bridges remain open**: The paper evaluates pairwise bridges only and leaves a systematic study of endpoint geometry (embedding distributions, volatility schedules) and multi-modality bridges (e.g., text-image-audio) to future work.

## Related Work & Insights
- **vs DDBM (Zhou et al., 2023) & BDBM (Kieu et al., 2025)**: DDBM matches BIT's reverse-time SDE but is unidirectional and limited to same-modality tasks; BDBM builds bidirectional bridges via Chapman-Kolmogorov equations but lacks state-only marginal drifts (precluding CFG and unconditioned round-trip restoration), and neither tackles text-to-image translation.
- **vs FlowTok (He et al., 2025) & CrossFlow (Liu et al., 2025)**: Both pursue data-to-data image-text flow matching, but must train specialized variational encoders with contrastive losses to inject stochasticity into deterministic ODEs; BIT obtains stochasticity natively from the bridge SDE and transfers directly to non-vision domains like cell-fate modeling.
- **vs ELF (Hu et al., 2026)**: Also uses near-invertible continuous token embeddings for continuous-space language generation, but is restricted to unidirectional noise-to-text flow matching rather than bidirectional cross-modality bridges.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First to demonstrate at ~100M-pair scale that a single continuous bidirectional diffusion bridge SDE can unify T2I, I2T, and source-aware cross-modal editing without starting from Gaussian noise.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Cleanly controlled ablations across endpoint type, stochasticity, CFG, REPA, and 1B scaling plus validation on LARRY cell-fate modeling, though NFE/step-count ablations and longer-text benchmarks would strengthen it further.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous stochastic calculus paired with candid regularity caveats and clear algorithmic pseudocode.
- Value: ⭐⭐⭐⭐☆ Establishes a principled non-autoregressive, invertible paradigm for unified multimodal generation whose static token bridge and noise-backsolving replay are broadly reusable.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] There and Back Again: On the Relation between Noise and Image Inversions in Diffusion Models](../../ICLR2026/image_generation/there_and_back_again_on_the_relation_between_noise_and_image_inversions_in_diffu.md)
- [\[CVPR 2026\] Bidirectional Normalizing Flow: From Data to Noise and Back](../../CVPR2026/image_generation/bidirectional_normalizing_flow_from_data_to_noise_and_back.md)
- [\[ICLR 2027\] Registers Matter for Pixel-Space Diffusion Transformers](registers_matter_for_pixel-space_diffusion_transformers.md)
- [\[ICLR 2027\] Simplifying and Improving On-Policy Distillation for Few-Step Diffusion](simplifying_and_improving_on-policy_distillation_for_few-step_diffusion.md)
- [\[ICLR 2027\] SALD: Self-Referenced Advantage Learning for Diffusion Models](sald_self-referenced_advantage_learning_for_diffusion_models.md)

</div>

<!-- RELATED:END -->
