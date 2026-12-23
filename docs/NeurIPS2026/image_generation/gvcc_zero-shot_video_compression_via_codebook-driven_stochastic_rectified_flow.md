---
title: >-
  [Paper Note] GVCC: Zero-Shot Video Compression via Codebook-Driven Stochastic Rectified Flow
description: >-
  [NeurIPS 2026][Image Generation][Video Compression] Converts pretrained rectified-flow video models into marginal-preserving stochastic differential equations, transmitting codebook noise indices to steer generation trajectories for training-free ultra-low-bitrate video compression.
tags:
  - Image Generation
  - Image Generation
  - Video Compression
  - Rectified Flow
  - Stochastic Differential Equation
date: 2026-10-28
content_hash: ddd6ba2d859a4150
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/gvcc_zero-shot_video_compression_via_codebook-driven_stochastic_rectified_flow/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/gvcc_zero-shot_video_compression_via_codebook-driven_stochastic_rectified_flow/) for clean math rendering, diagrams, and cross-venue search.

# GVCC: Zero-Shot Video Compression via Codebook-Driven Stochastic Rectified Flow

**Conference**: NeurIPS 2026  
**arXiv**: [2603.26571](https://arxiv.org/abs/2603.26571)  
**OpenReview**: [https://openreview.net/forum?id=uATPoYzBvE](https://openreview.net/forum?id=uATPoYzBvE)  
**Code**: None  
**Area**: Image Generation  
**Keywords**: Video Compression, Rectified Flow, Codebook-Driven, Stochastic Differential Equation (SDE), Zero-Shot Generation  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/gvcc_zero-shot_video_compression_via_codebook-driven_stochastic_rectified_flow/](https://en.papernotes.org/NeurIPS2026/image_generation/gvcc_zero-shot_video_compression_via_codebook-driven_stochastic_rectified_flow/)  

## TL;DR
By converting pretrained rectified-flow video generative models into marginal-preserving stochastic differential equations, GVCC transmits per-step codebook atom indices and signs to directly steer the decoder's generation trajectory, achieving training-free zero-shot video compression at ultra-low bitrates.

## Background & Motivation
At ultra-low bitrates (e.g., below 0.01 bpp), conventional hybrid video codecs (such as HEVC and VVC) as well as end-to-end learned neural video codecs (such as DVC and DCVC) inevitably suffer from severe detail loss, blurriness, and unnatural oversmoothing. This degradation is an inescapable manifestation of the rate–distortion–perception trade-off: codecs optimized for mean squared error regress to conditional expectations under severe bit-budget constraints rather than sampling sharp, realistic textures from the true posterior distribution. Although recent generative video codecs incorporate diffusion models or GANs, they almost universally adopt a hybrid post-processing design: a separate latent codec transmits a compressed representation, while the generative backbone merely acts as a post-hoc restorer, lacking control over transmitted symbols or the generative trajectory itself.

Repurposing a pretrained video foundation model directly as a zero-shot codec presents a fundamental mechanical dilemma. In the image domain, zero-shot codebook-driven diffusion codecs (e.g., DDCM, Turbo-DDCM) rely on injecting reproducible Gaussian noise at each reverse sampling step and substituting this innovation term with shared codebook atoms. However, frontier video generators (such as Wan 2.1) are formulated under rectified flow (RF), whose inference is governed by a deterministic ordinary differential equation (ODE). Once the initial latent noise is fixed, the deterministic ODE path provides no step-wise stochastic degrees of freedom to embed codebook bits. Meanwhile, naively applying 2D image diffusion codecs frame by frame breaks the joint temporal distribution, leading to intolerable flickering and inter-GOP appearance drift.

GVCC tackles this challenge by leveraging the marginal-preserving score-SDE construction: in continuous time, any probability-flow ODE admits an infinite family of reverse-time stochastic differential equations (SDEs) sharing identical 1D marginal distributions. Introducing a non-zero diffusion coefficient redistributes stochasticity from the initial latent into per-step continuous perturbations without altering the learned data marginals. This mechanism restores the discrete transmission channel required by codebook compression entirely at inference time, without retraining or fine-tuning the underlying model. **Core idea: convert pretrained rectified-flow video generators into marginal-preserving reverse-time SDEs, encode residual-matched codebook atoms as per-step stochastic innovations, and instantiate three conditioning paradigms—Text-to-Video (T2V), autoregressive Image-to-Video (I2V), and dual-anchor First-Last-Frame-to-Video (FLF2V)—to balance bitrate, fidelity, and temporal coherence.**

## Method

### Overall Architecture
The GVCC pipeline couples a pretrained 14B video Diffusion Transformer (Wan 2.1) with a 3D causal VAE. Each Group of Pictures (GOP) consists of 33 frames. The encoder first maps the GOP frames into a spatio-temporal latent space using the 3D VAE. Along the reverse-time SDE trajectory, the encoder identifies the clean latent estimate, selects the most correlated atoms and signs from a pseudo-random Gaussian codebook via inner products with the denoising residual, and transmits the resulting indices. The decoder synchronizes the pseudo-random seed and model weights, reconstructs the identical step-wise innovation vector from the bitstream, replays the exact generative trajectory, and decodes the latent volume back to video frames via the 3D VAE.

To accommodate different operational regimes, GVCC introduces three conditioning strategies: pure generative prior compression without reference frames (T2V), autoregressive GOP chaining with tail latent residual correction (I2V), and dual-anchor frame interpolation with inter-GOP boundary sharing (FLF2V).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    subgraph S1["1. ODE-to-SDE Marginal-Preserving Conversion"]
        direction TB
        A["Input GOP Frames (33 frames)"] --> B["3D VAE Encoding to Latent x0"]
        B --> C["RF Velocity Field to Score Drift ft(xt)"]
    end
    subgraph S2["2. Codebook-Driven Stochastic Innovation Quantization"]
        direction TB
        C --> D["Compute Residual r = x0 - xhat_0|t"]
        D --> E["Match Top-M Atoms & Signs from Shared Codebook"]
        E --> F["Transmit Codebook Bitstream (M Indices + Signs)"]
    end
    subgraph S3["3. Multi-Conditioning & GOP Boundary Sharing"]
        direction TB
        F --> G{"Conditioning Strategy Branch"}
        G -->|T2V| H["Unconditioned Prior-Only Trajectory"]
        G -->|I2V| I["Autoregressive Reference Anchor + Tail Residual"]
        G -->|FLF2V| J["Dual Boundary Anchors + Boundary Sharing"]
    end
    J --> K["SDE Replay Trajectory + 3D VAE Reconstruction"]
    H --> K
    I --> K
```

### Key Designs

**1. ODE-to-SDE Marginal-Preserving Conversion: Constructing a Transmission Channel in Flow Models**

Rectified flow models learn a velocity field $\mathbf{u}_t(\mathbf{x}_t)$ along straight probability paths $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\mathbf{x}_1$. Their standard deterministic ODE integration $\mathrm{d}\mathbf{x}_t = \mathbf{u}_t(\mathbf{x}_t)\mathrm{d}t$ cannot absorb external bitstream perturbations during intermediate sampling steps. GVCC converts this process into a reverse-time score-SDE:
$$
\mathrm{d}\mathbf{x}_t = \mathbf{f}_t(\mathbf{x}_t)\mathrm{d}t + g_t\mathrm{d}\bar{\mathbf{w}}, \quad \mathbf{f}_t(\mathbf{x}_t) = \mathbf{u}_t(\mathbf{x}_t) - \frac{g_t^2}{2}\nabla\log p_t(\mathbf{x}_t)
$$
Because rectified flow uses a linear schedule ($\alpha_t = 1-t, \sigma_t = t$), the continuous score function $\nabla\log p_t(\mathbf{x}_t)$ simplifies to an exact analytical form using only the pretrained velocity model and the current state:
$$
\nabla\log p_t(\mathbf{x}_t) = -\frac{(1-t)\mathbf{u}_t(\mathbf{x}_t) + \mathbf{x}_t}{t}
$$
Substituting this into the drift yields $\mathbf{f}_t(\mathbf{x}_t) = \mathbf{u}_t(\mathbf{x}_t) + \frac{g_t^2}{2}\cdot\frac{(1-t)\mathbf{u}_t(\mathbf{x}_t) + \mathbf{x}_t}{t}$. To match the information capacity of a finite codebook, the diffusion coefficient is constrained by the effective rank of the residual subspace. A quadratic schedule $g_t = g_{\text{scale}} \cdot t^2$ guarantees that noise injection smoothly vanishes at $t \to 0$, preventing bit wastage on sub-resolution noise, while the final $N$ steps switch to bit-free deterministic ODE updates.

**2. Codebook-Driven Stochastic Innovation Quantization: Replacing Gaussian Randomness with Compact Indices**

At each discrete Euler–Maruyama step, standard Gaussian noise is replaced by a deterministic combination of shared codebook atoms $\mathcal{C} = \{\mathbf{z}^{(1)}, \dots, \mathbf{z}^{(K)}\}$. At step $t$, the encoder computes a clean latent estimate $\hat{\mathbf{x}}_{0|t} = \mathbf{x}_t - t\cdot \mathbf{u}_t(\mathbf{x}_t)$ and calculates the residual against the ground-truth latent $\mathbf{r} = \mathbf{x}_0 - \hat{\mathbf{x}}_{0|t}$. It selects the $M$ atoms with the highest absolute inner product with $\mathbf{r}$ along with their projection signs:
$$
\{j_1, \dots, j_M\} = \operatorname{top-M}_i |\langle \mathbf{z}^{(i)}, \mathbf{r}\rangle|, \quad s_k = \mathrm{sign}(\langle \mathbf{z}^{(j_k)}, \mathbf{r}\rangle)
$$
These atoms are linearly aggregated and normalized to unit variance:
$$
\mathbf{z}^* = \frac{\sum_{k=1}^M s_k \mathbf{z}^{(j_k)}}{\mathrm{std}\left(\sum_{k=1}^M s_k \mathbf{z}^{(j_k)}\right)}
$$
The decoder evaluates the identical $\mathbf{z}^*$ using only the received indices and signs, advancing the state via $\mathbf{x}_{t-\Delta t} = \mathbf{x}_t - \mathbf{f}_t(\mathbf{x}_t)\Delta t + g_t\sqrt{\Delta t}\mathbf{z}^*$. Here, the drift term $\mathbf{f}_t$ confines the sample to the manifold of natural videos (plausibility), while the codebook innovation $\mathbf{z}^*$ steers the trajectory toward the source video (fidelity).

**3. Multi-Conditioning & GOP Boundary Sharing: Trading Off Bitrate, Anchoring, and Continuity**

To navigate the rate–distortion–perception spectrum across extended sequences, GVCC establishes three conditioning mechanisms:
- **T2V (Text-to-Video)**: Operates without reference frames, allocating $100\%$ of the transmission budget to codebook atoms. It establishes the lowest-bitrate operating point ($\sim 0.00268$ bpp) driven solely by the generative video prior.
- **I2V (Image-to-Video)**: Conditions each GOP on a single reference frame. The initial GOP encodes the source first frame, while subsequent GOPs autoregressively inherit the reconstructed final frame of the preceding GOP. To curb error propagation, it applies tail-frame atom boosting ($M \to M_{\text{tail}}$) and transmits an 8-bit min/max quantized, zlib-compressed tail latent residual.
- **FLF2V (First-Last-Frame-to-Video)**: Conditions each GOP on both its initial and trailing frames using CompressAI's `cheng2020-attn` image codec. Crucially, boundary-sharing GOP chaining reuses the reconstructed trailing frame of $\text{GOP}_n$ directly as the initial anchor of $\text{GOP}_{n+1}$. Consequently, each subsequent GOP requires transmitting only a single anchor frame, halving reference frame overhead across long video streams.

## Key Experimental Results

### Main Results
Evaluated on all seven sequences of the UVG 1080p benchmark against traditional video standards (HEVC HM-16.25, VVC VTM-17.0) and competitive neural/generative codecs (DCVC-RT, GLC-Video, Free-GVC, GNVC-VD).

| Method | Setting | BPP ↓ | PSNR (dB) ↑ | LPIPS-Alex ↓ | DISTS ↓ | VMAF ↑ |
|---|---|---|---|---|---|---|
| **GVCC-T2V** | M=80, K=16384 | 0.00268 | 27.84 | **0.1329** | 0.0815 | 44.25 |
| **GVCC-FLF2V** | M=80, K=16384 | 0.00680 | 31.40 | **0.0872** | **0.0524** | 67.80 |
| **GVCC-I2V** | Capped Tail Res | 0.05230 | 32.83 | 0.0840 | 0.0497 | 67.59 |
| DCVC-RT | q0 (matched rate) | 0.00450 | 30.12 | 0.3130 | 0.2180 | 32.10 |
| DCVC-RT | q21 | 0.00533 | 33.45 | 0.2913 | 0.1872 | 65.88 |
| Free-GVC | t*=250 (CogVideoX) | 0.00578 | 28.12 | 0.1650 | 0.1120 | 41.83 |
| GLC-Video | q0 | 0.00634 | 29.54 | 0.3340 | 0.2310 | 39.79 |
| HEVC | QP45 | 0.00251 | 29.80 | 0.4520 | 0.3120 | 40.51 |
| VVC | QP45 | 0.00146 | 30.45 | 0.4210 | 0.2980 | 42.02 |

### Ablation Study
Ablation of key hyperparameters evaluated on the UVG Beauty sequence (720p, T2V-1.3B):

| Config | Modified Parameter | BPP | PSNR (dB) | LPIPS ↓ | Note |
|---|---|---|---|---|---|
| Default | M=64, K=16384, T=20, g_scale=3.0 | 0.00483 | 31.68 | 0.122 | Optimal balance across metrics |
| Small Codebook | K=1024 | 0.00483 | 31.04 | 0.141 | Reduced search space, weaker residual alignment |
| Large Codebook | K=65536 | 0.00483 | 31.91 | 0.119 | Marginal gain; encode time surges from 90s to 237s |
| Low Steps | T=5 | 0.00120 | 19.30 | 0.576 | High discretization error, severe distortion |
| Medium Steps | T=10 | 0.00240 | 25.10 | 0.514 | Suboptimal perceptual convergence |
| Low Diffusion Scale | g_scale=1.0 | 0.00483 | 30.12 | 0.245 | Insufficient stochastic exploration to guide trajectory |
| High Diffusion Scale | g_scale=5.0 | 0.00483 | 29.30 | 0.597 | Innovation exceeds codebook subspace budget, quality collapses |
| Extreme Diffusion Scale | g_scale=8.0 | 0.00483 | 22.90 | 0.797 | Trajectory completely overpowered by random noise |
| Short GOP | GOP=17 | 0.00510 | 29.80 | 0.224 | Fails to leverage 3D VAE temporal redundancy reduction |

### Key Findings
- **Superior Perceptual Realism at Ultra-Low Bitrates**: At $\sim 0.00268$ bpp, GVCC-T2V attains an LPIPS of 0.1329, reducing perceptual distortion by more than $50\%$ compared to DCVC-RT (0.2913) and HEVC (0.4520). User studies prefer GVCC-T2V over DCVC-RT in $97\%$ of head-to-head comparisons.
- **Narrow Diffusion Scale Operating Window**: $g_{\text{scale}}$ requires careful tuning within $[2.0, 3.0]$. Scaling beyond this regime violates the bit-budget constraint, as $M=64$ atoms cannot span the inflated residual variance, causing sampling divergence.
- **Smooth Inter-GOP Continuity with Boundary Sharing**: In temporal diagnostic stress tests on the Jockey sequence, FLF2V exhibits negligible boundary discontinuity ($\Delta_{\text{boundary}} = +0.0076$ LPIPS), whereas autoregressive I2V produces noticeable seam jumps ($+0.0435$ LPIPS) caused by tail residual quantization discontinuities.

## Highlights & Insights
- **Zero-Shot SDE Formulation for Flow Models**: Establishes a rigorous mathematical bridge between deterministic rectified-flow generation and codebook-driven compression, unlocking zero-shot compression capabilities on modern flow-matching foundation models without retraining.
- **Complementary Division of Labor**: Decouples video synthesis into unconditioned prior drift (maintaining the natural spatio-temporal video manifold) and residual-driven codebook perturbations (guaranteeing source fidelity), achieving robust perception-distortion trade-offs.
- **Boundary-Sharing Dual Anchoring**: The FLF2V interpolation chaining scheme amortizes the transmission overhead of high-resolution boundary frames across GOP transitions, preventing cumulative drift while conserving bitrate.

## Limitations & Future Work
- **High Computational Latency**: Running 20 SDE steps on a 14B DiT requires approximately 90 seconds to encode and 60 seconds to decode a 33-frame GOP on an RTX 6000 Ada GPU, necessitating model distillation or consistency acceleration for real-time deployment.
- **Out-of-Distribution Degradation**: On uncurated out-of-distribution video inputs (e.g., dense text or unnatural face geometries), the generative prior exhibits slight hallucination, leading to lower PSNR compared to in-distribution domains.
- **Imbalanced Bitrate in I2V**: In the autoregressive I2V variant, the uncompressed tail latent residual consumes over $90\%$ of the bitstream, requiring a more efficient and compressible residual coding scheme.

## Related Work & Insights
- **vs Free-GVC (arXiv 2026)**: Free-GVC applies reverse channel coding to CogVideoX-2B, which demands computationally heavy iterative optimization to search for latent codes. In contrast, GVCC directly matches codebook atoms via closed-form inner products within an SDE framework, avoiding online gradient optimization.
- **vs GNVC-VD (arXiv 2025)**: GNVC-VD operates as a hybrid pipeline where an auxiliary neural codec transmits compact latents and a video diffusion model acts as a post-processor. GVCC eliminates auxiliary codecs, allowing the generative model to serve as the unified encoder-decoder backbone.
- **vs Turbo-DDCM (ICML 2025 / arXiv 2025)**: Turbo-DDCM is confined to 2D image diffusion models with explicit Gaussian noise schedules. GVCC generalizes codebook transmission to high-dimensional spatio-temporal rectified flows, solving the lack of stochasticity in flow-based video generators.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant mathematical derivation of the RF-ODE to SDE conversion that unlocks codebook compression on modern flow matching models.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Comprehensive evaluation across full UVG sequences with multiple perceptual metrics, temporal diagnostic suites, and extensive hyperparameter sweeps.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous presentation, clear distinction between plausibility and fidelity mechanisms, and transparent discussion of limitations.
- Value: ⭐⭐⭐⭐☆ Lays a solid theoretical and empirical foundation for future foundation-model-based extreme video compression architectures.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Low-Dimensional Adaptation of Rectified Flow: A Diffusion and Stochastic Localization Perspective](https://en.papernotes.org/NeurIPS2026/image_generation/low-dimensional_adaptation_of_rectified_flow_a_diffusion_and_stochastic_localiza/)
- [\[ECCV 2026\] Generalization and Memorization in Rectified Flow](https://en.papernotes.org/ECCV2026/image_generation/generalization_and_memorization_in_rectified_flow/)
- [\[NeurIPS 2026\] Accelerating Rectified Flow Models via Trajectory-Aware Caching](https://en.papernotes.org/NeurIPS2026/image_generation/accelerating_rectified_flow_models_via_trajectory-aware_caching/)
- [\[ECCV 2026\] Improving Image-to-Image Translation via a Rectified Flow Reformulation](https://en.papernotes.org/ECCV2026/image_generation/improving_image-to-image_translation_via_a_rectified_flow_reformulation/)
- [\[ICCV 2025\] AnyPortal: Zero-Shot Consistent Video Background Replacement](../../ICCV2025/image_generation/anyportal_zero-shot_consistent_video_background_replacement.md)

</div>

<!-- RELATED:END -->
