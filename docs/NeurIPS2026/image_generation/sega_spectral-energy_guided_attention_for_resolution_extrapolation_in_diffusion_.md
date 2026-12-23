---
title: >-
  [Paper Note] SEGA: Spectral-Energy Guided Attention for Resolution Extrapolation in Diffusion Transformers
description: >-
  [NeurIPS 2026][Image Generation][Diffusion Transformers] SEGA dynamically scales RoPE components based on intermediate latent spectral energy to achieve training-free high-resolution extrapolation in DiTs.
tags:
  - NeurIPS 2026
  - Image Generation
  - Diffusion Transformers
  - Resolution Extrapolation
  - RoPE
date: 2026-10-30
content_hash: 7c8e9f2a1b4d3e5a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/sega_spectral-energy_guided_attention_for_resolution_extrapolation_in_diffusion_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/sega_spectral-energy_guided_attention_for_resolution_extrapolation_in_diffusion_/) for clean math rendering, diagrams, and cross-venue search.

# SEGA: Spectral-Energy Guided Attention for Resolution Extrapolation in Diffusion Transformers

**Conference**: NeurIPS 2026  
**arXiv**: [2605.22668](https://arxiv.org/abs/2605.22668)  
**OpenReview**: [https://openreview.net/forum?id=IUujREirW0](https://openreview.net/forum?id=IUujREirW0)  
**Code**: [https://rajabi2001.github.io/sega/](https://rajabi2001.github.io/sega/)  
**Area**: Image Generation  
**Keywords**: Diffusion Transformers, Resolution Extrapolation, Rotary Position Embedding, Spectral Energy Guidance, Training-Free High-Resolution Synthesis  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/sega_spectral-energy_guided_attention_for_resolution_extrapolation_in_diffusion_/](https://en.papernotes.org/NeurIPS2026/image_generation/sega_spectral-energy_guided_attention_for_resolution_extrapolation_in_diffusion_/)  

## TL;DR
Addressing attention dilution and frequency imbalance when extrapolating Diffusion Transformers beyond their training resolutions, SEGA introduces a training-free framework that dynamically scales individual RoPE dimensions according to the latent's spectral energy, dramatically improving both global structural coherence and fine-detail fidelity.

## Background & Motivation
Diffusion Transformers (DiTs), such as Flux and Qwen-Image, have set new quality standards for text-to-image synthesis. However, their practical application is heavily bottlenecked by the fixed resolution ranges seen during training (typically between $1024^2$ and $2048^2$). When practitioners attempt to directly extrapolate these pretrained models to ultra-high resolutions (e.g., $4096^2$ or beyond 36 megapixels) at inference time, image generation quality drops severely, manifesting as catastrophic structural collapse, severe repetitive object artifacts, and washed-out textures. While supervised fine-tuning or training native high-resolution models can resolve these issues, it remains prohibitively constrained by the scarcity of high-resolution image pairs, the quadratic computational burden of extended token sequences, and model-specific training overhead. Consequently, developing training-free direct-inference extrapolation techniques has become a central objective.

In RoPE-based DiT architectures, this extrapolation failure originates primarily in positional encoding. As the 2D token grid expands, relative coordinate offsets deviate dramatically from the training distribution, spreading attention weights thinly across distant positions. This attention dilution degrades spatial discrimination. Existing training-free methods adapted from long-context LLMs (such as NTK-aware scaling and YaRN) attempt to compensate by scaling attention logits uniformly alongside base frequency adjustments. However, in 2D visual domains, individual RoPE dimensions are inherently tied to specific spatial wavelengths: long-wavelength dimensions govern macroscopic layout and semantic structure, whereas short-wavelength dimensions encode fine-grained local textures. Uniform static scaling inevitably triggers an unfavorable trade-off: over-scaling causes high-frequency ringing and structural fractures, while under-scaling induces attention diffusion and over-smoothing. Crucially, the latent's spectral distribution evolves dynamically across denoising timesteps (shifting from high-entropy white noise to structured visual energy) and varies substantially across prompts of differing visual complexity.

This paper's core insight is to construct an explicit duality between the latent's spatial-frequency energy and the attention sensitivity of individual RoPE dimensions. Since RoPE dimensions correspond to concrete spatial wavelengths, attention scaling should be dynamically governed by the empirical energy present in each frequency band at each denoising step. **Core idea: introduce SEGA (Spectral-Energy Guided Attention), a training-free framework that performs lightweight 2D Fast Fourier Transforms on intermediate latents at each denoising step, adaptively modulating per-dimension RoPE scaling via axis-wise energy profiles and Wiener entropy spectral flatness gating.**

## Method

### Overall Architecture
SEGA operates as a plug-and-play, training-free inference-time mechanism integrated directly into the RoPE transformation within DiT self-attention blocks. At each denoising timestep $t$, SEGA extracts spectral priors from the intermediate latent representations to dynamically synthesize dimension-wise, directionally decoupled attention scaling modulators.

The execution pipeline consists of three sequential stages: first, the input latent is channel-averaged and spatially zero-centered before a single 2D Fast Fourier Transform (2D FFT) extracts orthogonal 1D axis-wise profiles and an omnidirectional radial profile; second, the axis-wise log-energy is standardized into zero-mean dimension-specific corrections, while the radial profile's Wiener entropy provides a global gate governing modulation amplitude; finally, the composite dynamic modulator scales the query and key rotary embeddings alongside the resolution extrapolation ratio, adaptively focusing attention across all spatial frequency bands.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Intermediate Latent Z<br/>(H×W×C Spatial Grid)"] --> B["Stage 1: Lightweight Latent Spectral Analysis<br/>2D FFT Extracts Axis and Radial Profiles"]
    B --> C["Stage 2: Per-Dimension RoPE Energy Modulation<br/>Wavelength Alignment + Wiener Entropy Gating"]
    C --> D["Stage 3: Spectral-Adaptive Attention Scaling<br/>Modulate Q/K Embeddings & Compute Attention"]
    D --> E["High-Resolution Synthesized Latent<br/>Balanced Global Coherence & Fine Textures"]
```

### Key Designs

**1. Lightweight Latent Spectral Analysis: Directional Decoupling and Scale Aggregation**

To accommodate anisotropic high-resolution aspect ratios (such as ultra-wide panoramas versus tall portraits), global scalar scaling fails to treat height and width axes appropriately. SEGA starts from the latent hidden state $\mathbf{Z} \in \mathbb{R}^{H \times W \times C}$, averages across channels, and subtracts the spatial mean to produce a zero-centered 2D representation $\tilde{\mathbf{M}} \in \mathbb{R}^{H \times W}$. A single 2D FFT produces the power spectrum $|\mathcal{F}_{\text{2D}}[\tilde{\mathbf{M}}]|^2$. Two complementary spectral views are then derived in parallel: marginalizing the orthogonal frequency dimension yields 1D axis-wise energy profiles $\mathcal{E}_H$ and $\mathcal{E}_W$, which map spectral energy along individual spatial axes; simultaneously, averaging energy within concentric annular rings produces the rotation-invariant radial profile $\mathcal{E}_{\text{iso}}$, characterizing the overall distribution across spatial scales. This analytical stage incurs less than 1% computational overhead and requires zero learnable parameters.

**2. Per-Dimension RoPE Energy Modulation: Wavelength Alignment and Zero-Mean Redistribution**

Conventional approaches apply identical scaling multipliers across all rotary dimensions, ignoring the fact that each RoPE dimension $d$ governs attention sensitivity at a specific spatial wavelength $T_d = 2\pi / \theta_d$. SEGA maps each RoPE dimension to its corresponding spatial frequency band in the axis-wise profile $\mathcal{E}_a$, retrieves the log-energy $\hat{E}_d^{(a)}$, and performs cross-dimension standardization:

$$z_d^{(a)} = \frac{\hat{E}_d^{(a)} - \mu^{(a)}}{\nu^{(a)}}$$

To ensure that the total attention energy is not systematically shifted, SEGA applies a non-linear hyperbolic tangent transform to form a strictly zero-sum per-dimension correction ($ \sum_d s_d^{(a)} = 0 $):

$$s_d^{(a)} = \tanh(z_d^{(a)}) - \mathbb{E}[\tanh(z^{(a)})]$$

Under this scheme, rotary dimensions residing in low-energy spatial frequency bands yield $s_d^{(a)} < 0$, which increases attention scaling to preserve positional discrimination; conversely, dimensions residing in over-represented bands receive reduced scaling, effectively preventing high-frequency ringing and structural artifacts.

**3. Wiener Entropy Gating: Denoising Phase Awareness**

Different denoising phases exhibit distinct structural properties. In early steps, the latent is dominated by high-entropy Gaussian white noise with an essentially flat spectrum, where aggressive frequency-specific scaling risks cementing spurious noise patterns into permanent structural errors. In later steps, coherent macro structures emerge, concentrating spectral energy into distinct bands where targeted frequency modulation is most beneficial. SEGA computes the spectral flatness (Wiener entropy, the ratio of geometric to arithmetic means) from the radial profile $\mathcal{E}_{\text{iso}}$:

$$\mathrm{SF}(\mathcal{E}_{\text{iso}}) = \frac{\exp\left(\frac{1}{n_{\text{bins}}} \sum_{b=0}^{n_{\text{bins}}-1} \ln \mathcal{E}_{\text{iso}}[b]\right)}{\frac{1}{n_{\text{bins}}} \sum_{b=0}^{n_{\text{bins}}-1} \mathcal{E}_{\text{iso}}[b]} \in (0, 1]$$

This spectral flatness metric is remapped via a non-linear gate into a scalar amplitude factor $\sigma$:

$$\sigma = 1 - \left[\mathrm{SF}(\mathcal{E}_{\text{iso}})\right]^\gamma \in [0, 1]$$

The exponent $\gamma \ge 1$ (set to 1.5 empirically) dictates gate activation sensitivity. Early in denoising, high spectral flatness keeps $\sigma \to 0$, causing SEGA to safely fall back to baseline scaling; as visual structure resolves and spectral entropy drops, $\sigma \to 1$, applying the dimension-wise modulation at full strength.

**4. Spectral-Adaptive Attention Scaling: End-to-End Integration**

The final per-dimension RoPE scaling term $m_d^{(a)}$ synthesizes the baseline resolution extrapolation ratio $m_{\text{ref}} = (R_{\text{target}} / R_{\text{train}})^\kappa$ (with $\kappa = 0.08$) and the dynamic modulator:

$$m_d^{(a)} = m_{\text{ref}} \cdot \mathcal{M}_d^{(a)}(\mathbf{Z}) = m_{\text{ref}} \cdot \left(1 - \sigma \cdot s_d^{(a)}\right)$$

During the self-attention forward pass, this multiplier scales the query and key embedding vectors directly:

$$\boldsymbol{f}^{\text{SEGA}}(\mathbf{x}, n, d) = m_d^{(a)} \cdot \boldsymbol{f}^{\text{RoPE}}(\mathbf{x}, n, d)$$

By modulating query and key vectors prior to dot-product attention rather than multiplying full attention matrices post-softmax, SEGA retains seamless compatibility with optimized attention backends (e.g., FlashAttention) while dynamically reshaping spatial attention focus.

### Loss & Training
SEGA is an entirely training-free, direct-inference framework requiring no backpropagation, weight fine-tuning, or prompt optimization. By default, it builds upon a 2D-adapted variant of NTK-aware frequency scaling ($b' = b \cdot s^{2D/(D-2)}$). Hyper-parameters are globally fixed to $\gamma = 1.5$ and $\kappa = 0.08$, remaining robust across prompts, aspect ratios, and target resolutions without per-image tuning.

## Key Experimental Results

### Main Results
Quantitative evaluations were performed on the Aesthetic-4K benchmark using two state-of-the-art open-source DiT backbones: Flux and Qwen-Image. Target resolutions spanned $2048 \times 4096$, $4096 \times 2048$, $3072 \times 3072$, and $4096 \times 4096$. Metrics evaluated include human aesthetic alignment (ImageReward, PickScore, HPSv2), semantic alignment (CLIP Score), perceptual quality (MUSIQ, CLIP-IQA), and distribution fidelity (FID and patch-based $\text{FID}_p$). The table below highlights performance on Flux across asymmetric ($2048 \times 4096$) and extreme square ($4096 \times 4096$) resolutions:

| Resolution & Method | IR↑ | PS↑ | CS↑ | MSQ↑ | FID↓ | $\text{FID}_p$↓ |
|---|---|---|---|---|---|---|
| **$2048 \times 4096$** | | | | | | |
| Base (Flux Direct) | 0.39 | 21.64 | 27.32 | 52.96 | 158.86 | 67.31 |
| HiFlow (Multi-stage Flow Guidance) | 1.14 | 22.61 | 27.72 | 44.30 | 152.24 | 69.23 |
| I-Max (Projected Flow Extrapolation) | 1.11 | 22.71 | 27.60 | 32.58 | 157.82 | 68.21 |
| ScaleDiff (Cascaded Diffusion) | 1.17 | 22.84 | 29.03 | **55.84** | 157.62 | 72.21 |
| YaRN (Uniform Scaling) | 0.97 | 22.63 | 28.48 | 52.30 | 156.97 | 83.35 |
| DyPE (Dynamic Timestep Extrapolation) | 1.10 | 22.90 | 28.87 | 53.35 | 159.81 | 85.12 |
| UltraImage (Dominant Frequency Shift) | 0.82 | 22.41 | 28.57 | 55.40 | 157.33 | 59.19 |
| **SEGA (Ours)** | **1.21** | **22.91** | **29.18** | 53.65 | **151.93** | **64.54** |
| **$4096 \times 4096$** | | | | | | |
| Base (Flux Direct) | -0.72 | 20.31 | 25.34 | 26.52 | 183.33 | 121.93 |
| HiFlow | **1.26** | 23.17 | 28.40 | 33.37 | 155.56 | 60.70 |
| I-Max | **1.26** | 23.10 | 28.45 | 26.36 | 151.74 | 64.06 |
| YaRN | 0.88 | 22.21 | 28.30 | 42.87 | 160.48 | 98.52 |
| DyPE | 1.01 | 22.56 | 28.79 | 43.23 | 156.21 | 97.88 |
| UltraImage | 0.61 | 21.74 | 28.16 | 43.61 | 167.04 | 63.91 |
| **SEGA (Ours)** | **1.26** | **23.18** | **29.22** | **45.73** | **150.05** | **51.28** |

Experiments on Qwen-Image corroborate these findings: at $4096^2$, SEGA attains an ImageReward of 1.51 (substantially outperforming DyPE's 0.97 and UltraImage's 0.81) and a MUSIQ score of 45.03, establishing a decisive state of the art for direct-inference high-resolution generation.

### Ablation Study
To isolate the contribution of each algorithmic component, systematic ablations were conducted on Flux at $4096 \times 4096$ resolution, comparing profile designs, gating mechanisms, and base extrapolation choices:

| Configuration / Variant | IR↑ | PS↑ | HPS↑ | CS↑ | MSQ↑ | CQA↑ | FID↓ |
|---|---|---|---|---|---|---|---|
| NTK + Fixed Scaling | 0.66 | 22.10 | 0.270 | 28.38 | 42.21 | 0.690 | 162.92 |
| SEGA Axis-only (without Wiener Gating) | 1.15 | 23.05 | 0.290 | 28.86 | 44.08 | 0.701 | 152.98 |
| SEGA Global-only (without Axis Decoupling) | 1.13 | 22.89 | 0.286 | 28.81 | 43.55 | 0.671 | 153.58 |
| Substituted Base: YaRN + SEGA | 0.94 | 22.21 | 0.280 | 28.23 | 44.36 | 0.707 | 159.80 |
| Substituted Base: DyPE + SEGA | 1.18 | 22.78 | 0.287 | 28.84 | 45.18 | 0.720 | 154.51 |
| **Full SEGA (NTK + Axis + Global)** | **1.26** | **23.25** | **0.291** | **29.22** | **45.72** | **0.725** | **150.05** |

### Key Findings
- **Dynamic spectral guidance is vital for extreme resolutions**: Replacing static scaling with dynamic spectral guidance drives ImageReward from 0.66 to 1.26 and slashes FID from 162.92 to 150.05, confirming that uniform attention scaling cannot bridge the 2D visual extrapolation gap.
- **Axis-wise and global profiles are strictly complementary**: Relying solely on axis-wise energy profiles (Axis-only) or global Wiener entropy gating (Global-only) improves over static baselines, but their combination is required to suppress early noise amplification while ensuring precise late-stage directional compensation.
- **Choice of base frequency allocation is decisive**: Adapting SEGA over 2D-modified NTK achieves the most coherent layouts. YaRN's piece-wise frequency blending disrupts continuous 2D geometry, yielding noticeably degraded FID (159.80).

## Highlights & Insights
- **Rigorous Duality between RoPE Dimensions and Spatial Frequencies**: Grounds RoPE attention scaling on sound 2D Fourier analysis, replacing empirical heuristic tuning with principled, content-aware frequency allocation.
- **Wiener Entropy as a Natural Phase Transition Detector**: Exploits spectral flatness to smoothly track the diffusion model's phase transition from unstructured white noise to structured imagery, dispensing with manual, rigid timestep schedules.
- **Robust Generalization across Asymmetric Aspect Ratios**: Directionally decoupled 1D axis-wise integrations ensure that extreme non-square aspect ratios receive tailored horizontal and vertical attention guidance, presenting high utility for video generation.

## Limitations & Future Work
- **Computational Overhead of Extended Sequence Attention**: While SEGA avoids multi-stage cascade sampling, generating at $4096^2$ still requires processing tens of thousands of latent tokens, where global attention memory footprints remain significant.
- **Potential Spectral Drift in Deep Sampling Schedules**: Under very long sampling trajectories (>100 steps), high-frequency spectral estimates may exhibit minor sensitivity to localized patterns, pointing toward future exploration of wavelet multiresolution transforms.
- **Extension to Spatiotemporal Video Transformers**: The 2D spatial spectral decomposition naturally suggests extending to 3D spatiotemporal Fourier volumes, potentially tackling joint spatial and temporal length extrapolation in video DiTs.

## Related Work & Insights
- **vs YaRN / LongRoPE**: Established language extrapolation methods assume 1D monotonic token sequences and rely on fixed frequency partition ramps. SEGA demonstrates that 2D visual grids require dynamic spectral balancing to prevent geometric collapse.
- **vs HiFlow / I-Max / ScaleDiff**: Existing multi-stage guidance techniques demand generating low-resolution anchor trajectories, substantially inflating sampling latency and tethering final quality to base-resolution errors. SEGA operates via clean single-stage direct inference.
- **vs UltraImage / DyPE**: UltraImage scales attention purely as a static function of target resolution, and DyPE uses heuristic timestep scheduling without sensing image complexity. SEGA achieves dual adaptivity across both timesteps and content complexity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegant, theoretically grounded dual-domain formulation linking RoPE geometry to spatial Fourier energy.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive benchmarks across Flux and Qwen architectures, four extreme resolutions, and diverse evaluation metrics with rigorous ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical derivations, coherent motivation, and structured empirical validation.
- Value: ⭐⭐⭐⭐⭐ Highly practical, zero-training plug-and-play solution unlocking ultra-high-resolution visual synthesis on pre-trained DiTs.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers](pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers.md)
- [\[NeurIPS 2026\] PDE-SSM: A Spectral State Space Approach to Spatial Mixing in Diffusion Transformers](https://en.papernotes.org/NeurIPS2026/image_generation/pde-ssm_a_spectral_state_space_approach_to_spatial_mixing_in_diffusion_transform/)
- [\[NeurIPS 2026\] Permutation-Invariant Spectral Learning via Dyson Diffusion](https://en.papernotes.org/NeurIPS2026/image_generation/permutation-invariant_spectral_learning_via_dyson_diffusion/)
- [\[ICCV 2025\] EDiT: Efficient Diffusion Transformers with Linear Compressed Attention](../../ICCV2025/image_generation/edit_efficient_diffusion_transformers_with_linear_compressed_attention.md)
- [\[CVPR 2026\] Gated Condition Injection without Multimodal Attention: Towards Controllable Linear-Attention Transformers](../../CVPR2026/image_generation/gated_condition_injection_without_multimodal_attention_towards_controllable_line.md)

</div>

<!-- RELATED:END -->
