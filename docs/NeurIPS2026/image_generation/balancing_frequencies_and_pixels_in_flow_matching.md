---
title: >-
  [Paper Note] Balancing Frequencies and Pixels in Flow Matching
description: >-
  [NeurIPS 2026][Image Generation][Flow Matching] Proposes Focal Log-Frequency Loss (f-loss) and scheduled fv-loss to balance spectral learning in pixel flow models, accelerating convergence by up to 40% and improving FID.
tags:
  - NeurIPS 2026
  - Image Generation
  - Flow Matching
  - Spectral Bias
  - Diffusion Models
date: 2026-12-01
content_hash: 2609027480000000
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/balancing_frequencies_and_pixels_in_flow_matching/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/balancing_frequencies_and_pixels_in_flow_matching/) for clean math rendering, diagrams, and cross-venue search.

# Balancing Frequencies and Pixels in Flow Matching

**Conference**: NeurIPS 2026  
**arXiv**: [2609.02748](https://arxiv.org/abs/2609.02748)  
**Code**: [https://github.com/LucasDegeorge/fv-loss](https://github.com/LucasDegeorge/fv-loss)  
**Area**: Image Generation  
**Keywords**: Flow Matching, Spectral Balance, Focal Frequency Loss, Pixel-Space Generation, Spectral Bias  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/balancing_frequencies_and_pixels_in_flow_matching/](https://en.papernotes.org/NeurIPS2026/image_generation/balancing_frequencies_and_pixels_in_flow_matching/)  

## TL;DR
Addressing the issue where standard regression objectives in pixel-space flow matching are overwhelmingly dominated by low-frequency energy, this paper proposes the Focal Log-Frequency Loss ($f$-loss) paired with a dynamic schedule transitioning to pixel-space $v$-loss ($fv$-loss), achieving up to 40% convergence speedup and state-of-the-art ImageNet pixel synthesis without modifying the network architecture.

## Background & Motivation
Natural images exhibit a well-established power spectrum decay approximately following a $1/f^2$ distribution: the vast majority of signal energy resides in the lowest spatial frequencies that govern macro contours and global silhouettes, while perceptually salient structures such as sharp edges and fine-grained textures occupy sparse high-frequency bands with minimal numerical energy. In pixel-space flow matching and diffusion models, standard training objectives uniformly penalize spatial errors using mean squared error or velocity regression losses (e.g., the reformulated $v$-loss in JiT). Consequently, optimization gradients are monopolized by low-frequency residual energy, forcing the network to spend early training fitting smooth macroscopic shapes while severely delaying the acquisition of high-frequency details.

This objective-level imbalance compounds with neural networks' inherent spectral bias—where low-frequency functions are learned significantly faster than high frequencies—causing severe distortion in generative dynamics. Empirical diagnoses reveal that pixel models trained with standard $v$-loss overestimate low frequencies by more than 20% in the power spectrum while suffering an alarming deficit of nearly 60% near the Nyquist limit. Prior remedies typically resort to complex multi-scale cascaded architectures, auxiliary frequency branches, or intricate sampling-time heuristics. While these methods demonstrate the importance of frequency awareness, they disrupt the structural simplicity of standard Transformer backbones and introduce heavy parameter and latency overheads.

This paper identifies that resolving this spectral bottleneck does not require architectural redesign, but rather fundamentally reshaping the optimization signal across training stages: early training urgently demands spectral equalization across all octaves, whereas late training necessitates strict local spatial coherence and sub-pixel phase alignment. **Core idea: introduce the Focal Log-Frequency Loss ($f$-loss)—which normalizes 2D Fourier magnitude residuals by their global peak and compresses them logarithmically as a continuous infinite-band Laplacian pyramid—and couple it with a smooth Sigmoid transition into pixel-space $v$-loss ($fv$-loss), achieving rapid spectral balancing and sharp spatial refinement.**

## Method

### Overall Architecture
The proposed approach operates strictly at the training objective level for pixel-space flow matching without altering the model parameterization or inference flow. Preserving the linear probability path and clean data parameterization ($x$-prediction), the method establishes an orthogonal synergy between frequency-domain and spatial-domain supervision. The end-to-end training process proceeds as follows: the denoised prediction $\bm{x}_\theta$ from the DiT backbone is compared against the clean ground truth target $\bm{x}_1$ in both domains. In the spectral domain, a 2D Discrete Fourier Transform (2D DFT) extracts the residual spectrum, which is processed by the Focal Log-Frequency Loss ($f$-loss) via peak normalization and logarithmic scaling. In the spatial domain, the standard pixel-space $v$-loss penalizes local reconstruction errors. A time-dependent Sigmoid schedule dynamically blends both losses, steering the model from rapid global frequency equalization early on to precise spatial phase locking in later stages.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Noisy Input x_t and Timestep t"] --> B["DiT Backbone Predicts x_θ"]
    B --> C["2D Discrete Fourier Transform (2D DFT)"]
    C --> D["Focal Log-Frequency Loss: f-loss<br/>Peak Normalization + Logarithmic Compression"]
    B --> E["Spatial Pixel Velocity Loss: v-loss<br/>1/(1-t)² Weighted Regression"]
    D --> F["Sigmoid Dynamic Blending Schedule: fv-loss<br/>Early Spectral Balance → Late Spatial Refinement"]
    E --> F
    F --> G["Backpropagation and Optimization"]
```

### Key Designs

**1. Focal Log-Frequency Loss: Equalizing Spectral Octaves and Suppressing Energy Dominance**
Standard mean squared spectral losses remain susceptible to natural image statistics, allowing massive low-frequency residuals to dominate the gradient flow. To systematically counteract this, the paper formulates the $f$-loss with three mutually reinforcing components:
$$
\mathcal{L}_{f} = \sum_{u,v} \frac{1}{(1-t)^{2}} \cdot \frac{e_{u,v}}{\max_{u',v'} e_{u',v'}} \cdot \log\left(1 + \left|\mathcal{F}_{\text{pred}}(u,v) - \mathcal{F}_{\text{target}}(u,v)\right|\right)
$$
where $e_{u,v} = |\mathcal{F}_{\text{pred}}(u,v) - \mathcal{F}_{\text{target}}(u,v)|$ represents the absolute magnitude error at spatial frequency coordinate $(u, v)$. The mechanism incorporates: (1) preserving the flow matching timestep weighting $\frac{1}{(1-t)^2}$ to ensure consistent trajectory optimization dynamics; (2) applying an adaptive focal weight $\frac{e_{u,v}}{\max_{u',v'} e_{u',v'}}$ evaluated via stop-gradient, which dynamically normalizes residual magnitudes across the spectrum to $[0, 1]$ per sample and mitigates inter-sample variance; and (3) a logarithmic compression $\log(1 + e_{u,v})$. This logarithmic transform functions as a continuous generalization of the classical Laplacian pyramid: by linearizing the frequency hierarchy, every doubling of spatial frequency (octave) receives comparable structural weighting, effectively preventing high-energy low-frequency bands from overshadowing high-frequency details.

**2. Dynamic Frequency-to-Pixel Scheduling: Complementing Spectral Balancing with Phase Alignment**
While $f$-loss drastically accelerates early convergence across all frequency bands, Fourier magnitude errors are inherently phase-invariant, meaning they do not penalize spatial displacement or misalignment of local edges and textures. In contrast, pixel-space $v$-loss directly penalizes coordinate-level discrepancies, making it uniquely suited for locking sharp edges into precise spatial locations and ensuring phase coherence. Consequently, training solely with $f$-loss eventually plateaus. The paper resolves this tension through the unified $fv$-loss objective:
$$
\mathcal{L} = w_f \cdot \mathcal{L}_f + w_v \cdot \mathcal{L}_v
$$
where $w_f = \lambda(s)$ and $w_v = 1 - \lambda(s)$, with $\lambda(s)$ implemented as a smooth Sigmoid decay centered at the empirical crossover step $s^\star$ (roughly 200k steps for B/L models and 350k steps for XL models). This design guarantees that the model first leverages $f$-loss to rapidly overcome spectral bias and construct fine structural textures, before seamlessly transitioning to $v$-loss for fine-grained spatial and phase refinement.

### Loss & Training
The framework adopts the clean data $x$-prediction formulation of JiT. Training is conducted using AdamW ($\beta_1=0.9, \beta_2=0.95$, constant learning rate $2\times 10^{-4}$ following 5 warmup epochs) with a batch size of 1024. Diffusion timesteps are sampled from a logit-normal distribution $\text{logit}(t) \sim \mathcal{N}(-0.8, 0.8^2)$. Sampling uses 50 steps of the Heun second-order ODE solver over 50k generated samples. Thanks to highly optimized 2D FFT implementations, $f$-loss adds merely a +4% wall-clock overhead over pure $v$-loss; even with simultaneous computation of both losses in $fv$-loss, the total overhead is only +14%, which is dwarfed by the massive training speedup achieved.

## Key Experimental Results

### Main Results
On the ImageNet $256\times 256$ class-conditional generation benchmark, the proposed $fv$-loss outperforms state-of-the-art pixel flow models across standard, feature-aligned (REPA), and perceptual-loss enhanced regimes using the identical JiT-XL/16 architecture.

| Method | Backbone | REPA | Perceptual | Training Steps | FID ↓ | IS ↑ |
|---|---|---|---|---|---|---|
| JiT-XL/16 (Baseline) | XL/16 | ✗ | ✗ | 750k | 2.21 | 297.4 |
| **Ours ($fv$-loss)** | XL/16 | ✗ | ✗ | 750k | **2.13** | 290.3 |
| EPG (ICLR 2026) | XL/16 | ✓ | ✗ | 1000k | 2.04 | 283.2 |
| PixelFlow (2025) | XL/4 | ✓ | ✗ | 1600k | 1.98 | 282.1 |
| DiP (CVPR 2026) | XL/16 | ✓ | ✗ | 1600k | 1.98 | 282.9 |
| PixNerd (ICLR 2026) | XL/16 | ✓ | ✗ | 1600k | 1.95 | 298.0 |
| DeCo (CVPR 2026) | XL/16 | ✓ | ✗ | 1600k | 1.90 | 303.0 |
| **Ours ($fv$-loss + REPA)** | XL/16 | ✓ | ✗ | **750k** | **1.87** | 301.0 |
| PixelGen (2026) | XL/16 | ✓ | ✓ | 800k | 1.83 | 293.6 |
| **Ours ($fv$-loss + REPA + Perc.)** | XL/16 | ✓ | ✓ | **500k** | **1.83** | **323.4** |

### Ablation Study
The table below contrasts the guided FID trajectories across epochs on JiT-B/16 and JiT-L/16 models at $256\times 256$ resolution, demonstrating the behavior of each loss regime over time.

| Configuration | Epoch 80 (Early) | Epoch 200 (Mid) | Epoch 320 (Final) | Description |
|---|---|---|---|---|
| **JiT-B/16: $v$-loss** | 8.44 | 4.52 | 4.11 | Baseline pixel regression, sluggish early convergence |
| **JiT-B/16: $f$-loss** | 6.82 | 4.54 | 4.23 | Fast early drop, plateaus without phase alignment |
| **JiT-B/16: $fv$-loss** | **7.05** | **4.20** | **3.95** | Best trade-off, superior early and final generation |
| **JiT-L/16: $v$-loss** | 5.40 | 2.98 | 2.63 | Larger model baseline |
| **JiT-L/16: $f$-loss** | 4.34 | 2.92 | 2.58 | Substantial early lead |
| **JiT-L/16: $fv$-loss** | **3.93** | **2.82** | **2.55** | Dominates throughout, breaking the 2.55 barrier |

In schedule ablation experiments (Table 3), the proposed Sigmoid switch achieves the top FID of 3.95; reversing the schedule (early pixel, late frequency) degrades FID sharply to 4.30. In decomposition ablations (Table 9), the continuous log-formulation (FID 41.78 unguided) decisively outperforms discrete multi-band Laplacian partitions ($4\times 4$ bands: FID 43.79; coarse $2\times 4$ bands: FID 47.48).

### Key Findings
- **Drastic Early Convergence Acceleration**: At Epoch 80, $fv$-loss slashes guided FID on JiT-L/16 from 5.40 to 3.93 (a 27.2% relative gain). Intricate textures such as straw thatch roofs and feline fur stripes emerge in tens of thousands of steps, dramatically curtailing debugging and validation iterations.
- **Orthogonal Synergy with Representation Alignment**: When paired with REPA alignment, $fv$-loss achieves an FID of 1.87 in 750k steps, beating DeCo's 1.90 which required 1.6M steps (more than $2\times$ compute savings). Adding perceptual loss matches PixelGen's 1.83 FID in 500k vs. 800k steps, while elevating Inception Score from 293.6 to 323.4.
- **Cross-Backbone Generalizability**: Validated on PixelDiT, $fv$-loss records FIDs of 10.18, 6.88, and 5.92 at 200k, 400k, and 600k steps, outperforming baseline $v$-loss (15.09, 10.60, 10.25) by nearly a $2\times$ convergence speedup.

## Highlights & Insights
- **Reinterpreting Logarithmic Spectral Loss as a Continuous Laplacian Pyramid**: The formulation mathematically illuminates how logarithmic compression $\log(1+e_{u,v})$ establishes equal octave weighting across scales. A standard 2D FFT replaces cumbersome multi-branch image pyramids with minimal code and zero auxiliary parameters.
- **Decoupling Frequency Magnitude and Spatial Phase Dynamics**: The paper provides a clear conceptual taxonomy: Fourier magnitude equalizes the global spectral hierarchy to bypass low-frequency dominance, while spatial pixel regression enforces local phase locking and boundary sharpness. Harmonizing both via scheduled transition provides a foundational blueprint for generative loss design.
- **Pure Drop-In Optimization Upgrade**: Unlike concurrent works requiring architectural modifications, specialized sub-networks, or complex temporal schedulers, $fv$-loss is entirely architecture-agnostic and functions as a drop-in replacement for any pixel-space flow model.

## Limitations & Future Work
- **Empirical Transition Crossover Calibration**: The optimal crossover step $s^\star$ currently relies on empirical identification of intersecting FID curves on validation checkpoints. Developing an automated, gradient-norm or spectral-entropy-driven adaptive weighting mechanism remains an open question.
- **Attenuated Gains in Latent Space**: As evidenced by SiT experiments in the appendix, pre-trained VAE encoders already compress away substantial high-frequency content, rendering frequency rebalancing less impactful in latent diffusion than in direct pixel synthesis.
- **Direct Phase Modeling in the Spectral Domain**: The current framework relies on the pixel-domain $v$-loss to restore phase coherence; constructing explicit, differentiable phase-sensitive regularizers directly in the Fourier domain is a promising theoretical frontier.

## Related Work & Insights
- **vs JiT (Back to Basics, 2025)**: JiT pioneered stable pixel-space flow matching with $x$-prediction, but remained vulnerable to $1/f^2$ spectral bias; this paper adopts its clean architecture and rectifies its optimization dynamics via $fv$-loss with virtually zero overhead.
- **vs DeCo (CVPR 2026) / DDT (CVPR 2026)**: DeCo decouples frequencies using dual-branch neural architectures and dedicated cross-attention; this work proves that objective-level spectral rebalancing achieves superior generative fidelity and cuts training steps by more than half without modifying a single layer.
- **vs Focal Frequency Loss (ICCV 2021)**: Prior focal frequency loss operates on uncompressed raw spectral errors, leading to optimization instability; the logarithmic octave compression and adaptive maximum normalization introduced here prove critical for training stability and performance.

## Rating
- Novelty: ⭐⭐⭐⭐ [Compelling physical insight linking $1/f^2$ image energy decay with continuous Laplacian pyramids and dynamic phase scheduling]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across B/L/XL scales, 256/512 resolutions, spectral analyses, wall-clock timing, and architecture transfers]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally clear motivation, rigorous mathematical grounding, and visually compelling empirical diagnostics]
- Value: ⭐⭐⭐⭐⭐ [A highly effective, plug-and-play training objective for modern VAE-free, end-to-end pixel generative modeling]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Are we really tilting? The mechanics of reward guidance in flow and diffusion models](are_we_really_tilting_the_mechanics_of_reward_guidance_in_generative_models.md)
- [\[NeurIPS 2026\] Contextual Flow Matching: Adaptive Step Selection in Flow Models](https://en.papernotes.org/NeurIPS2026/image_generation/contextual_flow_matching_adaptive_step_selection_in_flow_models/)
- [\[NeurIPS 2026\] Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models](reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m.md)
- [\[NeurIPS 2026\] Debiased Counterfactual Generation via Flow Matching from Observations](https://en.papernotes.org/NeurIPS2026/image_generation/debiased_counterfactual_generation_via_flow_matching_from_observations/)
- [\[NeurIPS 2026\] Drift Flow Matching](https://en.papernotes.org/NeurIPS2026/image_generation/drift_flow_matching/)

</div>

<!-- RELATED:END -->
