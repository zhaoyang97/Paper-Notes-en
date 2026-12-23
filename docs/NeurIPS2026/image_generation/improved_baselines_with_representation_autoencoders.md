---
title: >-
  [Paper Note] Improved Baselines with Representation Autoencoders
description: >-
  [NeurIPS 2026][Image Generation][Representation Autoencoder] RAEv2 improves representation autoencoders via parameter-free multi-layer sum aggregation, complementary RAE-REPA synergy, and zero-cost self-guidance via x-prediction reparameterization.
tags:
  - NeurIPS 2026
  - Image Generation
  - Representation Autoencoder
  - Diffusion Transformers
  - Self-Guidance
date: 2026-10-25
content_hash: f27b13400eecf251
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/improved_baselines_with_representation_autoencoders/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/improved_baselines_with_representation_autoencoders/) for clean math rendering, diagrams, and cross-venue search.

# Improved Baselines with Representation Autoencoders

**Conference**: NeurIPS 2026  
**arXiv**: [2605.18324](https://arxiv.org/abs/2605.18324)  
**Area**: Image Generation  
**Keywords**: Representation Autoencoders, Diffusion Transformers, Multi-layer Aggregation, Representation Alignment, Self-Guidance  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/improved_baselines_with_representation_autoencoders/](https://en.papernotes.org/NeurIPS2026/image_generation/improved_baselines_with_representation_autoencoders/)  

## TL;DR
RAEv2 simplifies and supercharges Representation Autoencoders (RAE) by adopting parameter-free multi-layer feature addition, uncovering a complementary semantic-spatial mechanism between RAE and REPA, and repurposing the REPA head into a zero-overhead $x$-prediction self-guidance module, yielding over 10× faster convergence and a state-of-the-art 1.06 gFID in just 80 epochs on ImageNet-256.

## Background & Motivation
Representation Autoencoders (RAE) have emerged as an appealing alternative to standard Variational Autoencoders (VAEs) for training Diffusion Transformers, driving vision generation closer to a unified tokenization space for both visual understanding and generation. However, RAE faces severe practical hurdles: its image reconstruction quality significantly lags behind specialized VAEs; prior works conventionally rely solely on the final-layer features of a vision encoder, discarding lower-level geometric and spatial cues; and mitigating these reconstruction defects has historically required tedious encoder fine-tuning or specialized extra data distributions.

Simultaneously, a prevailing belief in the community has suggested that RAE obsoletes representation alignment (REPA), presuming that since the pretrained encoder is already utilized as the input latent space, distilling the same representation into intermediate diffusion layers represents a wasteful skip connection. Compounding this, RAE models struggle with standard classifier-free guidance (CFG), requiring AutoGuidance (AG) which trains a secondary, weaker diffusion model as an unconditional baseline—significantly complicating the training pipeline and inflating inference cost.

This paper systematically revisits these core assumptions through large-scale empirical exploration across 27 vision encoders. **The core idea is to aggregate the last $K$ encoder layers via parameter-free addition to boost reconstruction, leverage REPA to regularize intermediate token-token spatial structure complementarily with RAE semantics, and reparameterize the intermediate REPA head as an $x$-prediction internal self-guidance signal that eliminates both secondary models and duplicate forward passes.**

## Method

### Overall Architecture
RAEv2 comprises an end-to-end framework integrating representation feature aggregation, flow-matching diffusion modeling, and self-guided sampling. Given an input image, a frozen pretrained vision foundation encoder (such as DINOv3-L) extracts patch embeddings across depth. Instead of using only the final layer, a multi-layer sum (MLS) over the last $K$ layers generates a compact latent token grid that preserves spatial and channel dimensions without expanding sequence length. A DiTDH-XL flow-matching backbone processes the noisy latent representations; simultaneously, intermediate representations from block 8 are mapped via a lightweight REPA head trained with an $x$-prediction objective to directly reconstruct the clean latent representation. During sampling, the full model's $x$-prediction and the REPA head's weaker prediction are contrasted via internal guidance, producing high-fidelity generative guidance within a single forward evaluation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IMG["Input Image I"] --> ENC["Pretrained Vision Encoder<br/>(DINOv3-L, 24 Layers)"]
    ENC --> D1["Multi-Layer Feature Summation<br/>Sum last K layers: x = ∑ z_l"]
    D1 --> LAT["Compact Latent x ∈ R^{N×d}"]
    LAT --> DEC["RAE Decoder<br/>High-Fidelity Reconstruction"]
    LAT --> FLOW["Flow Matching Perturbed Latent x_t"]
    FLOW --> DIT_EARLY["DiTDH-XL Early Transformer<br/>Intermediate features h (Block 8)"]
    DIT_EARLY --> D2["RAE & REPA Complementary Synergy<br/>REPA head h_phi predicts clean x_hat_repa"]
    DIT_EARLY --> DIT_LATE["DiTDH-XL Deep Transformer<br/>Full model predicts x_hat_full"]
    D2 --> D3["Zero-Cost Internal Guidance via x-prediction<br/>x_hat_guided = x_hat_full + w·(x_hat_full - x_hat_repa)"]
    DIT_LATE --> D3
    D3 --> OUT["Convert to velocity v_t / ODE Solver Step"]
```

### Key Designs

**1. Multi-Layer Feature Summation: Overcoming Top-Layer Reconstruction Degradation**

To resolve the issue where the final layer of a pretrained vision encoder discards spatial and textural details essential for pixel reconstruction, RAEv2 explores parameter-free multi-layer feature combination. Naive concatenation along sequence length explodes token count to $KN$, drastically inflating transformer compute; channel-wise concatenation scales feature dimension to $Kd$, hindering diffusion optimization.

RAEv2 employs a simple Multi-Layer Sum (MLS), summing the token representations across the final $K$ layers of an $L$-layer encoder:

$$\boldsymbol{x} = \sum_{\ell=L-K+1}^{L} \boldsymbol{z}_{\ell} \in \mathbb{R}^{N \times d}$$

In high-dimensional representation spaces, addition preserves the geometric structure of the underlying subspaces without introducing distortion or variance. Compared to multi-layer random projection (MLR), MLS consistently avoids projection degradation. Scaling $K$ (e.g., $K=23$ for DINOv3-L) monotonically improves reconstruction quality (reducing rFID from 0.60 to 0.18 and raising PSNR to 27.03 dB) while preserving ImageNet linear probing classification performance at ~85.2%, thereby delivering a dual-purpose representation for understanding and generation.

**2. RAE & REPA Complementary Synergy: Decoupling Global Semantics from Spatial Attention Regularization**

Addressing the assumption that RAE makes REPA obsolete, the authors analyze Pearson correlations between generation performance (gFID) and encoder properties across 27 vision foundation models. The empirical analysis demonstrates that RAE and REPA function via complementary mechanisms: RAE performance strongly correlates with global semantic capability (linear probing accuracy LP has $|r|=0.81$ with gFID, while local distance similarity LDS has $|r|=0.13$). Conversely, standalone REPA paired with standard VAE relies on spatial structure regularization ($|r|=0.89$ for LDS, and anticorrelated with LP).

When combining RAE with REPA at intermediate depth (block 8 with weight $\lambda=0.5$), RAE supplies a semantically rich latent space while REPA regularizes the token-to-token spatial self-similarity structure within the diffusion backbone. The composite correlation between gFID and the average of normalized LP and LDS reaches $|r|=0.83$. This synergy explains why stronger encoders excelling in both global semantics and spatial structure—such as DINOv3-L—yield superior generation performance under RAEv2, whereas previous RAE recipes favored weaker backbones like DINOv2-B.

**3. Zero-Cost Internal Guidance via x-prediction: Eliminating Secondary Models and Extra Forward Passes**

Because RAE does not align well with conventional CFG, previous setups relied on AutoGuidance (AG), necessitating an independently trained weaker diffusion model. RAEv2 leverages the insight that the target in RAE is already the clean encoder representation $\boldsymbol{x} = E(\boldsymbol{I})$. The intermediate REPA projection head $h_\phi(\boldsymbol{h})$ mapping block 8 hidden features is inherently predicting the clean latent:

$$\hat{\boldsymbol{x}}_{\text{repa}} = h_{\phi}(\boldsymbol{h})$$

Because $h_\phi$ accesses only early-stage representations, its prediction is naturally weaker than the full network's prediction. By reparameterizing the diffusion backbone's output to also predict the clean representation $\hat{\boldsymbol{x}}_{\text{full}}$ directly instead of velocity, the REPA head serves as the weaker baseline for internal guidance:

$$\hat{\boldsymbol{x}}_{\text{guided}} = \hat{\boldsymbol{x}}_{\text{full}} + w \cdot (\hat{\boldsymbol{x}}_{\text{full}} - \hat{\boldsymbol{x}}_{\text{repa}})$$

The guided prediction is converted back to velocity via $\boldsymbol{v} = (\boldsymbol{x}_t - \hat{\boldsymbol{x}}_{\text{guided}})/t$ for numerical ODE integration. Because the REPA head runs inside the same forward pass as the primary model, this formulation requires zero auxiliary model training and halves the required number of function evaluations (NFEs) relative to standard CFG.

### A Worked Example
For class-conditional generation on ImageNet-256:
1. Initialize Gaussian noise latent $\boldsymbol{x}_1 \sim \mathcal{N}(\mathbf{0}, \boldsymbol{I})$ with dimension $16 \times 16 \times 1024$.
2. Condition on 8 class tokens and 4 Gaussian Fourier timestep tokens concatenated with image tokens into the DiTDH-XL backbone.
3. At block 8, intermediate hidden states $\boldsymbol{h}$ (dim 1152) pass through a linear projection head $h_\phi$ to emit intermediate prediction $\hat{\boldsymbol{x}}_{\text{repa}}$.
4. Representations propagate through the remaining 20 blocks and 2 DDT decoder layers to output full denoised representation $\hat{\boldsymbol{x}}_{\text{full}}$.
5. In the same forward step, compute internal guidance $\hat{\boldsymbol{x}}_{\text{guided}} = \hat{\boldsymbol{x}}_{\text{full}} + w \cdot (\hat{\boldsymbol{x}}_{\text{full}} - \hat{\boldsymbol{x}}_{\text{repa}})$ and derive instantaneous flow velocity $\boldsymbol{v}$.
6. Iterate Euler ODE integration for 50 steps to recover latent $\boldsymbol{x}_0$, which is mapped through the frozen RAE decoder into a sharp $256 \times 256$ RGB image.

### Loss & Training
The model is trained via continuous-time flow matching using logit-normal time distribution, combining flow velocity matching with intermediate REPA supervision:

$$\mathcal{L} = \mathcal{L}_{\text{FM}}(\boldsymbol{v}_{\theta}, \boldsymbol{v}_{t}) + \lambda \cdot \mathcal{L}_{\text{REPA}}(\hat{\boldsymbol{x}}_{\text{repa}}, \boldsymbol{x})$$

with alignment coefficient $\lambda=0.5$. Optimization uses AdamW with global batch size 1024, base learning rate $2 \times 10^{-4}$ linearly decayed to $2 \times 10^{-5}$ by epoch 50 following 25 warmup epochs, bfloat16 mixed precision, gradient clipping at 1.0, and an EMA decay of 0.9995.

## Key Experimental Results

### Main Results
On class-conditional ImageNet-256, training efficiency is benchmarked via $\text{EP}_{\text{FID@2}}$ (epochs to reach unguided gFID $\le 2$). Generation quality is assessed with Representation Fréchet Distance ($\text{FD}_r$) across six feature spaces (Inception, ConvNeXt, DINOv2, MAE, SigLIP, CLIP) and their geometric mean $\text{FD}_r^6$.

| Method | Epochs | $\text{EP}_{\text{FID@2}} \downarrow$ | Guided gFID $\downarrow$ | Incep. $\downarrow$ | DINOv2 $\downarrow$ | CLIP $\downarrow$ | $\text{FD}_r^6 \downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SiT-XL/2 | 800 | $\gg 800$ | 2.12 | 1.26 | 7.89 | 17.69 | 8.44 |
| DDT-XL | 800 | – | 1.26 | 0.75 | 4.26 | 13.86 | 5.70 |
| SiT-XL/2-REPA | 800 | $\gg 800$ | 1.42 | 0.85 | 4.27 | 12.65 | 5.45 |
| LightningDiT | 800 | $\gg 800$ | 1.42 | 0.85 | 3.76 | 10.21 | 4.57 |
| REG | 800 | 560 | 1.54 | 0.92 | 3.45 | 10.86 | 4.64 |
| REPA-E | 800 | 480 | 1.12 | 0.70 | 2.44 | 6.28 | 3.04 |
| RAE-XL | 800 | 177 | 1.13 | 0.69 | 2.11 | 7.87 | 3.26 |
| **RAEv2 ($K=7$, ours)** | **80** | **35** | **1.06** | **0.64** | **1.15** | **5.21** | **2.17** |

### Ablation Study

**1. Guidance Mechanism Comparison (DiTDH-XL, 80 epochs, DINOv3-L)**

| Guidance Scheme | $K=7$ gFID $\downarrow$ | $K=7$ IS $\uparrow$ | $K=23$ gFID $\downarrow$ | $K=23$ IS $\uparrow$ | Inference Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: |
| w/o Guidance | 1.65 | 228.0 | 3.01 | 206.0 | None |
| Standard CFG | 1.49 | 242.1 | 2.83 | 220.1 | 2× NFE |
| AutoGuidance (AG) | 1.14 | 255.3 | 1.37 | 252.0 | Extra model required |
| **REPA Guidance (Ours)** | **1.06** | **255.3** | **1.25** | **256.8** | **None (1× NFE, zero extra model)** |

**2. Vision Encoder Selection (DiTDH-XL @ 20 epochs, unguided)**

| Encoder | LP Top-1 (%) $\uparrow$ | LDS $\uparrow$ | Composite $\text{Avg} \uparrow$ | RAE gFID $\downarrow$ | RAEv2 ($K=1$) gFID $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MoCov3-B | 76.4 | 0.15 | 0.46 | 13.84 | 8.35 |
| WebSSL-1B | 84.1 | 0.18 | 0.51 | 8.60 | 4.16 |
| DINOv2-B | 83.9 | 0.41 | 0.62 | 3.75 | 2.81 |
| DINOv3-B | 84.5 | 0.38 | 0.61 | 4.25 | 2.76 |
| **DINOv3-L** | **87.0** | **0.42** | **0.65** | **3.30** | **2.61** |

### Key Findings
- **Order-of-Magnitude Convergence Acceleration**: RAEv2 achieves $\text{EP}_{\text{FID@2}}$ in only 35 epochs versus 177 epochs for RAE and over 480 epochs for earlier baselines, slashing training compute from over a week to roughly 10.5 hours on an 8×H100 cluster.
- **Controllable Pareto Trade-off**: Increasing $K$ monotonically enhances reconstruction ($K=23$ gives rFID 0.18, PSNR 27.03 dB), whereas guided generation peaks at $K=7$ (gFID 1.06), allowing flexible tuning between generation fidelity and pixel reconstruction accuracy.
- **Generalization Across Modalities**: On Text-to-Image benchmarks, RAEv2 hits 82.7 on GenEval after fine-tuning (surpassing Flux-VAE 78.3 and RAE 81.5). On navigation world modeling on RECON, RAEv2-NWM reaches an FVD of 105.61 (compared to 762.73 for DIAMOND and 312.01 for RAE), suppressing consecutive-frame temporal flickering.

## Highlights & Insights
- **Multi-layer summation provides parameter-free geometric regularization**: Summing the last $K$ layers retains fine-grained low-level structures within high-dimensional subspaces without requiring decoder-side or encoder-side finetuning.
- **De-mystifying the RAE vs. REPA relationship**: Proves that RAE and REPA act on complementary dimensions—global semantics vs. spatial token-token similarity—unlocking superior performance when scaling to stronger foundation models like DINOv3-L.
- **Internal $x$-prediction guidance unlocks zero-cost guidance**: Repurposing early-layer REPA distillation heads as internal negative baselines circumvents the compute penalties of both AutoGuidance and CFG.

## Limitations & Future Work
- **Heuristic aggregation strategy**: Only simple addition and random projection are investigated; learnable attention weights or layerwise routing could further enhance the reconstruction-generation Pareto boundary.
- **Discrete representation search**: Identifying optimal representations currently relies on evaluating existing discrete checkpoints rather than learning continuous representations end-to-end.

## Related Work & Insights
- **vs. RAE (Zheng et al., 2025)**: RAEv2 adds multi-layer aggregation to fix poor reconstruction and replaces cumbersome AutoGuidance with zero-cost REPA-based self-guidance, yielding a 10× training speedup.
- **vs. REPA / iREPA (Yu et al., 2024; Singh et al., 2025)**: Shows that representation alignment remains vital even when the diffusion latent space itself is already a pretrained representation.
- **vs. AutoGuidance / Internal Guidance (Karras et al., 2024; Zhou et al., 2025)**: Unifies internal representation dynamics with flow-matching $x$-prediction, achieving self-guidance without auxiliary models or multiple forward passes.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Resolves persistent misconceptions regarding RAE and REPA, delivering an elegant zero-cost self-guidance formulation.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorous sweeps across 27 vision encoders, ImageNet-256, T2I, and navigation world models.
- Writing Quality: ⭐⭐⭐⭐⭐ Clearly written, crisp motivational narrative, and thorough mathematical explanations.
- Value: ⭐⭐⭐⭐⭐ Substantially reduces diffusion training overhead, advancing unified representation learning for vision foundation models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Diffusion Transformers with Representation Autoencoders](../../ICLR2026/image_generation/diffusion_transformers_with_representation_autoencoders.md)
- [\[CVPR 2026\] MeanFlow Transformers with Representation Autoencoders](../../CVPR2026/image_generation/meanflow_transformers_with_representation_autoencoders.md)
- [\[NeurIPS 2026\] Representation Fréchet Loss for Visual Generation](representation_fréchet_loss_for_visual_generation.md)
- [\[NeurIPS 2026\] Align & Invert: Solving Inverse Problems with Diffusion and Flow-based Models via Representation Alignment](https://en.papernotes.org/NeurIPS2026/image_generation/align_invert_solving_inverse_problems_with_diffusion_and_flow-based_models_via_r/)
- [\[NeurIPS 2026\] SEGA: Spectral-Energy Guided Attention for Resolution Extrapolation in Diffusion Transformers](sega_spectral-energy_guided_attention_for_resolution_extrapolation_in_diffusion_.md)

</div>

<!-- RELATED:END -->
