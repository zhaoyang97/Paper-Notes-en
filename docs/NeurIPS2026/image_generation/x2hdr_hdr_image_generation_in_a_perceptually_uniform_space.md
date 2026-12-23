---
distinctions: [Spotlight]
date: 2026-10-28
content_hash: c05865b050a3c413
description: '[NeurIPS 2026][Image Generation][HDR Image Generation] X2HDR encodes
  HDR/RAW images in PU21. In a paired-frame experiment, the frozen LDR VAE reconstructed
  PU21-encoded HDR with near-LDR fidelity. Task-specific denoiser LoRAs enable
  text-to-HDR synthesis and single-image RAW-to-HDR reconstruction.'
tags:
- NeurIPS 2026
- Image Generation
- HDR Image Generation
- Perceptually Uniform Encoding
- PU21
- Diffusion Transformer
- RAW Reconstruction
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/x2hdr_hdr_image_generation_in_a_perceptually_uniform_space/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/x2hdr_hdr_image_generation_in_a_perceptually_uniform_space/) for clean math rendering, diagrams, and cross-venue search.

# X2HDR: HDR Image Generation in a Perceptually Uniform Space

**Conference**: NeurIPS 2026  
**arXiv**: [2602.04814](https://arxiv.org/abs/2602.04814)  
**OpenReview**: [https://openreview.net/forum?id=xjyKFJeXLL](https://openreview.net/forum?id=xjyKFJeXLL)  
**Paper**: [https://arxiv.org/abs/2602.04814](https://arxiv.org/abs/2602.04814)  
**Code**: [https://X2HDR.github.io/](https://X2HDR.github.io/)  
**Area**: Image Generation  
**Keywords**: HDR Image Generation, Perceptually Uniform Encoding, PU21, Diffusion Transformer, RAW Reconstruction  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/x2hdr_hdr_image_generation_in_a_perceptually_uniform_space/](https://en.papernotes.org/NeurIPS2026/image_generation/x2hdr_hdr_image_generation_in_a_perceptually_uniform_space/)  

## TL;DR
X2HDR encodes HDR and RAW images with PU21. In a paired-frame experiment, the frozen LDR VAE reconstructed PU21-encoded HDR with fidelity close to, but not identical to, LDR. Task-specific denoiser LoRAs enable text-to-HDR generation and single-image RAW-to-HDR reconstruction.

## Background & Motivation
High-dynamic-range (HDR) imaging captures real-world physical radiance and color fidelity far beyond the limits of standard low-dynamic-range (LDR) formats, offering superior visual realism. However, acquiring authentic HDR content in practice remains notoriously difficult: conventional multi-exposure bracketing suffers from severe motion artifacts and ghosting in dynamic scenes, while specialized physical HDR sensors remain cost-prohibitive. Meanwhile, state-of-the-art text-to-image (T2I) diffusion models (such as Stable Diffusion and FLUX) exhibit remarkable visual generative capabilities, yet they are almost universally constrained to standard sRGB outputs due to the acute lack of massive paired HDR training datasets.

Recent attempts to bridge this gap, such as LEDiff and Bracket Diffusion, directly emulate the classical bracketing pipeline: they task diffusion backbones with synthesizing a sequence of multi-exposure LDR "bracket" images that are subsequently merged into an HDR radiance map. While conceptually straightforward, this bracket-and-merge paradigm incurs crippling architectural and computational complexity. For instance, LEDiff requires training separate denoisers for highlight hallucination and shadow recovery alongside finetuning the VAE decoder for linear values. Bracket Diffusion requires joint multi-exposure latent denoising, driving single-image inference latency to hundreds of seconds while frequently suffering from severe shadow clipping and fusion inconsistencies.

This paper identifies that the true culprit behind this complexity is a fundamental **representational mismatch**. Contemporary diffusion models are pretrained on billions of nonlinearly gamma-compressed LDR images, whereas HDR and sensor RAW data natively reside in linear-light intensity spaces. Because human visual perception is vastly more sensitive to luminance variations in low-light regimes than in extreme highlights, linear distributions dramatically clash with the latent distributions expected by pretrained models. The authors resolve this tension by shifting the entire pipeline into a perceptually uniform space. **Core idea: encode HDR and RAW imagery into a perceptually uniform space (PU21), keep the pretrained LDR VAE completely frozen, and adapt only the denoiser via low-rank adaptation (LoRA), establishing an elegant, unified framework for text-to-HDR synthesis and single-RAW HDR reconstruction without multi-exposure merging.**

## Method

### Overall Architecture

X2HDR generates one HDR image directly rather than synthesizing and merging exposure brackets at inference. During training, PU21 encoding prepares the reference HDR for the frozen VAE. A frozen text encoder handles the prompt, and the reconstruction branch adds RAW conditioning. Each task trains its own denoiser LoRA. At inference, sampling starts from a noise latent and integrates the learned flow; the frozen VAE and inverse PU21 transform then produce linear HDR RGB.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    H["Reference HDR · training only"] --> P["PU21 Encoding"] --> V["Frozen VAE encoder<br/>Target latent"]
    R["Single RAW · reconstruction"] --> C["RAW Conditioning<br/>Demosaic → PU21 → image tokens"]
    V -.->|Training: noise and velocity supervision| D["Denoiser LoRA<br/>Separate adapter per task"]
    C --> D
    T["Frozen text encoder"] --> D
    N["Gaussian noise latent"] -->|Inference start| D
    D -->|Inference: end of integration| O["Frozen VAE decoder<br/>Inverse PU21 → linear HDR"]
```

### Key Designs

**1. PU21 Encoding: Giving shadow differences more room**

Linear RGB represents equal light increments with equal numerical steps, but the eye is more sensitive to the same absolute luminance increment in shadows. Linear normalization crowds shadow detail into one end of the code range, unlike the nonlinear LDR images seen during VAE pretraining. X2HDR globally rescales the reference HDR so its peak luminance corresponds to $4000\ \mathrm{cd/m^2}$, then applies a log-quadratic approximation of PU21 channel by channel. Here, $L$ is an absolute linear RGB channel value, not a separately computed pixel luminance:

$$
V = a(\log_2 L - L_{\min})^2 + b(\log_2 L - L_{\min}),\qquad L_{\min}=\log_2(0.005).
$$

The reported approximation uses $L\in[0.005,10000]$, $a=0.001908$, and $b=0.0078$. The transform is monotonic on this domain, and the closed-form inverse in Eq. (2) converts decoded values back to linear RGB. Neither lossless VAE reconstruction nor recovery of the original absolute scene exposure follows from that invertibility. In the paired-frame experiment (paper Table 1), the frozen VAE reaches 9.44 JOD on PU21 HDR, close to 9.86 for LDR and above 8.54 for linear HDR. This is a measurement on a specific dataset and VAE, not a guarantee across models.

**2. RAW Conditioning: Constraining denoising with a single sensor measurement**

RAW preserves an approximately linear sensor measurement, but shadows are noisy and saturated regions have lost information. The method demosaics the RAW capture and applies peak scaling and PU21 encoding to both the input and the training reference. The DiT accepts variable-length sequences and concatenates RAW image tokens $c_{\mathrm{RAW}}$ with text tokens $c_p$ and noisy target latent tokens. The EasyControl implementation adds attention masking, position-encoding cloning, and conditional LoRA. The RAW input provides conditioning, not the initial state for sampling. Shadow denoising can use surviving measurements; highlight inpainting instead extrapolates from a learned prior and cannot recover the true clipped pixels.

**3. Denoiser LoRA: Learning to generate HDR in the frozen representation**

A frozen VAE that can reconstruct encoded HDR does not imply that the pretrained denoiser can already generate such latents. For FLUX.1-dev, training uses $z=(1-t)x_0+t\epsilon$, where $x_0$ is the reference HDR latent, $t\in[0,1]$, and $\epsilon$ is standard Gaussian noise. Flow matching regresses the path velocity $\epsilon-x_0$ with squared error, conditioning on $c_p$ for text generation and additionally on $c_{\mathrm{RAW}}$ for reconstruction. Original linear weights, such as attention projections, stay frozen; only the low-rank update $W'=W+\frac{\alpha}{r}BA$ is learned. Inference integrates the learned velocity field from noise, with no target HDR or exposure merging.

### Loss & Training

- **Text-to-HDR (FLUX.1-dev):** 3,278 HDR images provide 32,200 crops at 512×512 and 6,714 at 1024×1024, retaining crops with at least 5 stops of effective dynamic range. LoRA rank and $\alpha$ are both 32, and training uses the `[PU21]` trigger token. The two resolutions use per-GPU batch sizes of 8 and 2, respectively, with 4 gradient accumulation steps and roughly 3,000 training steps on 4 GPUs.
- **RAW-to-HDR (FLUX.1-dev):** 517 scenes provide 22,160 paired crops at 512×512. Training references come from merged RAW brackets; inference takes only one RAW capture. LoRA rank and $\alpha$ are both 128. Training runs for 8 epochs with batch size 2 on 4 GPUs, dropping the text prompt 50% of the time. Both FLUX LoRAs use a learning rate of $10^{-4}$.

## Key Experimental Results

### Main Results

Q-Eval-100K uses LDR-oriented vision-language models to score image quality and text alignment on PU21-encoded generated images, on a $[0,1]$ scale. Appendix D.11 finds a residual bias toward LDR in paired images, so the authors avoid reporting scores for comparisons that mix LDR and HDR outputs. Effective dynamic range is measured in exposure stops: smooth luminance with a Gaussian of $\sigma=3$ pixels and compute $\text{DR}_{\text{stops}}=\log_2(\tilde L_{99.5}/\tilde L_{0.5})$, where subscripts denote percentiles. A large range does not guarantee a natural luminance distribution. Reconstruction uses reference-based ColorVideoVDP JOD (higher is better) and $Q^*$ metrics optimized over exposures through an inverse display model. These JOD scores should not be directly compared with the human preference JOD below.

**Table 1: Quantitative results for Text-to-HDR generation on 100 diverse ChatGPT prompts (512×512 resolution)**

| Method | Image Quality $\uparrow$<br/>(Q-Eval-100K) | Text Alignment $\uparrow$<br/>(Q-Eval-100K) | Dynamic Range $\uparrow$<br/>($\text{DR}_{\text{stops}}$) | Inference Time $\downarrow$<br/>(seconds) | Peak Memory $\downarrow$<br/>(GB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LEDiff (CVPR 2025) | 0.488 | 0.623 | 4.3 | 7.4 | 8.6 |
| Bracket Diffusion (2025) | 0.524 | 0.671 | 11.1 | 557.5 | 38.0 |
| **X2HDR (Ours, SD-1.5 backbone)** | 0.568 | 0.672 | **14.4** | **2.2** | **2.9** |
| **X2HDR (Ours, FLUX.1-dev backbone)** | **0.668** | **0.831** | 14.2 | 11.2 | 33.0 |

**Table 2: Quantitative results for single-image RAW-to-HDR reconstruction on 96 scenes from the independent SI-HDR dataset (512×512)**

| Method | JOD $\uparrow$<br/>(ColorVideoVDP) | $Q^*_{\mathrm{PSNR}}$ (dB) $\uparrow$ | $Q^*_{\mathrm{SSIM}}$ $\uparrow$ | $Q^*_{\mathrm{LPIPS}}$ $\downarrow$ | $Q^*_{\mathrm{DISTS}}$ $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| RawHDR (ICCV 2023) | 6.58 | 19.3 | 0.591 | 0.282 | 0.133 |
| LEDiff (CVPR 2025) | 6.74 | 19.7 | 0.570 | 0.319 | 0.151 |
| Bracket Diffusion (2025) | 7.08 | 21.6 | 0.727 | 0.282 | 0.148 |
| **X2HDR (Ours)** | **7.57** | **22.5** | **0.741** | **0.174** | **0.089** |

At the shared output resolution of 512×512 for text generation, FLUX leads in image quality and text alignment, but SD-1.5 has slightly higher dynamic range and is faster; FLUX is slower and uses more memory than LEDiff. For the RAW test, each scene contributes one randomly selected exposure after excluding the brightest and darkest. Text-capable models receive empty prompts. LEDiff and Bracket Diffusion take sRGB-converted RAW inputs, and image-conditioned Bracket Diffusion runs at 256×256 before upsampling. Table 2 therefore compares the adapted systems rather than controlling for identical input interfaces.

The perceptual study (§7) sampled 20 prompts or RAW scenes per task. The 26 observers judged naturalness in pairwise comparisons on an HDR display with a measured peak of 1,987 cd/m². Stimuli were normalized to a median of 8 cd/m²; the text-generation prompts were hidden. Thurstone Case V scores have task-specific zero points: the across-method mean for text generation (FLUX 1.81, SD-1.5 0.90 JOD), and the input RAW for reconstruction (X2HDR 1.87, Bracket Diffusion −0.60 JOD). X2HDR was close to the reference HDR. Scores are not directly comparable across tasks and do not validate text alignment.

### Ablation Study

**Table 3: Ablation on HDR representation space across Text-to-HDR and RAW-to-HDR**

| Task | Configuration | Quality / JOD $\uparrow$ | Text Align / $Q^*_{\mathrm{PSNR}}$ $\uparrow$ | Dynamic Range (stops) $\uparrow$ / $Q^*_{\mathrm{LPIPS}}$ $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: |
| **Text-to-HDR** | HDR (Linear normalized) w/ LoRA | 0.578 | 0.744 | 5.5 stops |
| | HDR (SMPTE PQ) w/ LoRA | 0.661 | 0.822 | **14.5 stops** |
| | **HDR (PU21, Default) w/ LoRA** | **0.668** | **0.831** | 14.2 stops |
| **RAW-to-HDR** | HDR (Linear normalized) w/ LoRA | 5.60 | 12.9 dB | 0.551 |
| | HDR (SMPTE PQ) w/ LoRA | 7.48 | 22.3 dB | 0.178 |
| | **HDR (PU21, Default) w/ LoRA** | **7.57** | **22.5 dB** | **0.174** |

**Table 4: VAE reconstruction fidelity on 512 aligned (LDR, HDR) Blu-ray movie frame pairs (FLUX VAE)**

| Input Encoding | JOD (ColorVideoVDP) $\uparrow$ | $Q^*_{\mathrm{PSNR}}$ (dB) $\uparrow$ | $Q^*_{\mathrm{SSIM}}$ $\uparrow$ | $Q^*_{\mathrm{LPIPS}}$ $\downarrow$ | $Q^*_{\mathrm{DISTS}}$ $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Native LDR (sRGB) | 9.86 | 38.8 | 0.961 | 0.026 | 0.008 |
| HDR (Linear RGB) | 8.54 | 27.9 | 0.867 | 0.129 | 0.067 |
| **HDR (PU21 Encoded)** | **9.44** | **35.6** | **0.965** | **0.020** | **0.010** |

### Key Findings
1. **The gain is not unique to PU21**: With the denoiser finetuned in every setting, PQ has slightly wider effective dynamic range than PU21 (14.5 vs. 14.2 stops), while PU21 leads on image quality, text alignment, and RAW reconstruction metrics. Linear encoding yields 5.5 stops. Applying inverse PU21 to the unadapted text generation output can also cause exaggerated contrast and clipping; §6.4 presents qualitative evidence for that setting, not a numeric comparison in Table 3.
2. **Better VAE fidelity does not imply better downstream results**: Appendix D.4 finetunes the VAE on 60,399 HDR samples. Standalone HDR reconstruction improves from 9.44 to 9.72 mean JOD, but downstream RAW reconstruction falls from 7.57 to 7.34. Only $Q^*_{\mathrm{SSIM}}$ improves, from 0.741 to 0.759. The authors suggest latent distribution shift as a possible explanation, not a verified cause; the finding applies to the tested finetuning setup.
3. **A wider range is not necessarily usable**: In Fig. 6, Bracket Diffusion sometimes compresses large shadow regions to near zero despite a relatively high effective dynamic range. X2HDR examples separate highlight emitters at EV −4 and show shadow details at EV +4. These are exposure-adjusted views, not synthesized brackets used as model inputs.

## Highlights & Insights
- **Root-cause problem framing**: Rather than treating HDR generation as an engineering problem of fusing multiple synthetic exposures, the paper diagnoses the representational mismatch between linear radiance and human perceptual response, solving it via a closed-form perceptual transform.
- **Evidence across two backbones**: The authors test PU21 plus LoRA for text generation on FLUX.1-dev and SD-1.5. That is not a guarantee of drop-in transfer to arbitrary LDR backbones.
- **Versatility across generation and computational photography**: The framework seamlessly unifies unconstrained creative synthesis (Text-to-HDR) with rigorous physical restoration (RAW-to-HDR), presenting a compelling blueprint for next-generation camera ISP pipelines.

## Limitations & Future Work
- **Author-identified limitations**:
  1. Out-of-domain stylistic generation: Training data predominantly features real-world photographic scenes; consequently, generating stylized content (such as cartoons or vector art) occasionally produces suboptimal textures.
  2. Severe clipping hallucinations: In single-image RAW reconstruction, when extreme overexposure wipes out very large contiguous regions, the model occasionally hallucinates plausible yet physically inconsistent structures.
  3. Display-agnostic generation: Output radiance is fixed to a nominal 4,000 cd/m² scale and does not dynamically condition on target display capabilities (e.g., peak luminance, color volume, or local dimming zones).
- **Independent insights & extensions**:
    - Appendix D.10 reports banding in smooth, dark gradients in about 2 of 100 text-generated images using BF16. FP32 mitigates it in the reported examples; perceptual quantization-aware training is a possible avenue for memory-constrained inference.
    - Appendix E proposes extending the recipe to video with temporal constraints to reduce frame-to-frame exposure flicker.

## Related Work & Insights
- **vs LEDiff (CVPR 2025)**: LEDiff adapts separate denoisers for highlight inpainting and shadow recovery and finetunes the VAE decoder. X2HDR avoids exposure merging. Both X2HDR backbones yield wider dynamic range in text generation, but only SD-1.5 uses less peak memory than LEDiff.
- **vs Bracket Diffusion (2025)**: Bracket Diffusion jointly denoises multiple exposures and sometimes clips shadows. X2HDR samples one HDR latent over multiple denoising steps, avoiding bracket fusion.
- **vs RawHDR (ICCV 2023)**: RawHDR trains a shallow U-Net from scratch, lacking semantic generative priors and failing on overexposed skies. X2HDR harnesses the massive generative priors of DiT backbones to perform realistic inpainting and denoising.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ (Elegant paradigm shift replacing multi-exposure fusion with perceptually uniform representation)
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ (Rigorous paired Blu-ray VAE benchmarks, ablation studies, and calibrated HDR monitor perceptual studies)
- Writing Quality: ⭐⭐⭐⭐⭐ (Exceptionally clear narrative, precise physical-perceptual formulations, and transparent limitation analysis)
- Value: ⭐⭐⭐⭐⭐ (Highly practical, scalable framework for upgrading modern generative models to HDR)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Parallel Rollout Approximation for Pixel-Space Autoregressive Image Generation](https://en.papernotes.org/NeurIPS2026/image_generation/parallel_rollout_approximation_for_pixel-space_autoregressive_image_generation/)
- [\[NeurIPS 2026\] Structured State-Space Regularization for Generation-Friendly Image Tokenization](https://en.papernotes.org/NeurIPS2026/image_generation/structured_state-space_regularization_for_generation-friendly_image_tokenization/)
- [\[CVPR 2025\] LEDiff: Latent Exposure Diffusion for HDR Generation](../../CVPR2025/image_generation/lediff_latent_exposure_diffusion_for_hdr_generation.md)
- [\[NeurIPS 2026\] Generate in Reconstruction Space, Match in Semantic Space: Transport Geometry for One-Step Generation](https://en.papernotes.org/NeurIPS2026/image_generation/generate_in_reconstruction_space_match_in_semantic_space_transport_geometry_for/)
- [\[NeurIPS 2026\] Uniform Diffusion Models revisited: Leave-One-Out Denoiser and Absorbing State Reformulation](uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re.md)

</div>

<!-- RELATED:END -->
