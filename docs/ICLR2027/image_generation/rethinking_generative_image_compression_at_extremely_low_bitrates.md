---
title: >-
  [Paper Note] Rethinking Generative Image Compression at Extremely Low Bitrates
description: >-
  [ICLR 2027][Image Generation][Generative Image Compression] RAE-CoD builds compression-oriented diffusion in a frozen DINOv3 representation autoencoder space with direct semantic condition alignment, cutting VFM RelMSE and Fréchet Distance ratio by at least 25.7% and 69.1% at 0.001-0.008 bpp while preserving recognizable structure down to 16 bits.
tags:
  - ICLR 2027
  - Image Generation
  - Generative Image Compression
  - Representation Autoencoders
  - Extremely Low Bitrates
date: 2026-12-19
content_hash: 9e2e631e3f968849
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/rethinking_generative_image_compression_at_extremely_low_bitrates/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/rethinking_generative_image_compression_at_extremely_low_bitrates/) for clean math rendering, diagrams, and cross-venue search.

# Rethinking Generative Image Compression at Extremely Low Bitrates

**Conference**: ICLR 2027  
**arXiv**: [2609.39315](https://arxiv.org/abs/2609.39315)  
**OpenReview**: [https://openreview.net/forum?id=FoWmPowLwj](https://openreview.net/forum?id=FoWmPowLwj)  
**Code**: [https://github.com/LuizScarlet/RAE-CoD](https://github.com/LuizScarlet/RAE-CoD)  
**Area**: Image Generation  
**Keywords**: generative image compression, extremely low bitrates, representation autoencoders, diffusion models, semantic collapse  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/rethinking_generative_image_compression_at_extremely_low_bitrates/](https://en.papernotes.org/ICLR2027/image_generation/rethinking_generative_image_compression_at_extremely_low_bitrates/)  

## TL;DR
This paper identifies and diagnoses "semantic collapse" in generative image codecs pushed toward zero bits, and introduces RAE-CoD—a compression-oriented diffusion model operating in a frozen DINOv3 representation autoencoder (RAE) space with direct semantic condition alignment—reducing five-VFM relative feature MSE and Fréchet Distance ratio by at least 25.7% and 69.1% on MSCOCO-30K (0.001–0.008 bpp) while preserving coherent, recognizable imagery down to 16 bits.

## Background & Motivation
Learned image compression has steadily improved rate-distortion efficiency through entropy-coded latents, yet minimizing distortion at very low bitrates inevitably yields overly smooth, blurry reconstructions. Generative codecs—spanning adversarial models and diffusion-prior codecs such as HiFiC, PerCo-SD, CoD, AEIC-ME, and ResULIC—synthesize realistic textures at low rates, but evaluations almost always stop at each method's conventional minimum operating point. What happens between that threshold and zero bits remains largely unexplored. In theory, as the rate approaches zero, a codec must lose source-specific details, yet a generative decoder should still sample plausible, structurally intact scenes from the natural-image distribution, keeping semantic recognizability and naturalness high while source consistency fades smoothly.

When pushing representative generative codecs below their normal operating rates, the authors instead uncover an abrupt failure mode termed **semantic collapse**: well before the bitstream vanishes, objects deform into implausible shapes, salient entities disappear, and reconstructions become neither source-faithful nor recognizable as valid scenes. Grouping existing approaches into reconstruction-driven and diffusion-driven codecs reveals two root causes. First, for reconstruction-driven codecs (GAN and one-step diffusion codecs relying on MSE and LPIPS), gradient-geometry analysis on AEIC-ME decoder features shows that MSE and LPIPS agree with each other but are nearly orthogonal to semantic cosine objectives from five vision foundation models (VFMs), with negative gradient alignment growing more frequent at lower rates; under extreme fine-tuning, MSE induces blur while LPIPS induces structured artifacts. Second, for diffusion-driven codecs, zero-shot reverse-channel coding (DiffC) across comparable DDT-XL backbones in pixel space (Pixel-DiT), reconstruction-oriented VAE space (VAE-DiT), and representation autoencoder space (RAE-DiT) demonstrates that while pixel and VAE spaces excel at high-rate distortion and moderate-rate perceptual fidelity, neither preserves semantics efficiently at extreme rates (linear probing on ImageNet-1K yields only 5.62% Top-1 for SD2.1 VAE latents versus 77.7%–86.5% for the five VFMs), whereas RAE-DiT sustains coherent entities far longer.

Since the extreme-rate bottleneck stems from both objective misalignment and semantically unstructured diffusion spaces, stacking reconstruction losses inside pixel or VAE latents cannot fix semantic collapse. **Core idea: build a compression-oriented diffusion model directly inside a frozen DINOv3 representation autoencoder (RAE) space, drive it with a deep latent codec fusing representation and pixel features, and replace reconstruction losses with direct cosine alignment between the compressed condition and the clean target representation—turning abrupt semantic collapse into a graceful transition toward unconditional generation.**

## Method

### Overall Architecture
RAE-CoD chains three main components: a frozen representation autoencoder (RAEv2, pairing a DINOv3-L/16 encoder with a 28-layer transformer decoder), a Deep Compression Latent Codec, and a Conditional Decoupled Diffusion Transformer (DDT). On the encoding side, frozen DINOv3 representation features and lightweight convolutional pixel features are concatenated and deeply downsampled into an entropy-coded main latent plus a 4-bit vector-quantized hyper latent. On the decoding side, the latent decoder reconstructs $1/16$-resolution conditioning tokens that guide the conditional DDT via flow matching in the RAE space, after which the frozen RAEv2 decoder maps the generated representation back to RGB pixels. All training objectives operate purely in the representation space without pixel MSE or LPIPS supervision.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Input Image 256×256"] --> E1["Frozen RAEv2 Encoder<br/>DINOv3-L/16 clean representation"]
    I --> E2["Convolutional Pixel Encoder<br/>complementary pixel-level features"]
    E1 --> C["Deep Compression Latent Codec<br/>dual-encoder fusion + 1/32 main latent + 4-bit VQ hyper latent"]
    E2 --> C
    C --> Cond["Decoded Compression Condition<br/>1/16 resolution, 256 tokens"]
    Cond -->|Direct semantic alignment during training| Aux["Representation-Space Flow Matching & Direct Semantic Alignment<br/>full FM + early REPA + auxiliary cosine alignment"]
    Cond --> DDT["Conditional Decoupled Diffusion Transformer<br/>DDT encoder self-condition + x-prediction head"]
    DDT -->|100-step Euler + internal guidance| Xhat["Predicted Clean Representation 1024×16×16"]
    Xhat --> Dec["Frozen RAEv2 Decoder<br/>reconstructs 256×256 RGB image"]
```

### Key Designs

**1. Representation Autoencoder Latent Space (RAE Space): Replacing pixel and VAE spaces with pretrained semantic structure**

The DiffC diagnostic shows that pixel coordinates and reconstruction-oriented VAE latents do not organize information semantically, making it hard for a denoiser to maintain coherent object identities once the bitrate drops below 0.01 bpp. RAE-CoD adopts the frozen RAEv2 space built on DINOv3-L/16: intermediate patch tokens from layers $\{11, 13, 15, 17, 19, 21, 23\}$ are averaged, combined with the broadcast global mean of the last selected layer, and channel-standardized to form the clean $1/16$-resolution diffusion target $x_0$ ($1024\times 16\times 16$ for a $256\times 256$ input).

At inference time, the diffusion model predicts $\hat{x}_0$ inside this semantically structured latent space, and the frozen 28-layer transformer RAEv2 decoder renders pixels from $\hat{x}_0$. Because the diffusion target itself lives on a rich semantic manifold, even an ultra-sparse condition—or nearly unconditional sampling—still decodes into recognizable objects and plausible layouts rather than malformed artifacts.

**2. Deep Compression Latent Codec: Dual-encoder complementarity and a 4-bit VQ hyper latent**

Standard neural codecs have shallow entropy bottlenecks that struggle near 0.001 bpp, where a conventional factorized hyperprior alone can consume a large share of the bit budget. RAE-CoD deepens the bottleneck substantially: it concatenates the $1/16$-resolution DINOv3 representation with complementary features from a four-stage convolutional pixel encoder (using Inception-style depthwise convolutions and gated channel mixing), then downsamples to a $1/32$-resolution main latent $y$ ($256\times 8\times 8$) and a $1/128$-resolution hyper latent $z$ ($256\times 2\times 2$).

To keep side information minimal at extreme rates, the hyper latent $z$ is vector-quantized with a 4-bit (16-entry) codebook rather than a factorized entropy model, fixing its payload at exactly 16 bits across the $2\times 2$ grid (0.000244 bpp at $256\times 256$). The main latent $y$ uses scalar quantization with a 4-step quadtree-partition spatial context and Gaussian entropy model. The latent decoder fuses $\hat{y}$ and $\hat{z}$ back to $1/16$ resolution ($1152\times 16\times 16$, flattened into 256 condition tokens). At the extreme 16-bit operating point, the main latent $y$ is dropped entirely, leaving only the 16-bit hyper latent to steer global scene semantics.

**3. Conditional Decoupled Diffusion Transformer (Conditional DDT): Reusing pretrained representation diffusion priors with internal guidance**

Training a high-capacity diffusion decoder from scratch for extreme compression is costly and risks weak generative priors. RAE-CoD initializes from a pretrained RAEv2 DDT (~875.4M parameters: 28 encoder blocks of width 1440 and 2 wide decoder blocks of width 2048) and replaces its class-conditioning interface with the 256 codec tokens. Noisy representation tokens, timestep tokens, and projected codec tokens are concatenated inside the deep encoder to produce a low-frequency self-condition $c_{\mathrm{low}}$, which modulates the shallow, wide decoder head parameterized for $x$-prediction of $\hat{x}_0$.

Instead of classifier-free guidance (CFG), sampling reuses the weaker early prediction $x_{\mathrm{base}}$ from the REPA head attached after encoder block 8 to apply internal guidance $x_{\mathrm{base}}+1.78\cdot(x_{\mathrm{full}}-x_{\mathrm{base}})$ over $t\in[0.1,1]$ during 100-step shifted Euler integration (time shift 8). Because the codec condition is decoded once and reused across all 100 steps, the denoiser leverages strong pretrained priors without repeated codec overhead.

**4. Representation-Space Flow Matching & Direct Semantic Alignment: Eliminating gradient conflict from reconstruction losses**

While flow matching loss $\mathcal{L}_{\mathrm{FM}}$ and early-layer REPA loss $\mathcal{L}_{\mathrm{REPA}}$ back-propagate into the latent codec, both pass through randomly noised diffusion states $x_t=(1-t)x_0+t\epsilon$, yielding noisy, ambiguous gradients under an extreme bit bottleneck. Adding a pixel MSE auxiliary loss to stabilize the codec reintroduces the gradient conflict diagnosed earlier.

RAE-CoD resolves this with a deterministic semantic auxiliary objective $\mathcal{L}_{\mathrm{aux}}$: a lightweight token-wise MLP ($1152\to 1024\to 1024$, discarded at inference) projects the decoded condition $c$ and minimizes its cosine distance to the clean DINOv3 target $x_0$. This directly forces the entropy-constrained condition to retain high-level semantics without detouring through pixel reconstruction.

**5. Two-Level Extreme-Bitrate Evaluation Protocol (VFM + Blinded VLM): Disentangling naturalness from source faithfulness**

Conventional distortion metrics and single similarity scores cannot distinguish a natural, source-divergent image from a semantically collapsed one. The authors pair two complementary levels of evaluation. At the feature level, five frozen VFMs spanning supervised, self-supervised, and vision-language pretraining (Inception-v3, ConvNeXt-v2, DINOv2, SigLIP2, CLIP) yield aggregate relative feature MSE ($\mathrm{RelMSE}^{5}$), cosine similarity ($\mathrm{COS}^{5}$), and an anchor-normalized Fréchet Distance ratio:

$$\mathrm{FDr}^{5}(\hat{\mathcal{X}})=\frac{1}{5}\sum_{m=1}^{5}\frac{\mathrm{FD}_{\phi_{m}}(\mathcal{X},\hat{\mathcal{X}})}{\mathrm{FD}_{\phi_{m}}(\mathcal{X},\hat{\mathcal{X}}_{\mathrm{A}})}$$

At the semantic level, a metadata-blind Qwen3.5-9B judge runs a three-stage protocol separating **Semantic Recognizability (SR)**, **Semantic Quality (SQ)**, and **Semantic Consistency (SC)**. First, the VLM independently inventories up to 12 nonredundant semantic units from the source and from the anonymous reconstruction (scoring importance $w_c$, identity confidence $p_c$, and four intrinsic quality dimensions combined into $q_c$), then normalizes raw SR and SQ per image against the clean source upper anchor and a minimum-quality JPEG (Q=1) lower anchor. Finally, a text-only call matches the two inventories bidirectionally—withholding images and SR/SQ scores—to obtain semantic recall $\rho$, precision $\pi$, their harmonic mean $F$, and global scene similarity $G$, combined as $\mathrm{SC}=0.4\cdot G+0.6\cdot F$.

### Loss & Training
The complete end-to-end training objective is:

$$\mathcal{L}=\lambda_{\mathrm{rate}}\mathcal{R}_{y}+\lambda_{\mathrm{vq}}\mathcal{L}_{\mathrm{VQ}}+\mathcal{L}_{\mathrm{FM}}+\lambda_{\mathrm{repa}}\mathcal{L}_{\mathrm{REPA}}+\lambda_{\mathrm{aux}}\mathcal{L}_{\mathrm{aux}}$$

where $\mathcal{R}_y$ is the estimated entropy of $y$, $\mathcal{L}_{\mathrm{VQ}}$ is the codebook commitment loss, $\mathcal{L}_{\mathrm{FM}}$ and $\mathcal{L}_{\mathrm{REPA}}$ are $x$-prediction flow matching losses, and $\mathcal{L}_{\mathrm{aux}}$ is the cosine distance to $x_0$, weighted with $\lambda_{\mathrm{repa}}=1$, $\lambda_{\mathrm{vq}}=0.25$, and $\lambda_{\mathrm{aux}}=0.5$.

To avoid destroying the pretrained diffusion prior with an abrupt high rate penalty, training uses a two-stage progressive schedule on 23.2M $256\times 256$ images from ImageNet-21K and CC12M (AdamW, effective batch size 128, BF16, EMA decay 0.9995, four A100 GPUs):
- **Stage I (LoRA progressive rate pruning)**: Keep RAEv2 and base DDT frozen; train the latent codec (~57.2M params), condition projection, and rank-32 LoRA adapters at learning rate $10^{-4}$, ramping $\lambda_{\mathrm{rate}}$ from 0.1 (step 0) to 2 (step 20K), and then through $\{12, 16, 24, 32, 48\}$ every 30K steps starting at step 30K.
- **Stage II (Full-parameter branched fine-tuning)**: Branch from each Stage-I rate checkpoint, merge LoRA weights, fix $\lambda_{\mathrm{rate}}\in\{12, 16, 24, 32, 48\}$, and jointly fine-tune the codec and all DDT parameters for 100K iterations at $10^{-5}$. Conditioning is dropped with probability 0.1 during training, and timesteps follow $u=\operatorname{sigmoid}(\xi)$ with $t=8u/(1+7u)$.

## Key Experimental Results

### Main Results
RAE-CoD is evaluated on MSCOCO-30K ($256\times 256$) and Kodak ($256\times 256$) against five representative generative codecs (PerCo-SD, ResULIC, CoD, AEIC-ME, DiT-IC—fine-tuned from their lowest-rate official checkpoints) plus space-controlled baselines (Pixel-CoD, VAE-CoD) sharing the same deep latent codec and training recipe. Because the paper presents main comparisons primarily via rate-semantic curves and win-rate plots (Figs. 7, 8, and 10), the table below consolidates the headline quantitative metrics reported in the text:

| Benchmark & Protocol | Metric | RAE-CoD | Comparison / Context |
|---|---|---|---|
| MSCOCO-30K (5-VFM aggregate, ~0.008 bpp) | $\mathrm{RelMSE}^{5}$ ($\downarrow$) | **-25.7%** vs. best competitor | Outperforms PerCo-SD, ResULIC, CoD, AEIC-ME, DiT-IC, Pixel-CoD, and VAE-CoD; margin widens near 0.001 bpp |
| MSCOCO-30K (5-VFM aggregate, ~0.008 bpp) | $\mathrm{FDr}^{5}$ ($\downarrow$) | **-69.1%** vs. best competitor | Normalized against highest-rate AEIC-ME; lowest across the entire 0.001–0.008 bpp range |
| MSCOCO-30K (Blinded VLM across full curve) | SR / SQ / SC | SR: **86.7–87.2**, SQ: **69.2–70.7**, SC: **61.5 → 17.2** | Near-constant recognizability and quality with smoothly decreasing consistency; no semantic collapse |
| Kodak User Study (10 users × 120 votes/pair) | Pairwise preference ($\uparrow$) | **64.2%–90.8%** | Preferred in all 5 matched-rate comparisons against ResULIC, PerCo-SD, AEIC-ME, and CoD variants |
| Case Study (Fig. 12, MSCOCO-30K) | SR / SQ / SC | 0.00826 bpp: 95.9 / 100.0 / 70.2; 16-bit (0.000244 bpp): 95.2 / 100.0 / 26.5 | AEIC-ME at 0.00348 bpp (>14× higher rate) collapses to 53.0 / 24.4 / 5.0 |

### Ablation Study
BD-rate is computed over four operating points from 0.001 to 0.008 bpp (more negative = greater bitrate savings at matched semantic performance):

| Ablation Axis | Config | $\mathrm{RelMSE}^{5}$ BD-rate ($\downarrow\%$) | $\mathrm{COS}^{5}$ BD-rate ($\downarrow\%$) | $\mathrm{FDr}^{5}$ BD-rate ($\downarrow\%$) | Note |
|---|---|---|---|---|---|
| Auxiliary loss (vs. None) | None | 0 | 0 | 0 | Flow matching and REPA only |
| Auxiliary loss | Pixel MSE only | -43.38 | -41.75 | -73.20 | Helps over no auxiliary loss, but far weaker than semantic alignment |
| Auxiliary loss | **Semantic only (default)** | **-76.87** | **-77.18** | **-87.49** | Best across all three aggregate VFM metrics |
| Auxiliary loss | Both (Pixel MSE + Semantic) | -65.58 | -64.90 | -81.98 | Adding pixel MSE degrades savings by 5.5–12.3 points vs. semantic only |
| Encoder choice (vs. RAE encoder only) | RAE encoder only | 0 | 0 | 0 | Frozen DINOv3 representation input only |
| Encoder choice | Pixel encoder only | +50.65 | +49.47 | +37.35 | Requires at least 37.35% more bits at matched quality |
| Encoder choice | **Both (default)** | **-32.10** | **-32.92** | **-66.34** | Pixel and RAE features are complementary, cutting FDr bitrate by 66.34% |

### Key Findings
- **Pixel reconstruction supervision actively hurts semantic alignment at extreme rates**: Pure semantic cosine alignment achieves -76.87% / -77.18% / -87.49% BD-rate on $\mathrm{RelMSE}^{5}$ / $\mathrm{COS}^{5}$ / $\mathrm{FDr}^{5}$, whereas adding pixel MSE on top (Both) degrades all three metrics to -65.58% / -64.90% / -81.98%, directly corroborating the gradient-conflict analysis.
- **Representation features carry the bulk of efficiency, while pixel features remain complementary**: Relying solely on the pixel encoder costs 37.35%–50.65% more bits than using only the frozen RAE encoder, yet fusing both saves an additional 32.10%–66.34% over RAE-only by supplying local spatial detail that the frozen representation omits.
- **Choice of diffusion space sets the extreme-rate ceiling**: Holding the deep latent codec and training recipe fixed, RAE-CoD consistently outperforms Pixel-CoD and VAE-CoD; ImageNet-1K linear probing reinforces this gap, with SD2.1 VAE latents scoring just 5.62% Top-1 compared to 77.73%–86.47% across the five VFMs.
- **16-bit extreme compression and one-step DiffC stabilization**: Dropping the main latent $y$ and coding only the 16-bit hyper latent still anchors broad scene semantics, though different noise draws alter object identity and layout. Appending a single DiffC reverse-channel-coding step near $t=1$ (~4 theoretical bits, totaling ~20 bits or 0.000305 bpp) constrains the sampled state and markedly improves semantic stability.

## Highlights & Insights
- **Sharp diagnosis of semantic collapse**: Rather than stopping at qualitative failure cases, the paper isolates two testable mechanisms—reconstruction-vs.-semantic gradient orthogonality/negativity and space-level semantic efficiency under DiffC—providing a clean conceptual map of the sub-operating-rate regime.
- **Full-pipeline commitment to the RAE space**: RAE-CoD drops MSE and LPIPS completely and aligns the entropy-coded condition directly to DINOv3 targets, turning an abrupt failure cliff into the theoretically ideal regime where SR and SQ stay flat while SC decays smoothly.
- **Reusable blinded VLM evaluation protocol**: The three-stage "independent unit inventory → per-image clean/JPEG anchor normalization → text-only bidirectional matching" design solves VLM scale drift and decouples intrinsic visual coherence from source fidelity. It transfers cleanly to image editing, extreme super-resolution, and semantic video compression.
- **Fixed-rate 4-bit VQ hyperprior + one-step DiffC**: Replacing a factorized hyperprior with a 16-bit VQ message and optionally adding a few reverse-channel-coding bits to pin down early diffusion noise offers a practical blueprint for ultra-low-rate semantic communication.

## Limitations & Future Work
- **Resolution and scale constraints**: As noted by the authors, all experiments are restricted to $256\times 256$ images and a ~0.9B-parameter DDT, leaving high-resolution scaling (e.g., $1024\times 1024$+) and model-size scaling laws unexplored.
- **Decoding latency and bitstream serialization**: Inference requires 100-step Euler sampling plus RAEv2 decoding, which is substantially slower than one-step diffusion codecs. In addition, the 20-bit one-step DiffC experiment measures theoretical KL bits in memory without serializing a standalone bitstream (omitting arithmetic-coder termination, metadata, and container overhead).
- **Potential representation proximity in evaluation**: Although the five evaluation VFMs exclude DINOv3 and are backed by blinded Qwen3.5-9B judging and a Kodak user study, operating in DINOv3 space shares inductive biases with self-supervised ViT evaluators like DINOv2; downstream task metrics (e.g., detection/segmentation) and larger human studies would further strengthen validation.
- **Future directions**: Combining RAE-CoD with one-step or few-step RAE distillation for fast decoding, extending the framework to arbitrary resolutions and video, and packaging the hybrid VQ + DiffC scheme into a deployable progressive bitstream are promising next steps.

## Related Work & Insights
- **vs CoD / Pixel-CoD (Jia et al., 2026b)**: CoD performs compression-oriented diffusion in pixel space, giving a stronger high-rate distortion ceiling without an autoencoder bottleneck, but loses semantic structure quickly at extreme bitrates; RAE-CoD trades high-rate pixel ceilings for dramatically stronger semantic fidelity at 0.001–0.008 bpp.
- **vs AEIC-ME / StableCodec (Zhang et al., 2025; 2026b)**: These one-step diffusion codecs offer fast decoding and inspire RAE-CoD's deep entropy bottleneck and progressive rate pruning, yet their reliance on MSE and LPIPS causes gradient conflict and semantic collapse below normal operating rates; RAE-CoD removes reconstruction losses at the cost of multi-step sampling.
- **vs PerCo-SD / ResULIC (Körber et al., 2024; Ke et al., 2025)**: Both condition reconstruction-oriented VAE latent diffusion priors (e.g., Stable Diffusion) on compressed controls or semantic residuals, but VAE latents exhibit weak linear semantic separability (5.62% Top-1 for SD2.1 VAE), leading to deformation at extreme rates that RAE-CoD avoids via DINOv3 RAE latents.
- **vs DiffC (Liu et al., 2025)**: DiffC converts pretrained diffusion models into zero-shot progressive codecs via reverse-channel coding without retraining, though PFR search is compute-heavy; this paper both repurposes DiffC as a space-isolation probe and layers a single DiffC step onto 16-bit RAE-CoD to reduce sampling variance with ~4 extra theoretical bits.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Clearly identifies and dissects "semantic collapse" near zero bits, then translates both diagnostic findings directly into an RAE-space compression-oriented diffusion codec.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Well-rounded evidence spanning gradient geometry, DiffC space controls, five-VFM aggregates, a blinded VLM protocol, human preferences, and clean ablations; mainly constrained by 256×256 resolution and curve-only main results.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp problem framing, tight causal link from diagnosis to architecture, and transparent appendix details on protocols, architectures, and caveats.
- Value: ⭐⭐⭐⭐☆ Establishes both a strong paradigm and a principled evaluation protocol for ultra-low-bitrate semantic image compression and generative coding.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Quasi-Monte Carlo Methods Enable Extremely Low-Dimensional Deep Generative Models](../../ICLR2026/image_generation/quasi-monte_carlo_methods_enable_extremely_low-dimensional_deep_generative_model.md)
- [\[ICLR 2026\] Autoregressive-based Progressive Coding for Ultra-Low Bitrate Image Compression](../../ICLR2026/image_generation/autoregressive-based_progressive_coding_for_ultra-low_bitrate_image_compression.md)
- [\[ICCV 2025\] Learning to See in the Extremely Dark](../../ICCV2025/image_generation/learning_to_see_in_the_extremely_dark.md)
- [\[NeurIPS 2025\] Diff-ICMH: Harmonizing Machine and Human Vision in Image Compression with Generative Prior](../../NeurIPS2025/image_generation/diff-icmh_harmonizing_machine_and_human_vision_in_image_compression_with_generat.md)
- [\[ICLR 2027\] Distilling Drifting Transformers with Representation Autoencoders](distilling_drifting_transformers_with_representation_autoencoders.md)

</div>

<!-- RELATED:END -->
