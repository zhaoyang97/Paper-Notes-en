---
title: >-
  [Paper Note] Moore, Escher, Penrose: A Conformal Golden Braid
description: >-
  [ICLR 2027][Image Generation][Conformal Transform] A training-free braided diffusion sampler pairs a non-invertible Escher conformal map with a matched reflexive generalized inverse to generate coherent self-referential scenes.
tags:
  - ICLR 2027
  - Image Generation
  - Conformal Transform
  - Constrained Diffusion Sampling
  - Generalized Inverse
date: 2026-12-19
content_hash: 0a3556c29b8b83bd
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/moore_escher_penrose_a_conformal_golden_braid/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/moore_escher_penrose_a_conformal_golden_braid/) for clean math rendering, diagrams, and cross-venue search.

# Moore, Escher, Penrose: A Conformal Golden Braid

**Conference**: ICLR 2027  
**arXiv**: [2610.02210](https://arxiv.org/abs/2610.02210)  
**OpenReview**: [https://openreview.net/forum?id=LHm0tOWX3c](https://openreview.net/forum?id=LHm0tOWX3c)  
**Area**: Image Generation  
**Keywords**: Conformal Transform, Constrained Diffusion Sampling, Generalized Inverse, Escher Recursive Imagery, Zero-Shot Image Generation  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/moore_escher_penrose_a_conformal_golden_braid/](https://en.papernotes.org/ICLR2027/image_generation/moore_escher_penrose_a_conformal_golden_braid/)  

## TL;DR
This paper introduces a training-free braided sampler for frozen text-to-image diffusion and flow-matching models that pairs a non-invertible Escher conformal warp $T$ with a matched reflexive generalized inverse $T^\dagger$, alternating denoising between the untwisted Droste source space and the twisted Escher space so scene content and recursive geometry evolve together.

## Background & Motivation
M. C. Escher's 1956 lithograph *Print Gallery* depicts a self-referential loop in which a viewer gazes at a print of a town whose buildings spiral back into the gallery containing the viewer. de Smit and Lenstra (2003) established that this geometry arises by applying a complex conformal power map $w = z^\alpha$ ($\alpha \in \mathbb{C}$) to a scale-periodic Droste source image satisfying $s(\lambda z) = s(z)$. Yet a coordinate correspondence only dictates where pixels map; it does not tell buildings, objects, and textures how to fuse seamlessly across the spiral join. Composing brand-new scenes directly inside this recursive geometry with a pretrained text-to-image prior remains challenging.

Prompting a frozen generator for self-reference imposes no exact pixel-level relation between regions, while applying the transformation post-hoc after generation enforces repetition at the cost of abrupt, poorly connected boundaries because the denoiser never saw the warped adjacencies. Injecting the forward warp $T$ during sampling lets the model react to the twist, but subsequent denoising steps either treat the intended artistic distortion as an artifact to "repair" or let corresponding copies drift apart; repeatedly applying $T$ merely compounds the warp. Even if an operator projects noisy iterates back onto geometrically admissible Escher images, denoising exclusively in the twisted space remains an out-of-distribution task for a prior trained on ordinary upright photographs.

The authors tackle this tension by maintaining two coupled representations—an untwisted, scale-recursive Droste source class $\mathcal{S}$ and its twisted Escher image class $\mathcal{E}$—linked by a matched operator pair. **Core idea: construct a reflexive generalized inverse $T^\dagger$ for the band-selecting forward map $T$ so that $TT^\dagger$ acts as an idempotent projector onto admissible Escher images without compounding the warp, and braid denoising steps across $T$ and $T^\dagger$ so the frozen model jointly develops natural scene content in source space and coherent visual joins in transformed space.**

## Method

### Overall Architecture
The method requires no fine-tuning and operates directly inside the sampling loop of a frozen rectified-flow text-to-image backbone (defaulting to the 12B-parameter latent model FLUX.1-dev, and transferring to the pixel-space model PixelDiT-1300M). At designated noise levels, geometric operators act on the model's clean-image prediction $\hat{x}_0 = x_t - \sigma_t v_\theta(x_t, t)$ in pixel space. Sampling starts with brief free denoising to establish global semantics, transitions into a twist-free scale-repetition warm-up to plant a nested scaffold, enters a braided switching window that alternates Escher and Droste denoising via $T$, $T^\dagger$, and in-loop $4\times$ super-resolution, and concludes with free denoising in the Escher representation to polish local appearance and seams.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Text Prompt + Initial Noise<br/>Free denoising with frozen flow prior"] --> B["Twist-Free Scale-Repetition Warm-Up<br/>Apply T0 every step at high noise"]
    B --> C["Matched Reflexive Generalized Inverse Pair<br/>T maps to Escher / T† returns to Droste"]
    C --> D["Cross-Representation Braided Sampling & Fresh Re-Noising<br/>Alternate Escher and Droste denoising"]
    D --> E["In-Loop 4× Super-Resolution & Transform Families<br/>Preserve inner details across five geometries"]
    E --> F["Final Escher Refinement<br/>Output 1024×1024 recursive scene"]
```

### Key Designs

**1. Twist-Free Scale-Repetition Warm-Up: Planting a nested scaffold before twisting**

Introducing a rotating conformal spiral too early, when high-noise predictions lack coherent structure, often causes the model to ignore the intended recursion and fill the center with ordinary textures. Between $\sigma = 0.95$ and $\sigma = 0.87$, the sampler therefore applies an untwisted scale-repetition operator $T_0 = E_1 B_1$ (corresponding to $p=0$ periods per turn) to every clean prediction. By extracting a fundamental source annulus and repeating it inward and outward by scale factor $\lambda$, $T_0$ encourages picture-in-picture anchors such as frames, mirrors, and windows while keeping the image upright and close to the pretrained model's natural data distribution.

Super-resolution is deliberately omitted during this warm-up phase because repeatedly enhancing noisy estimates tends to darken the image. Roughly 22 lightweight warm-up steps at working resolution suffice to seed scale recursion before any conformal twist is applied.

**2. Matched Reflexive Generalized Inverse Pair: Enforcing idempotent projection without compounding warps**

A naive inverse coordinate warp cannot restore recursive consistency during diffusion sampling: the forward Escher map $T$ discards everything outside a chosen source annulus $A = \{re^{i\theta} : R(\theta)/\lambda < r \le R(\theta)\}$ and regenerates the rest of the canvas, making $T$ non-invertible, while denoiser updates push iterates off the admissible Escher manifold. Re-applying $T$ to an Escher image compounds the twist rather than projecting it. To resolve this, the authors factor both operators into matched band-extraction and periodic-extension maps:

$$T = E_2 B_1, \qquad T^\dagger = E_1 B_2$$

Here $B_1$ extracts the source band $A$ and $E_1$ extends it via the Droste folding map $d(z) = \lambda^{m(z)} z$; $B_2$ reads the exact corresponding Escher band through the coordinate-matched representative $\psi(q) = \exp(\alpha_p[\log q - \log\eta + n(q)L])$, and $E_2$ renders that band with the conformal exponent $\beta_p = 1 - i p L / (2\pi)$ ($\alpha_p = \beta_p^{-1}$, $L = \log\lambda$). Because $B_1 E_1 = B_2 E_2 = \mathrm{id}$ in the continuous formulation, the pair satisfies the first two Penrose reflexive identities:

$$T T^\dagger T = T, \qquad T^\dagger T T^\dagger = T^\dagger, \qquad P_{\mathcal{E}} = T T^\dagger = E_2 B_2$$

Consequently, $P_{\mathcal{E}}$ is an idempotent projector onto the admissible Escher class $\mathcal{E}$: valid Escher images survive a round trip unchanged, whereas arbitrary denoised iterates are restored to strict recursion from the selected band without compounding distortion. Importantly, $T^\dagger$ is an algebraically chosen reflexive generalized inverse selected by Droste structure rather than a Euclidean minimum-norm or orthogonal Moore–Penrose projection.

**3. Cross-Representation Braided Sampling & Fresh Re-Noising: Developing source content and warped joins together**

Projection alone still leaves the denoiser working solely in the unfamiliar twisted domain. The sampler therefore braids denoising blocks with $T$ and $T^\dagger$ along the alternating path $\cdots \to D_{\mathcal{S}} \to T \to D_{\mathcal{E}} \to T^\dagger \to D_{\mathcal{S}} \to T \to \cdots$. Denoising in the Escher representation ($D_{\mathcal{E}}$) allows the frozen prior to inspect warped boundaries and blend architectural or textural seams directly in the final geometry; applying $T^\dagger$ then lifts those edits back to the untwisted Droste representation, where $D_{\mathcal{S}}$ refines objects and inner copies in-distribution before a final $T$ returns the scene to Escher space.

Standard non-operator steps follow the regular rectified-flow Euler update. Whenever a geometric operator is applied (including during warm-up), the modified clean prediction $\tilde{h}_{\mathrm{clean}}$ is re-noised to the next schedule level using freshly drawn Gaussian noise:

$$h_{\mathrm{next}} = a_{\mathrm{next}}\tilde{h}_{\mathrm{clean}} + b_{\mathrm{next}}\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)$$

Drawing fresh noise avoids warping existing noise: passing isotropic noise through a linear resampler $W$ alters its covariance from $I$ to $WW^*$, violating the denoiser's noise assumptions. An optional post-hoc "time travel" pass (off by default) re-noises the finished output to $\sigma_{\mathrm{tt}} = 0.75$ and denoises without operators to attempt smoothing residual seams.

**4. In-Loop $4\times$ Super-Resolution & Transform Families: Preserving inner detail across five recursive geometries**

Repeated bilinear resampling across representation switches rapidly blurs compressed inner copies. At each $T$ or $T^\dagger$ switch inside the braided window, the sampler upscales the decoded pixel prediction by $4\times$ using Real-ESRGAN (RRDBNet x4plus, fp16), applies the geometric map at high resolution, and area-downsamples back to $1024\times 1024$ (re-encoding through the VAE for latent backbones):

$$M_{\mathrm{pix}}(x) = \operatorname{down}_4\!\left(M(\operatorname{SR}_4(x))\right), \qquad M \in \{T, T^\dagger\}$$

Writing the coordinate rule in log-space as $y(w) = s(\exp Q(w))$ modulo the period lattice $\Lambda = L\mathbb{Z} + 2\pi i\mathbb{Z}$ generalizes the framework to five transformation families: **Conformal twist** (varying signed periods per revolution $p$), **Poles** (superposing local twists around multiple centers), **Möbius** (precomposing with $(w-a)/(w-b)$ for two linked centers), **Square** (non-conformal rectangular nesting via square-perimeter arclength), and **Rimrings** (adding a radial term $h(r) = Ar/(R_0 - r)$ that packs bands near an outer rim, where $T^\dagger$ is omitted because inversion is numerically unstable and visible band divisions are intentional).

### A Worked Example
Under the default FLUX.1-dev schedule ($1024\times 1024$, 128 FlowMatch Euler steps, distilled guidance scale 3.5, inset scale $s_{\mathrm{in}} = 1/\lambda = 1/4$, $p = 1$) generating a library mirror scene: steps 0–18 ($\sigma: 1.0 \to 0.95$) run free denoising to lay out bookshelves and a central mirror; steps 19–40 ($\sigma: 0.95 \to 0.87$) apply $T_0$ with fresh re-noising on every step, planting a $1/4$-scale upright copy inside the mirror; at step 41 ($\sigma_{\mathrm{hi}} = 0.87$), the prediction is VAE-decoded, upscaled $4\times$ with Real-ESRGAN, warped by $T$, downsampled, and re-encoded into Escher space; steps 42–49 denoise for 9 steps in Escher space so shelves curve smoothly across the spiral join; at step 50 ($\sigma \approx 0.83$), $4\times$ SR + $T^\dagger$ pulls the reconciled geometry back into Droste space; steps 51–96 denoise in source space to sharpen the inner library copy; at step 97 ($\sigma_{\mathrm{lo}} = 0.50$), a final $4\times$ SR + $T$ maps the enriched scene back into Escher space; and steps 98–127 ($\sigma: 0.50 \to 0$) finish with operator-free denoising to polish lighting, edges, and fine textures.

## Key Experimental Results

### Main Results
Primary evaluation is qualitative, comparing recursive structure and identical central $128\times 128$ crops enlarged $8\times$ across fixed prompt–seed pairs, accompanied by animated zoom views without new content generation (`https://assafshocher.github.io/escher/supplement.html`). Appendices B and D additionally report cross-backbone transfer settings/runtime and a quantitative discrete idempotence check:

| Backbone | Domain & Size | Resolution / Steps | Intervention Schedule ($\sigma_w / \sigma_{\mathrm{hi}} / \sigma_{\mathrm{lo}} / \sigma_{\mathrm{tt}}$) | Hardware & Runtime |
|----------|---------------|--------------------|----------------------------------------------------------------------------------|--------------------|
| FLUX.1-dev (default) | Latent DiT (12B, $8\times$ VAE) | $1024\times 1024$ / 128 | $0.95 / 0.87 / 0.50 / 0.75$ | Single 96 GB Blackwell GPU, $\approx 2$ min (peak $\approx 45$ GB) |
| PixelDiT-1300M (transfer) | Pixel DiT (1.3B, no VAE) | $1024\times 1024$ / 128 | $0.96 / 0.92 / 0.69 / 0.82$ | Single RTX 5090, $\approx 20$ s |

| Checkerboard Idempotence Check ($P = TT^\dagger$) | Scale Ratio $\lambda = 2$ | Scale Ratio $\lambda = 4$ | Scale Ratio $\lambda = 16$ | Note |
|--------------------------------------------------|---------------------------|---------------------------|----------------------------|------|
| Discrete round-trip residual $\|P^2(Tx) - P(Tx)\|$ | 0.011 | 0.012 | 0.014 | At the bilinear-resampling floor; layout preserved with mild edge blur |

### Ablation Study
Figure 8 fixes the base prompt and initial seed per row (e.g., cereal box and library mirror scenes) and evaluates cumulative additions using both full outputs and central $8\times$ crops (pixels 448–575):

| Config | Global Recursive Layout | Central $8\times$ Crop | Note |
|--------|-------------------------|------------------------|------|
| Prompt-only | Plausible scene, no nesting | No recursive copy | Base prompt cannot enforce geometric correspondence |
| Extended-prompt | Stylized scene, lacks exact recursion | No coherent inner loop | Appending Escher description does not bind regions |
| Post-hoc $T$ | Enforces spiral repetition | Harsh seams and broken connections | Denoiser cannot adapt boundaries after generation |
| $T$ at $\sigma = 0.87$ | Initial twist appears | Loose, drifting inner copy | Missing warm-up and inverse return |
| $+ \text{Warm-up } T_0$ | Outer recursive scaffold forms | Cereal box shows ordinary art; mirror shows shelves without a second mirror | Lacks $T^\dagger$–$T$ braiding to build inner recursion |
| $+ T^\dagger$ & final $T$ at $\sigma = 0.50$ | Coherent global twist and joins | Clear secondary recursive scene emerges inside | Braided switching drives the core recursion gain |
| $+ \text{In-loop } 4\times \text{SR}$ (full model) | Sharp global and recursive fidelity | Small edges and inner details clearly restored | $4\times$ SR counteracts bilinear resampling blur |
| $+ \text{Time travel}$ ($\sigma_{\mathrm{tt}} = 0.75$, optional) | Sometimes softens joins, inconsistent | Can amplify seams (e.g., waterfall) | Disabled in the main sampler |

### Key Findings
- **The $T^\dagger$ and final $T$ braid is decisive for genuine inner recursion**: With warm-up and a single $T$ alone, the $8\times$ central crops revert to conventional content (plain illustration on the cereal box, ordinary shelves in the mirror); adding $T^\dagger$ to denoise in source space before the final $T$ at $\sigma_{\mathrm{lo}} = 0.50$ is what develops a recognizable nested scene.
- **In-loop $4\times$ SR sharpens inner copies but hurts warm-up**: Applying Real-ESRGAN at the three window switches substantially clarifies fine details in $8\times$ crops, whereas applying SR during high-noise warm-up ($\sigma \in [0.95, 0.87]$) darkens noisy predictions and is therefore omitted there.
- **The recipe transfers cleanly from latent to pixel space once noise levels are re-matched**: Moving from FLUX.1-dev to the VAE-free PixelDiT-1300M removes the encode/decode overhead and cuts runtime from $\approx 2$ minutes to $\approx 20$ seconds, but requires shifting intervention $\sigma$ levels upward (matching running-estimate correlation to the final image) because PixelDiT progresses further at the same $\sigma$.
- **Geometry families and failure modes expose clear boundaries**: Poles, Möbius, and Square all preserve recognizable scene motifs under altered topologies, and Rimrings turns its uninverted band edges into plausible material layers (tortillas, ledges, coils, plate rims). Conversely, a fixed recursion center can lock onto an off-target background window instead of an off-center canvas (Figure 9, left), and optional time travel can accentuate seams rather than remove them (Figure 9, right).

## Highlights & Insights
- **Algebraic reflexive inversion solves non-invertible geometric projection**: Rather than chasing a Euclidean minimum-norm pseudoinverse, factoring $T = E_2 B_1$ and $T^\dagger = E_1 B_2$ over matched fundamental bands yields exact continuous Penrose reflexivity ($TT^\dagger T = T$), giving an idempotent projector $TT^\dagger$ that restores constraints without compounding warps.
- **Braiding converts an OOD generation problem into alternating in-distribution synthesis and warped seam reconciliation**: The paper's sharpest insight is that projection alone leaves the model struggling in an unfamiliar twisted space; just three window switches ($T \to T^\dagger \to T$) let one frozen prior compose natural objects in Droste space and stitch spiral connections in Escher space.
- **Transferable constrained-sampling blueprint**: Pairing analytic reflexive generalized inverses with cross-space braiding, switch-only $4\times$ SR, and fresh Gaussian re-noising is backbone-agnostic and readily applicable to other non-bijective or periodic illusion tasks such as self-tiling, spherical/hyperbolic warps, and pixel-space rectified-flow editing.

## Limitations & Future Work
- **Fixed recursion center causes subject misalignment**: Because the recursion center is fixed on the canvas, warm-up can anchor the nest on a centered background feature (such as a window) rather than an off-center subject (such as a painter's canvas); attention-guided or saliency-based center placement is a natural extension.
- **Discrete resampling and nonlinear steps break exact continuous identities**: Finite raster resolution, bilinear interpolation, $4\times$ SR, and final free denoising lie outside the continuous Penrose identities, so outputs cannot guarantee pixel-exact self-similarity and optional time travel occasionally worsens seams.
- **Lack of automated quantitative benchmarks and unstable inverses**: Evaluation relies almost entirely on qualitative visual inspection and a synthetic checkerboard residual test, lacking automated metrics or user studies for recursion fidelity and prompt alignment; additionally, strongly divergent maps like Rimrings still lack stable inverses.

## Related Work & Insights
- **vs Visual Anagrams (Geng et al., 2024) & LookingGlass (Chang et al., 2025)**: These methods fuse denoising predictions across orthogonal or spatial warps using bijective views or Laplacian pyramids. This paper addresses **non-invertible scale-recursive maps** that discard content outside a fundamental band, introducing a matched reflexive inverse pair and sequential cross-representation braiding.
- **vs Generative Powers of Ten (Wang et al., 2024) & ZoomLDM (Yellapragada et al., 2025)**: Both coordinate multi-scale diffusion for semantic zooming where content is free to change across magnifications, whereas this work enforces exact self-referential repetition under conformal rotation using a frozen prior.
- **vs DDNM (Wang et al., 2023) & $\Pi$GDM (Song et al., 2023)**: Pseudoinverse-guided inverse-problem samplers project iterates against an external measurement operator; here the constraint couples regions of the generated image to each other, repurposing generalized inversion for internal representation switching.
- **vs Cipolina-Kun et al. (2022)**: That work unwarped Escher's *Print Gallery* into straightened views to inpaint the missing center and mapped the completion back. This paper extends the straightened-space intuition from inpainting an existing artwork to generating entirely new scenes while iteratively updating both representations throughout sampling.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Elegantly unifies conformal complex analysis, Penrose reflexive generalized inverses, and braided sampling for frozen diffusion models.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong qualitative galleries, multi-geometry comparisons, $8\times$ crop ablations, and FLUX-to-PixelDiT transfer, though lacking quantitative generation metrics or human evaluation.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, disciplined mathematical exposition with transparent failure cases and honest separation between continuous theory and discrete raster behavior.
- Value: ⭐⭐⭐⭐☆ While centered on recursive computational art, the matched-inverse braided sampling paradigm offers a reusable blueprint for non-bijective constrained generation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICCV 2025\] Golden Noise for Diffusion Models: A Learning Framework](../../ICCV2025/image_generation/golden_noise_for_diffusion_models_a_learning_framework.md)
- [\[ICML 2026\] Conformal Reliability: A New Evaluation Metric for Conditional Generation](../../ICML2026/image_generation/conformal_reliability_a_new_evaluation_metric_for_conditional_generation.md)
- [\[ICML 2026\] Conf-Gen: Conformal Uncertainty Quantification for Generative Models](../../ICML2026/image_generation/conf-gen_conformal_uncertainty_quantification_for_generative_models.md)
- [\[NeurIPS 2025\] Towards a Golden Classifier-Free Guidance Path via Foresight Fixed Point Iterations](../../NeurIPS2025/image_generation/towards_a_golden_classifier-free_guidance_path_via_foresight_fixed_point_iterati.md)
- [\[CVPR 2026\] Beyond the Golden Data: Resolving the Motion-Vision Quality Dilemma via Timestep Selective Training](../../CVPR2026/image_generation/beyond_the_golden_data_resolving_the_motion-vision_quality_dilemma_via_timestep_.md)

</div>

<!-- RELATED:END -->
