---
title: >-
  [Paper Note] PDMD: Projected Distribution Matching Distillation for Video Diffusion Models
description: >-
  [ICLR 2027][Video Generation][Distribution Matching Distillation] One-line orthogonal projection of the DMD update against the student-critic endpoint residual filters critic error without extra networks or passes, reaching 83.73 VBench on Wan2.1 and 83.17 VideoGen-Eval on MiniMax-H3 at 4 NFE.
tags:
  - ICLR 2027
  - Video Generation
  - Distribution Matching Distillation
  - Step Distillation
  - Few-Step Generation
date: 2026-12-19
content_hash: 5ae486a48d295b63
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/video_generation/pdmd_projected_distribution_matching_distillation_for_video_diffusion_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/video_generation/pdmd_projected_distribution_matching_distillation_for_video_diffusion_models/) for clean math rendering, diagrams, and cross-venue search.

# PDMD: Projected Distribution Matching Distillation for Video Diffusion Models

**Conference**: ICLR 2027  
**arXiv**: [2609.35768](https://arxiv.org/abs/2609.35768)  
**OpenReview**: [https://openreview.net/forum?id=qOH29wi5Iw](https://openreview.net/forum?id=qOH29wi5Iw)  
**Code**: [https://pdmd2026.github.io/](https://pdmd2026.github.io/)  
**Area**: Video Generation  
**Keywords**: video diffusion models, distribution matching distillation, step distillation, error filtering, few-step generation  
**Web**: [https://en.papernotes.org/ICLR2027/video_generation/pdmd_projected_distribution_matching_distillation_for_video_diffusion_models/](https://en.papernotes.org/ICLR2027/video_generation/pdmd_projected_distribution_matching_distillation_for_video_diffusion_models/)  

## TL;DR
Projected Distribution Matching Distillation (PDMD) adds a single-line orthogonal projection to DMD that removes the update component parallel to the student-critic endpoint residual, filtering critic estimation error with zero extra networks, losses, or forward passes and achieving 83.73 VBench on Wan2.1 and 83.17 VideoGen-Eval on MiniMax-H3 joint video-audio generation at 4 NFE.

## Background & Motivation
Modern video diffusion transformers such as Sora, Wan, Seedance, and MiniMax-H3 have made rapid progress in visual fidelity and motion dynamics, yet inference typically requires dozens of function evaluations (NFEs) over long spatiotemporal token sequences. Distribution Matching Distillation (DMD) compresses a many-step teacher into a few-step student by minimizing the reverse KL divergence via the difference between an online critic score and a frozen teacher score. In practice, however, DMD training is notoriously unstable: as iterations progress, generated videos become increasingly oversaturated, accumulate high-frequency speckle and unnatural textures, and eventually collapse.

This degradation stems from the online critic. Because the critic is trained alternately with a moving student, it inevitably suffers from both approximation error and tracking lag, and its score enters every student update directly so errors compound over time. Existing remedies such as DMD2, rCM, AnyFlow, and ADV mitigate instability by taking extra critic steps, adding an adversarial discriminator, or introducing auxiliary trajectory-consistency and regularization losses. While helpful, these additions bring extra memory overhead, additional forward passes, multi-stage training schedules, or coupled optimization instability.

Rather than bolting new modules or objectives onto DMD, this paper asks whether critic error can be filtered out using quantities DMD already computes. **Core idea: treat the student-critic endpoint residual—the difference between the critic's zero-cost one-step denoised endpoint and the student sample—as an unbiased estimator of critic error at a fixed noisy query, and orthogonally project out the component of the DMD update parallel to this residual to suppress a constant fraction of critic error while preserving high-dimensional signal.**

## Method

### Overall Architecture
PDMD retains the exact student-teacher-critic architecture and alternating training loop of standard DMD, introducing no auxiliary network, dataset, loss term, or extra model pass. Given Gaussian noise and text conditioning, the few-step student produces a clean endpoint that is re-noised under the teacher schedule to form a noisy query; the frozen teacher and online critic evaluate scores at this query to compute the raw DMD score-difference update, while the critic score is linearly converted into its one-step denoised endpoint. PDMD then forms the student-critic endpoint residual and projects out the parallel component from the DMD update before backpropagating into the student.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Gaussian noise z + text condition c"] --> B["Few-step student generates x0^s<br/>and re-noises to query x_t"]
    B --> C["Frozen teacher & online critic<br/>compute score-difference update d"]
    C --> D["Student-Critic Endpoint Residual<br/>convert x0^c & form r = x0^c - x0^s"]
    D --> E["Orthogonal Projection Error Filtering<br/>project out r-parallel component -> d_perp"]
    E --> F["Backpropagate to update student<br/>alternate with critic training"]
```

### Key Designs

**1. Student-Critic Endpoint Residual: Unbiased Critic-Error Estimation at Zero Extra Cost**

In standard DMD, the student update is the score difference $\bm{d} = \bm{s}_{\mathrm{critic}}(\bm{x}_t, t, \bm{c}) - \bm{s}_{\mathrm{teacher}}(\bm{x}_t, t, \bm{c})$. Although the critic's approximation and lag errors corrupt this update, the true error is unobserved and cannot be subtracted directly. Because the critic is trained with a squared $\ell_2$ denoising loss on re-noised student endpoints $\bm{x}_t = \alpha_t \bm{x}_0^s + \sigma_t \bm{\epsilon}$, its population-optimal endpoint at a fixed noisy query $Q = q$ is the conditional mean of the student endpoint, $\bm{c}^\star(q) = \mathbb{E}[\bm{x}_0^s \mid Q=q]$.

The learned critic score converts linearly into its one-step denoised endpoint $\bm{x}_0^c = (\bm{x}_t + \sigma_t^2 \bm{s}_{\mathrm{critic}}) / \alpha_t$ with no extra forward pass. Defining the student-critic endpoint residual as $\bm{r} = \bm{x}_0^c - \bm{x}_0^s$ decomposes it into the true critic endpoint error $\bm{e} = \bm{x}_0^c - \bm{c}^\star(q)$ minus zero-mean conditional sample variation $\bm{\xi} = \bm{x}_0^s - \bm{c}^\star(q)$, yielding an unbiased estimator of critic error:

$$\mathbb{E}[\bm{R} \mid Q=q] = \bm{e}, \qquad \bm{R} = \bm{x}_0^c - \bm{S} = \bm{e} - \bm{\xi}$$

Since converting endpoints to scores at a fixed noise level only applies a positive scalar rescaling, this observable residual points along the critic error direction in score space as well—including stale-score error caused by critic lag—using only quantities already computed during a DMD step.

**2. Orthogonal Projection Error Filtering: One-Line Suppression of Critic Error with High-Dimensional Signal Retention**

Given the residual $\bm{r}$, PDMD removes the component of the DMD update $\bm{d}$ parallel to $\bm{r}$ via an orthogonal rank-one projection (leaving $\bm{d}$ unchanged when $\bm{r}=\bm{0}$):

$$\bm{d}_{\perp} = \bm{P}_{\bm{r}}^{\perp}\bm{d} = \bm{d} - \frac{\langle \bm{d}, \bm{r} \rangle}{\|\bm{r}\|^2}\bm{r}$$

In practice, this requires only a single line of code on top of DMD. For joint video-audio models such as MiniMax-H3, the projection is applied per sample and independently to the video and audio latents, each using its own endpoint residual.

Applying Cauchy-Schwarz to the conditional moments yields a lower bound on the expected fraction of critic-error energy removed, $\gamma_e(\bm{R}) = \|\bm{P}_{\bm{R}}\bm{e}\|^2 / \|\bm{e}\|^2$:

$$\mathbb{E}\!\left[\gamma_e(\bm{R}) \mid Q=q\right] \geq \frac{\|\bm{e}\|^2}{\|\bm{e}\|^2 + \operatorname{tr}\bm{\Sigma}(q)}$$

where $\operatorname{tr}\bm{\Sigma}(q)$ is the conditional variance (Bayes risk) of student endpoints at query $q$. When the critic error matches this conditional variance, the projection removes at least 50% of critic-error energy in expectation; moreover, the attenuation automatically strengthens when critic lag grows and relaxes when the critic catches up. Under high-dimensional concentration and weak alignment between the ideal update and the residual, this rank-one deletion removes a constant fraction of critic error while discarding only a vanishing fraction of useful DMD signal—retaining a median 88% of the video update norm on MiniMax-H3 while visibly stripping high-frequency speckle from decoded update targets.

### Loss & Training
PDMD leaves DMD's loss formulation, optimizer, and alternating training schedule unchanged. On Wan2.1-T2V-1.3B (full-parameter fine-tuning, 81 frames at 480×832), training uses 42K captions with no real video on 64 H100 GPUs (global batch size 64), AdamW with student/critic learning rates of $4\times 10^{-7} / 8\times 10^{-8}$, a 1:1 student-to-critic update ratio, teacher guidance scale 5, and no discriminator loss. On MiniMax-H3-33B (joint video-audio DiT, 5-second 544p mixed aspect ratios), both student and critic use rank-128 LoRA (scaling 128) trained on 248K VidProM prompts without real video across 16 H100 GPUs (global batch size 16), student/critic learning rates of $5\times 10^{-5} / 1\times 10^{-5}$, and the standard 1:5 TTUR schedule (with 1:1 also validated).

## Key Experimental Results

### Main Results
On 4-NFE text-to-video generation with Wan2.1-T2V-1.3B (944 AnyFlow-augmented VBench prompts, 5 seeds each), PDMD leads in VBench total score, quality, and dynamic degree, and is preferred over every baseline—including the 50-step teacher—by 20 human annotators in visual and motion quality:

| Method | NFE | VBench Total | Quality | Dynamic | Semantic | User Visual (Win-Loss%) | User Motion (Win-Loss%) |
|--------|-----|--------------|---------|---------|----------|-------------------------|-------------------------|
| Wan2.1-T2V-1.3B (Teacher) | 50×2 | 83.06 | 85.02 | 68.61 | 75.23 | +17.6 | +24.3 |
| rCM | 4 | 83.13 | 85.14 | 78.06 | 75.10 | +33.8 | +17.7 |
| ADV | 4 | 81.47 | 83.61 | 63.89 | 72.91 | +34.6 | +19.2 |
| AnyFlow | 4 | 83.54 | 85.28 | 59.44 | 76.57 | +24.0 | +28.9 |
| DMD† | 4 | 82.70 | 85.06 | 86.39 | 73.24 | +53.6 | +35.2 |
| DMD2† | 4 | 83.44 | 85.84 | 76.67 | 73.84 | +39.5 | +30.9 |
| **PDMD (Ours)** | **4** | **83.73** | **85.89** | **89.72** | 75.09 | – | – |

On 4-NFE joint video-audio generation with MiniMax-H3-33B (387 VideoGen-Eval prompts at 544p), PDMD achieves the highest visual total score, tops all six audio metrics among 4-NFE models, and wins pairwise human evaluations against every 4-NFE baseline:

| Method | NFE | Video Total | Quality | Dynamic | Semantic | Audio PQ | Audio IB | DeSync ↓ | User Overall (Win-Loss%) |
|--------|-----|-------------|---------|---------|----------|----------|----------|----------|--------------------------|
| MiniMax-H3-33B (Teacher) | 50 | 82.41 | 82.22 | 66.67 | 83.20 | 6.567 | 0.229 | 0.797 | -37.0 |
| H3 Turbo LoRA | 4 | 81.57 | 81.29 | 54.78 | 82.69 | 6.406 | 0.183 | 0.839 | +34.6 |
| rCM† | 4 | 81.18 | 80.98 | 58.40 | 81.95 | 6.063 | 0.194 | 0.916 | +43.7 |
| AnyFlow† | 4 | 81.97 | 81.82 | 64.60 | 82.60 | 6.092 | 0.161 | 0.905 | +59.2 |
| DMD† | 4 | 82.76 | 82.68 | 61.76 | 83.05 | 6.381 | 0.176 | 0.905 | +29.7 |
| DMD2† | 4 | 82.27 | 82.51 | 59.95 | 81.34 | 6.305 | 0.153 | 0.921 | +35.1 |
| **PDMD (Ours)** | **4** | **83.17** | **83.25** | **71.83** | 82.86 | **6.530** | **0.195** | **0.802** | – |

### Ablation Study
Controlled ablations on MiniMax-H3 (update ratios, 2-NFE distillation, learning-rate scaling, and partial projection) confirm that the specific projection direction—rather than mere step-size shrinkage—drives training stability:

| Config (MiniMax-H3 VideoGen-Eval) | NFE | Student:Critic | Video Total | Quality | Audio PQ | DeSync ↓ | Note |
|-----------------------------------|-----|----------------|-------------|---------|----------|----------|------|
| DMD† (1:1) | 4 | 1:1 | 82.37 | 82.24 | 6.321 | 0.891 | Unprojected baseline with 1 critic step |
| DMD† (1:5, 1/10 lr) | 4 | 1:5 | 82.76 | 82.68 | 6.381 | 0.905 | Needs 10× lower lr to peak at 5,500 iters; still oversaturates |
| PDMD (1:1) | 4 | 1:1 | 82.90 | 83.14 | 6.538 | 0.808 | Beats all 4-NFE baselines without TTUR |
| PDMD (1:5, Full) | 4 | 1:5 | 83.17 | 83.25 | 6.530 | 0.802 | Compatible with TTUR for further gain |
| PDMD (1.25× student lr) | 4 | 1:5 | 83.18 | – | – | – | Stays stable through 5,000 iters; rules out pure norm shrinkage |
| Partial PDMD ($\beta=0.5$) | 4 | 1:5 | 74.90 | – | – | – | Restoring half the removed component drops below 4-step base (79.48) by 4k iters |
| DMD† (2-NFE) | 2 | 1:5 | 81.58 | 81.87 | 4.529 | 1.022 | Severe audio and sync degradation at 2 steps |
| PDMD (2-NFE) | 2 | 1:5 | 82.88 | 82.83 | 6.061 | 0.838 | Holds 80+ total across 6k iters; strong audio gains |

### Key Findings
- **Direction matters more than update magnitude**: Across six MiniMax-H3 projection variants (none, random, critic score, teacher endpoint residual, residual-parallel only, and PDMD), random projection barely changes norm and degrades like DMD, while keeping only the residual-parallel component (11% norm) collapses fastest into prompt-independent pebble textures. PDMD removes a median 12% of the video update norm and stays stable; raising its student learning rate by 1.25× still ends at 83.18 at 5,000 iterations, ruling out simple step-size shrinkage.
- **Long-horizon stability and reduced oversaturation**: On Wan2.1, matched DMD† peaks at 82.70 (1,500 iterations) before collapsing to 63.04 (5,000) and 56.09 (7,500), whereas PDMD scores 83.44 at 5,000 and stays above 83.5 through 10,000 iterations. Color statistics corroborate the visual gain, with mean saturation dropping from 0.709 to 0.476 on Wan2.1 and from 0.460 to 0.357 on MiniMax-H3.
- **2D theoretical verification**: On a ring of eight Gaussians with an exact teacher, PDMD cuts mean squared error to the ideal update by 28% for $\sigma \in [0.15, 1.1]$. Under a 20× slower critic on a two-mode target, PDMD cuts single-mode collapse from 14/20 (DMD) and 16/20 (random projection) down to 3/20.

## Highlights & Insights
- **Zero-overhead one-line error filter**: PDMD stabilizes few-step video distillation without any discriminator, real-video data, extra forward pass, or multi-stage recipe, making it an immediate drop-in upgrade for existing DMD pipelines.
- **Adaptive lag damping**: The theoretical factor $\rho(q) = \operatorname{tr}\bm{\Sigma}(q) / (\|\bm{e}\|^2 + \operatorname{tr}\bm{\Sigma}(q))$ reveals why PDMD beats fixed step-size reductions—it aggressively damps delayed feedback precisely when the critic is stale and naturally releases the update once the critic catches up.
- **Modality-agnostic transferability**: Applying the projection independently to video and audio latents simultaneously improves audio-video sync (DeSync 0.905 → 0.802) and audio aesthetics on MiniMax-H3, and the same critic-error filter can plug directly into DMD2, rCM, AnyFlow, or image/3D distillation frameworks.

## Limitations & Future Work
- **Single-step (1-NFE) quality remains limited**: At 1 NFE, PDMD outputs still appear smeared, suggesting that one-step video generation may require an auxiliary objective such as a discriminator loss or lower-variance biased error estimators.
- **Theoretical scope and exact-critic boundary**: The analysis guarantees conditional error removal rather than global convergence of coupled student-critic dynamics; if useful signal aligns with the residual—or when the critic is already exact—the projection can still discard useful signal.
- **Perceptual gap to frontier teachers and diversity**: On MiniMax-H3, human raters still prefer the 50-step teacher by 37.0 percentage points overall despite PDMD's higher VideoGen-Eval total score, highlighting both a remaining perceptual gap and metric limitations; sample diversity across seeds and prompts is also not systematically evaluated.

## Related Work & Insights
- **vs DMD / DMD2**: Standard DMD suffers from compounding critic errors and oversaturation, while DMD2 mitigates tracking lag with extra critic steps (TTUR) and adversarial discriminator supervision at higher memory and tuning cost. PDMD filters critic error directly inside the update, working both standalone at a 1:1 update ratio and complementarily alongside TTUR.
- **vs rCM / AnyFlow / ADV**: rCM and AnyFlow rely on two-stage trajectory or flow-map pretraining followed by DMD, and ADV adds adaptive regression and temporal regularizers. PDMD preserves a single-stage pure-DMD workflow while outperforming these heavier hybrids at 4 NFE on both video and audio benchmarks.
- **vs Perp-Neg / APG**: Perp-Neg and APG apply orthogonal projection to inference-time classifier-free guidance components to curb oversaturation; PDMD brings orthogonal projection to training-time distribution matching gradients along a provably unbiased critic-error estimator.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints critic error as the root of DMD oversaturation and turns an already-computed endpoint residual into a provably unbiased, one-line error filter.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Spans 2D theoretical verification, 1.3B Wan2.1, and 33B MiniMax-H3 joint video-audio distillation, backed by thorough direction/step-size/ratio/2-NFE ablations and user studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Tightly connects theory, decoded update visualizations, controlled ablations, and large-scale video benchmarks with clear, disciplined exposition.
- Value: ⭐⭐⭐⭐⭐ A zero-cost, drop-in one-line improvement to DMD with immediate practical utility for video and multimodal diffusion distillation.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] CoDMD: Copula-aware Distribution Matching Distillation for Fast Video Generation](../../NeurIPS2026/video_generation/codmd_copula_aware_distribution_matching_distillation_for_fast_video_generation.md)
- [\[ICCV 2025\] Adversarial Distribution Matching for Diffusion Distillation Towards Efficient Image and Video Synthesis](../../ICCV2025/video_generation/adversarial_distribution_matching_for_diffusion_distillation_towards_efficient_i.md)
- [\[ICLR 2027\] Parallel Decoding Distillation for Fast Image and Video Generation](parallel_decoding_distillation_for_fast_image_and_video_generation.md)
- [\[ICLR 2027\] Enhancing Autoregressive Video Generation via Representation Adversarial Distillation](enhancing_autoregressive_video_generation_via_representation_adversarial_distill.md)
- [\[CVPR 2026\] Transition Matching Distillation for Fast Video Generation](../../CVPR2026/video_generation/transition_matching_distillation_for_fast_video_generation.md)

</div>

<!-- RELATED:END -->
