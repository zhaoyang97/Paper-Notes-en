---
title: >-
  [Paper Note] GeoShrink: Accelerating Diffusion Transformers with Two Lines of Code
description: >-
  [ICLR 2027][Image Generation][Diffusion Transformers] GeoShrink accelerates Diffusion Transformers at the solver interface via geometry-aware innovation shrinkage and minimax geometric anchoring, improving PSNR by +3.10 dB on FLUX.1-dev and +5.44 dB on HunyuanVideo at ~5x speedup.
tags:
  - ICLR 2027
  - Image Generation
  - Diffusion Transformers
  - Training-Free Acceleration
  - Geometric Anchoring
date: 2026-12-19
content_hash: 98b351e94c2bdc0f
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code/) for clean math rendering, diagrams, and cross-venue search.

# GeoShrink: Accelerating Diffusion Transformers with Two Lines of Code

**Conference**: ICLR 2027  
**arXiv**: [2609.33723](https://arxiv.org/abs/2609.33723)  
**OpenReview**: [https://openreview.net/forum?id=JPPvmnym2h](https://openreview.net/forum?id=JPPvmnym2h)  
**Area**: Image Generation  
**Keywords**: Diffusion Transformers, Training-Free Acceleration, Solver-Interface Prediction, Geometric Shrinkage, Geometric Anchoring  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code/](https://en.papernotes.org/ICLR2027/image_generation/geoshrink_accelerating_diffusion_transformers_with_two_lines_of_code/)  

## TL;DR
GeoShrink is a training-free Diffusion Transformer acceleration method operating entirely at the solver interface: it preserves the original dense sampling grid, evaluates the model only at geometrically spaced anchor steps, and fills skipped steps by adding an adaptively shrunk fraction of the latest observed output innovation, achieving +3.10 dB PSNR on FLUX.1-dev and +5.44 dB PSNR on HunyuanVideo over the strongest fidelity baselines at roughly $5\times$ speedup.

## Background & Motivation
Diffusion Transformers (DiTs) have emerged as the standard backbone across image (SD3.5, FLUX.1-dev), video (HunyuanVideo), human motion (HY-Motion), audio (TangoFlux, ACE-Step), and 3D generation (TRELLIS, Hunyuan3D-2), yet sampling remains costly because a large network must be evaluated repeatedly along the denoising trajectory. Existing training-free acceleration strategies fall into two camps: directly reducing the number of sampling steps (or adopting higher-order numerical solvers), and caching or forecasting intermediate network features across timesteps (e.g., DeepCache, FORA, TeaCache, ToCa, TaylorSeer, SpeCa, and ResilPhase). Direct step reduction degrades integration accuracy on coarse grids under aggressive NFE compression, whereas feature caching and forecasting couple tightly to model-specific internal representations, requiring per-backbone engineering of cache layers, token ratios, reuse intervals, or verification rules.

The underlying tension is that a numerical solver only consumes the model's output velocity (or noise) field at each stage rather than any internal hidden states, yet predicting skipped solver-facing outputs from past exact evaluations raises a delicate question: how much of the latest observed change should be reused? Empirically, small retention weights underuse trajectory momentum, whereas full reuse or aggressive extrapolation ($\omega > 1$) rapidly amplifies color, contrast, and structural drift. Meanwhile, without controlling how fast the gap between consecutive exact queries grows, an unexpected turn in the future trajectory can cause prediction exposure to blow up.

This paper sidesteps internal feature access altogether and formulates acceleration purely at the solver interface: keep the original dense solver grid intact, store only the three most recent exact outputs, and turn high-dimensional feature forecasting into estimating the reliability of an already observed update direction. **Core idea: compute a parameter-free geometric shrinkage weight from the turning angle between consecutive output innovations and the normalized forecast horizon, and pair it with a minimax geometric anchor schedule that minimizes the worst-case adjacent gap expansion, unifying how much to reuse and where to query in two lines of core logic.**

## Method

### Overall Architecture
GeoShrink leaves the pretrained network, the underlying solver $\mathcal{D}_t$, and the original dense noise schedule $\{\sigma_t\}_{t=0}^T$ untouched. Given a total step count $T$ and an exact evaluation budget $B$, the method first computes $B$ anchor stages via a geometric anchor schedule (including three initial bootstrap queries and the terminal stage). Sampling then loops through every stage of the original grid from $t=T$ down to $t=1$: at anchor stages, the model runs an exact forward pass and refreshes the three-slot output buffer; at skipped stages, a geometric shrinkage predictor synthesizes the solver-facing output from the buffer before the original solver updates the latent state.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: noise x_T, grid {σ_t}, steps T, budget B"] --> B["Geometric Anchor Scheduling<br/>minimize max gap ratio, project to grid"]
    B --> C["Loop over original grid t = T → 1"]
    C -->|t in anchor set| D["Exact model forward V_θ(x_t, σ_t, c)<br/>update 3-slot exact output buffer"]
    C -->|t is skipped| E["Geometric Shrinkage Prediction<br/>compute ω_t from θ and ρ_t, predict v_t"]
    D --> F["Original solver update x_{t-1} = D_t(x_t, v_t)"]
    E --> F
    F -->|loop finishes| G["Output final sample x_0"]
```

### Key Designs

**1. Geometric Anchor Scheduling: allocating exact queries to minimize worst-case gap expansion**

Because future trajectory turning is unobservable during inference, prediction exposure on skipped stages must be bounded through anchor spacing. Denoting consecutive anchor gaps in a forward progress coordinate by $h_j$, Lemma 1 shows that any skipped stage inside the cell following $h_j$ has a normalized forecast horizon bounded by the adjacent gap ratio $h_{j+1}/h_j$. Bounding every adjacent ratio by $\Gamma$ caps the geometric exposure $R_t$ at $\Gamma^2$ and guarantees a model-free floor of $(1+\Gamma^2)^{-1}$ on the retention coefficient $\omega_t$.

Under a fixed query budget $B$, total span $T-1$, and unit bootstrap gaps $h_1 = h_2 = 1$ (so three exact outputs are available immediately to form two consecutive innovations), minimizing the maximum adjacent gap ratio $\max_{2\le j\le B-2} h_{j+1}/h_j$ admits a unique continuous solution—a geometric mesh:

$$h_j = r_\star^{\max(j-2, 0)},\quad j=1,\dots,B-1,\qquad \sum_{j=1}^{B-1} r_\star^{\max(j-2,0)} = T-1,\quad r_\star \ge 1$$

Intuitively, anchors are densest at the beginning where trajectory curvature is high and bootstrap observations are needed, then expand smoothly at a constant ratio $r_\star$ so no single skipped interval stretches disproportionately. To map these continuous anchors onto the discrete solver grid, GeoShrink applies a guarded order-preserving integer projection $\Pi_{\mathrm{grid}}$ (fixing offsets $0, 1, 2$ and $T-1$, and clamping even-rounded interior anchors between lower and upper slot guards), guaranteeing exactly $B$ distinct grid stages.

**2. Geometric Shrinkage Prediction: adapting innovation retention from trajectory turning and horizon**

At any skipped stage $t$, GeoShrink reads only the three most recent exact queries $t^{(3)} > t^{(2)} > t^{(1)} > t$ to form the latest innovation $\Delta v = v_t^{(1)} - v_t^{(2)}$ and the previous innovation $\Delta v^- = v_t^{(2)} - v_t^{(3)}$. Predictions are restricted to the bounded one-dimensional family $v_t(\omega) = v_t^{(1)} + \omega \Delta v$ with $0 \le \omega \le 1$: compared with linear extrapolation ($\omega > 1$), capping $\omega \le 1$ prevents overshoot when the vector field bends, while compared with zero-order reuse ($\omega = 0$), retaining a fraction of $\Delta v$ tracks local trajectory momentum.

To determine $\omega_t$ without tunable hyperparameters, the method treats the unit directions of $\Delta v$ and $\Delta v^-$ as projective lines, measures local turning via the squared sine of their acute angle $\sin^2\theta = \|P_{\Delta v^-}^{\perp}\Delta v\|_2^2 / \|\Delta v\|_2^2$, and measures forecast distance using the update-midpoint normalized horizon $\rho_t = (\mu_t - \sigma_t^{(1)}) / (\sigma_t^{(1)} - \sigma_t^{(2)})$ where $\mu_t = (\sigma_t + \sigma_{t-1})/2$. Transporting the latest unit direction along the spherical chordal tangent by $\rho_t$ and normalizing yields an extrapolated line $\widetilde{u}_t$; orthogonally projecting $\Delta v$ onto $\widetilde{u}_t$ and then projecting back onto the cache-compatible line $\operatorname{span}(\Delta v)$ yields a unique round-trip projection rule:

$$v_t = v_t^{(1)} + \frac{v_t^{(1)} - v_t^{(2)}}{1 + \rho_t^2 \sin^2\theta},\qquad \omega_t = \frac{1}{1 + \rho_t^2 \sin^2\theta}$$

Both geometric cues combine cleanly in the exposure term $R_t = \rho_t^2 \sin^2\theta$: when the trajectory is nearly straight ($\sin^2\theta \approx 0$) or the query is close to the last anchor (small $\rho_t$), $\omega_t$ approaches $1$ to reuse the full innovation; when strong turning or a long forecast horizon is detected, $\omega_t$ shrinks smoothly toward conservative zero-order reuse. The appendix further proves that this exact weight minimizes a turning-penalized quadratic variational objective and extends without cross-block coupling to orthogonal direct-sum (e.g., multimodal) output spaces.

### A Worked Example
Consider running FLUX.1-dev or HunyuanVideo on its 50-step reference grid ($T=50$) with an exact evaluation budget of $B=10$ (roughly $5\times$ speedup). Before sampling starts, GeoShrink solves $1 + \sum_{k=0}^{7} r_\star^k = 49$ for the geometric ratio $r_\star$ and applies the guarded integer projection to pick 10 anchor stages: the first three stages ($t=50, 49, 48$) and the final stage ($t=1$) are fixed as anchors, while the six interior anchors spread out geometrically. During sampling, steps 50, 49, and 48 execute exact DiT forward passes to populate the three-slot output buffer and yield the first pair of innovations $(\Delta v, \Delta v^-)$. At skipped stages such as $t=47$, the DiT is bypassed completely: GeoShrink evaluates $\rho_t$ from the stage midpoint and $\sin^2\theta$ from the two cached innovations, computes $\omega_t \in (0, 1]$, forms $v_t = v_t^{(1)} + \omega_t \Delta v$, and passes $v_t$ to the unmodified solver to take a fine-grained step to $x_{t-1}$. Each subsequent anchor triggers a fresh exact forward pass that resets accumulated drift until the full 50-step grid completes and outputs $x_0$.

## Key Experimental Results

### Main Results
All experiments are run on NVIDIA A100 GPUs across five random seeds. Speedups measure sampling latency (excluding encoding and decoding) relative to the corresponding full-NFE reference.

| Model | Benchmark | Method | Speedup | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Task Score ↑ |
|-------|-----------|--------|---------|--------|--------|---------|--------------|
| SD3.5 Medium (28 steps) | Pick-a-Pic | TeaCache ($l=0.4$) | 2.66× | 20.872 | 0.7616 | 0.2942 | 0.7671 (ImageReward) |
| SD3.5 Medium (28 steps) | Pick-a-Pic | SpeCa ($\tau_0=7, \beta=0.3$) | 2.40× | 20.759 | 0.7743 | 0.2704 | 0.7873 (ImageReward) |
| SD3.5 Medium (28 steps) | Pick-a-Pic | ResilPhase ($\mathcal{N}=3, O=1$) | 2.76× | 18.483 | 0.7451 | 0.2921 | 0.7813 (ImageReward) |
| SD3.5 Medium (28 steps) | Pick-a-Pic | **GeoShrink ($B=10$)** | **2.80×** | **24.744** | **0.8450** | **0.2078** | **0.7924** (ImageReward) |
| FLUX.1-dev (50 steps) | Pick-a-Pic | TeaCache ($l=1.4$) | 4.82× | 18.0757 | 0.6850 | 0.4123 | 0.9207 (ImageReward) |
| FLUX.1-dev (50 steps) | Pick-a-Pic | ResilPhase ($\mathcal{N}=6, O=1$) | 4.97× | 18.5211 | 0.7083 | 0.3499 | 0.9219 (ImageReward) |
| FLUX.1-dev (50 steps) | Pick-a-Pic | **GeoShrink ($B=10$)** | **4.98×** | **21.6227** | **0.7903** | **0.2552** | **0.9468** (ImageReward) |
| HunyuanVideo (50 steps) | ChronoMagic-150 | TeaCache ($l=0.4$) | 4.62× | 17.620 | 0.6706 | 0.3492 | 41.1334 (MTScore) |
| HunyuanVideo (50 steps) | ChronoMagic-150 | ResilPhase ($\mathcal{N}=6, O=1$) | 4.98× | 19.881 | 0.6854 | 0.2878 | 42.7770 (MTScore) |
| HunyuanVideo (50 steps) | ChronoMagic-150 | **GeoShrink ($B=10$)** | **4.99×** | **25.317** | **0.8202** | **0.1699** | **42.9833** (MTScore) |
| HunyuanVideo (50 steps) | VBench | ResilPhase ($\mathcal{N}=6, O=1$) | 4.98× | 18.920 | 0.6709 | 0.3341 | 79.78 (VBench) |
| HunyuanVideo (50 steps) | VBench | **GeoShrink ($B=10$)** | **4.99×** | **22.8045** | **0.7925** | **0.1930** | **80.18** (VBench) |

Across diverse non-image modalities at matched NFE budgets, retaining the dense solver grid with GeoShrink consistently outperforms direct step reduction:

| Modality / Model / Benchmark | Budget (NFE) | Comparison | Key Metrics (Direct → GeoShrink) |
|------------------------------|--------------|------------|----------------------------------|
| Audiovisual / MiniMax-H3 / ChronoMagic-150 | 10 (30-step ref) | Direct vs. GeoShrink | PSNR 17.49 → **24.21**; LPIPS 0.363 → **0.168**; SI-SDR -0.28 → **1.51** |
| Human Motion / HY-Motion-1.0 / SSAE-100 | 10 (50-step ref) | Direct vs. GeoShrink | RA-MPJPE 120.62 → **5.30**; Global MPJPE 501.16 → **26.01**; VelErr 7.33 → **0.69** |
| 3D Generation / TRELLIS / T3Bench-300 | 10 (25-step SLAT) | Direct vs. GeoShrink | Center CD2 $2.01\times 10^{-6}$ → **$1.01\times 10^{-6}$**; LPIPS 0.0094 → **0.0042** |
| 3D Generation / Hunyuan3D-2 / GSO-100 | 25 (50-step ref) | Direct vs. GeoShrink | Surface CD2 $3.75\times 10^{-4}$ → **$1.80\times 10^{-4}$**; Normal 6.55° → **6.19°** |
| Audio / TangoFlux / AudioCaps-100 | 20 (40-step ref) | Direct vs. GeoShrink | LSD 8.01 → **4.85**; MS-STFT 0.332 → **0.090**; SI-SDR 6.92 → **18.52** |
| Music / ACE-Step / MusicCaps-100 | 30 (40-step ref) | Direct vs. GeoShrink | LSD 7.33 → **6.95**; MS-STFT 0.285 → **0.229**; SI-SDR 9.18 → **11.30** |

### Ablation Study
Component ablation on SD3.5 Medium at $4\times$ acceleration separating geometric anchoring (Geo) and innovation shrinkage (Shrink):

| Config | PSNR ↑ | SSIM ↑ | LPIPS ↓ | ImageReward ↑ | Note |
|--------|--------|--------|---------|---------------|------|
| Fixed-Linear | 9.882 | 0.4048 | 0.7023 | -1.2556 | uniform spacing + linear extrapolation; severe divergence |
| Geo-Linear | 15.457 | 0.6213 | 0.4148 | 0.2786 | geometric anchoring alone adds +5.58 dB PSNR |
| Fixed-Shrink | 19.556 | 0.6923 | 0.3883 | 0.5594 | shrinkage alone adds +9.67 dB PSNR (largest single gain) |
| **GeoShrink** | **19.851** | **0.7355** | **0.3606** | **0.6192** | full model achieves the best result across all metrics |

### Key Findings
- **Shrinkage prevents collapse while geometric anchoring sharpens fidelity**: Replacing linear extrapolation with geometric shrinkage alone (Fixed-Linear → Fixed-Shrink) lifts PSNR by +9.67 dB and swings ImageReward from -1.2556 to +0.5594. Adding geometric anchoring further raises SSIM by +0.0432 and ImageReward by +0.0598, confirming that controlling forecast overshoot and bounding gap expansion are complementary.
- **Strong advantage over internal feature-caching baselines on image and video**: At ~5× acceleration, GeoShrink beats the strongest fidelity baseline (ResilPhase) by +3.10 dB PSNR on FLUX.1-dev and +5.44 dB PSNR on HunyuanVideo ChronoMagic-150 while simultaneously leading on ImageReward, MTScore, and VBench, establishing a better speed-quality Pareto frontier without touching internal layers.
- **Massive gains on kinematically sensitive modalities, with minor variance on select 3D/music budgets**: On HY-Motion, GeoShrink reduces geometric and kinematic errors by tens to hundreds of times over direct step reduction (at 40 NFE, RA-MPJPE drops from 25.69 to 0.10), showing how sensitive motion trajectories are to coarse solver grids. Conversely, Hunyuan3D-2 (e.g., 15 NFE) and ACE-Step music generation (e.g., 25 NFE MS-STFT/SI-SDR) exhibit small single-metric reversals at isolated budgets, indicating modality-dependent sensitivity to output-space interpolation.

## Highlights & Insights
- **Architecture-agnostic solver-interface acceleration**: Unlike feature caching and forecasting methods (TeaCache, TaylorSeer, SpeCa) that require backbone-specific hooks and cache policies, GeoShrink reads only the last three model outputs and noise levels, enabling plug-and-play deployment across image, video, audiovisual, motion, audio, music, and 3D diffusion transformers.
- **Reframing high-dimensional forecasting as scalar reliability estimation**: By deriving $(1 + \rho_t^2 \sin^2\theta)^{-1}$ from chordal tangent transport and round-trip line projection, the method eliminates learned predictors and calibration sets while remaining candid in theory about what past observations can and cannot identify (Propositions 4–5 and Appendix C.9).
- **Principled minimax derivation of geometric anchor spacing**: Rather than relying on heuristic schedules, minimizing the worst-case adjacent gap ratio under fixed coverage and unit bootstrap spans uniquely yields a geometric mesh—a clean scheduling principle that transfers directly to other history-based ODE and flow-matching accelerators.

## Limitations & Future Work
- **Blindness to purely tangential acceleration and lack of affine exactness**: As noted in Appendix C.9, the projective angle $\sin^2\theta$ only detects normal turning and is blind to purely tangential speed changes ($g(t)=b(t)v$). Because GeoShrink deliberately avoids time-scaled extrapolation ($\lambda_{q,n}\Delta v$), it is not affine-exact except when consecutive spans match.
- **Limited headroom on already few-step distilled generators**: The method requires three initial bootstrap exact evaluations and targets multi-step reference grids (25–50 steps); its speedup ceiling is naturally narrower on 4-to-8-step distilled diffusion or consistency models.
- **Untested empirical potential of blockwise shrinkage on heterogeneous modalities**: While Appendix C.8 derives a clean Blockwise GeoShrink extension for orthogonal direct-sum spaces, the main experiments do not test whether modality-specific or frequency-band shrinkage weights $\omega_b$ resolve the minor reversals observed on Hunyuan3D-2 and ACE-Step.

## Related Work & Insights
- **vs TeaCache / FORA / ToCa (internal feature caching)**: These methods reuse intermediate attention or MLP representations across timesteps and require architecture-specific layer/token choices; GeoShrink operates strictly outside the backbone with minimal memory overhead (three cached outputs) and achieves markedly higher fidelity at ~5× speedup.
- **vs TaylorSeer / SpeCa / ResilPhase (internal feature forecasting)**: These approaches extrapolate hidden features via Taylor series, speculative verification, or phase mapping, still coupling tightly to internal DiT layers and hyperparameters; GeoShrink predicts only the solver-facing output with zero tunable parameters yet surpasses them on both FLUX.1-dev and HunyuanVideo.
- **vs DPM-Solver++ / UniPC / Align Your Steps (fast solvers and direct step reduction)**: Fast numerical solvers shorten the sampling grid directly, which can miss fine temporal or kinematic dynamics at low NFE; GeoShrink shows that preserving the original dense grid with sparse exact queries is often more effective, and the two directions are orthogonal and potentially composable.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Breaks out of internal feature-caching conventions by unifying parameter-free geometric shrinkage and minimax geometric anchoring directly at the solver interface.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 7 generative modalities and 10 modern DiT backbones with strong baselines, clean ablations, and transparent reporting of minor reversals.
- Writing Quality: ⭐⭐⭐⭐⭐ Concise and intuitive main exposition paired with a rigorous, self-critical theoretical appendix covering variational equivalence, continuum limits, and error propagation.
- Value: ⭐⭐⭐⭐⭐ Delivers genuine plug-and-play acceleration across diverse diffusion transformers with two lines of core logic and no training or backbone modifications.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] AReA: Adaptive Receptive-Field Attention for Efficient High-Resolution Diffusion Transformers](area_adaptive_receptive-field_attention_for_efficient_high-resolution_diffusion_.md)
- [\[ICLR 2026\] Generation then Reconstruction: Accelerating Masked Autoregressive Models via Two-Stage Sampling](../../ICLR2026/image_generation/generation_then_reconstruction_accelerating_masked_autoregressive_models_via_two.md)
- [\[ICLR 2027\] Registers Matter for Pixel-Space Diffusion Transformers](registers_matter_for_pixel-space_diffusion_transformers.md)
- [\[ICLR 2026\] DiffSparse: Accelerating Diffusion Transformers with Learned Token Sparsity](../../ICLR2026/image_generation/diffsparse_accelerating_diffusion_transformers_with_learned_token_sparsity.md)
- [\[ICLR 2027\] Distilling Drifting Transformers with Representation Autoencoders](distilling_drifting_transformers_with_representation_autoencoders.md)

</div>

<!-- RELATED:END -->
