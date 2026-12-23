---
title: >-
  [Paper Note] SALD: Self-Referenced Advantage Learning for Diffusion Models
description: >-
  [ICLR 2027][Image Generation][Diffusion Model] SALD evaluates each image-caption pair at low- and high-noise paths with a single shared diffusion model, combining sample-level advantage weighting (AGD), per-image noise-gap memory (TAM), and spectral residual gating (SAD) to consistently improve FID and text-image alignment across four architectures and seven benchmarks.
tags:
  - ICLR 2027
  - Image Generation
  - Diffusion Model
  - Flow Matching
  - Curriculum Learning
date: 2026-12-19
content_hash: fe2e725b0fd7ea2a
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/sald_self-referenced_advantage_learning_for_diffusion_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/sald_self-referenced_advantage_learning_for_diffusion_models/) for clean math rendering, diagrams, and cross-venue search.

# SALD: Self-Referenced Advantage Learning for Diffusion Models

**Conference**: ICLR 2027  
**arXiv**: [2610.01496](https://arxiv.org/abs/2610.01496)  
**OpenReview**: [https://openreview.net/forum?id=gIL85FnRcA](https://openreview.net/forum?id=gIL85FnRcA)  
**Code**: [https://github.com/arya-domain/SALD](https://github.com/arya-domain/SALD)  
**Area**: Image Generation  
**Keywords**: diffusion model, flow matching, self-referenced learning, curriculum learning, spectral bias  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/sald_self-referenced_advantage_learning_for_diffusion_models/](https://en.papernotes.org/ICLR2027/image_generation/sald_self-referenced_advantage_learning_for_diffusion_models/)  

## TL;DR
Without introducing an external teacher or additional trainable parameters, SALD evaluates each image-caption pair along a low-noise reference path and a high-noise training path using the same diffusion model, combining sample-level advantage weighting (AGD), persistent per-image noise-gap memory (TAM), and spectral residual gating (SAD) to consistently lower FID and improve text-image alignment across SANA, PixArt-$\Sigma$, and FLUX.2 Klein on seven benchmarks.

## Background & Motivation
Diffusion and flow-matching models have become the standard backbones for high-resolution image synthesis, yet standard mean-squared error objectives still average gradients uniformly over training pairs, timesteps, and latent elements. As post-training progresses, difficulty diverges sharply across image-caption pairs: clean portraits on plain backgrounds converge quickly, whereas cluttered scenes with reflections, occlusion, and thin text retain high error for much longer. Meanwhile, neural spectral bias causes coarse low-frequency structures to be learned before fine high-frequency textures, so uniform training keeps spending gradient budget on already learned samples and frequency bands.

Existing remedies address only fragments of this issue. Timestep or SNR reweighting schemes such as EDM and Min-SNR apply the same global rule to every sample at a given noise level; hard-example mining and distributionally robust optimization (DRO) rely on raw single-path loss magnitudes that conflate intrinsic sample difficulty with random noise draws; classical curriculum learning depends on static difficulty orderings that go stale as the model improves. In parallel, recent language-model self-distillation methods (such as SDFT and SDPO) show that a single model can generate rich online supervision from an internal reference, but they rely on in-context demonstrations or feedback-conditioned output distributions that do not exist in continuous-noise diffusion training.

Because diffusion models already possess a natural difficulty axis defined by the noise schedule, a lower-noise view of the same image-caption pair can act as an internal reference for a higher-noise view. Rather than distilling the easy-path prediction into the hard path, this paper converts the error increase between the two paths into a relative difficulty signal. **Core idea: evaluate every image-caption pair with one shared diffusion model along a gradient-free low-noise reference path and a differentiable high-noise training path, and extract self-referenced advantages from both scalar loss gaps and residual power-spectrum differences to unify sample reweighting, per-image noise-gap curricula, and frequency-derived latent weighting.**

## Method

### Overall Architecture
SALD targets flow-matching latent diffusion models, taking a frozen VAE image latent and its text prompt as input and predicting the standard velocity field with zero changes to the inference pipeline. At each training step, the framework first determines a discrete noise-level gap for each image using a warm-up base schedule modulated by its historical difficulty memory, then draws independent Gaussian noises to build an easy low-noise path and a hard high-noise path for the same model. The easy path runs under `no_grad` strictly as an internal reference, while the hard path retains the computation graph for backpropagation; scalar loss differences and 2D FFT residual power-spectrum differences feed three coupled modules that produce per-sample batch weights, updated memory states, and per-element latent weights before forming the unified training objective.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Image Latent + Text Condition"] --> B["Temporal Advantage Memory (TAM)<br/>Modulate noise gap via EMA history"]
    B -->|Low-noise step + independent noise| C["Easy Path Forward (no_grad reference)<br/>Compute residual and scalar loss"]
    B -->|High-noise step + independent noise| D["Hard Path Forward (gradient on)<br/>Compute residual and scalar loss"]
    C --> E["Spectral Advantage Decomposition (SAD)<br/>Compare 2D FFT power spectra into latent weights"]
    D --> E
    C --> F["Advantage-Guided Diffusion (AGD)<br/>Normalize loss increase into batch weights"]
    D --> F
    F -->|Write detached value to EMA buffer| B
    E --> G["Unified SALD Objective<br/>Batch sample weight x spectral latent weight"]
    F --> G
    G --> H["Backpropagate to Update Shared Parameters"]
```

### Key Designs

**1. Temporal Advantage Memory (TAM): maintain an adaptive per-image easy-to-hard noise-gap curriculum**

A single-step advantage estimate is noisy because fresh Gaussian noise is sampled at every iteration, and fixing a constant noise gap throughout training either destabilizes early estimates or fails to push persistently hard examples later on. TAM allocates one non-trainable scalar memory entry per training image (shared across all captions of that image), initialized to zero. During the first $K$ warm-up steps, a base gap ramps linearly from $1$ to $\Delta_{\max}$; afterward, the base gap is sampled uniformly from $\{1, \dots, \Delta_{\max}\}$.

Before constructing the two noisy latents for an example, TAM modulates the base gap with the image's stored difficulty memory and clips it to the valid discrete range:

$$\delta_i = \operatorname{clip}\!\left(\operatorname{round}\!\left[\delta_{\mathrm{base}}(s)\bigl(1+\lambda\tanh(m_i)\bigr)\right], 1, \Delta_{\max}\right)$$

where $m_i$ is the stored memory and $\lambda \ge 0$ controls modulation strength. A low-noise index is sampled on the discrete schedule and shifted by $\delta_i$ to form the high-noise index. After computing the current advantage, TAM updates the buffer via an exponential moving average $m_i \leftarrow \alpha m_i + (1-\alpha)\operatorname{sg}(A_i)$ using only the numerical value with no backpropagation through time. Persistently positive memory widens future noise gaps for hard images while negative memory narrows them for well-learned ones, yielding a continuous per-sample curriculum without external priors.

**2. Advantage-Guided Diffusion (AGD): convert dual-path relative loss increases into differentiable batch weights**

Uniform flow-matching loss treats all samples in a mini-batch equally, whereas raw loss-magnitude reweighting mixes intrinsic sample hardness with timestep and image complexity. AGD measures how much the time-weighted mean-squared velocity error grows from the easy path to the hard path, defining the self-referenced advantage as $A_i = \ell_{\mathrm{h},i} - \operatorname{sg}(\ell_{\mathrm{e},i})$. Crucially, stop-gradient is applied only to the easy reference loss, so $A_i$ remains differentiable with respect to model parameters through the hard path. A large positive advantage indicates that an image-caption pair degrades sharply when visual cues are corrupted and thus relies on text conditioning that the model has not yet mastered.

To reallocate gradient budget across the mini-batch without altering the overall loss scale, AGD passes the temperature-scaled advantage through a sigmoid and normalizes across the batch of size $B$:

$$q_i = \operatorname{sigmoid}(A_i/\tau), \qquad \omega_i = \frac{B\,q_i}{\sum_{j=1}^{B} q_j}$$

This normalization enforces a mean batch weight of $1$ and couples all samples through the denominator. Because $\omega_i$ is not detached, backpropagation includes both the weighted hard-path loss gradient and a second-order coupling term through $\omega_i$ that pulls high-error samples toward easier ones. Controlled experiments in the appendix confirm what $A_i$ tracks: for fixed timesteps, pair identity explains $73.3\%$ of advantage variance across noise draws, and progressively truncating captions causes $A_i$ to rise monotonically, showing that AGD specifically up-weights underdetermined text-image pairs.

**3. Spectral Advantage Decomposition (SAD): derive frequency-aware latent element weights from residual power spectra**

Because AGD assigns a single scalar weight to an entire image, it cannot distinguish which frequency components inside the latent residual remain under-learned. Motivated by neural spectral bias, SAD applies an orthonormal 2D real FFT independently to each channel of the easy and hard velocity residuals, computes their power spectra, and defines the spectral advantage $S_i = P_{\mathrm{h},i} - \operatorname{sg}(P_{\mathrm{e},i})$ with stop-gradient applied only to the easy spectrum. Frequency bins where the hard residual carries higher spectral energy than the easy reference yield positive spectral advantage.

SAD maps $S_i$ through a sigmoid gate with temperature $\tau_s$, transforms the gate back to the latent domain via inverse real FFT, takes its magnitude, and normalizes across all $D = CHW$ latent elements to maintain an average weight near $1$:

$$G_i = \operatorname{sigmoid}(S_i / \tau_s), \qquad \widetilde{M}_i = \left|\mathcal{F}_r^{-1}(G_i)\right|, \qquad M_i = \frac{D\,\widetilde{M}_i}{\sum_{p=1}^{D}\widetilde{M}_{i,p} + \varepsilon_m}$$

As in AGD, $M_i$ stays differentiable through the hard residual power spectrum. The authors explicitly note that because power spectra discard Fourier phase, $M_i$ is a zero-phase frequency-derived latent weight rather than a spatially localized pixel-error map. Even so, ablations against a single-path $P_{\mathrm{h},i}$-only gate show that subtracting the easy reference narrows active gate bins ($G_i > 0.5$) from nearly every frequency down to the $38\%\text{--}50\%$ of bins that genuinely worsen under higher noise, visibly sharpening fine textures and high-frequency details.

### Loss & Training
SAD first weights each sample's squared hard-path residual element-wise, and AGD aggregates those sample losses across the mini-batch:

$$\ell_i^{\mathrm{SAD}} = \frac{w(t_{\mathrm{h},i})}{D}\sum_{p=1}^{D} M_{i,p}\, r_{\mathrm{h},i,p}^2, \qquad \mathcal{L}_{\mathrm{SALD}}(\theta) = \frac{1}{B}\sum_{i=1}^{B}\omega_i\,\ell_i^{\mathrm{SAD}}$$

Only the easy-path references ($\ell_{\mathrm{e},i}$ and $P_{\mathrm{e},i}$) are detached; both $\omega_i$ and $M_i$ carry gradients into $\theta$, while TAM updates non-trainable state values. All main experiments fine-tune official pretrained checkpoints on NVIDIA RTX A6000 GPUs with AdamW and bf16 mixed precision for $10\text{k}$ steps (global batch size $B=8$), using default hyperparameters $\tau=0.5$, $\tau_s=0.5$, $\alpha=0.90$, and $\Delta_{\max}=250$. The extra gradient-free easy-path forward adds roughly $25\%$ per-step training overhead, but wall-clock-matched comparisons (giving baselines $12.5\text{k}$ steps) show SALD still leads, with zero inference overhead.

## Key Experimental Results

### Main Results
The paper evaluates SALD across four architectures (SANA 0.6B/1.6B, PixArt-$\Sigma$, FLUX.2 Klein Base 4B), seven image-text datasets, and two resolutions ($512\times 512$ and $1024\times 1024$) against uniform fine-tuning (Base) and recent baselines SpeeD, Temporal Diff, and SRA (all trained for $10\text{k}$ steps). Representative results are summarized below:

| Model & Resolution | Dataset | Metric | Ours (SALD) | Prev. SOTA / Best Baseline | Gain over Best Baseline |
|---|---|---|---|---|---|
| SANA 1.6B ($512$) | COCO 2017 | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **22.76** / **26.88** / **0.7391** | 25.38 (SpeeD) / 26.87 / 0.7405 | FID -2.62 |
| SANA 1.6B ($512$) | MultiGen-20M | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **23.86** / **26.29** / **0.7533** | 26.05 (SRA) / 26.29 / 0.7539 | FID -2.19 |
| SANA 1.6B ($512$) | CUB-200 | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **18.16** / **26.29** / **0.7537** | 20.72 (Temp. Diff) / 26.28 / 0.7722 | FID -2.56 |
| SANA 1.6B ($512$) | Oxford 102 Flowers | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **27.37** / **26.57** / **0.7781** | 32.04 (SpeeD) / 26.54 / 0.7781 | FID -4.67 |
| SANA 0.6B ($512$) | COCO 2017 | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **29.31** / **27.06** / **0.7374** | 31.26 (SRA) / 27.06 / 0.7397 | FID -1.95 |
| PixArt-$\Sigma$ ($512$) | CUB-200 | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **20.50** / **29.55** / **0.7452** | 22.14 (Temp. Diff) / 25.48 / 0.7452 | FID -1.64 |
| SANA 0.6B ($1024$) | DALL$\cdot$E 3 1M | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **11.98** / **31.06** / **0.7826** | 13.84 (Temp. Diff) / 30.73 / 0.7839 | FID -1.86 |
| FLUX.2 Klein 4B ($1024$) | MAGICK | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **31.63** / **25.49** / **0.7591** | 35.05 (SRA) / 24.93 / 0.7803 | FID -3.42 |
| FLUX.2 Klein 4B ($1024$) | DALL$\cdot$E 3 1M | FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | **10.85** / **31.84** / **0.7585** | 13.44 (SRA) / 31.82 / 0.7618 | FID -2.59 |

On the compositional benchmark GenEval (SANA 0.6B trained on MultiGen-20M, Appendix Table 11), SALD reaches **63.20%** overall, substantially outperforming Base (54.42%), Min-SNR (58.45%), and the strongest reweighting baseline DRO (60.20%), with the largest margins on Counting (56.56% vs. at most 49.69%) and Color Attribution (41.75% vs. at most 38.25%).

### Ablation Study
Key ablations on SANA 0.6B for COCO 2017 ($512\times 512$) and MAGICK ($1024\times 1024$), compiled from Table 3 and Appendix Table 13:

| Config | COCO FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | MAGICK FID $\downarrow$ / CLIP $\uparrow$ / LPIPS $\downarrow$ | Note |
|---|---|---|---|
| Base (uniform) | 31.59 / 26.80 / 0.7408 | 38.59 / 26.68 / 0.7470 | Standard uniform flow-matching baseline |
| AGD only | 30.95 / 26.30 / 0.7462 | 37.75 / 26.73 / 0.7354 | Best single-module COCO FID |
| TAM only | 30.98 / 26.50 / 0.7474 | 37.35 / 26.74 / 0.7323 | Best single-module MAGICK FID |
| SAD only | 31.02 / 26.49 / 0.7427 | 37.86 / 26.70 / 0.7314 | Best single-module LPIPS on both sets |
| AGD + TAM (w/o SAD) | 30.78 / 26.60 / 0.7529 | 37.34 / 26.72 / 0.7396 | Dropping spectral weighting degrades LPIPS |
| TAM + SAD (w/o AGD) | 30.36 / 26.86 / 0.7391 | 37.23 / 26.78 / 0.7389 | Strongest pair, yet behind full model on all metrics |
| Abs. loss $\|\ell_{\mathrm{h},i}\|$ (no contrast) | 30.23 / 26.70 / 0.7409 | 37.42 / 26.34 / 0.7463 | Removing easy-hard contrast hurts both FID and CLIP |
| Cross-Batch Advantage | 30.18 / 26.92 / 0.7386 | 37.57 / 26.75 / 0.7434 | Intra-sample contrast beats inter-sample contrast |
| $\omega_i$ detached (plain reweighting) | 29.94 / 26.66 / 0.7416 | — | Confirms differentiable weight gradients add value |
| Detach disabled on easy path | 30.05 / 26.85 / 0.7390 | 37.43 / 26.67 / 0.7445 | Allows weight exploitation; stop-gradient is essential |
| 12 inference steps | 30.63 / 26.68 / 0.7472 | 37.85 / 26.62 / 0.7476 | Beats 20-step Base with 40% fewer sampling steps |
| Full SALD (AGD + TAM + SAD) | **29.31** / **27.06** / **0.7374** | **36.74** / **26.85** / **0.7230** | All three modules complementary; best across all six metrics |

### Key Findings
- **Clear complementarity across the three modules**: Each module targets a distinct aspect (AGD lowers COCO FID most, TAM lowers high-resolution MAGICK FID most, SAD lowers LPIPS most), and no pairwise combination matches the full model, which improves COCO FID by a further 1.05 over the strongest pair (TAM+SAD).
- **Both reference detachment and weight differentiability matter**: Removing `stop-gradient` from the easy reference lets the model game the weights instead of improving velocity predictions, while detaching $\omega_i$ or $M_i$ into plain static weighting raises COCO FID to 29.94 and 29.86, respectively.
- **Well-behaved U-shaped hyperparameter sensitivity**: Defaults $\tau=0.5$, $\alpha=0.90$, and $\Delta_{\max}=250$ sit cleanly at the optimum. Too small $\tau=0.1$ over-focuses on extreme samples and hurts LPIPS, too large $\tau=2.0$ collapses toward uniform loss, and $\Delta_{\max}=500$ pushes the easy path near noiseless states, noticeably degrading 512-resolution COCO FID (31.96).
- **Revisit boundary of TAM on web-scale datasets**: Appendix Table 12 reveals that on CUB-200, Flowers, and Flickr8k every image is revisited $7\text{--}10$ times within $10\text{k}$ steps, making per-image memory active (disabling memory via $\lambda=0$ on CUB-200 raises FID from 23.70 to 24.04). On MultiGen-20M, however, no entry is revisited even at $100\text{k}$ steps, so TAM reduces cleanly to the base gap schedule and the observed gains come from AGD, SAD, and the schedule.

## Highlights & Insights
- **Reframing self-distillation as self-referenced advantage learning**: Instead of forcing the hard path to mimic easy-path predictions, SALD uses the easy path solely as an internal baseline to measure relative degradation. This sidesteps the lack of demonstrations or teacher distributions in diffusion while keeping the exact flow-matching velocity target unbiased.
- **Transparent spectral interpretation**: The authors carefully distinguish frequency-derived zero-phase latent weights from spatially localized error maps, and back this up with visualizations showing how the easy spectral reference focuses active gate bins onto the $38\%\text{--}50\%$ of frequencies whose error actually grows with noise.
- **Transferable dual-difficulty self-referencing paradigm**: Pairing a gradient-free easier corruption state with a differentiable harder state of the same sample requires no architectural or sampler changes and can transfer directly to video diffusion, 3D generation, or masked autoencoders using low vs. high masking ratios.

## Limitations & Future Work
- **Roughly 25% higher per-step training cost**: Evaluating the gradient-free easy path and FFT operations adds ~25% compute per step; although wall-clock-matched runs show faster convergence offsets this overhead, cheaper reference proxies remain worth exploring.
- **Per-image TAM memory is sparse at web scale**: Storing one scalar per training image scales linearly with dataset size and barely activates when samples are rarely revisited (e.g., MultiGen-20M); replacing per-image buffers with cluster- or prototype-level difficulty memory is a natural extension.
- **Experimental scope limited to flow-matching post-training**: Empirical validation covers fine-tuning pretrained flow-matching models ($10\text{k}$ steps predominantly); the DDPM $\epsilon$-prediction extension in Appendix B, from-scratch pretraining, and video/3D modalities remain untested.
- **Strong theoretical assumptions**: Theorem 1 assumes unbiased stochastic gradients despite stopping gradients through the easy reference (acknowledged as an assumption in Appendix C), and the online TAM convergence analysis assumes post-ramp independent mini-batches and bounded residuals.

## Related Work & Insights
- **vs Timestep Reweighting (EDM / P2 / Min-SNR)**: These methods assign global weights purely by timestep or SNR, treating every image identically at a given noise level; SALD adds per-sample relative difficulty (AGD) and per-image gap curricula (TAM), outperforming Min-SNR across both 512 and 1024 resolutions (e.g., MultiGen-20M FID 29.15 vs. 31.34).
- **vs Hard-Example Mining & DRO**: Single-path loss weighting and DRO rely on absolute loss magnitude, conflating sample hardness with noise variance; SALD subtracts the same sample's easy-path loss to isolate relative difficulty, beating raw hard-path loss weighting across 3 seeds on COCO ($29.30 \pm 0.02$ vs. $30.26 \pm 0.08$).
- **vs Language Self-Distillation (SDFT / SDPO) & Diffusion Self-Guidance (SRA)**: Language self-distillation requires demonstrations/feedback and often an EMA teacher copy, while SRA aligns internal representations; SALD needs no extra parameter copy and preserves the original prediction target, making it lightweight and architecture-agnostic.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Unifies sample-level, temporal-curriculum, and spectral self-referenced advantages in a single teacher-free model with zero inference changes.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers 4 architectures, 7 datasets, 2 resolutions, plus wall-clock-matched runs, GenEval, multi-seed checks, and gradient-path ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear mathematical exposition with unusually candid discussion of SAD's non-spatial nature, TAM's revisit limits, and theorem assumptions.
- Value: ⭐⭐⭐⭐☆ Low-friction drop-in post-training objective for flow-matching models that delivers consistent gains even on 4B high-resolution backbones.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning](normguard_reward-preserving_norm_constraints_in_flow-matching_reinforcement_lear.md)
- [\[ICLR 2026\] RefAny3D: 3D Asset-Referenced Diffusion Models for Image Generation](../../ICLR2026/image_generation/refany3d_3d_asset-referenced_diffusion_models_for_image_generation.md)
- [\[ICLR 2027\] FlowBender: Feedback-Aware Training for Self-Correcting Conditional Flows](flowbender_feedback-aware_training_for_self-correcting_conditional_flows.md)
- [\[ICLR 2027\] Trajectory Replay: Continuous-Time Mixture Transport for Lifelong Generative Models](trajectory_replay_continuous-time_mixture_transport_for_lifelong_generative_mode.md)
- [\[ICLR 2026\] TreeGRPO: Tree-Advantage GRPO for Online RL Post-Training of Diffusion Models](../../ICLR2026/image_generation/treegrpo_tree-advantage_grpo_for_online_rl_post-training_of_diffusion_models.md)

</div>

<!-- RELATED:END -->
