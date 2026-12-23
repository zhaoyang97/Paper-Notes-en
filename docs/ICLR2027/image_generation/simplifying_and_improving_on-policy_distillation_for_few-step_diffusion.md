---
title: >-
  [Paper Note] Simplifying and Improving On-Policy Distillation for Few-Step Diffusion
description: >-
  [ICLR 2027][Image Generation][Few-Step Diffusion Distillation] SMD simplifies on-policy few-step diffusion distillation into pure velocity regression with a training-only zero-integral Pivot proxy and weak-teacher repulsion, scaling to 33B models at 4-NFE with zero inference overhead.
tags:
  - ICLR 2027
  - Image Generation
  - Few-Step Diffusion Distillation
  - On-Policy Distillation
  - Velocity Matching
date: 2026-12-19
content_hash: 0b3304fa8a9a8582
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/simplifying_and_improving_on-policy_distillation_for_few-step_diffusion/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/simplifying_and_improving_on-policy_distillation_for_few-step_diffusion/) for clean math rendering, diagrams, and cross-venue search.

# Simplifying and Improving On-Policy Distillation for Few-Step Diffusion

**Conference**: ICLR 2027  
**arXiv**: [2610.18472](https://arxiv.org/abs/2610.18472)  
**OpenReview**: [https://openreview.net/forum?id=Gw5ySwdrU1](https://openreview.net/forum?id=Gw5ySwdrU1)  
**Area**: Image Generation  
**Keywords**: few-step diffusion distillation, on-policy distillation, velocity matching, proxy path, teacher repulsion  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/simplifying_and_improving_on-policy_distillation_for_few-step_diffusion/](https://en.papernotes.org/ICLR2027/image_generation/simplifying_and_improving_on-policy_distillation_for_few-step_diffusion/)  

## TL;DR
This paper introduces Simplified Matching Distillation (SMD), a purely regression-based on-policy distillation framework that augments simple velocity matching with a training-only zero-integral residual proxy (Pivot) and weak-teacher repulsion, achieving strong 4-NFE generation across image, editing, 3D, video, and 33B joint audio-video models without modifying the deployed student.

## Background & Motivation
Diffusion and flow matching models underpin modern image, video, and 3D generation, yet their iterative denoising typically demands tens to hundreds of sequential function evaluations (NFE), creating a major barrier for interactive deployment. Few-step distillation compresses pretrained multi-step teachers into a handful of sampling steps, with on-policy distillation—training the student on states rolled out by the student itself—becoming the dominant paradigm. Distribution Matching Distillation (DMD) and its variants approximate a reverse-KL gradient by re-noising student outputs and tracking the student score with an online fake-score network, but they frequently suffer from reduced diversity, unstable training dynamics, and over-saturated visuals.

Recent trajectory-based methods such as $\pi$-Flow and PDD remove online score estimation by supervising student rollouts directly with teacher predictions inside each sampling interval. However, they confront a core tension: within a coarse integration step, the dense teacher velocity field can curve sharply, so a single constant student velocity cannot fit all local targets along the interval. Prior work addresses this by introducing extra generator machinery—such as $\pi$-Flow's learned policy with substep integration or PDD's parallel decoding heads—while the authors observe that plain on-policy velocity matching already works remarkably well on image models yet fluctuates noticeably on high-curvature video trajectories due to conflicting local regression targets.

This paper aims to retain a purely regression-based, data-free pipeline with no fake-score network, no adversarial loss, and no architectural changes to the deployed student, while stabilizing high-curvature distillation and suppressing poor modes. **Core idea: decouple within-step teacher velocity variation via a lightweight, training-only residual branch (Pivot) whose basis functions integrate to zero, and repel the student from weaker reference predictions produced by the same frozen teacher, forming Simplified Matching Distillation (SMD).**

## Method

### Overall Architecture
SMD trains a few-step student purely on-policy without real target data: starting from Gaussian noise, the student unrolls along a fixed coarse time grid with gradients stopped across transitions. Within each coarse step, the student makes a single forward pass to predict an interval-mean velocity while retaining late-layer features; the training-only Pivot branch predicts zero-integral residual coefficients from those features to bend an intermediate proxy path whose endpoints remain identical to the student's coarse update. Intermediate query points are sampled along this proxy path to query both a target prediction and a weaker reference prediction from the frozen teacher, and the student and Pivot are jointly updated with an imitation-plus-repulsion regression loss; at inference, both Pivot and the teacher are discarded, leaving the original student architecture and coarse Euler sampler intact.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Gaussian noise + condition<br/>rollout on coarse time grid"] --> B["On-policy velocity matching baseline<br/>student predicts coarse velocity & keeps late features"]
    B --> C["Pivot zero-integral proxy path<br/>predicts basis coefficients for local curved path"]
    C --> D["Intermediate query sampling<br/>queries target & weak reference from frozen teacher"]
    D --> E["Weak-reference teacher repulsion<br/>imitates target velocity & repels weak reference"]
    E -->|stop-grad & advance rollout| B
    E -->|drop Pivot & teacher at inference| F["Original student 4-NFE coarse sampling"]
```

### Key Designs

**1. On-policy velocity matching baseline: learning coarse updates directly without auxiliary score models**

Rather than assuming distribution matching or explicit endpoint supervision is required, the authors first establish a minimal on-policy regression baseline. For a coarse transition from the student's rollout state $x_t$ to $t-\Delta$, the student predicts a single velocity $v_\theta = v_\theta(x_t, t)$, constructs an intermediate state $x_\tau = x_t - \tau \Delta v_\theta$ at time $s = t - \tau \Delta$ for $\tau \sim \mathcal{U}(0,1)$, and directly regresses $v_\theta$ toward the frozen teacher's local velocity:

$$
\mathcal{L}_{\text{base}} = \mathbb{E}_\tau \left[ \left\| v_\theta - v_T(x_\tau, s) \right\|^2 \right]
$$

No extra student forward pass at $x_\tau$ and no ground-truth target samples are needed. When the teacher trajectory has low curvature (as in Qwen-Image), teacher predictions across $\tau$ provide mutually compatible supervision that rapidly adapts the teacher-initialized student to coarse steps. When trajectory curvature is high (as in the high-noise regime of Wan2.1-T2V-1.3B), teacher velocities swing significantly within a single interval, causing conflicting updates to a constant $v_\theta$ and producing checkpoint-to-checkpoint quality oscillations.

**2. Pivot zero-integral proxy path: decoupling local velocity variation from the coarse student endpoint**

To accommodate high-curvature velocity variations without adding inference-time substeps or output heads, SMD attaches a lightweight training-only residual network called Pivot (parameters $\phi$). Pivot taps features from the student's $K$-th layer from the end—motivated by a block-swap study showing late blocks dominate few-step quality—processes them through $M$ Transformer blocks, and uses a zero-initialized linear projection to emit $P$ coefficient vectors $a_m$ of the same shape as the velocity. These coefficients weight zero-integral basis functions $b_m(\tau)$ to form a time-varying residual $r_\phi(\tau) = \sum_{m=1}^P a_m b_m(\tau)$ and proxy velocity $v(\tau) = v_\theta + r_\phi(\tau)$:

$$
\int_0^1 b_m(\tau)\,\mathrm{d}\tau = 0 \implies x_{\tau=1} = x_t - \Delta \int_0^1 v(r)\,\mathrm{d}r = x_t - \Delta v_\theta
$$

In the default polynomial parameterization, the integrated path basis is $B_m(\tau) = \tau(1-\tau)(2\tau-1)^{m-1}$ and $b_m(\tau) = B_m'(\tau)$, which automatically integrates to zero (spectral, piecewise-linear, and Gauss-Lobatto collocation bases are also evaluated). Because the zero-integral constraint locks both endpoints to the student's coarse step, Pivot can freely bend intermediate query states $x_\tau$ and absorb local velocity swings during training while the student focuses purely on the interval-mean update; removing Pivot at inference incurs zero computational overhead.

**3. Weak-reference teacher repulsion: reusing the same frozen teacher as a negative signal**

Pure imitation of the target teacher velocity $v_T(x_\tau, s)$ can still leave the student drifting toward flat or poorly aligned modes. SMD augments imitation with a repulsive regularization term built from a weaker reference prediction $\tilde{v}_T(x_\tau, s)$ queried from the exact same frozen teacher at $(x_\tau, s)$:

$$
\mathcal{L}_{\text{SMD}} = \mathbb{E}_\tau \left[ \left\| v(\tau) - v_T(x_\tau, s) \right\|^2 - \lambda \left\| v(\tau) - \tilde{v}_T(x_\tau, s) \right\|^2 \right], \quad 0 \le \lambda < 1
$$

The weak reference adapts cleanly to each teacher's native inference scheme without external networks: for CFG teachers, it uses the unconditional ($w=0$) or unguided conditional ($w=1$) branch; for embedded-guidance models, it passes a lower guidance input; and for guidance-distilled teachers such as MiniMax H3, it runs an extra forward pass with one intermediate layer skipped (e.g., layer 25). A moderate weight ($\lambda \in [0.1, 0.4]$) pushes the student away from inferior modes without destabilizing imitation, yielding consistent gains in text rendering, visual naturalness, and audio clarity.

**4. Extensions beyond self-distillation: cross-model transfer, routed multi-experts, and causal video compression**

Because velocity regression only requires compatible velocity representations, SMD extends naturally beyond self-distillation. First, it enables cross-capacity and cross-architecture transfer, such as distilling a FLUX.2-klein-9B teacher into a 4B student or Lens-RL-3.8B. Second, it consolidates four reward-specialized LoRA teachers (CLIPScore, GenEval, OCR, PickScore) into a single 4-NFE SD3.5-Medium student via training-only prompt-category routing. Third, for causal video compression, it replaces DMD by pairing a frozen multi-step causal teacher (providing local imitation targets) with a frozen bidirectional Wan2.1-T2V-14B teacher that injects a global correction direction $\Delta v_{\text{bi}} = \text{sg}(v_{\text{bi}}^{\text{uncond}} - v_{\text{bi}}^{\text{cond}})$ through an MSE pseudo-target, eliminating the fake-score model entirely.

### Loss & Training
All runs use 8 NVIDIA A100 GPUs and require no ground-truth target images or videos—only prompts (and source conditions for editing, 3D, and reference-conditioned tasks). Gradients are detached between rollout transitions, 1–4 query points $\tau \sim \mathcal{U}(0,1)$ are sampled per transition, and losses are averaged across transitions, queries, and batch elements. Students typically use LoRA (rank 128 or 256; full-rank for multi-teacher SD3.5-Medium), while Pivot uses 3–7 Transformer blocks (full-rank or LoRA-128) with learning rates around $10^{-4}$ ($10^{-5}$ for 3D students). Training converges in 200–2,500 iterations; notably, Qwen-Image uses a global batch size of just 16 for 1,000 steps versus PDD's reported 2,048.

## Key Experimental Results

### Main Results
SMD is benchmarked across text-to-image, instruction-based image editing, 3D shape/texture generation, text-to-video, and 33B joint audio-video synthesis. The table below summarizes headline 4-NFE quantitative comparisons (multi-step teachers listed for reference):

| Task / Backbone | Benchmarks & Metrics | Ours (SMD, 4-NFE) | Strong 4-NFE Baseline | Multi-Step Teacher | Gain vs. Best 4-NFE Baseline |
|---|---|---|---|---|---|
| FLUX.1-dev (12B) | GenEval / DPG-Bench / OneIG Overall | **0.715** / **84.8** / **0.420** | $\pi$-Flow: 0.675 / 84.3 / 0.419 | 50-NFE: 0.664 / 84.2 / 0.430 | +0.040 / +0.5 / +0.001 |
| Qwen-Image (20B) | GenEval / DPG-Bench / OneIG Text | **0.873** / **88.7** / **0.944** | PDD: 0.860 / 88.5 / 0.897 (Lightning Text: 0.921) | 50×2: 0.874 / 88.3 / 0.889 | +0.013 / +0.2 / +0.023 |
| Qwen-Image-Edit-2511 | ImgEdit Overall / GEdit Overall | **4.51** / **8.19** | Lightning: 4.48 / 8.14 | 40×2: 4.51 / 7.88 | +0.03 / +0.05 |
| Wan2.1-T2V-14B | VBench Quality / Semantic / Dynamic Degree | 85.72 / 80.52 / **83.89** | AnyFlow: 85.78 / 82.10 / 73.61 (DMD2: 84.33 / 80.26 / 49.72) | 50×2: 84.56 / 81.24 / – | Dynamic Degree +10.28 |
| MiniMax H3 (33B Audio-Video) | Temporal / Naturalness / Audio Clarity / Audio Quality | **3.738** / **3.638** / **3.486** / **3.514** | LightX2V-DMD v1.1: 3.644 / 3.556 / 1.829 / 3.133 | – | Audio Clarity +1.657 |
| SD3.5-Medium (Multi-Teacher) | GenEval / OCR / PickScore / ImageReward | **0.7289** / **0.5948** / **22.56** / **1.141** | Self-distill: 0.6153 / 0.3019 / 21.60 / 0.8163 | 28-NFE: 0.6279 / 0.5813 / 21.76 / 0.8512 | Beats 28-NFE base teacher on all 6 metrics |

For 3D generation, SMD distills Hunyuan3D-2.1 shape synthesis and the high-resolution shape and texture stages of TRELLIS.2 to 4-NFE each; qualitative renders confirm intact geometry and fine surface detail across both fixed-size latents and structured sparse voxels, avoiding the fragmented shapes seen under direct 4-step teacher sampling. For causal video generation, replacing DMD with SMD achieves 83.95 VBench Total (84.22 at $\lambda_{\text{corr}}=0$), outperforming a parameter-matched DMD* control (83.48) and closely matching Causal Forcing (84.04).

### Ablation Study
Ablations on Qwen-Image (OneIG-Bench-EN Overall / Text) and Wan2.1-T2V-1.3B (VBench Quality / Semantic / Total) isolate Pivot design and teacher repulsion:

| Config | Qwen-Image (Overall / Text) | Wan2.1-T2V-1.3B (Quality / Semantic / Total) | Note |
|---|---|---|---|
| w/o Pivot residual | 0.535 / 0.937 | 84.83 / 76.16 / 83.09 | Clear video drop without Pivot (Total -1.05) |
| Pivot pretrained init ($K=4, M=3$) | 0.538 / 0.938 | **85.61** / 78.29 / **84.14** | Consistent gains on both image and video |
| Pivot random init ($K=4, M=3$) | 0.541 / 0.944 | 85.30 / **79.28** / 84.10 | Matches pretrained init; gains do not rely on weight copying |
| Pivot $M=7, K=8$ (random init) | **0.547** / **0.967** | – | Deeper Pivot from earlier student layer further lifts image scores |
| Basis: Polynomial ($P=4$) vs. Piecewise ($P=32$) | 0.538 vs. **0.543** | **84.14** vs. 83.33 (Total) | Aggregate scores are close; video favors low-order Polynomial |
| w/o repulsion ($\lambda=0$) | 0.539 / 0.943 | 84.97 / 77.62 / 83.50 | Pivot-only imitation baseline |
| Unconditional reference ($w=0, \lambda=0.2$) | **0.542** / 0.958 | **85.83** / 77.59 / **84.18** | Best overall setting across both backbones |
| Conditional reference ($w=1, \lambda=0.2$) | 0.538 / 0.938 | 84.66 / 75.59 / 82.85 | Underperforms unconditional reference, especially on video |
| Strong repulsion ($w=0, \lambda=0.4$) | – | 85.24 / 77.59 / 83.71 | Excessive repulsion weakens the gain |

### Key Findings
- **Pivot delivers the largest stability gain on high-curvature video models**: Removing Pivot drops Wan2.1-T2V-1.3B VBench Total from 84.14 to 83.09 (Semantic -2.13), and random initialization matches pretrained initialization, confirming that the benefit stems from zero-integral curvature decoupling rather than copying teacher blocks.
- **Surprising generalization from minimal prompt coverage**: Distilling Qwen-Image on even a single Text prompt reaches 0.538 OneIG Overall (versus 0.541 at 30K prompts), and single-prompt image and video students still generalize to unseen prompts, although single-prompt video students can carry over local visual textures.
- **Moderate unconditional repulsion is the sweet spot**: Using $w=0$ with $\lambda=0.2$ outperforms both $\lambda=0$ and conditional ($w=1$) repulsion on image and video backbones, whereas pushing $\lambda$ to 0.4 degrades performance.
- **Marked audio-visual advantage at 33B scale**: On 4-NFE MiniMax H3, the DMD baseline produces diffuse, muddled spectrograms (Audio Clarity 1.829), while SMD preserves clean time-frequency structure (Audio Clarity 3.486) alongside better temporal coherence and visual naturalness.

## Highlights & Insights
- **Zero-integral proxy paths cleanly separate training capacity from inference simplicity**: Enforcing $\int_0^1 b_m(\tau)\,\mathrm{d}\tau=0$ lets Pivot bend intermediate trajectories to fit curved teacher dynamics while keeping the coarse endpoint fixed, so dropping Pivot after training introduces neither mismatch nor inference cost.
- **Diagnostic progression from a minimal baseline to targeted fixes**: Instead of stacking heuristics upfront, the paper first shows plain on-policy velocity matching is already strong, then uses synthetic curvature analysis to pinpoint why video training oscillates, making Pivot well-motivated.
- **Teacher-agnostic negative references transfer broadly**: Constructing weak references via unconditional CFG, lower guidance, or layer skipping requires no auxiliary model and can be transferred to other flow-matching distillation or discriminator-free post-training setups.
- **Practical efficiency at frontier scale**: Dropping the fake-score network cuts memory and alternating-update overhead, enabling Qwen-Image distillation with batch size 16 and Wan2.1 distillation in 200 iterations, making post-training accessible even for 33B multimodal models.

## Limitations & Future Work
- **Extreme step compression (1–2 NFE) and diversity trade-offs remain open**: Experiments focus on 4-NFE (plus 8-NFE for H3) without testing 1-NFE limits; on Qwen-Image, SMD's OneIG Diversity (0.144) beats Lightning (0.108) but trails $\pi$-Flow (0.180) and PDD (0.192), and tapping earlier student layers (larger $K$) can further narrow cross-seed compositional variation.
- **Sensitivity to teacher-student pairing and per-model hyperparameters**: Cross-architecture distillation from FLUX.2-klein-9B into Lens-RL-3.8B improves diversity and style but lowers GenEval and text rendering; bidirectional correction in causal video behaves non-monotonically (with $\lambda_{\text{corr}}=0$ scoring highest in Total); and layer-skip indices, basis order, and $\lambda$ still require per-backbone tuning.
- **Qualitative-only evaluation for 3D and reference-conditioned audio-video**: Hunyuan3D-2.1, TRELLIS.2, and reference-conditioned H3 lack quantitative benchmarks or human preference studies, and SMD trails LightX2V-DMD slightly on H3 Prompt Alignment, motivating future work on adaptive repulsion schedules or lightweight reward alignment.

## Related Work & Insights
- **vs. DMD / DMD2 / SenseFlow (Distribution Matching)**: DMD-family methods re-noise student samples and maintain an online fake-score network to estimate reverse-KL gradients, which adds memory overhead and can trigger instability, low diversity, and over-saturation. SMD eliminates both the fake-score model and adversarial objectives via pure regression, proving far cleaner on 33B audio-video spectra, though DMD retains a slight edge in H3 prompt alignment.
- **vs. $\pi$-Flow / PDD (Trajectory Regression)**: $\pi$-Flow predicts a policy integrated over inference substeps and PDD relies on parallel output heads fused for inference. SMD isolates within-interval capacity in a training-only zero-integral Pivot branch, keeping the student head and sampler completely untouched and training Qwen-Image with batch size 16 (vs. 2,048 for PDD), at the cost of slightly lower sample diversity.
- **vs. Consistency Models / Flow Maps (rCM, MeanFlow, AnyFlow)**: Flow-map and continuous-time consistency methods learn arbitrary time-pair operators or require expensive Jacobian-Vector Products (JVPs). SMD avoids JVPs and time-conditioning changes altogether, offering a much simpler training loop, though it does not natively provide any-step flexible inference like AnyFlow.

## Rating
- Novelty: ⭐⭐⭐⭐☆ The zero-integral training-only Pivot proxy and self-contained weak-teacher repulsion elegantly reduce few-step distillation to pure regression.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive coverage across image, editing, 3D, video, 33B audio-video, and cross-model/multi-expert/causal-video extensions with thorough ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear narrative progression from baseline to curvature diagnosis to targeted refinements, backed by transparent hyperparameters and appendix details.
- Value: ⭐⭐⭐⭐⭐ Zero inference overhead, low memory footprint, and proven scalability to 33B multimodal foundation models make it immediately useful for diffusion post-training.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Uni-DAD: Unified Distillation and Adaptation of Diffusion Models for Few-step Few-shot Image Generation](../../CVPR2026/image_generation/uni-dad_unified_distillation_and_adaptation_of_diffusion_models_for_few-step_few.md)
- [\[NeurIPS 2026\] D-OPSD: On-Policy Self-Distillation for Continuously Tuning Step-Distilled Diffusion Models](../../NeurIPS2026/image_generation/d-opsd_on-policy_self-distillation_for_continuously_tuning_step-distilled_diffus.md)
- [\[CVPR 2026\] LogCD: Local-to-global Consistency Distillation for Few-step Image Generation](../../CVPR2026/image_generation/logcd_local-to-global_consistency_distillation_for_few-step_image_generation.md)
- [\[ICLR 2027\] Purify Before You Align: Improving Representation Alignment for Diffusion Models](purify_before_you_align_improving_representation_alignment_for_diffusion_models.md)
- [\[ICLR 2027\] A Latent Distribution Perspective on Evaluating and Improving Latent Generative Models](a_latent_distribution_perspective_on_evaluating_and_improving_latent_generative_.md)

</div>

<!-- RELATED:END -->
