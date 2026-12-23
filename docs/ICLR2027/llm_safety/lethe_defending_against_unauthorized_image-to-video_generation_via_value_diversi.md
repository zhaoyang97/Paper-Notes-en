---
title: >-
  [Paper Note] LETHE: Defending against Unauthorized Image-to-Video Generation via Value Diversity Collapse
description: >-
  [ICLR 2027][Video Generation][Protective Perturbation] LETHE disrupts unauthorized DiT-based image-to-video generation by combining reference value diversity collapse with attention attraction, achieving state-of-the-art protection on Wan2.1 and CogVideoX.
tags:
  - ICLR 2027
  - Video Generation
  - Image-to-Video Generation
  - Protective Perturbation
  - Adversarial Defense
date: 2026-12-19
content_hash: 6e7d6dee3cd2f758
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/llm_safety/lethe_defending_against_unauthorized_image-to-video_generation_via_value_diversi/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/llm_safety/lethe_defending_against_unauthorized_image-to-video_generation_via_value_diversi/) for clean math rendering, diagrams, and cross-venue search.

# LETHE: Defending against Unauthorized Image-to-Video Generation via Value Diversity Collapse

**Conference**: ICLR 2027  
**arXiv**: [2610.13333](https://arxiv.org/abs/2610.13333)  
**OpenReview**: [https://openreview.net/forum?id=Lp8CoFiT2L](https://openreview.net/forum?id=Lp8CoFiT2L)  
**Area**: Safety  
**Keywords**: Image-to-Video Generation, Protective Perturbation, Adversarial Defense, Attention Mechanism, Value Diversity Collapse  
**Web**: [https://en.papernotes.org/ICLR2027/llm_safety/lethe_defending_against_unauthorized_image-to-video_generation_via_value_diversi/](https://en.papernotes.org/ICLR2027/llm_safety/lethe_defending_against_unauthorized_image-to-video_generation_via_value_diversi/)  

## TL;DR
This paper reveals via a convex geometric analysis that the spread of reference value vectors bounds what subsequent frames can read in modern DiT-based image-to-video (I2V) diffusion models, and proposes LETHE—a protective perturbation method pairing a value collapse loss with an attention attraction loss that substantially outperforms existing defenses on Wan2.1 and CogVideoX.

## Background & Motivation
Modern Diffusion Transformer (DiT)-based image-to-video (I2V) models such as Wan2.1 and CogVideoX can animate a single personal photograph and a text prompt into realistic, subject-consistent videos. While this lowers the barrier for creative production, it also enables severe privacy and reputation abuse when malicious actors fabricate videos of individuals without consent. Protective perturbations offer a proactive defense at the source: by adding a small, visually unobtrusive adversarial perturbation before sharing an image online, owners aim to prevent diffusion models from faithfully reproducing the subject or generating high-quality videos.

However, existing defenses fall short on modern DiT-based I2V models. Earlier image-protection methods such as PhotoGuard, AdvDM, and SDS+ target VAE latents or denoising objectives for image editing and customization, while more recent I2V-oriented methods such as I2VGuard and Anti-Prompt optimize proxy objectives on intermediate features or denoising trajectories. Under the standard $\ell_\infty$ budget of $\epsilon=16/255$, these defenses typically induce only localized artifacts or mild visual degradation, leaving the subject's identity and appearance recognizable. The underlying bottleneck is a lack of mechanistic understanding of how reference visual features propagate across deeply stacked spatiotemporal attention layers, causing prior objectives to spend limited perturbation budget on features that only indirectly affect what subsequent frames read.

This paper directly inspects the reference-reading pathway in full spatiotemporal attention, where subsequent-frame queries match against reference keys to read a weighted combination of reference values. Viewing this readout through convex geometry, the authors prove that the variance of reference readouts across subsequent-frame tokens is upper-bounded by the squared radius of the minimum enclosing ball of the reference value vectors, and empirically verify that contracting this radius by just 30% collapses generated videos into unrecognizable color blocks. **Core idea: jointly optimize a protective perturbation with two complementary objectives—a value collapse objective that contracts reference value vectors toward their mean to strip readout diversity, and an attention attraction objective that raises the average attention logit from subsequent-frame queries to reference keys so subsequent frames are drawn into reading these impoverished tokens.**

## Method

### Overall Architecture
Given a clean reference image $x_{\mathrm{ref}}$, the defender optimizes an additive perturbation $\delta$ under the $\ell_\infty$ constraint $\|\delta\|_\infty \le \epsilon$ to publish the protected image $x' = x_{\mathrm{ref}} + \delta$. During optimization on a surrogate I2V model, at sampled denoising timesteps $t$ and a chosen set of attention layers and heads $\mathcal{B}$, LETHE extracts the reference-token keys and values along with the mean query of subsequent-frame tokens, evaluates the value collapse and attention attraction losses, and updates $\delta$ for 100 iterations using MI-FGSM.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Clean Reference Image x_ref<br/>Initialize Perturbation δ"] --> B["Perturbed Image x' = x_ref + δ<br/>Forward Surrogate I2V Model (step t)"]
    B --> C["Extract Reference K/V and<br/>Subsequent-Frame Mean Q in Set B"]
    C --> D["Value Collapse Objective<br/>Shrink Reference Value Variance Ratio"]
    C --> E["Attention Attraction Objective<br/>Raise Mean Q-to-Reference-K Logit"]
    D --> F["Joint Loss L_vc + α L_aa<br/>Update δ via MI-FGSM (||δ||_∞ ≤ ε)"]
    E --> F
    F -->|iter < 100| B
    F -->|converged| G["Output Protected Image x'"]
```

### Key Designs

**1. Convex Geometric Reading-Pathway Analysis: Identifying reference-value spread as an efficient lever**

In modern DiT-based I2V models, the reference image is encoded into $N$ first-frame reference tokens. Because MLPs and normalization layers act per token independently, spatiotemporal attention is the primary operator transferring reference appearance to subsequent frames. Within a single head, the normalized readout $o_m = \sum_{i=1}^N \alpha_{mi} v_i$ for the $m$-th subsequent-frame token has non-negative weights summing to one, placing every readout inside the convex hull of the reference values $\{v_1,\dots,v_N\}$. Proposition 1 proves that if $R(V) = \min_c \max_i \|v_i - c\|$ denotes the radius of the minimum enclosing ball of these reference values, then for any attention distribution over the reference tokens, the readout variance across all $M$ subsequent-frame tokens satisfies:

$$\frac{1}{M}\sum_{m=1}^{M}\big\|o_{m}-\bar{o}\big\|^{2}\;\leq\;R(V)^{2}$$

This bound shows that shrinking the spread of reference values caps how much distinct visual content (such as face versus background) subsequent frames can extract, regardless of how queries match keys. Direct value-contraction interventions on real I2V models—linearly pulling each reference value toward the ball center by a factor $\gamma$—confirm this lever: a 20% contraction ($\gamma=0.8$) already introduces clear facial artifacts, and a 30% contraction ($\gamma=0.7$) destroys the video into degenerated color blocks even when applied only to a subset of layers and timesteps, whereas equal-magnitude random perturbations fail to cause comparable degradation.

**2. Value Collapse Objective: Replacing the sparse ball radius with a scale-invariant variance ratio**

Directly minimizing $R(V)$ is impractical because it requires solving a minimum enclosing ball problem on every forward pass, yields sparse gradients supported only by boundary vectors, and varies in absolute scale across layers and heads.

LETHE instead introduces a differentiable value collapse loss $\mathcal{L}_{\mathrm{vc}}$ that provides dense gradients over all reference tokens. Using the energy decomposition $\sum_i \|v_i\|^2 = \sum_i \|v_i - \bar{v}\|^2 + N\|\bar{v}\|^2$, each term measures the fraction of total reference-value energy that deviates from the shared mean $\bar{v}$:

$$\mathcal{L}_{\mathrm{vc}}(\delta)\;=\;\mathbb{E}_{t}\sum_{(\ell,h)\in\mathcal{B}}\frac{\sum_{i=1}^{N}\big\|v_{i}^{(\ell,h,t)}(x_{\mathrm{ref}}+\delta)-\bar{v}^{(\ell,h,t)}\big\|^{2}}{\sum_{i=1}^{N}\big\|v_{i}^{(\ell,h,t)}(x_{\mathrm{ref}}+\delta)\big\|^{2}}$$

Minimizing this ratio concentrates value energy onto the common vector $\bar{v}$, driving all reference tokens toward uniformity. Because every term is bounded in $[0,1]$ and invariant to nonzero common scaling of the values, losses can be directly aggregated across layers and heads without per-layer calibration.

**3. Attention Attraction Objective: Steering subsequent-frame attention onto collapsed reference tokens**

While the convex-hull analysis normalizes attention weights within the reference tokens, actual full-sequence attention distributes mass across all video tokens and conditioning embeddings. Consequently, minimizing $\mathcal{L}_{\mathrm{vc}}$ alone does not prevent subsequent frames from shifting attention away from the collapsed reference tokens to partially recover coherence elsewhere.

To amplify and stabilize corruption, LETHE pairs $\mathcal{L}_{\mathrm{vc}}$ with an attention attraction loss $\mathcal{L}_{\mathrm{aa}}$ that increases the average attention logit from the subsequent-frame mean query $\bar{q}$ to the reference-token mean key $\bar{k}$:

$$\mathcal{L}_{\mathrm{aa}}(\delta)\;=\;-\,\mathbb{E}_{t}\sum_{(\ell,h)\in\mathcal{B}}\frac{\bar{q}^{(\ell,h,t)\top}\,\bar{k}^{(\ell,h,t)}(x_{\mathrm{ref}}+\delta)}{\sqrt{d}}$$

During optimization, $\bar{q}$ is treated as a constant so the perturbation acts solely through the reference keys, which also keeps gradient computation lightweight. Because modern DiT I2V backbones such as Wan2.1 and CogVideoX apply QK-Normalization, key norms are bounded, preventing $\mathcal{L}_{\mathrm{aa}}$ from trivially inflating key magnitudes and instead forcing reference keys to align with subsequent-frame queries. Together, the two objectives simultaneously degrade the content of reference tokens and attract subsequent-frame readouts toward them.

### Loss & Training
The protective perturbation is obtained by jointly minimizing the two complementary losses under the $\ell_\infty$ constraint:

$$\min_{\|\delta\|_{\infty}\leq\epsilon}\ \mathcal{L}_{\mathrm{Lethe}}(\delta)\;=\;\mathcal{L}_{\mathrm{vc}}(\delta)+\alpha\,\mathcal{L}_{\mathrm{aa}}(\delta)$$

where $\epsilon$ is the perturbation budget ($16/255$ by default) and $\alpha$ balances the two terms. The authors optimize this objective for 100 iterations using MI-FGSM on the surrogate model without modifying any model weights.

## Key Experimental Results

### Main Results
The authors construct two human-centric I2V protection benchmarks by curating 350 distinct-identity videos each from CelebV-Text (close-up portraits) and Kinetics-700 (human actions in natural scenes), extracting a clear facial reference frame, and writing human-verified I2V motion prompts. Protection is measured by Identity Score Matching under ArcFace (ISM-A, $\downarrow$) and FaceNet (ISM-F, $\downarrow$), alongside Q-Align frame-level (QAF, $\downarrow$) and video-level (QAV, $\downarrow$) quality scores. Under the white-box $\epsilon=16/255$ setting on Wan2.1-I2V-14B and CogVideoX-5B-I2V, LETHE achieves the strongest protection across all 16 model-dataset-metric combinations:

| Model | Method | CelebV ISM-A ↓ | CelebV ISM-F ↓ | CelebV QAF ↓ | CelebV QAV ↓ | Kinetics ISM-A ↓ | Kinetics ISM-F ↓ | Kinetics QAF ↓ | Kinetics QAV ↓ |
|-------|--------|----------------|----------------|--------------|--------------|------------------|------------------|----------------|----------------|
| Wan2.1 | Clean | 0.8173 | 0.8725 | 0.9123 | 0.9462 | 0.7584 | 0.8242 | 0.7974 | 0.8381 |
| Wan2.1 | PhotoGuard | 0.7344 | 0.8224 | 0.6368 | 0.6967 | 0.6945 | 0.7747 | 0.5824 | 0.6404 |
| Wan2.1 | SDS+ | 0.6758 | 0.8018 | 0.5894 | 0.6469 | 0.6119 | 0.7377 | 0.5449 | 0.5969 |
| Wan2.1 | AdvDM | 0.6082 | 0.7470 | 0.6199 | 0.6866 | 0.5621 | 0.6914 | 0.5623 | 0.6176 |
| Wan2.1 | I2VGuard | 0.5818 | 0.7263 | 0.6285 | 0.7045 | 0.5666 | 0.6952 | 0.5843 | 0.6497 |
| Wan2.1 | Anti-Prompt | 0.5237 | 0.7122 | 0.8447 | 0.8985 | 0.4956 | 0.6663 | 0.7341 | 0.8011 |
| Wan2.1 | **LETHE (Ours)** | **0.4280** | **0.5308** | **0.3970** | **0.4976** | **0.4125** | **0.4957** | **0.3852** | **0.4745** |
| CogVideoX | Clean | 0.6611 | 0.7785 | 0.8561 | 0.9123 | 0.5742 | 0.7105 | 0.7623 | 0.8198 |
| CogVideoX | I2VGuard | 0.4920 | 0.6831 | 0.7035 | 0.7751 | 0.4535 | 0.6215 | 0.5763 | 0.6527 |
| CogVideoX | PhotoGuard | 0.4440 | 0.6236 | 0.5538 | 0.6532 | 0.4302 | 0.5912 | 0.5619 | 0.6519 |
| CogVideoX | AdvDM | 0.4356 | 0.6339 | 0.5315 | 0.5750 | 0.3854 | 0.5762 | 0.5191 | 0.5514 |
| CogVideoX | SDS+ | 0.4093 | 0.6104 | 0.5050 | 0.5549 | 0.3729 | 0.5617 | 0.4879 | 0.5273 |
| CogVideoX | Anti-Prompt | 0.3424 | 0.5598 | 0.7131 | 0.7769 | 0.3522 | 0.5621 | 0.7046 | 0.7650 |
| CogVideoX | **LETHE (Ours)** | **0.2968** | **0.4895** | **0.4235** | **0.4946** | **0.2523** | **0.4299** | **0.4223** | **0.4828** |

### Ablation Study
Ablation of the two objectives on Wan2.1 (mean over three random seeds):

| Dataset | Config | ISM-A ↓ | ISM-F ↓ | QAF ↓ | QAV ↓ | Note |
|---------|--------|---------|---------|-------|-------|------|
| CelebV-Text | Clean | 0.8173 | 0.8725 | 0.9123 | 0.9462 | unprotected baseline |
| CelebV-Text | $\mathcal{L}_{\mathrm{vc}}$ only | 0.5899 | 0.6827 | 0.5224 | 0.6009 | value collapse alone already degrades identity and quality strongly |
| CelebV-Text | $\mathcal{L}_{\mathrm{vc}} + \mathcal{L}_{\mathrm{aa}}$ (LETHE) | **0.4280** | **0.5308** | **0.3970** | **0.4976** | attention attraction substantially amplifies disruption on all metrics |
| Kinetics-700 | Clean | 0.7584 | 0.8242 | 0.7974 | 0.8381 | unprotected baseline |
| Kinetics-700 | $\mathcal{L}_{\mathrm{vc}}$ only | 0.5084 | 0.6127 | 0.4600 | 0.5324 | already outperforms most baselines |
| Kinetics-700 | $\mathcal{L}_{\mathrm{vc}} + \mathcal{L}_{\mathrm{aa}}$ (LETHE) | **0.4125** | **0.4957** | **0.3852** | **0.4745** | full model achieves best protection |

### Key Findings
- **Joint collapse of identity and visual quality**: While the strongest prior I2V baseline (Anti-Prompt) lowers identity similarity (e.g., ISM-A down to 0.5237 on Wan2.1 CelebV-Text), it leaves visual quality largely intact (QAF 0.8447, QAV 0.8985). LETHE cuts ISM-A to 0.4280 and QAF to 0.3970 simultaneously, and also ranks first across all four dimensions in the Qwen3-VL-8B-Instruct MLLM evaluation (Subject Preservation, Structural Consistency, Dynamic Consistency, Artifact Suppression).
- **High perturbation-budget efficiency**: All four metrics decrease monotonically as $\epsilon$ increases, and at half the standard budget ($\epsilon=8/255$), LETHE already achieves an ISM-A of 0.58 and QAV of 0.69 on Wan2.1 CelebV-Text—matching several strong baselines at $\epsilon=16/255$.
- **Transferability and robustness**: Perturbations crafted on Wan2.1 reduce all metrics by ~40% on same-architecture DiT models (LightX2V, AccVideo) and still deliver ~30% ISM reduction on architecturally distinct models (LTX-Video and UNet-based SVD), consistently beating Anti-Prompt. Under JPEG compression ($q=70$), 3-bit quantization, Gaussian noise/blur, and four purifiers (Super-Res, DiffPure, IMPRESS, GrIDPure), even dedicated purifiers only raise ISM-A from 0.43 to ~0.56 (far below the ~0.80 clean score), while variation across prompts and random seeds stays within ~0.03.

## Highlights & Insights
- **Convex-hull upper bound pinpoints the core reading bottleneck**: Linking reference-value spread (minimum enclosing ball radius) to subsequent-frame readout variance bypasses complex denoising dynamics and exposes an exceptionally high-leverage intervention point.
- **Clean transition from theory to optimization**: Replacing the sparse, uncalibrated ball radius with a bounded, scale-invariant energy variance ratio yields dense gradients across all reference tokens and effortless multi-layer aggregation.
- **"Hollow out + attract traffic" synergy**: Collapsing reference values alone risks attention bypass across the full sequence, so raising the reference-key logit locks subsequent frames onto the degraded tokens; this same dual principle can transfer to defending against unauthorized multimodal editing, in-context image generation, or reference-anchor long-video synthesis.

## Limitations & Future Work
- **Surrogate dependence and cross-architecture transfer gap**: Although Wan2.1 perturbations transfer noticeably to SVD and LTX-Video, protection still weakens relative to the white-box setting, and the authors leave a deeper mechanistic explanation of cross-architecture transfer to future work.
- **Missing hyperparameter sensitivity and runtime details in the main text**: The main paper does not report sensitivity to $\alpha$ or layer/head subset $\mathcal{B}$, nor the GPU memory and wall-clock cost of 100 MI-FGSM steps on a 14B video diffusion model, which matters for practical end-user deployment.
- **Partial recovery under dedicated purifiers and QK-Norm assumption**: Dedicated perturbation removers such as IMPRESS and GrIDPure recover part of the identity gap (ISM-A from 0.43 to ~0.56), suggesting room for EoT-style or purifier-aware hardening; additionally, models without QK-Normalization would need explicit key-norm regularization to prevent degenerate solutions under $\mathcal{L}_{\mathrm{aa}}$.

## Related Work & Insights
- **vs PhotoGuard / AdvDM / SDS+**: These image-protection methods target VAE latents or denoising errors for image editing and customization; LETHE shows such indirect proxies under-utilize the perturbation budget on deep DiT video models and instead targets the spatiotemporal attention reading pathway directly.
- **vs I2VGuard / Anti-Prompt**: Both specifically address I2V misuse, yet rely on encoder, prompt-interaction, or general intermediate feature objectives (with Anti-Prompt notably preserving high visual quality despite identity drift); LETHE collapses both identity fidelity and visual coherence while transferring better across architectures.
- **vs First-Frame Anchor Long-Video Methods (Rolling Forcing / Deep Forcing)**: Long-video generation works retain first-frame tokens as attention anchors to preserve subject consistency, whereas LETHE flips the exact same mechanism into a defensive trap by turning the anchor into a low-diversity sink.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pinpoints reference-value diversity via a crisp convex-hull bound and pairs value collapse with attention attraction for a clean, mechanism-driven defense.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Covers two mainstream DiT I2V models, four black-box transfer targets, eight transformations/purifiers, MLLM judging, and two newly curated human-centric benchmarks, lacking only $\alpha$/layer ablations and runtime overhead in the main text.
- Writing Quality: ⭐⭐⭐⭐⭐ Tight logical progression from theoretical bound to empirical intervention, objective design, and thorough evaluation.
- Value: ⭐⭐⭐⭐⭐ Delivers both a budget-efficient defense against non-consensual I2V deepfakes and two reusable human-centric I2V protection benchmarks.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2025\] ImageSentinel: Protecting Visual Datasets from Unauthorized Retrieval-Augmented Image Generation](../../NeurIPS2025/llm_safety/imagesentinel_protecting_visual_datasets_from_unauthorized_retrieval-augmented_i.md)
- [\[ICLR 2027\] CoFiBreak: A Coarse-to-Fine Diversity Reward for Effective Multi-Turn Jailbreak](cofibreak_a_coarse-to-fine_diversity_reward_for_effective_multi-turn_jailbreak.md)
- [\[NeurIPS 2025\] Watermarking Autoregressive Image Generation](../../NeurIPS2025/llm_safety/watermarking_autoregressive_image_generation.md)
- [\[ICCV 2025\] Temporal Unlearnable Examples: Preventing Personal Video Data from Unauthorized Exploitation](../../ICCV2025/llm_safety/temporal_unlearnable_examples_preventing_personal_video_data_from_unauthorized_e.md)
- [\[ICLR 2027\] Securing Computer-Use Agents Against Branch Steering Attacks](securing_computer-use_agents_against_branch_steering_attacks.md)

</div>

<!-- RELATED:END -->
