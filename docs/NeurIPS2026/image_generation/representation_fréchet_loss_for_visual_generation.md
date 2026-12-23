---
title: >-
  [Paper Note] Representation Fréchet Loss for Visual Generation
distinctions: [Oral]
description: >-
  [NeurIPS 2026][Image Generation][Fréchet Distance] Decouples population size for distributional estimation from batch size for gradient computation, turning Fréchet Distance into a scalable post-training objective that improves one-step visual generation and repurposes multi-step models without distillation.
tags:
  - NeurIPS 2026
  - Image Generation
  - Fréchet Distance
  - One-Step Generator
  - Representation Learning
date: 2026-10-30
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/image_generation/representation_fréchet_loss_for_visual_generation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/image_generation/representation_fréchet_loss_for_visual_generation/) for clean math rendering, diagrams, and cross-venue search.

# Representation Fréchet Loss for Visual Generation

**Conference**: NeurIPS 2026  
**arXiv**: [2604.28190](https://arxiv.org/abs/2604.28190)  
**OpenReview**: [https://openreview.net/forum?id=9OK87o8Wkf](https://openreview.net/forum?id=9OK87o8Wkf)  
**Code**: [https://github.com/Jiawei-Yang/FD-loss](https://github.com/Jiawei-Yang/FD-loss)  
**Area**: Image Generation  
**Keywords**: Visual Generation, Fréchet Distance, One-Step Generator, Representation Learning, Post-Training  
**Web**: [https://en.papernotes.org/NeurIPS2026/image_generation/representation_fréchet_loss_for_visual_generation/](https://en.papernotes.org/NeurIPS2026/image_generation/representation_fréchet_loss_for_visual_generation/)  

## TL;DR
By decoupling the population size required for statistical estimation of Fréchet Distance from the batch size used for back-propagation, this work introduces representation-space FD-loss as a scalable post-training objective that substantially improves one-step visual generators and repurposes multi-step denoisers into competitive one-step models without teacher distillation or adversarial training.

## Background & Motivation
Fréchet Inception Distance (FID) usually scores generation results rather than training the generator directly. The problem is that statistical estimation and back-propagation call for different sample sizes: evaluation often uses 50k images, while training batches typically contain 64 to 1024. With 2048-dimensional Inception-v3 features, the centered covariance of 1024 samples has rank at most 1023, leaving some directions unrepresented. At the other extreme, keeping computation graphs for 50k images at every step is expensive.

At the same time, the visual generation landscape is confronting two core tensions. First, high-fidelity generative models rely predominantly on multi-step iterative denoising processes (such as Diffusion and Rectified Flow). Existing acceleration approaches that compress these models into single-step generators require intricate multi-stage pipelines, such as score distillation against teacher networks, consistency distillation, or adversarial training with unstable discriminators. Second, a profound metric paradox has emerged in recent benchmarks: state-of-the-art generators report FID scores that already surpass real validation images (for instance, real ImageNet-1k validation images achieve an FID of 1.68 against the training set, whereas multiple recent models reach below 1.2), yet their synthetic samples remain visibly artificial and easily distinguishable by humans, highlighting the blind spots and saturation of the single, aging Inception feature manifold.

The central insight of this paper is that the statistical population scale for distributional estimation does not need to be bound to the optimization batch size. **Core idea: Decouple the population size for distributional estimation from the batch size for gradient back-propagation by tracking feature statistics across an extended sample window via feature queues or exponential moving averages (EMA) of moments, making Fréchet Distance a scalable, adversarial-free, and distillation-free distribution-matching objective for generative post-training.**

## Method

### Overall Architecture
FD-loss uses reference image feature statistics as the post-training signal rather than assigning a target to each generated image. A pretrained generator turns noise into a one-step output, and a frozen representation model extracts image features. **Decoupled estimation** uses the current batch and past information to estimate the generated distribution; **normalized FD-loss** compares it with offline reference statistics and back-propagates only through the current batch. Inference uses only the one-step generator and its existing image decoder, if applicable. **Multi-representation evaluation** is separate from training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    Z["Noise and conditioning"] --> G["One-step image generation"]
    G -->|Post-training| F["Frozen representation model"]
    F --> D["Decoupled estimation<br/>Queue or EMA"]
    H["Past features or moments<br/>No gradient"] --> D
    D --> L["Normalized FD-loss"]
    R["Offline reference statistics"] --> L
    L -->|Back-propagation through current batch only| U["Update generator"]
    G -.->|Separate evaluation| E["Multi-representation evaluation<br/>FDr"]
```

### Key Designs

**1. Decoupled estimation: Use past samples for statistics, not gradients**

FD models real and generated features in the same representation space as separate Gaussian distributions and compares their means and covariances. With Inception-v3, this is FID. A single optimization batch is too small to estimate high-dimensional covariance reliably, but keeping computation graphs for tens of thousands of images is costly. The queue replaces the oldest batch of features with the current one and estimates the mean and covariance over the whole queue, treating past features as constants.

The exponential moving average (EMA) alternative stores no per-sample features. It smooths the feature mean and the mean of the feature outer products separately, then recovers the covariance as $\boldsymbol{\Sigma}_g=\mathbf{M}_g-\boldsymbol{\mu}_g\boldsymbol{\mu}_g^\top$. The previous state carries no gradient, and the current batch moments enter with weight $1-\beta$. The representation model's weights are frozen, but gradients can still pass through it from the current batch to the generator. An overly long queue or a decay factor too close to 1 can give stale generator statistics too much influence over the update.

**2. Normalized FD-loss: Train jointly across representation spaces with different numerical scales**

FD in each feature space adds the squared difference between means to a trace term that measures covariance discrepancy. Equation (2) gives the closed-form distance between the two Gaussian approximations: even zero FD means only that the means and covariances match in that representation, not that the original image distributions match. Appendix B.3 precomputes the square root of the reference covariance, sandwiches the generated covariance between two copies of it, and sums the square roots of the resulting symmetric matrix's eigenvalues. This equivalent computation avoids an explicit full matrix square root at each step; it does not guarantee gradient stability or training convergence.

FD values can differ by orders of magnitude across spaces. Equation (6) scales each term's gradient by its own numerical magnitude: the denominator is detached, and $c$ prevents division by zero. This does not equalize gradient norms. The paper applies the normalization even for a single representation and sets $w_i=1$. The default combination, FD-SIM, uses SigLIP2, Inception-v3, and MAE.

$$
\mathcal{L}=\sum_i w_i\frac{\mathrm{FD}_{\phi_i}(\mathcal{R},\mathcal{G})}{\operatorname{sg}(\mathrm{FD}_{\phi_i}(\mathcal{R},\mathcal{G}))+c}
$$

**3. Multi-representation evaluation: Distinguish a low score in one feature space from overall quality**

Evaluation normalizes differently from training. In each representation space, it uses the training set as a common reference and divides the generated set's FD by the real validation set's FD, then averages across spaces. Validation images score 1 by definition. A score below 1 means closer to the training set under the chosen feature statistics, not greater realism to human observers. The six evaluation representations are Inception-v3, ConvNeXt-v2, DINOv2, MAE, SigLIP2, and CLIP; none of the training combinations in Table 1 uses CLIP.

$$
\mathrm{FDr}^{K}(\mathcal{G})=\frac{1}{K}\sum_{i=1}^{K}\frac{\mathrm{FD}_{\phi_i}(\mathcal{G},\mathcal{T})}{\mathrm{FD}_{\phi_i}(\mathcal{V},\mathcal{T})}
$$

### Loss & Training
All experiments start from pretrained generators. pMF and iMF already support one-step sampling. For JiT, trained for multi-step denoising, the authors call the model once at the pure-noise endpoint, treat its output as the clean-image prediction, and fine-tune that one-step path with the same distributional loss. This requires neither teacher distillation, adversarial training, nor per-sample regression targets. Running the one-step path without post-training gives poor results, as Table 2 shows separately.

The ImageNet experiments default to initializing the EMA's first and uncentered second moments with 50k images from the base generator and use decay $\beta=0.999$; the queue variant uses enough images to fill the queue. Training uses a global batch size of 1024, bf16, and AdamW ($\beta_1=0.9,\ \beta_2=0.95$, weight decay 0) with a cosine schedule and 5 warm-up epochs. The learning rate is $10^{-6}$ for pMF and iMF and $10^{-5}$ for JiT. The analyses in Tables 1–2 use 50 epochs, and the system-level results in Tables 3–4 use 100. “Distillation-free” describes the FD-loss post-training stage: pMF and iMF retain the base models' existing CFG-distilled settings (Table B.2). NFE counts generator evaluations, not end-to-end latency.

## Key Experimental Results

### Main Results
The table summarizes class-conditional generation on ImageNet-1k at 256×256. Each generator supplies 50k images (50 per class across 1,000 classes). Distance metrics use full training-set statistics as the reference; Inception Score does not use a real-image reference. FDr⁶ averages dimensionless ratios and is not a percentage. The untreated one-step JiT control comes from Table 2; the post-trained rows use the 100-epoch setting from Tables 3–4, with the Inception-only pMF-H result taken from Appendix Table F.6.

| Method / Generator | NFE | Space | #Params | FDr⁶ ↓ | FID ↓ | Inception Score ↑ |
|---|---|---|---|---|---|---|
| Real validation set (50k images, evaluation baseline) | N/A | N/A | N/A | 1.00 | 1.68 | 232.2 |
| **Latent-Space One-Step Models** | | | | | | |
| iMF-XL (Base) | 1 | latent | 610M | 8.39 | 1.82 | 278.9 |
| iMF-XL + FD-loss (SIM) | 1 | latent | 610M | **2.45** | **0.76** | **301.3** |
| **Pixel-Space One-Step Models** | | | | | | |
| pMF-L (Base) | 1 | pixel | 410M | 9.09 | 2.72 | 261.7 |
| pMF-L + FD-loss (SIM) | 1 | pixel | 410M | **2.09** | **0.78** | **309.2** |
| pMF-H (Base) | 1 | pixel | 935M | 6.87 | 2.29 | 267.2 |
| pMF-H + FD-loss (Incep.) | 1 | pixel | 935M | 4.86 | **0.72** | 298.8 |
| pMF-H + FD-loss (SIM) | 1 | pixel | 935M | **1.89** | **0.77** | **310.1** |
| **Repurposed Multi-Step Models** | | | | | | |
| JiT-L (50-step multi-step base) | 200 | pixel | 459M | 10.73 | 2.59 | 288.5 |
| JiT-L (Direct 1-step inference) | 1 | pixel | 459M | 214.75 | 291.59 | 2.0 |
| JiT-L + FD-loss (SIM) | 1 | pixel | 459M | **3.24** | **0.77** | **317.3** |
| JiT-H (50-step multi-step base) | 200 | pixel | 953M | 7.66 | 1.97 | 296.0 |
| JiT-H + FD-loss (SIM) | 1 | pixel | 953M | **2.65** | **0.75** | **313.0** |

### Ablation Study
Table 1 ablates pMF-B/16 after 50 epochs of post-training on ImageNet 256×256. Table 1(a, b) fixes the Inception representation and varies the estimation window; Table 1(c) compares representations. The best observed queue size and EMA decay apply to this setup, not necessarily to other generators.

| Config / Variant | Setting / Representations | FID ↓ | IS ↑ | FDr⁶ ↓ | Note |
|---|---|---|---|---|---|
| **Base Model (No Post-Training)** | N/A | 3.31 | 254.6 | 13.70 | Untuned pMF-B baseline |
| Batch-wise Estimation ($N=0$) | $\beta=0$ / batch size 1024 only | 3.84 | 250.9 | 17.06 | Severely degraded due to covariance noise |
| Queue Estimator | Queue size $N=5\text{k}$ | 1.05 | 280.0 | 11.89 | Decoupling rapidly stabilizes training |
| Queue Estimator | Queue size $N=50\text{k}$ | 0.89 | 288.3 | 10.91 | Optimal balance point for feature queues |
| Queue Estimator | Queue size $N=500\text{k}$ | 1.22 | 294.4 | 17.67 | Authors attribute the degradation to stale features |
| **EMA Estimator** | Decay factor $\beta=0.9$ | 0.98 | 283.6 | 11.19 | Smooth running moment estimation |
| **EMA Estimator** | Decay factor $\beta=0.99$ | 0.84 | 291.8 | **10.74** | Lowest $\mathrm{FDr}^6$ among EMA settings |
| **EMA Estimator** | Decay factor $\beta=0.999$ (Default) | **0.81** | **294.5** | 10.81 | Lowest FID among EMA settings |
| Single Representation | Inception only | **0.81** | 294.5 | 10.81 | Low FID but limited multi-representation gain |
| Single Representation | DINOv2 only | 4.89 | 347.1 | 8.47 | Higher FID but lower $\mathrm{FDr}^6$ |
| Multi-Representation | SigLIP2 + Inception | 0.89 | 307.5 | 5.95 | Both distance metrics decrease relative to the untreated baseline |
| **Multi-Representation** | SigLIP2 + Inception + MAE (SIM) | 0.94 | 307.8 | **4.20** | Lowest $\mathrm{FDr}^6$ in the representation comparison |

### Key Findings
- **A larger estimation window is not always better**: Using only the current batch worsens FID from 3.31 to 3.84. A 50k queue yields 0.89, but a 500k queue raises FID to 1.22 and worsens $\mathrm{FDr}^6$ to 17.67. EMA at $\beta=0.999$ gives the lowest FID in Table 1(b) (0.81), whereas $\beta=0.99$ gives slightly lower $\mathrm{FDr}^6$ (10.74 vs. 10.81).
- **Low FID does not imply better perceived quality**: In Table 1, Inception-only training achieves FID 0.81 and $\mathrm{FDr}^6$ 10.81; SIM achieves 0.94 and 4.20. Figure 4 compares representations qualitatively. The human preference study in Figure 6 compares FD-SIM with the corresponding base models, not the different representation choices. Participants preferred the post-trained results across all three generator families, but still preferred real validation images over the strongest tested generator.
- **Distillation-free multi-step repurposing**: In Table 2, JiT-L without post-training has one-step FID 291.59. After 50 epochs with FD-SIM, it reaches 0.85 FID and 3.29 $\mathrm{FDr}^6$; the 100-epoch system-level result is 0.77 and 3.24. Both use 1 NFE and outperform the 50-step baseline on these two metrics. The 200 NFE reported in Table 4 is an upper bound assuming classifier-free guidance (CFG) throughout.

## Highlights & Insights
- **The estimation window is not the gradient window**: Table 1 shows the practical benefit of estimating the distribution with historical features while differentiating only through the current batch for this pMF-B/16 setup. It does not prove that the approach is necessary for every generator or that its gradient equals one computed from a large batch sampled from the current model.
- **No reference-image loading does not mean no data dependence**: Post-training uses statistics computed beforehand from reference images. The text-to-image demonstration also uses dataset captions as conditioning and reports qualitative results only (§4.5, Appendix B.4); it does not establish gains on general text-to-image benchmarks.
- **Use independent evidence to interpret scores**: Optimized feature spaces are not independent validation. Table 1 reports held-out CLIP separately. Figure 6 and Appendix C report 2,929 valid votes from 17 participants, splitting tied votes equally; the number of votes is not the number of independent participants.

## Limitations & Future Work
- **Authors' limitations**: FD-loss and $\mathrm{FDr}^K$ both depend on the chosen representations and reference statistics. Non-Gaussian feature distributions with identical means and covariances can still have different modes, and adding representations does not guarantee coverage of differences people care about (§3.4, Appendix D).
- **Better scores need not mean fewer artifacts**: In Appendix A's Inception-metric stress test, IS reaches 660 while $\mathrm{FDr}^6$ deteriorates to 50.66 and visible artifacts appear. This is a result of that stress test, not a measurement of the default FD-SIM setup.
- **Promising Follow-up Directions**: Extending the decoupling principle to higher-order tensor moments or Maximum Mean Discrepancy (MMD); and applying FD-loss alongside preference optimization to steer the visual aesthetic of large text-to-image foundation models.

## Related Work & Insights
- **vs Score Distillation (e.g., DMD, SiD, ADD)**: Score distillation requires running heavy teacher diffusion models during training and often relies on auxiliary adversarial discriminators. FD-loss requires zero teacher inference and zero adversarial games, depending purely on frozen static feature statistics.
- **vs Batch-wise Moment / Fréchet Matching (e.g., Bińkowski et al., Doan et al.)**: Earlier attempts computed distributional metrics within single training batches, suffering from rank-deficient covariances and unstable gradients. Decoupling population scale via EMA solves this long-standing bottleneck.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Decoupling population estimation from gradient batch size elegantly converts Fréchet Distance into a practical, large-scale training objective.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive validation spanning pixel and latent spaces, one-step and repurposed multi-step models, extensive ablations, and blind human evaluation.
- Writing Quality: ⭐⭐⭐⭐⭐ Lucid argumentation, crisp conceptual framing, and insightful analysis of metric paradoxes.
- Value: ⭐⭐⭐⭐⭐ Establishes a highly efficient, data-free post-training paradigm with broad utility across generative pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Improved Baselines with Representation Autoencoders](improved_baselines_with_representation_autoencoders.md)
- [\[ICCV 2025\] Pretrained Reversible Generation as Unsupervised Visual Representation Learning](../../ICCV2025/image_generation/pretrained_reversible_generation_as_unsupervised_visual_representation_learning.md)
- [\[ECCV 2026\] MEPA: Multi-Scale Representation Alignment for Visual Autoregressive Modeling with Mixture of Experts](https://en.papernotes.org/ECCV2026/image_generation/mepa_multi-scale_representation_alignment_for_visual_autoregressive_modeling_wit/)
- [\[ICLR 2026\] Condition Errors Refinement in Autoregressive Image Generation with Diffusion Loss](../../ICLR2026/image_generation/condition_errors_refinement_in_autoregressive_image_generation_with_diffusion_lo.md)
- [\[ECCV 2026\] Towards Scalable Pre-training of Visual Tokenizers for Generation](https://en.papernotes.org/ECCV2026/image_generation/towards_scalable_pre-training_of_visual_tokenizers_for_generation/)

</div>

<!-- RELATED:END -->
