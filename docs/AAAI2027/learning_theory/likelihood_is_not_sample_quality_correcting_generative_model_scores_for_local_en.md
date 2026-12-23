---
title: >-
  [Paper Note] Likelihood Is Not Sample Quality: Correcting Generative Model Scores for Local Entropy across Text, Images, and Proteins
description: >-
  [AAAI 2027][Generative Models][Local Entropy] A text-and-image reading of how local entropy explains likelihood bias and how a residual score improves detection mainly in low-entropy settings.
tags:
  - AAAI 2027
  - Generative Models
  - Likelihood
  - Local Entropy
  - Out-of-Distribution Detection
content_hash: 8a8941a738da2d59
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/learning_theory/likelihood_is_not_sample_quality_correcting_generative_model_scores_for_local_en/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/learning_theory/likelihood_is_not_sample_quality_correcting_generative_model_scores_for_local_en/) for clean math rendering, diagrams, and cross-venue search.

# Likelihood Is Not Sample Quality: Correcting Generative Model Scores for Local Entropy across Text, Images, and Proteins

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.07252](https://arxiv.org/abs/2612.07252)  
**Area**: Learning Theory  
**Keywords**: generative models, likelihood, local entropy, free energy, out-of-distribution detection  
**Web**: [https://en.papernotes.org/AAAI2027/learning_theory/likelihood_is_not_sample_quality_correcting_generative_model_scores_for_local_en/](https://en.papernotes.org/AAAI2027/learning_theory/likelihood_is_not_sample_quality_correcting_generative_model_scores_for_local_en/)  

This note covers only the general statistical framework and the text and image evidence, not the other applications named in the paper title. The area field follows the existing directory pending review.

## TL;DR

The paper uses local entropy to explain why equally plausible texts and images can have different likelihoods, then scores samples by their deviation from a reference energy; the correction helps most in detecting perturbations from low-entropy sources but does not outperform raw energy in every setting.

## Background & Motivation

A model can assign a probability to a sample without that number revealing how good the sample is. In MNIST, a naturally drawn zero can have lower likelihood than a one: zeros admit greater variation in curvature, width, and slant, so a similar amount of class probability mass is spread across more ways of writing the digit. A global likelihood threshold intended to improve quality can therefore discard legitimate styles before it discards noisier images.

Text continuation has a similar mismatch. A prompt asking for the months of the year largely constrains the following words, while an open-ended story prompt permits many fluent directions. An open-ended continuation can have greater average token surprisal even without an obvious error. Conversely, scrambling a continuation from a predictable prompt can leave its score inside the range of unperturbed continuations. Distinguishing these effects requires knowing not just how surprising a sample is, but how much surprise is normal in its context.

**Core Idea**: Estimate the energy typical of the sample's region and use excess energy above that baseline as an anomaly signal rather than treating global likelihood as quality.

## Method

### Overall Architecture

The paper first explains the energy–entropy band using a macrostate model, then fits a line to observable local-entropy proxies and energies on reference samples. At scoring time, it takes a text or image, computes its energy and proxy, and subtracts the entropy contribution calibrated on the reference set; the output is a scalar whose larger values indicate higher energy relative to the local baseline. Fitting and scoring are two parts of the same linear correction, not an additional generation network, and do not require assigning macrostate labels to the samples being scored.

### Key Designs

**1. Macrostate baseline: distinguish regional probability mass from point probability**

Let $E(x)=-\log p_\theta(x)$ and use a macrostate to represent a region that produces similar samples, such as a digit class. If a region has many typical configurations but receives about the same total probability mass as another region, each typical configuration is less probable. The paper first motivates this with the count of accessible configurations, then expresses mean energy in terms of the entropy of the within-macrostate distribution $q_k$. Interpreting distributional entropy directly as the log of a configuration count is appropriate only near uniformity.

When the model matches the data distribution and macrostates do not overlap, the region's mean energy is $E_k=H(q_k)-\log\pi_k$, where $\pi_k$ is its frequency in the training distribution. The ideal score is $Q^\star(x)=E(x)-E_{\mathcal M(x)}$. Subtracting the same constant preserves ranking within a macrostate, while centering every macrostate at zero prevents a region from benefiting merely because it is frequent or has little variation. Subtracting only entropy leaves the imbalance in macrostate frequencies uncorrected; it is a global constant only for balanced frequencies (Eqs. (4)–(8), Appendix B).

**2. Local-entropy proxies: estimate variability from the sample itself**

For MNIST, the score uses the visible-state energy of a restricted Boltzmann machine (RBM) after marginalizing its hidden variables. This differs from negative log-likelihood only by a fixed normalization constant. The local-entropy proxy, context-dependent entropy (CDE), sums the model's conditional entropy of each pixel given the other pixels. Pixels determined by the existing strokes contribute little; pixels with more than one plausible value contribute more. This is not joint image entropy and does not require classifying the digit first (Appendix A.1).

For TinyLlama, energy is the mean surprisal of the observed continuation tokens, and the proxy is the mean entropy of the full next-token predictive distributions at those positions. Neither mean includes prompt or padding tokens. The first quantity asks how surprising the actual token was; the second asks how uncertain the model normally is in that context. For CIFAR-10, the pretrained denoising diffusion probabilistic model (DDPM) supplies a per-image squared noise-prediction error, not an exact negative log-likelihood. JPEG size in bits proxies complexity, not regional entropy. The paper estimates the error at 64 diffusion times and uses JPEG quality 95 (Appendices A.2–A.3).

**3. Linear residual correction: score samples without partitioning the data**

The paper fits the least-squares slope of energy against the local-entropy proxy on a reference set, then subtracts the scaled proxy from each sample's energy:

$$
F(x)=E(x)-\lambda S_{\mathrm{loc}}(x).
$$

The regression intercept is constant across samples, so omitting it leaves the ranking unchanged. The image reference sets use training data; TinyLlama uses unperturbed generated continuations. The slope stays fixed when scoring instead of being refitted on perturbed samples. Since the proxy can vary from sample to sample, the ideal score's guarantee of preserving within-macrostate rankings does not extend automatically to this approximation. On the fitting set, the standard deviation of ordinary least-squares residuals shrinks relative to raw energy by a factor of $\sqrt{1-r^2}$, but the ratio of interdecile ranges need not equal that factor. Narrower spread alone does not demonstrate better quality assessment (Eq. (9), Table 2).

Untruncated ancestral sampling provides a check independent of regression: when sampling directly from the predictive distribution used for scoring, the expected surprisal of the next token, conditional on the prefix, is the predictive entropy. Fixing $\lambda=1$ thus has a clear justification. Truncation changes the distribution used to draw tokens, so the equality is no longer guaranteed. In Appendix J's 60-prompt ancestral-sampling experiment, the slope was 1.01 for prompt means and 1.10 when individual continuations were pooled; these are different levels of aggregation.

### A Worked Example

The following numbers illustrate the formula and are not recorded paper samples. Suppose $\lambda=1$. A predictable continuation has energy 1.3 and proxy entropy 0.8, while an open-ended continuation has energy 2.4 and proxy entropy 2.3, all in nats per token. Ranking by energy alone would prefer the former, but the deviations from their respective baselines are 0.5 and 0.1, so the latter is closer to its reference energy. The reversal illustrates the goal of the correction, not a guarantee that the latter continuation is factually correct.

## Key Experimental Results

### Main Results

The table contains the image and text rows of Table 3. Pooled evaluations use all unperturbed digits or all clean continuations across prompts as the reference. MNIST perturbations flip pixels independently (probability 0.0065); text perturbations swap two words within a continuation. AUROC measures ranking discrimination, not accuracy at a fixed threshold.

| Dataset / Perturbation Source | AUROC: $E$ | AUROC: Likelihood Ratio | AUROC: Locally Typical Score | AUROC: $F$ | AUROC: $F$ (Same-Group Reference) |
|---|---:|---:|---:|---:|---:|
| MNIST / digit 1 | 0.60 | 0.84 | — | 0.98 | 0.99 |
| MNIST / digit 0 | 0.94 | 0.76 | — | 0.95 | 0.96 |
| TinyLlama / low-entropy prompt | 0.55 | 0.63 | 0.66 | 0.97 | 0.98 |
| TinyLlama / intermediate-entropy prompt | 0.80 | 0.88 | 0.90 | 0.96 | 0.96 |
| TinyLlama / high-entropy prompt | 0.98 | 0.94 | 0.99 | 0.96 | 0.96 |

According to the table caption, the same-group reference uses the same digit or prompt group rather than matching each sample's proxy entropy exactly. This changes the reference distribution, not the score calibration.

### Ablation Study

This analysis compares scoring with and without entropy correction rather than ablating network modules. The interdecile range (IDR) spans the 10th to 90th percentiles on the reference set. The raw spans are not comparable across models because the energies have different units.

| Reference Set | Pearson $r$ Between Energy and Proxy | Fitted $\lambda$ | IDR of $E$ | IDR of $F$ |
|---|---:|---:|---:|---:|
| Binarized MNIST / RBM | 0.90 | 1.09 | 46.65 | 19.16 |
| TinyLlama / three prompts with truncated sampling | 0.97 (Table 2) / 0.93 (Table 9) | 0.82 | 1.38 | 0.29 |
| CIFAR-10 / DDPM | 0.86 | 25.50 | 66,336 | 31,275 |

The correlation for the three TinyLlama prompts differs between the main text and Table 2 on one hand and Appendix J's Table 9 on the other. The appendix mentions rerunning truncated sampling, but the paper does not say explicitly whether this accounts for the difference. IDRs are taken from Table 2.

### Key Findings

- For the TinyLlama low-entropy prompt, perturbation-detection AUROC rises from 0.55 with raw energy to 0.97 after entropy correction; for the high-entropy prompt it instead falls from 0.98 to 0.96. This suggests correction of a specific reference bias, not a universal improvement in text scoring.
- Figure 3 and Appendix E compare generated images at similar proxy entropy and similar energy, respectively. The former asks what energy distinguishes at fixed complexity; the latter asks what entropy distinguishes at fixed energy. Lower-$F$ images generally look clearer, but the evidence is qualitative.
- For CIFAR-10 versus SVHN, Appendix H reports an AUROC of 0.098 for $E$, 0.876 for $F$, and 0.956 for JPEG size alone. The correction improves on the original model ranking but does not beat the complexity baseline.
- The low-temperature MNIST sampling in Appendix D ($T=0.5$) concentrates on ones. This agrees with Eq. (10): lower temperature weakens the volume compensation for higher-entropy regions and can reduce class coverage rather than merely removing poor samples.

## Highlights & Insights

- Separating high probability from high quality explains why a model can learn reasonable class frequencies yet favor simpler classes when ranking individual samples by likelihood. The comparison uses a region's typical value as its reference rather than comparing absolute scores across regions.
- Reporting both pooled and same-group references helps show whether a strong AUROC is driven by the starting score of the group being perturbed. A single number against a pooled reference can hide gains and losses across prompt groups.

## Limitations & Future Work

- The proxy does not directly measure accessible volume, JPEG settings affect measured complexity, and a linear fit need not stay calibrated under prompt or image-domain shifts. Appendix I's imbalance result comes from a particular Gaussian mixture and is not guaranteed for arbitrary distributions.
- Word swaps mainly test local word order or coherence, not factual accuracy or task completion. Matched image examples do not amount to blinded assessment. More varied prompts, independent human ratings, and group-specific errors could clarify when the score is useful.

## Related Work & Insights

- **vs likelihood ratios by Ren et al.**: The likelihood ratio removes a background energy estimated by a separate model; this paper removes a local-entropy term fitted on reference samples. The Table 3 backgrounds use independent pixels for images and a unigram model for text; neither directly estimates local entropy.
- **vs locally typical sampling by Meister et al.**: The locally typical score averages the absolute difference between surprisal and predictive entropy at the token level. The proposed score uses a signed difference of averages and a fitted slope, so the two scores handle direction and cancellation differently.
- **vs input-complexity correction by Serrà et al.**: The CIFAR-10 implementation likewise uses compressed size. The contribution is not a new compressor but the connection between the fitted coefficient and the statistical interpretation of the energy–entropy baseline.

## Rating

- Novelty: 4/5. It brings several existing corrections into a testable local-baseline framework.
- Experimental Thoroughness: 3/5. Text and image experiments offer complementary controls and counterexamples, but the quality evidence depends on perturbations and visual examples.
- Writing Quality: 4/5. The ideal score and operational approximation are clearly distinguished, despite discrepancies in some reported statistics.
- Value: 4/5. It offers a simple diagnostic for reranking: first ask whether a score is unusual for its region.
