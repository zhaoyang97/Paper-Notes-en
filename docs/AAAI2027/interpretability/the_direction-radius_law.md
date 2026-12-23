---
title: >-
  [Paper Note] The Direction-Radius Law
description: >-
  [AAAI 2027][LLM (Other)][Activation Geometry] A layer-local direction predicts residual-stream radius, and frozen-suffix interventions test whether the fitted radius can replace the observed one.
tags:
  - AAAI 2027
  - LLM (Other)
  - Residual Stream
  - Activation Geometry
  - Activation Replacement
content_hash: 1d7b29d3495d3cc3
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/interpretability/the_direction-radius_law/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/interpretability/the_direction-radius_law/) for clean math rendering, diagrams, and cross-venue search.

# The Direction-Radius Law

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.09733](https://arxiv.org/abs/2612.09733)  
**Code**: [https://github.com/NessimBenA/direction-radius-law](https://github.com/NessimBenA/direction-radius-law)  
**Area**: Interpretability  
**Keywords**: residual stream, activation geometry, direction–radius law, activation replacement  
**Web**: [https://en.papernotes.org/AAAI2027/interpretability/the_direction-radius_law/](https://en.papernotes.org/AAAI2027/interpretability/the_direction-radius_law/)  

## TL;DR

Across six decoder-only language models, one learned direction about each layer's training-set mean explains 92.7%–99.9% of held-out log-radius variance at the typical boundary, and replacing the observed radius with the predicted one usually changes next-token predictions only slightly.

## Background & Motivation

In a Transformer's residual stream, two hidden states can be numerically close without being interchangeable. An approximation that mostly copies the dominant input can have a small error but still lose an update that later blocks read. The authors first fit whole-block affine approximations in GPT-2, SmolLM-135M, and Pythia-1.4B. Splicing them back into the original networks changed the outputs less than skipping the block at 65 of 66 boundaries. This was a clue, not proof that the blocks are approximately linear on arbitrary inputs.

An affine map separates translation from linear action, suggesting that the network coordinate zero need not be the right origin. With the activation cloud centered at its layer mean, each state specifies a direction away from a typical state and a distance from it. These coordinates can be edited independently, even if they are statistically dependent on the states the model visits. A predictive fit alone cannot tell whether the suffix uses this regularity; an intervention can test one coordinate while leaving the other alone.

**Core idea: predict radius from centered direction, then put the edited radius back into the frozen model and compare different radius assignments at the same direction.**

## Method

### Overall Architecture

This is an analysis of trained models at individual block boundaries, not a new model architecture. The study reads the residual state after both attention and MLP updates have been added but before subsequent normalization. Training text defines the layer-local frame and the fitted relationship. On separate text, the authors edit a single boundary and have the unchanged suffix produce a next-token distribution. At the final boundary, the suffix is just final normalization and the output head; at earlier boundaries, it also includes subsequent Transformer blocks.

### Key Designs

**1. Layer-local coordinates and radial fitting: explain scale with a signed directional projection**

The training-block mean $\mu_\ell$ defines the layer-local origin. For a nonzero centered displacement, $r=\|h-\mu_\ell\|_2$ is the distance and $\hat u=(h-\mu_\ell)/r$ is the unit direction. The origin is fixed before evaluation rather than tuned for better fit. For checkpoint comparisons, each checkpoint gets its own training-block mean, so bulk drift is not confused with a change in cloud shape. Taking the logarithm turns radius ratios into differences, so the same multiplicative change counts equally at small and large radii.

Ridge regression predicts log-radius from unit direction, with the regularization strength selected on validation blocks. The predicted radius is:

$$
\rho_\ell(\hat u)=\exp\!\left(c_\ell+w_\ell^\top\hat u\right).
$$

A direction more aligned with $w_\ell$ gets a larger predicted radius; the opposite direction gets a smaller one. The intercept sets the scale and the coefficient norm sets the strength of the variation along the axis. Assigning one positive radius to every ray from the center yields a smooth codimension-one surface. Visited states lie near it over sampled directions; neither exact membership nor the intrinsic dimension of the states follows.

**2. Radial replacement: let the frozen suffix distinguish prediction, erasure, and mispairing**

The authors hold each token's direction from the layer mean fixed, replace only its radius, and let the unchanged model suffix generate the next-token distribution. Predict moves the state along its ray to the fitted surface, removing only the log-radius residual; this is generally not a Euclidean nearest-point projection onto the surface. The constant-radius sphere uses the median radius of the full geometry sample, erasing all radial variation. Radii permutation reassigns measured radii within token-position groups. This preserves the radius distribution at each position but changes tokenwise pairings, without swapping first-position and ordinary-position tokens. Skipping the full block is a separate removal baseline, not a direction-preserving edit.

For the clean output $p$ and edited output $q$, the paper uses $D_{\mathrm{KL}}(p\|q)$ in nats to compare full next-token distributions, so it can detect changes with an unchanged argmax. Relative perplexity instead uses the observed targets. For a cross-entropy difference of $\Delta\mathrm{CE}$ between edited and clean predictions, the percentage change is $100[\exp(\Delta\mathrm{CE})-1]\%$. Fit is measured on held-out geometry data, whereas behavioral cost uses separate held-out text; these measurements answer different questions.

**3. Matched-displacement controls: separate distance moved from direction of movement**

The three radial edits move states by different amounts, so raw KL cannot by itself isolate the geometry. The first control applies equally long Euclidean displacements to each token, one radial and one tangent. Tangent addition preserves radius only to first order. This asks whether changing direction or changing radius disrupts the suffix more at the same displacement.

The second control keeps radius fixed, and each of its two rotations moves the state by the same Euclidean distance as Predict. The off-law rotation follows the tangent projection of the learned axis, with the sign chosen to increase absolute log-radius discrepancy. The transverse rotation follows a random transverse direction that leaves the learned-axis projection unchanged to first order. The ratio of their KL costs asks whether increasing mismatch along the fitted axis costs more when both interventions rotate the state by the same displacement. Preservation is only first-order in the transverse control; this does not establish that the suffix measures distance to the surface.

### A Worked Example

Consider a token with an observed radius slightly larger than the one predicted for its direction. Predict moves it inward along the same ray. The constant-radius sphere keeps the direction but uses the common radius regardless of the token's original radius. A same-position permutation might assign a larger radius from another token and move the state outward instead. All three replays use the same intact prefix and frozen suffix. If Predict alters the output least, it may simply have moved the state the least; the matched-displacement controls prevent that explanation from being mistaken for evidence specific to the law.

## Key Experimental Results

### Main Results

Six models span four residual architectures and 138 block-output boundaries. WikiText-2 uses 128-token text blocks split 50/25/25 into training, validation, and test partitions. The primary analysis uses five data-split seeds except for Mistral-7B, which uses three; geometric confidence intervals come from 200 whole-block bootstrap draws. The table pairs geometric fit from Table 1a with replacement costs from Table 2. Behavioral entries give KL in nats followed by relative perplexity change in percent; the entries are the paper's model-level medians.

| Model | Linear held-out $R^2$ | Predict: KL / % | Constant-radius sphere: KL / % | Radii permutation: KL / % | Skip block: KL / % |
|---|---:|---:|---:|---:|---:|
| GPT-2 | 0.992 | 0.0012 / 0.07 | 0.4320 / 29.41 | 0.0345 / 2.10 | 0.1346 / 17.27 |
| SmolLM-135M | 0.984 | 0.0045 / 0.51 | 0.2671 / 24.42 | 0.1197 / 12.00 | 0.2388 / 23.54 |
| Pythia-160M | 0.927 | 0.0206 / 1.03 | 0.2139 / 15.32 | 0.0910 / 7.13 | 0.8157 / 129.80 |
| Pythia-1.4B | 0.974 | 0.0175 / 1.39 | 0.4148 / 56.36 | 0.0908 / 10.27 | 0.1604 / 20.51 |
| Qwen2.5-1.5B | 0.999 | 0.0109 / 1.38 | 0.1820 / 11.09 | 0.0188 / 1.50 | 0.1955 / 15.72 |
| Mistral-7B | 0.981 | 0.0201 / 1.95 | 0.3285 / 31.97 | 0.2122 / 21.10 | 0.0907 / 10.52 |

Predict has lower KL than the constant-radius sphere at all 138 boundaries and lower KL than radii permutation at 132. Its relative perplexity change is below 5% at 128 boundaries; this does not mean every layer admits lossless replacement.

### Ablation Study

This is an intervention at a fixed site, not a module ablation followed by retraining. Table 3 compares two rotations with matched displacement and fixed radius on 48 held-out text blocks. The table gives off-law KL divided by transverse KL, with paired text-block bootstrap intervals.

| Model | KL ratio | 95% interval |
|---|---:|---:|
| GPT-2 | 1.12 | [0.96, 1.28] |
| SmolLM-135M | 0.98 | [0.91, 1.09] |
| Pythia-160M | 1.25 | [1.12, 1.43] |
| Pythia-1.4B | 3.85 | [3.48, 4.38] |
| Qwen2.5-1.5B | 1.35 | [1.20, 1.58] |
| Mistral-7B | 1.42 | [1.22, 1.47] |

The first two intervals include 1, so these results do not distinguish the costs. In the other four models, rotating off-law is more costly. This offers stronger evidence for the behavioral relevance of the learned axis than comparing radial edits of unequal length, but does not show that the model explicitly computes the equation.

### Key Findings

- Training amplifies a relationship that is already present at initialization. Pythia-160M's $R^2$ rises from 0.641 to 0.948 near step 64,000, then falls back to 0.927; the radius coefficient of variation (standard deviation divided by mean) increases from 0.063 to 1.117, and constant-radius sphere KL rises from 0.000396 to 0.214. Changing the origin of a near-spherical shell can already produce weak directional variation at initialization. The opposite median alignment signs of independent random and trained endpoints do not track the rotation of a single axis.
- The relationship is not driven solely by first-position or extreme activations. After excluding first-position and cross-layer extreme-norm tokens and refitting, the six models retain held-out $R^2$ of 0.886–0.973 in supplementary Table S5. A WikiText-2 fit also remains predictive on C4, PG-19, and WikiText-103 without refitting. This tests geometric transfer, not behavioral replacement across corpora.
- Fit quality and replacement cost do not always move together. Geometric fit weakens at the final block in all six models. At Pythia-160M's last block, Predict incurs 1.68 KL and increases relative perplexity by 330%. At another late boundary in Pythia-1.4B, $R^2=0.960$ still coincides with a 17.3% increase in relative perplexity.

## Highlights & Insights

- The main design separates the quality of the fit from the model's ability to continue computing. The frozen suffix evaluates the latter directly, without relying on reconstruction error as a proxy.
- Permutation within position groups separates the marginal radius distribution from tokenwise pairings. Preserving typical radii is not enough to establish that an edit preserves information the model uses.
- One learned axis need not be one neuron. Supplementary §S2.6 reports that the largest coordinate accounts for 92.9% of the squared coefficient norm in GPT-2 but only 8.5% in Mistral-7B. The same geometry can have very different realizations in the hidden basis.

## Limitations & Future Work

- The study covers visited states on the tested text and decoder-only models up to 7B parameters. The fitted surface is defined for every unit direction, but that does not validate the fit or its behavioral effect on unsampled directions.
- The diagonal quadratic in Table 1a and angular-neighborhood predictors in supplementary §S2.6 show that the linear rule is compact, not unique. How optimization forms this structure, why the final block is different, and how the suffix reads radius remain unresolved.
- A paired analysis of the same tokens at the last block output, after final normalization, and at the output head could separate fitting error from readout amplification. The three-model comparison in supplementary §S5.2 already shows that a better fit after normalization does not guarantee a cheaper replacement.

## Related Work & Insights

- **vs All-but-the-Top and neural shape metrics**: Those studies center representations for postprocessing or to remove translation before a shape comparison. Here a fixed mean defines the intervention rays and is added back before replaying an edited state.
- **vs activation patching (Zhang and Nanda)**: Both approaches measure a replacement through unchanged downstream computation. This paper does not seek a circuit for a specific behavior; it tests a geometric regularity in residual streams across models.
- **vs nGPT**: nGPT imposes a hyperspherical constraint through the architecture. This study's constant-radius sphere is a diagnostic on ordinary frozen models; its cost does not establish how a model trained with a constant-norm architecture would perform.

## Rating

- Novelty: 4/5. Connects layer-centered radial fitting to internal substitutability.
- Experimental Thoroughness: 4/5. Covers architectures, checkpoints, and matched-displacement controls, though the training trajectory comes primarily from one model size.
- Writing Quality: 4/5. Distinguishes geometric, training, and behavioral evidence and leaves the terminal mechanism as a hypothesis.
- Value: 4/5. Provides a reusable way to distinguish statistical regularities in activations from their behavioral roles.
