---
title: >-
  [Paper Note] Hierarchical Text-mapped Visual Outlier Exposure for Open-Set Generative Model Attribution
description: >-
  [AAAI 2027][Image Generation][Open-Set Attribution] Hierarchical image and text features and text-mapped outlier exposure help reject unseen image sources, reaching 94.73% OSCR on unseen generators from known architectures.
tags:
  - AAAI 2027
  - Image Generation
  - Open-Set Attribution
  - Generative Fingerprints
  - Outlier Exposure
date: 2026-12-10
content_hash: 6d51a25b12d01c21
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/aigc_detection/hierarchical_text-mapped_visual_outlier_exposure_for_open-set_generative_model_a/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/aigc_detection/hierarchical_text-mapped_visual_outlier_exposure_for_open-set_generative_model_a/) for clean math rendering, diagrams, and cross-venue search.

# Hierarchical Text-mapped Visual Outlier Exposure for Open-Set Generative Model Attribution

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.05358](https://arxiv.org/abs/2612.05358)  
**Area**: AIGC Detection  
**Keywords**: open-set attribution, generative fingerprints, outlier exposure, cross-modal alignment  
**Web**: [https://en.papernotes.org/AAAI2027/aigc_detection/hierarchical_text-mapped_visual_outlier_exposure_for_open-set_generative_model_a/](https://en.papernotes.org/AAAI2027/aigc_detection/hierarchical_text-mapped_visual_outlier_exposure_for_open-set_generative_model_a/)  

## TL;DR

HTVOE uses architecture- and model-level cues to recognize known image sources and text-mapped feature outliers to learn when to reject unknown ones, reaching 94.98% AUC and 94.73% OSCR in the pooled test on unseen generators from known architectures.

## Background & Motivation

Image source attribution goes one step beyond real-versus-generated classification: if a generator produced an image, can it be identified? With a fixed candidate list, a classifier can use recurring statistical traces to distinguish sources it has seen during training. When the list is incomplete, the highest score still points to a known class even if none of the candidates match. Reference-based methods depend on reference-set coverage, whereas classifiers must learn a rejection boundary without supervision from genuine unknown sources.

Using pretrained CLIP features, the authors observe that images from generators sharing an architecture tend to lie closer together, with model-level clusters still visible within architectures (Figure 2). The observation suggests that training on model labels alone can discard shared cues; it does not prove that all generators are naturally separable. In particular, correctly recognizing an architecture does not establish which generator produced an image when new models share that architecture.

The challenge is twofold: preserve shared traces without losing model-specific differences, and teach the classifier when to abstain without access to real unknown training samples. **Core idea: give image and text representations the same architecture–model hierarchy, then use the text branch to construct unknown-source supervision in feature space rather than treating unknown sources as a single class with a fixed fingerprint.**

## Method

### Overall Architecture

The Unified Text–Image Hierarchy extracts architecture- and model-level features from an image and learns text features at both levels for labeled sources. During training, Text-Mapped Outlier Exposure constructs supervision from unknown prompts and known image features, while Cross-Level and Cross-Modal Alignment constrains both the relationship between levels and the distance between modalities. At inference, the task is to return a known source or reject the input; training outliers are not named candidate generators.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["Input image and class prompts"] --> H["Unified Text–Image Hierarchy"]
    H -->|Training: text and image features| O["Text-Mapped<br/>Outlier Exposure"]
    H -->|Training: features at both levels| A["Cross-Level and<br/>Cross-Modal Alignment"]
    O -.-> L["Joint training objective"]
    A -.-> L
    H -->|Inference: class similarity| Y["Known source or rejection"]
```

### Key Designs

**1. Unified Text–Image Hierarchy: use architecture cues as a prior for model attribution**

Each generated image has two labels: its generator architecture and the specific model under that architecture. An architecture prompt combines learnable context with a class-token embedding and passes both to the CLIP text encoder. Con-Net, a two-layer bottleneck network, converts the architecture text feature into a context offset for the model prompt. The offset is added to the model's own learnable context, and the model class-token embedding is appended before encoding. Models under the same architecture consequently share a conditioning input but retain their own learnable cues; the architecture prior does not come solely from the literal class name.

On the image side, the output of block 21 of CLIP ViT-L/14 is used for architecture-level attribution, and block 24 is used for model-level attribution. The original visual backbone was pretrained for semantic tasks. The authors add a multi-scale dilated convolution adapter (MDC-Adapter) to its blocks: after the attention residual, the adapter contributes a residual branch in parallel with the original MLP. Responses at different dilation rates are summed elementwise, allowing the adapter to aggregate weak recurring traces across spatial scales with few extra parameters. It supplements general-purpose semantic features rather than replacing the image encoder.

**2. Text-Mapped Outlier Exposure: learn rejection without real unknown training samples**

HTVOE interpolates model-level features of known images with model-level text features from unknown prompts and encourages a uniform prediction over known classes for these training outliers. The unknown prompts use the same hierarchy: learnable unknown architecture slots each have a set of subordinate model prompts. Their names need not refer to real generators; the shared space maintained by text–image alignment lets their embeddings serve as interpolation endpoints for visual features.

Let $I^{\mathrm{mo}}_i$ be the model-level feature of a known image and $T^{\mathrm{mo}}_j$ the text feature of an unknown model prompt. A training outlier is:

$$
o_{ij}=\alpha I^{\mathrm{mo}}_i+(1-\alpha)T^{\mathrm{mo}}_j,\qquad \alpha\sim\mathrm{Beta}(\beta,\beta).
$$

Using only prompt endpoints would concentrate unknown-source supervision at a few locations. Interpolation adds training features between those endpoints and known samples. The outlier loss targets the uniform distribution over known classes and uses KL divergence to penalize sharply peaked predictions for these features. The procedure constructs vectors for attribution training, not images or real generator identities for unknown inputs.

**3. Cross-Level and Cross-Modal Alignment: preserve hierarchy and feature comparability**

On the text side, cross-level alignment brings each parent architecture prompt closer to the prompts of its models. On the image side, for samples in a batch sharing an architecture, it brings the architecture-level feature of one sample closer to the model-level feature of another. Both terms measure deviation as one minus cosine similarity. This encourages shared family cues, while model-level cross-entropy preserves fine-grained distinctions rather than treating different models of the same architecture as one class.

Cross-modal alignment stays within each level. It uses Euclidean distance to bring an image's architecture-level feature closer to the correct architecture text feature and its model-level feature closer to the correct model text feature. CLIP's original image–text alignment can drift during adaptation. Explicit alignment supports feature interpolation for outlier exposure, but it does not establish that the learned unknown text features match the distribution of future generators.

### Loss & Training

The joint objective adds cross-level alignment, cross-modal alignment, and the outlier loss to the sum of the two classification cross-entropies. The paper gives the weights in that order, starting with cross-entropy, as $1,1,0.1,1$. The image encoder is frozen except for its adapters. The adapter residual has a weight of 0.1 and dilation rates of 2 and 4. The learnable prompt context has length 4; there are 4 unknown architecture slots and 8 model slots per unknown architecture. The interpolation distribution uses $\beta=10$.

Training uses $224\times224$ random crops, a batch size of 16, and 30 epochs with Adam at a learning rate of $10^{-4}$. The paper defines class probabilities by temperature-scaling cosine similarities. It does not specify how to choose the rejection score and a fixed threshold for deployment; no particular score or threshold should be attributed to the authors.

## Key Experimental Results

### Main Results

The evaluation uses ImageNet as the source of real images and covers 22 generators in total. Both protocols use the same training set: real images and images from 8 known generators (4 GANs and 4 diffusion models), with 250 images per training generator and 2,000 test images per generator. Protocol 1 holds out 10 additional generators from known architectures; Protocol 2 holds out 4 generators from 3 unseen architecture families: flow-based, VAE, and autoregressive. The values below are five-run means from Tables 1–2. The strongest baseline is selected separately for each metric.

| Test scope | Metric | HTVOE (%) | Best reported baseline (%) | Gain (percentage points) |
|---|---|---:|---|---:|
| Shared closed set | ACC | 99.41 | Li et al., 99.20 | +0.21 |
| Protocol 1, all unknown | AUC | 94.98 | DNA-Det, 83.76 | +11.22 |
| Protocol 1, all unknown | OSCR | 94.73 | Cioni et al., 83.06 | +11.67 |
| Protocol 2, all unknown | AUC | 99.21 | Cioni et al., 94.25 | +4.96 |
| Protocol 2, all unknown | OSCR | 98.77 | Cioni et al., 93.43 | +5.34 |

ACC measures closed-set classification accuracy, and AUC measures separation between known and unknown samples. Open Set Classification Rate (OSCR) summarizes the relationship between the correct classification rate for known samples and the false acceptance rate for unknown samples as the rejection threshold varies. In Protocol 1, HTVOE achieves 96.87% OSCR on unseen GANs and 93.14% on unseen diffusion models. The difference describes this split, not the general difficulty of attributing either family.

### Ablation Study

| Protocol 1 configuration (Table 4) | ACC (%) | AUC (%) | OSCR (%) | OSCR change from full model (percentage points) |
|---|---:|---:|---:|---:|
| Full model | 99.41 | 94.98 | 94.73 | 0.00 |
| Model-level representations only | 99.57 | 89.75 | 89.55 | −5.18 |
| Replace MDC-Adapter with bottleneck adapter | 99.38 | 90.22 | 90.06 | −4.67 |
| Remove TVOG | 99.32 | 86.93 | 86.85 | −7.88 |

### Key Findings

- In the pooled test on unseen generators from known architectures, removing TVOG reduces OSCR from 94.73% to 86.85%, the largest drop in Table 4. Closed-set ACC decreases only from 99.41% to 99.32%, showing why it cannot substitute for evaluation of rejection.
- In Supplementary Table 2, descriptive names give higher closed-set ACC than a fixed prefix plus an index (99.66% versus 99.41%), but the prefix-based prompts give higher open-set OSCR (94.73% versus 93.63%). Richer label semantics did not improve rejection in this experiment.
- Table 3 separately evaluates clustering of unknown-source features. HTVOE's Adjusted Rand Index (ARI) is 66.01% in Protocol 1 and 87.15% in Protocol 2. Better cluster agreement does not name unknown classes or establish relative difficulty outside these splits.

## Highlights & Insights

- The hierarchy enters both branches: it conditions prompts on the text side and determines which feature depths to use on the image side. The shared prior therefore shapes the representations rather than simply grouping model labels under architecture names after inference.
- The distinctive aspect of outlier exposure is what its vectors supervise. They do not designate new real classes; they indicate training locations where the classifier should not make a strong known-source prediction. Other open-set tasks with hierarchical labels and few unknown training samples could test the same idea if their modalities share a comparable feature space.

## Limitations & Future Work

- The unseen-architecture test covers only 3 families and 4 generators; the higher scores in Protocol 2 should not be extrapolated to arbitrary new architectures. Samples for different models come from several datasets and collection pipelines (Supplementary Table 1). Future evaluations could match image content and collection procedures across sources to test whether the system learns provenance rather than dataset differences.
- The supplement reports that structurally similar models remain difficult to distinguish, so rejection and fine-grained attribution are not interchangeable. Practical forensic use calls for calibrated estimates of false acceptance and independent provenance evidence, rather than treating a classification score as proof of identity.
- The discussion of Figure 4 suggests that adding unknown prompts can help but may also introduce redundancy. The main tables report means without variance. The authors propose extending the method to video, where it remains to be tested whether temporal cues add evidence beyond individual frames.

## Related Work & Insights

- **vs POSE**: POSE expands the open space near known features; HTVOE uses an unknown text prompt as the other endpoint for interpolation with a known image feature. Both expand the training feature space, but they differ in where the unknown-source supervision comes from.
- **vs Cioni et al.**: Both use pretrained visual representations to handle unseen sources; HTVOE additionally learns an architecture–model hierarchy and outlier supervision in a shared text–image space. Cioni et al. provide the strongest pooled baseline in Protocol 2, showing that pretrained representations alone already transfer well in this setting.

## Rating

- Novelty: 4/5. Combining hierarchical prompts with outlier exposure in a shared feature space addresses a concrete training problem in open-set attribution.
- Experimental Thoroughness: 4/5. Two protocols, component ablations, and supplementary analyses support the findings, but few unseen architectures are tested.
- Writing Quality: 4/5. The relationship between the hierarchy, alignment, and outlier supervision is clear; the inference score and threshold are underspecified.
- Value: 4/5. The evaluation addresses forensic objectives more directly than closed-set accuracy alone.
