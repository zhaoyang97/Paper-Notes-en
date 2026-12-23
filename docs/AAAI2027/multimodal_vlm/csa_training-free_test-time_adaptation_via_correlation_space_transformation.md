---
title: >-
  [Paper Note] CSA: Training-Free Test-Time Adaptation via Correlation Space Transformation
description: >-
  [AAAI 2027][Others][Test-Time Adaptation] CSA aligns paired visual and textual class prototypes at test time and uses their correlations to adjust frozen CLIP predictions without gradient updates.
tags:
  - AAAI 2027
  - Others
  - Test-Time Adaptation
  - Vision-Language Models
  - Canonical Correlation Analysis
  - Cross-Modal Alignment
content_hash: 5329b010ece895d0
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/multimodal_vlm/csa_training-free_test-time_adaptation_via_correlation_space_transformation/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/multimodal_vlm/csa_training-free_test-time_adaptation_via_correlation_space_transformation/) for clean math rendering, diagrams, and cross-venue search.

# CSA: Training-Free Test-Time Adaptation via Correlation Space Transformation

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.04958](https://arxiv.org/abs/2612.04958)  
**Area**: Multimodal VLM  
**Keywords**: Test-time adaptation, vision-language models, canonical correlation analysis, cross-modal alignment  
**Web**: [https://en.papernotes.org/AAAI2027/multimodal_vlm/csa_training-free_test-time_adaptation_via_correlation_space_transformation/](https://en.papernotes.org/AAAI2027/multimodal_vlm/csa_training-free_test-time_adaptation_via_correlation_space_transformation/)  

## TL;DR

CSA estimates a joint correlation space from visual class prototypes in an unlabeled test stream and fixed textual prototypes, then uses their correlations to weight a correction to frozen CLIP scores, reaching 72.00% mean cross-dataset accuracy and 66.05% mean out-of-distribution accuracy with ViT-B/16.

## Background & Motivation

In CLIP zero-shot classification, text is not an auxiliary input: it serves as the classifier. The predicted label is the class whose prompt embedding is closest to the image embedding. After a domain shift, images of the same class may cluster together yet still sit far from the right textual anchor. TDA adds evidence from previous test images, mainly correcting the visual side. BCA uses richer class descriptions, but a stronger text prior does not itself re-estimate how the two modalities' class structures correspond in the current target domain.

Training an alignment layer on the target domain would require extra optimization, and target labels are unavailable at test time. Grouping visual features by pseudo-class offers a cheaper alternative to matching individual images with descriptions: once the cache contains enough reliable pseudo-classes, it becomes possible to see which differences between classes are shared by both modalities. But when the cache is sparse or the early pseudo-labels are wrong, those estimated relationships should not replace the original classifier.

**Core idea: extract shared correlation directions from paired visual and textual class prototypes, then use joint-space predictions as a correlation-weighted residual rather than replacing CLIP's classifier.**

## Method

### Overall Architecture

The inputs are a known set of class names and a stream of unlabeled test images arriving one at a time; the outputs are class probabilities and a predicted label for each image. Class pairing retains the zero-shot prediction from handcrafted prompts and uses the visual cache to produce base scores. Correlation-space transformation then extracts shared coordinates from paired prototypes, and consistency-aware fusion adds joint-space scores to the base scores. Both CLIP encoders remain frozen: only the cache and the projections estimated from it change over the test stream.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Test image and class names"] --> B["Class Pairing"]
    B -->|Paired prototypes| C["Correlation-Space<br/>Transformation"]
    B -->|Base scores and image features| D["Consistency-Aware Fusion"]
    C -->|Joint space and correlations| D
    D --> E["Class probabilities and prediction"]
```

### Key Designs

**1. Class Pairing: build cross-modal correspondences from the test stream**

Frozen CLIP first compares the current image with the class prototypes derived from handcrafted prompts. The most probable zero-shot class determines which cache receives the feature, while confidence determines which entries remain: each pseudo-class keeps at most $K=3$ visual features, with the highest-entropy entry discarded when the cache overflows. The cache has two uses. A cached feature votes for its pseudo-class according to its similarity to the current image; these scores are added to the zero-shot scores to obtain the base scores $l^{\mathrm{base}}_{t,c}$. The features for each cached class are also averaged and normalized into a visual prototype. Voting retains evidence from individual neighbors, while averaging makes the class, rather than the cache entry, the unit of cross-modal estimation.

The textual side uses two sets of prototypes. Handcrafted prompts serve the zero-shot branch. The joint branch uses class descriptions encoded in advance by the frozen text encoder: by default, GPT-3 generates $L=8$ descriptions per class, and their embeddings are averaged and normalized. The large language model is not called at test time. Only classes with nonempty visual caches are paired. The two prototype sets are arranged in the same class order and centered separately using the modality-specific means over those classes. Text vectors remain fixed, but which textual classes participate and how they pair with the visual side evolve with the cache (Sections 3.2–3.3, Appendix A).

**2. Correlation-Space Transformation: find changes shared by both modalities**

CSA pairs visual and textual prototypes by pseudo-class and uses ridge-regularized canonical correlation analysis (CCA) to estimate a joint space that can change with the test stream. It estimates the within-modality covariances, adds $\lambda I$ to each, and estimates the cross-modal covariance from the matched prototype pairs. With $\lambda=10^{-4}$, whitening remains possible when there are fewer classes than feature dimensions and the sample covariances are rank-deficient. Singular value decomposition (SVD) of the whitened cross-modal covariance yields paired directions and their canonical correlations. Unlike a method that keeps high-variance directions from either modality alone, CCA ranks directions by how strongly their projected coordinates vary together (Section 3.3, Eqs. 5–9).

Let $Q_t$ and $P_t$ be the visual and textual canonical direction matrices, and $\rho_t$ the diagonal matrix of retained canonical correlations. With $C_t$ classes represented in the cache and original feature dimension $D$, the method retains $r_t=\min(r,C_t-1,D)$ directions. The two projections are:

$$
\phi_t^v(z)=\operatorname{Norm}\!\left(\rho_t^{1/2}Q_t^\top(z-\bar{\mu}_t^v)\right),\qquad
\phi_t^{\mathrm{txt}}(z)=\operatorname{Norm}\!\left(\rho_t^{1/2}P_t^\top(z-\bar{\tau}_t)\right).
$$

The means are taken over the paired visual and textual prototypes respectively, and $\operatorname{Norm}$ denotes L2 normalization. Both modalities weight each canonical direction by the square root of the same correlation before normalizing, giving more influence to strongly correlated directions. Both the query image and the class prototypes used for scoring enter the joint coordinate system; a joint-space coordinate is never compared directly with an original CLIP feature (Eq. 10).

**3. Consistency-Aware Fusion: weight the joint prediction by its reliability**

A cached class has both visual and textual coordinates in the joint space. CSA adds the two normalized vectors and normalizes again to construct a joint class prototype. The projected query image is compared with each joint prototype, and the score is scaled by $\alpha_{\mathrm{CSA}}$ to obtain the correction $l^{\mathrm{CSA}}_{t,c}$. Classes without cached images have no joint prototype and get a zero correction, but remain in the base classifier (Section 3.4, Eqs. 11–12).

The gate estimates the overall reliability of the current joint space, not confidence in an individual image or class. It measures consistency by averaging the retained canonical correlations and applies the correction as a residual:

$$
A^{(t)}_{\mathrm{VT}}=\frac{1}{r_t}\sum_{i=1}^{r_t}\rho_{t,i},\qquad
 g_t=\operatorname{sigmoid}\!\left(\gamma(A^{(t)}_{\mathrm{VT}}-\delta)\right),\qquad
 l^{\mathrm{final}}_{t,c}=l^{\mathrm{base}}_{t,c}+g_t l^{\mathrm{CSA}}_{t,c}.
$$

When average fitted correlation is high, the gate gives the correction more weight; when it is low, the output stays closer to the base prediction. With fewer than two cached classes, the method sets $g_t=0$ without estimating the joint space. A softmax over the fused scores yields probabilities (Eqs. 13–14). This mean canonical correlation is not the post-hoc alignment metric used in the experiments and requires no ground-truth labels.

### A Worked Example

Consider a three-class task where only two classes have cache entries at an update. After centering, each prototype set has at most one independent direction of variation, so the update uses only one canonical direction even if the configured dimension is $r=64$. The third class can still score through its handcrafted text prompt; it is not removed from the candidate set. If it later gains cache entries, it joins the paired statistics at the next recomputation. Early on, the limiting factor is not the original embedding size but the number of classes that can be paired from the test stream.

### Loss & Training

There is no loss minimization or back-propagation at test time; the canonical directions are computed from the current prototype statistics. The experiments recompute the projections every 10% of the test stream, with defaults $r=64$, $\delta=0.3$, $\gamma=10$, and $\alpha_{\mathrm{CSA}}=20$ (Sections 4.1 and 4.4, Appendix C). Training-free therefore does not mean that images are processed independently or that adaptation has no computational cost.

## Key Experimental Results

### Main Results

Tables 1–2 use ViT-B/16; Tables 5–6 add ResNet-50 results. The cross-dataset average covers 10 image classification datasets, while the out-of-distribution (OOD) average covers only four ImageNet variants and excludes original ImageNet. The paper reports runs on an NVIDIA RTX A6000 with batch size 1, averaging accuracy over three random seeds. Differences below are relative to the named comparator, not necessarily the strongest baseline in each row.

| Benchmark / Backbone | Metric | CSA | Comparator | Difference |
|---|---|---:|---|---:|
| Cross-dataset / ViT-B/16 | Mean accuracy | 72.00% | PTA 69.38% | +2.62 points |
| Cross-dataset / ViT-B/16 | Mean accuracy | 72.00% | DPE 69.40% | +2.60 points |
| OOD / ViT-B/16 | Mean accuracy | 66.05% | BoostAdapter 65.57% | +0.48 points |
| DTD / ViT-B/16 | Accuracy | 57.15% | CuPL 58.22% | −1.07 points |
| Cross-dataset / ResNet-50 | Mean accuracy | 64.87% | PTA 62.33% | +2.54 points |
| OOD / ResNet-50 | Mean accuracy | 49.20% | DPE 47.66% | +1.54 points |

With ViT-B/16, CSA reaches 72.00% mean cross-dataset accuracy, 2.62 percentage points above the training-free comparator PTA at 69.38%. That average advantage does not hold on every dataset: CSA trails CuPL on DTD and HisTPT on Food101. In Table 2, CSA leads on the four OOD variants, but scores 70.31% on original ImageNet, below CuPL's 75.54%.

### Ablation Study

The accuracy comparisons from Tables 4 and 12 use ViT-B/16. The first four rows show the component ablation; the last two distinguish descriptive enrichment from joint-space transformation. The two groups are not treated as the same intervention.

| Configuration | Mean Cross-Dataset Accuracy | Mean OOD Accuracy | Source |
|---|---:|---:|---|
| Ablation baseline | 67.60% | 63.17% | Table 4 |
| CSA without CCA alignment | 71.10% | 65.35% | Table 4 |
| CSA without consistency-aware joint prediction (CAJP) | 71.03% | 65.50% | Table 4 |
| Full CSA | 72.00% | 66.05% | Tables 4, 12 |
| Cache-enhanced CLIP with GPT-3 descriptions, no joint transformation | 68.34% | 63.72% | Table 12 |
| CSA with handcrafted class-name prototypes, no GPT-3 descriptions | 71.12% | 65.42% | Table 12 |

### Key Findings

- Removing CCA alignment or CAJP reduces mean cross-dataset accuracy by 0.90 and 0.97 percentage points, respectively, and mean OOD accuracy by 0.70 and 0.55 points. Figure 4 also reports that the CCA variant exceeds Procrustes and PCA by 0.86 and 1.69 points in mean cross-dataset accuracy, respectively.
- The cross-modal alignment metric in Eq. 1 subtracts the mean cosine similarity over mismatched visual–text prototype pairs from the mean similarity over class-matched pairs. On DTD the scores are 0.394, 0.453, and 0.509 for original CLIP, visual-only adaptation, and CSA, respectively. These are post-hoc diagnostics using ground-truth labels, and CSA's diagnostic is measured in the joint space. They are neither online gate values nor evidence of causation (Figure 1, Section 3.1).
- In Table 3, CSA runs at 30.12 fps using 1.2 GB, versus 11.23 fps and 1.2 GB for BoostAdapter and 82.3 fps and 0.7 GB for original CLIP. CSA is faster than the adaptation methods listed under those test conditions, but not faster than unadapted CLIP.
- Appendix Table 7 gives additional evidence of transfer to point clouds: on ModelNet-C at corruption severity 2, mean accuracy across seven corruptions rises from 55.13% for PTA to 56.64% for CSA. On the hardest ScanObjectNN variant under Jitter, CSA's 24.28% trails Point-Cache at 25.05%; it does not win on every corruption.

## Highlights & Insights

- Pairing classes instead of individual images lets the unlabeled test stream borrow correspondences from an existing classifier. The alignment target is the structure across classes, not a description of each test image.
- The same canonical correlations are used twice: to weight individual joint-space directions and to set the weight of the entire correction branch. This separates which coordinates to trust from how much to use the branch at the current stage of the stream.
- In Appendix Table 11, CSA retains the original prediction rules of TDA, BCA, and PTA as the base. For example, PTA plus CSA reaches 72.21% mean cross-dataset accuracy and 66.18% mean OOD accuracy. This supports using the joint space as a residual branch rather than tying it to a particular cache implementation.

## Limitations & Future Work

- The authors only test discriminative vision-language models. There is no evidence that the same method directly transfers to generative tasks with large vision-language models, where a fixed class list may also be absent.
- Canonical correlations measure whether the two prototype sets used for fitting vary together; they do not independently verify the pseudo-labels. If a class is consistently assigned to the wrong cache with high confidence, fitting may reinforce the wrong correspondence. An independent cache window could help test gate reliability, along with evaluations of class imbalance and stream order.
- Updating at percentages of the test stream relies on knowing progress through that stream. For streams of unknown length or evolving domains, fixed-count and drift-triggered updates could be compared while measuring the latency spikes caused by recomputation.

## Related Work & Insights

- **vs TDA**: TDA's visual cache adds label evidence from similar test images to CLIP scores. CSA keeps that anchor but also aggregates cached features by class and pairs them with textual prototypes to estimate the joint space.
- **vs BCA**: Both can use augmented class descriptions. CSA's distinguishing change is not the quantity of descriptions, but the use of online visual statistics and fixed textual statistics to jointly determine the coordinates for classification correction.
- **vs TPT**: TPT optimizes prompts at test time, whereas CSA updates neither prompts nor encoders. CSA relies on cache state and periodic factorizations instead, trading gradient optimization for cross-sample statistics.

## Rating

- Novelty: 4/5. CCA is established, but pseudo-class pairing and a correlation-weighted residual address what visual-only adaptation leaves unresolved.
- Experimental Thoroughness: 4/5. The experiments cover two image backbones, point-cloud transfer, component ablations, and throughput, but offer limited tests of stream order and systematic pseudo-label errors.
- Writing Quality: 4/5. The method maps clearly to the ablations, though the printed predictive entropy expression in Section 3.2 lacks the conventional minus sign; the cache policy is best read using the prose description of high-confidence retention.
- Value: 4/5. The method offers frozen dual encoders with maintainable class prototypes a gradient-free adaptation mechanism that preserves the original prediction as an anchor.
