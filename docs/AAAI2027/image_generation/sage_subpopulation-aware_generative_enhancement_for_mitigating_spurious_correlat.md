---
title: >-
  [Paper Note] SAGE: Subpopulation-Aware Generative Enhancement for Mitigating Spurious Correlations
description: >-
  [AAAI 2027][Image Generation][Spurious Correlations] SAGE generates targeted training data and a balanced reweighting set to improve worst-group accuracy without group labels.
tags:
  - AAAI 2027
  - Image Generation
  - Spurious Correlations
  - Diffusion Models
  - Data Augmentation
content_hash: 75e69bc08f51c616
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/image_generation/sage_subpopulation-aware_generative_enhancement_for_mitigating_spurious_correlat/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/image_generation/sage_subpopulation-aware_generative_enhancement_for_mitigating_spurious_correlat/) for clean math rendering, diagrams, and cross-venue search.

# SAGE: Subpopulation-Aware Generative Enhancement for Mitigating Spurious Correlations

**Conference**: AAAI 2027 (acceptance self-reported by the authors, not independently verified)  
**arXiv**: [2609.01051](https://arxiv.org/abs/2609.01051)  
**Code**: [https://github.com/luoym-lym/SAGE](https://github.com/luoym-lym/SAGE)  
**Area**: Image Generation  
**Keywords**: Spurious correlations, latent subpopulations, diffusion models, data augmentation, worst-group accuracy  
**Web**: [https://en.papernotes.org/AAAI2027/image_generation/sage_subpopulation-aware_generative_enhancement_for_mitigating_spurious_correlat/](https://en.papernotes.org/AAAI2027/image_generation/sage_subpopulation-aware_generative_enhancement_for_mitigating_spurious_correlat/)  

## TL;DR

SAGE learns diffusion conditions from within-class visual clusters and uses one generator both to augment rare training appearances and to build a balanced last-layer reweighting set, reaching 89.5%, 85.7%, and 79.1% worst-group accuracy on three image classification benchmarks without training or validation group labels.

## Background & Motivation

In Waterbirds, most waterbirds appear against water and most landbirds against land. Empirical risk minimization (ERM) can get many of these common examples right and lower its average error even while frequently misclassifying waterbirds on land. The coverage gap is not simply a shortage of one class, but a shortage of particular appearances within each class. Resampling misclassified examples changes their training weight but cannot give the same bird a new pose or background.

Generative augmentation can add new images, but telling a generator to draw a waterbird is not the same as telling it to fill gaps in the appearances of waterbirds in the training data. Naming the background directly presupposes that the researcher already knows the spurious attribute. A similar assumption appears in Deep Feature Reweighting (DFR): even though it retrains only the last layer, conventional DFR typically needs data balanced using true group annotations.

**Core Idea**: Turn clusters in a pretrained visual feature space into learnable generation conditions, then use different sampling rules for full-model training and last-layer reweighting.

## Method

### Overall Architecture

SAGE uses real training images with class labels only. The first stage performs within-class semantic clustering, sub-label conditioned generator adaptation, and within-class sub-label merging; the second stage uses dual-path synthesis and classifier training, taking inverse-density samples for training augmentation and fixed quotas for the reweighting set. The diffusion model generates images only during training preparation; downstream inference runs only the final classifier and outputs a class prediction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Real images and classes"] --> B["Within-class semantic clustering"]
    B --> C["Sub-label conditioned<br/>generator adaptation"]
    C --> D["Within-class sub-label merging"]
    D --> E["Dual-path synthesis and classifier training<br/>Inverse-density augmentation → ERM<br/>Fixed quotas → last-layer DFR"]
    A -->|Retain all real images| E
    E --> F["Test image → class"]
```

### Key Designs

**1. Within-class semantic clustering: find different appearances among images of the same class**

A frozen CLIP ViT-B/32 encoder first maps training images into normalized vectors. SAGE applies affinity propagation (AP) independently to each known class, using negative squared Euclidean distance as similarity and not specifying a cluster count up front. AP exchanges responsibility and availability messages between examples to select exemplars, then assigns each example to a cluster. Clustering within classes reveals different appearances of a given class rather than merely rediscovering its label.

Waterbirds and MetaShift use exact AP; CelebA has 162,770 training images, making a full pairwise similarity matrix impractical. The paper selects a core set of 10,000 images per class by farthest point sampling, finds exemplars on that set, and assigns the remaining images to their nearest exemplar using exact Faiss search. Clusters only proxy for spurious attributes: a background may dominate the feature space, but pose and lighting can form clusters too. Group labels are used for post-hoc analysis and test grouping, not to construct the generation conditions.

**2. Sub-label conditioned generator adaptation: learn a sampleable appearance condition alongside the class name**

Each cluster receives a new sub-label token initialized from `photo`. The Stable Diffusion v1.5 prompt includes both a fixed class name and that token: the name anchors class semantics, while denoising training lets the token pick up visual variations shared by the cluster. The paper jointly optimizes LoRA parameters on U-Net attention projections and the new token embeddings, leaving the rest of the text encoder, base U-Net, and VAE frozen.

Training adds noise to VAE latents and predicts it under text conditioning; the cross-attention keys and values come from the prompt, while the queries come from image features. Generation starts from Gaussian noise, denoises iteratively with the adapted U-Net, and decodes with the VAE. Diffusion training uses token-balanced weighted sampling, which is distinct from inverse-density sampling for downstream augmentation (Appendix B.2). One shared generator can switch between clusters without fitting a separate model per cluster or naming each visual attribute in natural language.

**3. Within-class sub-label merging: prevent one appearance from receiving multiple quotas just because it split into smaller clusters**

After diffusion adaptation, SAGE compares learned token embeddings pairwise within each class using cosine similarity. Token pairs above the class mean similarity times a multiplier $\beta$ are connected and then merged transitively into disjoint groups (Eq. 4); the multipliers are 2.5, 4.0, and 4.0 across the three datasets. Merging changes the unit used to allocate quotas; it neither removes real images nor combines different classes into one condition.

Let $G_m$ be the merged group containing token $t_k$, $N(G_m)$ the sum of original sample counts across its clusters, and $|G_m|$ the number of tokens in the group. The training-augmentation sampling probability (Eq. 3) can be written as:

$$
P_{\mathrm{train}}(t_k)=\frac{1}{|G_m|}\frac{N(G_m)^{-1}}{\sum_{G'\in\mathcal G} N(G')^{-1}}.
$$

The rule assigns mass among merged groups across all classes in inverse proportion to their original sample counts, then splits it evenly among the tokens in each group. This prevents fragments of one appearance from each receiving the full inverse-density weight and lets rare groups in a smaller class receive more mass globally. Neither true group identity nor classifier error determines the weights.

**4. Dual-path synthesis and classifier training: expand training coverage, then change the readout weights**

Training augmentation samples generation conditions using merged-group inverse-density weights. It generates as many synthetic images as there are original training images, adds them to all real images, and trains the downstream classifier with standard ERM. The goal is to change the distribution of appearances seen during feature learning, so the procedure adds coverage without removing real data or changing the architecture or objective.

The reweighting set does not reuse the inverse-density distribution: it gives every merged group the same fixed image quota so small random draws cannot omit proxy groups. SAGE then freezes the ERM feature extractor and refits the final linear classifier from scratch. Balance here refers to merged groups, not necessarily true attributes, and the synthetic reweighting set is distinct from the original benchmark validation split. The two paths allow one generator to expand training coverage and adjust the decision boundary without retraining the backbone at the reweighting step.

### A Worked Example

The Waterbirds token $t_{150}$ in Fig. 2 comes from a cluster of only 25 training images and is associated with land backgrounds. Holding the waterbird class prompt fixed and switching to $t_{177}$ yields the water background shown in the figure. These selected qualitative examples do not guarantee that each generated image has the intended attribute. Training augmentation can raise the chance of sampling a low-count group, though its exact share depends on the count after merging. Reweighting uses the same generator with equal group quotas, and the refitted linear layer still predicts bird type rather than background or sub-label.

## Key Experimental Results

### Main Results

Table 1 uses ImageNet-pretrained ResNet-50; worst-group accuracy (WGA) is the minimum test accuracy across observed class–attribute groups. MetaShift test images all have shelf backgrounds unseen in training, so its WGA takes the minimum across the two cat and dog groups on that background. The paper reports mean ± standard deviation across three runs for SAGE and Base (ERM); literature baselines follow their own reporting conventions.

| Dataset | SAGE WGA (%) | Strongest group-label-free baseline WGA in Table 1 (%) | WGA gain (percentage points) | Average accuracy: SAGE / Base (ERM) (%) |
| --- | ---: | --- | ---: | --- |
| Waterbirds | 89.5 ± 0.1 | DISC 88.7 ± 0.4 | +0.8 | 93.5 / 90.8 |
| CelebA | 85.7 ± 0.3 | MaskTune 78.0 ± 1.2 | +7.7 | 90.1 / 95.5 |
| MetaShift | 79.1 ± 1.8 | DISC 73.5 ± 1.4 | +5.6 | 82.3 / 77.4 |

SAGE leads by 0.8, 7.7, and 5.6 percentage points in the group-label-free setting in Table 1, but does not lead under all supervision conditions. For example, DDB, which uses additional group information or validation resources in Table 2, reaches 93.0% on Waterbirds versus 89.5% for SAGE. The worst-group gain on CelebA also comes with a drop in average accuracy, so it should not be read as a simultaneous improvement for every group.

### Ablation Study

Table 3 uses ERM alone, without DFR, and compares generic and targeted augmentation at the same total data scale. Generic augmentation uses unadapted Stable Diffusion v1.5 with class-only prompts.

| Dataset | Real-only WGA (%) | Generic augmentation WGA (%) | SAGE targeted augmentation WGA (%) | Targeted augmentation vs. real only (percentage points) |
| --- | ---: | ---: | ---: | ---: |
| Waterbirds | 73.2 | 70.5 | 77.5 | +4.3 |
| CelebA | 44.6 | 44.1 | 49.8 | +5.2 |
| MetaShift | 64.2 | 65.6 | 70.3 | +6.1 |

Table 4 freezes a backbone trained on real data alone and compares reweighting sets in isolation. The table below reports the three synthetic quotas and the real balanced validation control under the same simplified DFR protocol; the quotas fixed beforehand for the main results are not the best values selected post hoc.

| Dataset | Real balanced validation WGA (%) | Synthetic group quota → WGA (%) | Fixed group quota for main results |
| --- | ---: | --- | ---: |
| Waterbirds | 89.7 | 8 → 84.1; 12 → 88.6; 16 → 85.9 | 16 |
| CelebA | 62.8 | 8 → 80.2; 12 → 82.6; 16 → 79.5 | 16 |
| MetaShift | 69.5 | 2 → 62.6; 4 → 68.5; 6 → 73.4 | 6 |

### Key Findings

- Generation conditions and sampling matter, not just whether images were synthesized. Appendix E.4 fixes the adapted generator and the synthetic volume on Waterbirds: inverse-density, uniform, and proportional sampling yield 77.5%, 76.1%, and 75.6% WGA, respectively. At one quarter of the original training set size, inverse-density sampling yields only 65.9%.
- Appendix E.3 fixes proxy groups and image counts; generated reweighting sets still outperform real training images sampled by group, at 85.9% vs. 80.8%, 79.5% vs. 69.0%, and 73.4% vs. 67.9% WGA. That supports the usefulness of synthetic data in this control, not superiority over all real-image balancing strategies.
- Appendix C recomputes clusters on the union of training and validation data for purity analysis: it takes the share of the dominant true attribute in each cluster and averages those shares weighted by cluster size. MetaShift purity is 72.49%, showing that high WGA is possible without perfect alignment to true attributes; one benchmark does not establish general tolerance to clustering errors.

## Highlights & Insights

- The same generation conditions serve two statistical goals: expanding training coverage asks where samples are missing, while refitting the last layer asks whether each proxy group can influence the boundary. Separate quotas are better targeted than reusing one synthetic set for both.
- Within-class sub-label merging corrects a counting problem in quota allocation. When sampling weights depend on cluster sizes, discovering the same appearance twice can change the training distribution even if the generator itself is unchanged.
- Separating feature training from last-layer fitting makes diagnosis more direct: swapping backbones while holding the reweighting set fixed, or vice versa, distinguishes representation coverage from readout weights.

## Limitations & Future Work

- Appendix E.5 notes the lack of per-image class-fidelity and perceptual-diversity measurements. The minority coverage in Appendix E.4 is estimated from source-cluster attribute shares and is not measured by re-annotating synthetic images.
- The text cache supports checking the caption and the authors' qualitative account of Fig. 2, but not independent pixel inspection. If the generator has not learned a rare appearance, changing its quota cannot guarantee the right new examples.
- Controlled sampling and volume studies focus on Waterbirds, and alternative encoders are compared only on cluster purity. Generator adaptation for CelebA alone costs about 128 GPU-hours (Appendix B.3). Matched-budget comparisons on other benchmarks and spot checks of class fidelity and actual attribute coverage would clarify when synthesis pays off.

## Related Work & Insights

- **vs DFR**: Conventional DFR refits the last layer with true-group-balanced data. SAGE keeps that operation but replaces the curated reweighting set with synthetic data balanced by proxy group, changing what supervision it requires.
- **vs ASPIRE**: ASPIRE identifies spurious cues from text descriptions and edits images. SAGE uses within-class visual clusters as unnamed diffusion conditions, avoiding explicit attribute discovery at the cost of not knowing in advance what visual factor a cluster represents.

## Rating

- Novelty: 4/5; using a shared sub-label conditioned generator for two quota rules is more targeted than simply adding synthetic data.
- Experimental Thoroughness: 4/5; the main comparisons and component ablations are informative, but generation fidelity and cross-benchmark sampling sensitivity remain unverified.
- Writing Quality: 4/5; the paper distinguishes real training data, benchmark validation data, and synthetic reweighting data, making the supervision boundary easy to track.
- Value: 4/5; it provides a testable augmentation and reweighting strategy for image classification without group annotations.
