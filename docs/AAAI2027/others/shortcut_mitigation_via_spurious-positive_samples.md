---
title: >-
  [Paper Note] Shortcut Mitigation via Spurious-Positive Samples
description: >-
  [AAAI2027][Others][Shortcut learning] SCORE uses a small set of inspected images to regularize shortcut-related activations and improve worst-group accuracy.
tags:
  - AAAI2027
  - Others
  - Shortcut learning
  - Image classification
  - Group robustness
content_hash: 347a3369603b3dd4
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/others/shortcut_mitigation_via_spurious-positive_samples/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/others/shortcut_mitigation_via_spurious-positive_samples/) for clean math rendering, diagrams, and cross-venue search.

# Shortcut Mitigation via Spurious-Positive Samples

**Conference**: AAAI2027 (acceptance reported by the authors only)  
**arXiv**: [2605.13340](https://arxiv.org/abs/2605.13340)  
**Area**: Others  
**Keywords**: shortcut learning, spurious correlations, image classification, layer-wise relevance propagation, group robustness  
**Web**: [https://en.papernotes.org/AAAI2027/others/shortcut_mitigation_via_spurious-positive_samples/](https://en.papernotes.org/AAAI2027/others/shortcut_mitigation_via_spurious-positive_samples/)  

## TL;DR

SCORE uses human inspection of high-confidence predictions to identify shortcuts, then regularizes an intermediate layer to reduce reliance on those cues, attaining the highest worst-group accuracy in Table 1 on three of four settings.

## Background & Motivation

An image classifier can get the label right without learning to recognize the object itself. On Waterbirds, for instance, if waterbirds almost always appear over water, recognizing the background alone can score well on the training set. When the background no longer tracks the bird type, errors can concentrate in rare class–background combinations without noticeably lowering overall accuracy.

GroupDRO uses group labels to determine which examples should be treated as a group. JTT uses the initial model's errors as a proxy for examples that contradict the bias. The former cannot upweight groups that are entirely absent from training, and the latter cannot get supervision from counterexamples it never sees. Instead of looking only at where the model is wrong, the authors examine its most confident predictions for evidence it should not be using.

**Core Idea**: Flag a small set of predictions that expose shortcuts, convert localized image evidence into intermediate-layer regularization weights, and use those weights on other images of the same class.

## Method

### Overall Architecture

Given a trained classifier and its training images, SCORE performs shortcut screening, constructs spurious contribution embeddings from masked and original images, and applies two-term regularized fine-tuning to the entire network. Training uses the original class labels and a small set of human selections. At inference time, the tuned classifier maps the original image to a class prediction without heatmaps, human screening, or group labels.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Baseline and training images"] --> B["Shortcut Screening"]
    B --> C["Spurious Contribution Embeddings"]
    C --> D["Two-Term Regularized Fine-Tuning"]
    D -->|Tuned model| E["Inference: image to class"]
```

### Key Designs

**1. Shortcut Screening: look for the wrong evidence in the most confident predictions**

SCORE sorts training images by the prediction score for the target class and inspects the highest-ranked ones, not just model errors. Layer-wise relevance propagation (LRP) redistributes relevance backward from that class output to the input pixels. The paper uses signed $\epsilon$-LRP to show reviewers which regions support the prediction. A high score is a screening criterion, not proof of shortcut use.

Reviewers inspect the heatmaps and masked images, identify examples that highlight task-irrelevant evidence, and retain each original image with its LRP-masked counterpart. The paper calls these spurious-positive samples: “positive” means shortcut reliance was identified, not that the image has a positive class label or that the prediction is a false positive. A class with no clear shortcut need not contribute any selected samples.

**2. Spurious Contribution Embeddings: map localized evidence to an intermediate layer**

At the same network layer, the original image gives the actual activations, while the masked image gives shortcut relevance for the target class. SCORE uses positive relevance from the masked image that supports the target class to weight the intermediate-layer activations of the original image element-wise.

$$
z_i^l = f^l(x_i) \odot \operatorname{ReLU}(r_i^l)
$$

Here $f^l(x_i)$ is the activation of the original image at layer $l$, and $r_i^l$ is obtained by propagating relevance from the target-class output back to that layer using the corresponding masked image. Retaining only positive relevance targets units that raise the target-class score via shortcut features, rather than also suppressing evidence against the class.

For unselected images of the same class, SCORE averages the signed relevance of the selected examples before applying ReLU and substitutes the resulting weights for the per-sample relevance. This avoids collecting a mask for every image, but assumes that the class shares an intermediate-layer shortcut relevance pattern that is not heavily mixed with core evidence.

**3. Two-Term Regularized Fine-Tuning: separate direct supervision from same-class transfer**

The first term penalizes spurious contribution embeddings for selected samples. The second penalizes embeddings of the other same-class samples using the average pattern. Both use the $\ell_1$ norm. The first term uses each image's masked evidence to decide which activations to suppress; the second extends the constraint to samples with only class labels, so the change is not limited to the inspected examples.

These terms suppress weighted contributions rather than pruning a set of neurons. If a unit responds to both object appearance and background, the weighting only approximately separates the two. Jointly optimizing class cross-entropy and regularization is meant to preserve classification ability, but does not guarantee that core signals will be preserved.

### A Worked Example

On ISIC, the authors inspected the top 100 scoring samples for each class. For some benign predictions, heatmaps highlighted color patches rather than lesions; the authors selected 40 samples with clear shortcut evidence for supervision. They did not identify a comparably clear shortcut for the malignant class, so there was no need to build a relevance template for that class.

For a selected benign sample, SCORE derives intermediate-layer relevance for the benign output from the masked image and uses positive relevance to weight the original activations. For an unselected benign image, it uses average relevance for the benign class. Both images still receive class supervision; what differs is whether the regularization weight comes from the image's own mask or the average across selected examples.

### Loss & Training

The objective is class cross-entropy on the original images plus the sum of the two regularization terms weighted by $\alpha$. For the main experiments, additional samples from training form a class-balanced fine-tuning set with the selected examples. The balance is over classes, not groups defined by class and spurious attribute, so there is no need to fill missing groups.

The main setting uses ResNet50, regularizes the penultimate layer, fine-tunes on 1,000 samples for 20 epochs, and reports results with $\alpha = 0.05$. A separate variant, SCORE-V, uses a group-balanced held-out validation set. Its additional data requirement does not apply to the main method.

## Key Experimental Results

### Main Results

Table 1 reports test results averaged over five runs. WGA is the minimum accuracy over test groups; AVG is accuracy over the entire test set. Both are percentages. The comparison retains SCORE's AVG and the WGA for SCORE, the original ResNet50, and the strongest non-SCORE method in Table 1 for each setting.

| Dataset | SCORE AVG | SCORE WGA | ResNet50 WGA | Best Non-SCORE WGA |
|---|---:|---:|---:|---|
| Waterbirds-95 | 89.8 ± 1.7 | 85.9 ± 0.7 | 75.3 ± 0.6 | GroupDRO: 89.9 ± 0.6 |
| Waterbirds-100 | 80.8 ± 1.2 | 75.3 ± 0.5 | 36.5 ± 4.3 | PruSC: 67.1 ± 0.4 |
| ISIC | 82.6 ± 1.7 | 79.9 ± 2.5 | 34.4 ± 0.8 | PruSC: 75.1 ± 1.7 |
| Knee | 79.6 ± 2.0 | 68.7 ± 1.1 | 35.3 ± 1.2 | PruSC: 67.0 ± 0.8 |

On Waterbirds-100 and ISIC, where training groups are missing, SCORE raises WGA from 36.5% and 34.4% to 75.3% and 79.9%, respectively. Bird type and background are perfectly coupled in Waterbirds-100 training, while ISIC training has no malignant examples with color patches. The use of test groups to compute WGA does not mean SCORE receives group labels during training.

### Ablation Study

This comparison corresponds to Table 4 and reports WGA (%). The unregularized row uses a class-balanced training subset; the two regularized rows use SCORE's fine-tuning set, so those two rows are better suited to isolating the gain from the average-relevance term.

| Config | Per-Sample Penalty | Same-Class Average Penalty | ISIC | Waterbirds-100 |
|---|---:|---:|---:|---:|
| Class-balanced fine-tuning | No | No | 48.3 | 49.9 |
| Regularize selected samples only | Yes | No | 78.9 | 61.2 |
| Use both terms | Yes | Yes | 81.6 | 76.7 |

### Key Findings

- Relative to regularizing only the selected samples, extending the penalty to unselected samples adds 2.7 and 15.5 percentage points on ISIC and Waterbirds-100, respectively. Waterbirds-100 reaches 76.7% in this ablation and in the LRP-mask row of Table 5, but 75.3% in the main table. The paper does not clearly explain the difference, so these values should remain separate.
- In Table 3, increasing the number of selected samples from 50 to 200 raises Knee WGA from 68.0% to 77.3%, whereas ISIC goes from 81.2% to 81.0%. Reviewing more samples does not guarantee continued improvement on every dataset.
- Figures 1 and 5 show that both the high-scoring examples and local attributions highlight color patches less often on ISIC. This supports reduced reliance on the known shortcut, but attribution visualizations alone do not establish a causal mechanism.

## Highlights & Insights

- Starting with the most confident predictions instead of errors can expose shortcuts that almost always produce the “right” training label. The score and heatmap answer different questions: how confident the model is, and what evidence it uses.
- A small amount of supervision pinpoints the target pattern rather than estimating group frequencies. Same-class average relevance extends human screening to more images while retaining per-sample evidence as a direct constraint.
- Reading WGA and AVG together clarifies what improves. On ISIC, for instance, the worst group improves substantially, but SCORE's AVG is lower than the unmitigated ResNet50's 86.2%.

## Limitations & Future Work

- The method depends on human judgment of irrelevant cues in heatmaps. Screening high-confidence examples can miss shortcuts found only in low-confidence predictions or small subgroups; mixed samples that also highlight core evidence may cause the penalty to suppress useful signals.
- A class-average weight can obscure multiple shortcuts within one class. Clustering relevance patterns and reviewing the resulting templates could test whether separating them reduces suppression of core features.
- Some test data include deliberately constructed correlations, including the marker in Knee and the samples used to fill the missing ISIC group. The gains do not establish robustness to real changes in data acquisition. The Appendix F ViT extension lists only three settings in Table 11, so it does not confirm the main text's claim about all datasets.

## Related Work & Insights

- **vs GroupDRO**: GroupDRO optimizes group losses and requires training group labels. SCORE intervenes on identified internal shortcut contributions instead. Waterbirds-95 shows that SCORE does not always win when group annotations are available.
- **vs DFR**: DFR retrains the final layer to change the readout of existing features. SCORE tunes the whole network, allowing features under-learned during training to enter the representation. The distinction matters in settings such as Knee, where the shortcut is particularly strong.
- **vs CDEP**: CDEP applies an explanation penalty over predefined regions. SCORE locates shortcuts from a small set of heatmap examples and then constrains intermediate-layer contributions. This reduces the need for per-image region annotation but still depends on selection quality.

## Rating

- Novelty: 4/5. Converts a small number of heatmap reviews into intermediate-layer weights that transfer to other samples.
- Experimental Thoroughness: 4/5. Includes missing-group tests and regularizer ablations, but some numerical differences across tables are unexplained.
- Writing Quality: 4/5. The method is clear; some cross-table comparisons and appendix references are ambiguous.
- Value: 4/5. Offers an inspectable mitigation method for image classifiers without complete group labels.
