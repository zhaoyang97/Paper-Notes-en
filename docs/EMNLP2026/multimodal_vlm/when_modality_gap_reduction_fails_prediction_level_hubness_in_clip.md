---
title: >-
  [Paper Note] When Modality Gap Reduction Fails: Prediction-Level Hubness in CLIP
description: >-
  [EMNLP 2026][Multimodal VLM][Modality Gap] This paper reveals why reducing the average image–text modality gap in CLIP often fails to improve zero-shot accuracy: geometric displacement introduces asymmetric class-wise score shifts, inducing "prediction-level hubness" in the output space where predictions collapse onto a small subset of erroneous class prototypes.
tags:
  - "EMNLP 2026"
  - "Multimodal VLM"
  - "Modality Gap"
  - "CLIP"
  - "Prediction-Level Hubness"
  - "Zero-Shot Classification"
  - "Decision Boundaries"
content_hash: d1f6a8a466c79b8e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/multimodal_vlm/when_modality_gap_reduction_fails_prediction_level_hubness_in_clip/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/multimodal_vlm/when_modality_gap_reduction_fails_prediction_level_hubness_in_clip/) for clean math rendering, diagrams, and cross-venue search.

# When Modality Gap Reduction Fails: Prediction-Level Hubness in CLIP

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1002/)  
**Area**: Multimodal VLM  
**Keywords**: Modality Gap, CLIP, Prediction-Level Hubness, Zero-Shot Classification, Decision Boundaries  
**Web**: [https://en.papernotes.org/EMNLP2026/multimodal_vlm/when_modality_gap_reduction_fails_prediction_level_hubness_in_clip/](https://en.papernotes.org/EMNLP2026/multimodal_vlm/when_modality_gap_reduction_fails_prediction_level_hubness_in_clip/)  

## TL;DR
This paper reveals why reducing the average image–text modality gap in CLIP often fails to improve zero-shot accuracy: geometric displacement introduces asymmetric class-wise score shifts, inducing "prediction-level hubness" in the output space where predictions collapse onto a small subset of erroneous class prototypes.

## Background & Motivation
Contrastive Language–Image Pre-training (CLIP) maps visual and textual inputs into a shared embedding space, underpinning state-of-the-art cross-modal alignment and zero-shot transfer across vision-language domains. Nevertheless, CLIP representation spaces are known to exhibit a prominent "modality gap," where image and text representations segregate into separate modality-specific geometric clusters. Intuitively, the research community has widely assumed that this separation reflects suboptimal cross-modal alignment, sparking various strategies—ranging from post-hoc geometric translation along an estimated gap vector (Linear correction) to dedicated fine-tuning (e.g., CLIPRefine) and pre-training objectives (e.g., AlignCLIP)—to eliminate the gap under the expectation that pulling the two modalities closer will directly enhance downstream performance.

However, monotonically reducing the average modality gap does not reliably translate into downstream zero-shot accuracy gains. Across extensive benchmarks, shifting image and text representations closer steadily minimizes the squared Euclidean distance between modality centroids, yet classification accuracy frequently plateaus and then deteriorates catastrophically. This stark divergence indicates that evaluating cross-modal representation solely via aggregate centroid displacement ignores the micro-level geometric mechanics governing downstream discrete decisions.

In zero-shot image classification, accuracy depends strictly on class-wise decision margins between an input image and competing class-text prototypes, rather than the global center-of-mass alignment between modalities. **The core idea of this paper is that modality gap reduction induces an output-space failure mode termed "prediction-level hubness": geometric gap correction introduces non-uniform score shifts across classes, causing decision boundaries to warp and predictions to collapse onto a handful of high-bias class prototypes.**

## Method

### Overall Architecture
In standard CLIP zero-shot image classification, an input image $x_i$ is classified by calculating its cosine similarity with candidate text prototypes $t_c$ and taking the $\arg\max$ label. The modality gap is conventionally characterized by the mean gap vector $g$ separating image and text centroids. Linear correction shifts image and text embeddings in opposite directions along $g$ with correction strength $\alpha$ ($x_i - \alpha g$ and $t_c + \alpha g$).

Taking Linear correction as an analytically tractable testbed, the paper derives the exact algebraic impact of gap translation on zero-shot similarity scores, characterizes the emergence of prediction-level hubness in output label distributions, and evaluates a score-space bias intervention to establish causality.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Image Representation x_i & Text Prototypes t_c"] --> B["Modality Gap Estimation & Linear Correction<br/>Compute mean gap vector g, apply opposing shift by strength α"]
    B --> C["Class-Wise Asymmetric Bias Derivation<br/>Expand inner product to isolate class-dependent term b_c = -⟨g, t_c⟩"]
    C --> D["Margin Distortion & Prediction-Level Hubness<br/>Score bias causes wrong classes to dominate, concentrating predictions"]
    D --> E["Score-Space Bias Subtraction Intervention<br/>Subtract λαb_c from logits to verify causal recovery of accuracy"]
```

### Key Designs

**1. Class-Wise Gap-Induced Bias Derivation: Explaining Decision Boundary Distortion**

Given normalized image embeddings $x_i$ and text prototypes $t_j$, the modality gap vector is defined as $g = \frac{1}{N}\sum_{i=1}^N x_i - \frac{1}{N}\sum_{j=1}^N t_j$, with average gap magnitude $\text{MG} = \|g\|_2^2$. Under Linear correction with strength $\alpha$, the shifted vectors are $x_i^{(\alpha)} = x_i - \alpha g$ and $t_c^{(\alpha)} = t_c + \alpha g$. Expanding their unnormalized inner-product score yields:
$$s_{i,c}^{(\alpha)} = \langle x_i - \alpha g, t_c + \alpha g \rangle = \langle x_i, t_c \rangle + \alpha \langle x_i, g \rangle - \alpha \langle g, t_c \rangle - \alpha^2 \|g\|_2^2$$
For a given image $i$, the terms $\alpha \langle x_i, g \rangle$ and $\alpha^2 \|g\|_2^2$ are strictly identical across all candidate classes $c$. The only term that varies across classes is $-\alpha \langle g, t_c \rangle$. Therefore, shifting embeddings along the modality gap vector directly injects an explicit class-dependent score bias:
$$b_c = -\langle g, t_c \rangle$$
When competing class $c$ relative to ground-truth $y_i$ satisfies $\delta_{i,c} - \delta_{i,y_i} > \Delta_{i,y_i,c}^{(0)}$, previously correct classifications flip to class $c$. Classes whose prototypes align negatively with $g$ receive a systematic score boost, causing predictions to disproportionately migrate toward them.

**2. Quantifying Prediction-Level Hubness: Output-Space Concentration via Predicted-Class Gini**

In high-dimensional representation learning, hubness traditionally describes an intrinsic distortion where a tiny fraction of data points dominate the nearest-neighbor lists of many queries. This work extends the concept from continuous embedding geometry to discrete output label distributions, formally defining "prediction-level hubness" as the phenomenon where specific class labels absorb a disproportionate share of final predictions after gap correction.

To quantify this concentration, the authors define the predicted-class count vector $m^{(k)} = (m_1^{(k)}, \dots, m_C^{(k)})$, where $m_c^{(k)} = \sum_{i=1}^N \mathbf{1}[\hat{y}_i^{(k)} = c]$, and evaluate the Predicted-Class Gini coefficient $G^{(k)}$:
$$G^{(k)} = \frac{2 \sum_{r=1}^C r m_{(r)}^{(k)}}{C \sum_{r=1}^C m_{(r)}^{(k)}} - \frac{C + 1}{C}$$
where $m_{(1)}^{(k)} \le \dots \le m_{(C)}^{(k)}$ are sorted counts. A higher Predicted-Class Gini denotes severe prediction concentration into hubs. Complementarily, normalized prediction entropy $H_{\text{norm}}^{(k)} = -\frac{\sum p_c \log p_c}{\log C}$ tracks prediction diversity across classes.

**3. Transition-Level Destination Analysis & Score-Space Intervention: Causal Verification**

To demonstrate that gap-induced bias $b_c$ directly drives the formation of prediction hubs rather than serving as a mere correlation, the methodology incorporates transition-level tracking and score-space interventions. Prediction transitions are decomposed into wrong-to-correct ($W \to C$) and correct-to-wrong ($C \to W$), assessing whether harmful transitions cluster into specific destination classes.

Furthermore, under excessive correction ($\alpha = 0.5$), the authors implement a score-space bias subtraction intervention:
$$s'_{i,c} = s_{i,c}^{(\alpha)} - \lambda \alpha b_c$$
By setting intervention parameter $\lambda = 1$, the first-order class bias $\alpha b_c$ is analytically canceled. Testing whether this subtraction relieves prediction concentration and restores zero-shot accuracy serves as an interventional verification that the gap vector's alignment with prototypes is indeed the mechanism driving the failure mode.

### A Worked Example
Consider zero-shot evaluation on CIFAR-100 under excessive Linear correction ($\alpha = 0.5$):
1. **Baseline model ($\alpha = 0$)**: The 100 classes exhibit a well-balanced prediction spread, with Predicted-Class Gini at 0.27 and zero-shot accuracy at 62.3%.
2. **Applying Linear correction ($\alpha = 0.5$)**: The average modality gap shrinks monotonically toward near-zero. However, text prototypes whose orientations yield large positive $b_c = -\langle g, t_c \rangle$ experience a massive score boost.
3. **Margin flipping and hub emergence**: For thousands of images whose ground truth has moderate or low $b_{y_i}$, the condition $\delta_{i,c} - \delta_{i,y_i} > \Delta_{i,y_i,c}^{(0)}$ is triggered by a handful of high-$b_c$ classes. Erroneous transitions spike, with predictions collapsing onto these destination hubs. Predicted-Class Gini jumps from 0.27 to 0.56, while accuracy drops to 48.3%.
4. **Bias subtraction intervention ($\lambda = 1$)**: Subtracting $\alpha b_c$ from the logits neutralizes the asymmetric advantage, reducing Predicted-Class Gini and recovering the lost accuracy back toward baseline levels.

## Key Experimental Results

### Main Results
The authors evaluate CLIP ViT-B/32 across 10 standard zero-shot image classification benchmarks under Linear correction and the learned correction profile CLIPRefine.

Under Linear over-correction ($\alpha = 0.5$), Table 1 demonstrates that class-wise gap bias $b_c$ strongly correlates with total class predictions $m_c$, prediction count increases $\Delta m_c$, and received correct-to-wrong transitions $e_c$:

| Dataset | Correlation with Count $\rho_m$ | Correlation with Delta $\rho_{\Delta m}$ | Correlation with Errors Absorbed $\rho_e$ |
|---|---|---|---|
| Caltech101 | 0.821 | 0.824 | 0.792 |
| CIFAR-10 | 0.891 | 0.903 | 0.819 |
| CIFAR-100 | 0.869 | 0.863 | 0.833 |
| DTD | 0.586 | 0.918 | 0.770 |
| EuroSAT | 0.612 | 0.976 | 0.796 |
| FGVC-Aircraft | 0.570 | 0.531 | 0.585 |
| Flowers102 | 0.747 | 0.616 | 0.802 |
| Food-101 | 0.747 | 0.817 | 0.842 |
| ImageNet-1K | 0.835 | 0.812 | 0.748 |
| Oxford Pets | 0.749 | 0.783 | 0.793 |
| **Mean** | **0.743** | **0.804** | **0.778** |

Across all datasets, $b_c$ exhibits strong positive correlations ($\rho > 0.74$ on average), proving that prediction hubs are systematically governed by the orientation of $g$.

Table 2 verifies the within-dataset Spearman correlation between classification accuracy and Predicted-Class Gini across correction steps:

| Method | Cal101 | C10 | C100 | DTD | Euro | Aircraft | Flw102 | Food | IN | Pets | Avg. | Exp. Direction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Linear** | -0.819 | -0.998 | -0.997 | -0.996 | -0.725 | -0.766 | -0.934 | -0.995 | -1.000 | -0.993 | **-0.922** | 10/10 |
| **CLIPRefine** | +0.799* | -0.923 | -0.913 | -0.268 | -0.630 | -0.431 | -0.122 | -0.900 | -0.711 | -0.750 | **-0.485** | 9/10 |

*Note: Caltech101 features an intrinsically skewed ground-truth label distribution (Label Gini = 0.402). When normalized by ground-truth class frequencies, the correlation correctly flips to -0.979.

### Ablation Study / In-Depth Analysis

**1. Destination Concentration of Changed Predictions**
Analyzing the destination distributions of changed classifications confirms that degradation is mediated by hub collapse:

| Setting | Transition Type | Transition Count | Top-1 Destination Share | Top-5 Destination Share |
|---|---|---|---|---|
| Linear-best | Correct $\to$ Wrong ($C \to W$) | 1,556 | 0.116 | 0.391 |
| Linear-best | Wrong $\to$ Correct ($W \to C$) | 3,487 | 0.187 | 0.396 |
| Linear-worst ($\alpha = 0.5$) | Correct $\to$ Wrong ($C \to W$) | 33,804 | 0.294 | 0.672 |
| Linear-worst ($\alpha = 0.5$) | Wrong $\to$ Correct ($W \to C$) | 5,238 | 0.272 | 0.585 |
| CLIPRefine-best | Correct $\to$ Wrong ($C \to W$) | 3,547 | 0.156 | 0.460 |
| CLIPRefine-best | Wrong $\to$ Correct ($W \to C$) | 6,430 | 0.201 | 0.475 |
| CLIPRefine-worst | Correct $\to$ Wrong ($C \to W$) | 1,630 | 0.145 | 0.388 |
| CLIPRefine-worst | Wrong $\to$ Correct ($W \to C$) | 1,294 | 0.121 | 0.360 |

Under Linear-worst, harmful transitions escalate to 33,804, with the top 5 destination classes absorbing a striking 67.2% of all misdirected samples. In contrast, CLIPRefine keeps harmful transitions well-dispersed (Top-5 share is 38.8%).

**2. Modality-Wise Centering Diagnostic Ablation**
Subtracting modality-specific means after Linear correction eliminates the gap direction entirely. As a result, the accuracy range across $\alpha \in [-0.5, 0.5]$ collapses from 18.5 percentage points down to 0.2 points, and the Gini variation drops from 0.30 to 0.004, corroborating that performance sensitivity to $\alpha$ is completely governed by the gap direction vector $g$.

**3. Model Scaling Across Backbones**
Sweeping Linear correction on ViT-B/16 and ViT-L/14 confirms that scaling the backbone does not eliminate the failure mode. On ViT-L/14, the average correlation between accuracy and Predicted-Class Gini remains at -0.920 (matching -0.922 on ViT-B/32), and over-correction inflicts an average accuracy drop of 10.5 points (dropping 22.0 points on ImageNet-1K).

### Key Findings
- **Alignment vs. Margin Decoupling**: Average Euclidean distance between modality centroids is decoupled from class-wise decision boundaries. Optimizing the former can distort the latter.
- **Hubness Shift to Decision Space**: Rather than merely affecting high-dimensional geometric retrieval in continuous space, gap reduction drives discrete output predictions into a small set of attractor classes.
- **Local Scaling (CSLS) Mitigates but Retains Trend**: Scoring with Cross-domain Similarity Local Scaling (CSLS) reduces the over-correction penalty from 15.1 points to 7.4 points, but the negative correlation between Gini and accuracy persists across all 10 datasets.

## Highlights & Insights
- **Closed-Form Bias Decomposition**: Expanding the inner product neatly extracts the class-wise bias term $b_c = -\langle g, t_c \rangle$, explaining with minimal math how global displacement distorts local margins.
- **Output-Space Failure Diagnostic**: Shifting focus from representation-level kNN hubness to prediction-level Gini provides an actionable, label-scale-invariant metric for diagnosing alignment failures.
- **Joint Uniformity as a Geometric Correlate**: Joint image–text uniformity closely tracks accuracy and Gini under Linear correction (improving up to $\alpha \approx 0.10$ and deteriorating past the peak), offering a candidate geometric indicator for healthy cross-modal alignment.

## Limitations & Future Work
- **Closed-Set Classification Scope**: The theoretical derivation and Gini formulation rely on a fixed candidate set of text prototypes competing for an argmax. Applying this framework to open-ended generation, dense retrieval, or captioning requires reformulating the concentration metrics.
- **Intervention as Diagnostic, Not Practical Defense**: The score subtraction $s' = s - \lambda \alpha b_c$ and embedding centering serve primarily as hypothesis tests; they alter baseline performance in dataset-dependent manners rather than providing a plug-and-play enhancement.
- **Lack of Closed-Form Solutions for Learned Alignment**: While CLIPRefine avoids hubness, the exact optimization constraints that prevent learned models from developing prediction hubs remain an open question.

## Related Work & Insights
- **vs Liang et al. (Mind the Gap, 2022)**: Liang et al. identified the modality gap and introduced Linear correction; this paper directly pinpoints the failure mode of Linear correction in zero-shot classification, explaining why minimizing the gap vector hurts accuracy.
- **vs Radovanović et al. (2010) & Dinu et al. (2015)**: Prior literature studied nearest-neighbor hubness in embedding space; this work bridges representation geometry and downstream discrete predictions by introducing prediction-level hubness.
- **vs Yamaguchi et al. (CLIPRefine, 2025) & Eslami et al. (AlignCLIP, 2025)**: While learned fine-tuning better preserves joint uniformity, this paper introduces Predicted-Class Gini as an essential diagnostic constraint to monitor potential prediction collapse during alignment training.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Offers a fresh, rigorous decision-margin perspective on the long-standing mystery of why modality gap reduction fails.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across 10 datasets, 3 backbones, 3 alignment paradigms, transition distributions, and score interventions.
- Writing Quality: ⭐⭐⭐⭐⭐ Mathematically clear, analytically compelling, and effectively structured with intuitive examples and visualizations.
- Value: ⭐⭐⭐⭐⭐ Provides a vital reality check and new diagnostic metrics for the multimodal representation alignment literature.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[EMNLP 2026\] When Modality Gap Reduction Fails: Prediction-Level Misalignment in Vision-Language Models](when_modality_gap_reduction_fails_prediction_level_misalignment_in_vision_.md)
- [\[CVPR 2026\] Is the Modality Gap a Bug or a Feature? A Robustness Perspective](../../CVPR2026/multimodal_vlm/is_the_modality_gap_a_bug_or_a_feature_a_robustness_perspective.md)
- [\[ICLR 2026\] Closing the Modality Gap Aligns Group-Wise Semantics](../../ICLR2026/multimodal_vlm/closing_the_modality_gap_aligns_group-wise_semantics.md)
- [\[EMNLP 2026\] Intrinsic Temporal Adaptation of CLIP for Partially Relevant Video Retrieval](intrinsic_temporal_adaptation_of_clip_for_partially_relevant_1511.md)

</div>

<!-- RELATED:END -->
