---
title: >-
  [Paper Note] Rethinking Representation Geometry in Supervised Contrastive Learning under Long-Tailed Data
description: >-
  [ICLR 2027][Self-Supervised Learning][Contrastive Learning] Proves SCL and BCL fail to achieve regular simplex optimality under long-tailed data and introduces structural balancing (FBCL) to guarantee a regular simplex optimum and improve long-tailed recognition and transfer.
tags:
  - ICLR 2027
  - Self-Supervised Learning
  - Supervised Contrastive Learning
  - Long-Tailed Recognition
  - Representation Geometry
date: 2026-12-19
content_hash: cbdfc111c51e5f31
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/self_supervised/rethinking_representation_geometry_in_supervised_contrastive_learning_under_long/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/self_supervised/rethinking_representation_geometry_in_supervised_contrastive_learning_under_long/) for clean math rendering, diagrams, and cross-venue search.

# Rethinking Representation Geometry in Supervised Contrastive Learning under Long-Tailed Data

**Conference**: ICLR 2027  
**arXiv**: [2610.32039](https://arxiv.org/abs/2610.32039)  
**OpenReview**: [https://openreview.net/forum?id=1gOKz5MrW4](https://openreview.net/forum?id=1gOKz5MrW4)  
**Area**: Self-Supervised Learning  
**Keywords**: supervised contrastive learning, long-tailed recognition, representation geometry, regular simplex, structural balancing  
**Web**: [https://en.papernotes.org/ICLR2027/self_supervised/rethinking_representation_geometry_in_supervised_contrastive_learning_under_long/](https://en.papernotes.org/ICLR2027/self_supervised/rethinking_representation_geometry_in_supervised_contrastive_learning_under_long/)  

## TL;DR
This paper develops a theoretical framework for analyzing representation geometry in supervised contrastive learning under long-tailed distributions, proves that neither SCL nor BCL attains a regular simplex at its global minimum, and introduces structural balancing and Fully Balanced Contrastive Learning (FBCL), which provably restores regular simplex optimality and consistently improves long-tailed recognition and transfer learning.

## Background & Motivation
Real-world visual data typically follow long-tailed distributions, where a handful of head classes dominate the sample count while numerous tail classes contain very few examples. Supervised contrastive learning (SCL) and its long-tailed variants—such as PaCo, KCL, TSC, and Balanced Contrastive Learning (BCL)—have emerged as leading approaches for learning discriminative representations under class imbalance. Under balanced data, prior geometric analyses established that supervised contrastive losses are minimized when features collapse to class centers forming a regular simplex on the unit hypersphere, maximizing inter-class separation and the Fisher discriminant ratio. Notably, BCL was previously believed to preserve this regular simplex optimality even under long-tailed distributions.

Through both empirical visualization and rigorous analysis, this paper overturns that assumption: on a 3-class ImageNet subset with a 1000:10:1 imbalance ratio, both SCL and BCL learn skewed class-center angles that deviate noticeably from a regular simplex. The core tension lies in where balancing is applied. Existing methods balance class contributions only *inside* each individual anchor's loss—SCL normalizes over positives, and BCL additionally averages negatives per class in the denominator—yet when anchor-wise losses are aggregated into the overall objective, they are still averaged uniformly over samples. Consequently, every class remains implicitly weighted by its sample cardinality $B_y$, reintroducing class-frequency bias into both the inter-class geometry and intra-class variance contraction.

To resolve this blind spot, the authors first establish a general class-level lower-bound criterion to test whether any supervised contrastive objective admits a regular simplex as a global minimizer, and then extend balancing from inside each anchor loss to the aggregation across anchors. **Core idea: introduce Structural Balancing, which averages anchor-wise losses within each class before averaging equally across all classes, yielding Fully Balanced Contrastive Learning (FBCL) whose class-level lower bound eliminates all dependence on class cardinality and provably attains its unique global minimum at a regular simplex.**

## Method

### Overall Architecture
The method connects theoretical geometric diagnosis with a simple objective reformulation. Starting from a feature-level contrastive loss over a long-tailed mini-batch, the framework derives a class-level lower bound expressed purely over class centers and tests regular simplex optimality via a first-order symmetry condition, revealing why SCL and BCL fail. It then applies Structural Balancing to the outer aggregation of anchor losses to obtain the Fully Balanced Contrastive Learning (FBCL) objective, whose lower bound is free of class-cardinality terms and minimized uniquely by a regular simplex. An alignment-uniformity decomposition further shows that Structural Balancing equalizes the intra-class variance penalty across head and tail classes. For practical large-scale training, FBCL is integrated into a dual-branch architecture with a logit-adjusted cross-entropy head and class-complement prototypes.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long-Tailed Mini-Batch<br/>(Class Counts B1 >> BK)"] --> B["Class-Level Lower Bound & Simplex Criterion<br/>Exposes Remaining By Dependence in SCL/BCL"]
    B --> C["Structural Balancing & FBCL Loss<br/>Inner 1/By Mean + Outer 1/K Class Mean"]
    C --> D["Alignment Decomposition & Variance Balancing<br/>Variance Weight Shifts from By/B to ~1/K"]
    D --> E["Dual-Branch Training with Class-Complement<br/>L_LC + L_FBCL Yields Balanced Representations"]
```

### Key Designs

**1. Class-Level Lower Bound & Simplex Criterion: testing whether a contrastive loss induces a regular simplex under imbalance**

Directly characterizing the global minimizers of a feature-level loss $\mathcal{L}(Z; Y, \mathcal{B})$ over $B$ unit-norm embeddings is intractable under arbitrary class cardinalities. The authors reduce the problem to the $K$-point class-center space by deriving a class-level lower bound $\mathcal{LB}(\bar{Z}; K)$ via convexity and Jensen's inequality, where equality holds if and only if class collapse occurs (every sample feature equals its class mean $\bar{z}_y$). Lemma 1 proves that if a center configuration fails to minimize the lower bound, the corresponding collapsed feature configuration cannot be a global minimizer of the original feature-level loss.

Lemma 2 writes the class-level lower bound of general supervised contrastive losses in a unified log-sum form parameterized by coefficients $(\beta, a_y, b_y, c_y)$, and derives a necessary first-order condition for the regular simplex $\bar{Z}^*$ (with pairwise inner product $d = -1/(K-1)$) to be a minimizer:

$$\frac{a_y c_k}{b_y + e^{d-1}\sum_{m\neq y} c_m} + \frac{a_k c_y}{b_k + e^{d-1}\sum_{m\neq k} c_m} = \text{Constant}, \quad \forall k \neq y$$

Applying this criterion to SCL and BCL (Theorems 1 and 2) reveals why both fail: SCL retains cardinality dependence in all three terms ($a_y = B_y$, $b_y = B_y - 1$, $c_m = B_m$), while BCL removes it inside the logarithm ($b_y = 1$, $c_m = 1$) yet still carries the outer aggregation weight $a_y = B_y$. Whenever class counts are unequal, the left-hand side varies with $k$, proving that a regular simplex is not a global minimizer of either SCL or BCL.

**2. Structural Balancing & FBCL Loss: removing class-cardinality dependence from anchor aggregation**

Rewriting the overall BCL objective by grouping anchors by class exposes the hidden bias: $\mathcal{L}_{\mathrm{BCL}} = \sum_{y\in[K]} \frac{B_y}{B}\left(\frac{1}{B_y}\sum_{i\in\mathcal{B}_y}\ell_{\mathrm{BCL}}^{(i)}\right)$. Even though each anchor loss $\ell_{\mathrm{BCL}}^{(i)}$ already combines positive balancing (PB) and negative balancing (NB), summing uniformly over all $B$ samples assigns each class a weight of $B_y / B$.

Structural Balancing (SB) corrects this at the aggregation level by averaging anchor losses within each class first and then averaging equally across all $K$ classes. Applying SB to BCL yields the Fully Balanced Contrastive Learning (FBCL) objective:

$$\mathcal{L}_{\mathrm{FBCL}}(Z;Y,\mathcal{B}) = \frac{1}{K}\sum_{y\in[K]}\frac{1}{B_y}\sum_{i\in\mathcal{B}_y}\ell_{\mathrm{BCL}}^{(i)}$$

Proposition 3 shows that FBCL's class-level lower bound simplifies to $\frac{1}{K}\sum_{y\in[K]}\log(1+e^{-1}\sum_{k\neq y}\exp(\bar{z}_y\cdot\bar{z}_k))$, completely free of class counts $B_y$. Theorem 3 then establishes that FBCL reaches its global minimum $\log\big(1+(K-1)\exp(-\frac{K}{K-1})\big)$ if and only if features collapse to class centers forming a regular simplex. Because SB operates strictly on outer loss aggregation, it is plug-and-play and can be added to other long-tailed contrastive methods such as DBM+BCL and ProCo without architectural changes.

**3. Alignment Decomposition & Variance Balancing: equalizing intra-class contraction across head and tail classes**

Following Wang & Isola's decomposition $\mathcal{L} = \mathcal{L}^{\text{alignment}} + \mathcal{L}^{\text{uniformity}}$, the paper analyzes how each objective penalizes the intra-class variance $V_y = \frac{1}{B_y}\sum_{i\in\mathcal{B}_y}\|z_i - \bar{z}_y\|^2$. Because SCL and BCL share the same numerator and outer sum, both yield identical alignment terms in which $V_y$ is weighted by $\frac{B_y^2}{B(B_y - 1)} \approx \frac{B_y}{B}$. Thus, frequent head classes experience strong intra-class contraction while rare tail classes remain loosely clustered.

After applying Structural Balancing, the alignment weight on $V_y$ in FBCL becomes $\frac{B_y}{K(B_y - 1)} \approx \frac{1}{K}$, which is approximately independent of class frequency. This explains why FBCL narrows the intra-class variance gap between many-shot and few-shot classes while simultaneously lowering pairwise cosine similarity between class centers.

### Loss & Training
In practical large-scale mini-batch training where a single batch cannot cover all $K$ classes (e.g., 8,142 classes on iNaturalist), the method adopts the standard dual-branch framework with class-complement prototypes $\{c_k\}$: a ResNet-50 backbone feeds a linear prediction head trained with logit-adjusted cross-entropy $\mathcal{L}_{LC}$ ($\delta_y = \log \pi_y$) and a contrastive projection head (1024-d for ImageNet-LT and iNaturalist, 128-d for CIFAR-100-LT) trained with the practical FBCL loss normalized over the set of classes present in the batch $\mathcal{Y}_{\mathcal{B}}$. The joint loss is $\mathcal{L} = \lambda \mathcal{L}_{LC} + \mu \mathcal{L}_{CL}$.

Models are trained with SGD (momentum 0.9) and RandAug: 90 epochs on ImageNet-LT (lr=0.1, wd=$5\times10^{-4}$, batch size 256, $\tau=0.07$, $\lambda=1.0$, $\mu=0.35$), 100 epochs on iNaturalist (lr=0.2, wd=$1\times10^{-4}$, same batch/loss weights), and 200 epochs on CIFAR-100-LT (warmup lr to 0.15, $\tau=0.1$, $\lambda=2.0$, $\mu=0.6$).

## Key Experimental Results

### Main Results
Top-1 accuracy on ImageNet-LT (1,000 classes, 90 epochs) and iNaturalist (8,142 classes, 100 epochs) from Tables 1 and 2 demonstrates that Structural Balancing (SB) improves both BCL (forming FBCL) and stronger baselines such as DBM+BCL and ProCo:

| Method | ImageNet-LT Many | ImageNet-LT Med | ImageNet-LT Few | ImageNet-LT All | iNaturalist Many | iNaturalist Med | iNaturalist Few | iNaturalist All |
|--------|------|------|------|------|------|------|------|------|
| SimCLR | 65.0 | 52.6 | 36.2 | 55.2 | 68.1 | 70.7 | 69.9 | 70.1 |
| SCL | 65.8 | 53.3 | 36.1 | 55.8 | 68.4 | 71.1 | 70.2 | 70.4 |
| BCL | 65.8 | 53.7 | 36.2 | 56.0 | 70.0 | 72.0 | 71.1 | 71.3 |
| **FBCL (BCL+SB)** | 66.4 | 54.1 | 37.5 | 56.6 | 70.4 | 72.8 | 71.9 | 72.2 |
| DBM+BCL | 64.4 | 54.3 | 41.4 | 56.5 | 66.3 | 71.8 | 73.3 | 71.8 |
| **DBM+BCL+SB** | 64.9 | 54.5 | **42.3** | 56.9 | 66.5 | 72.4 | **73.8** | 72.3 |
| ProCo | 66.5 | 54.8 | 38.1 | 57.1 | 70.4 | 73.1 | 71.9 | 72.3 |
| **ProCo+SB** | **66.8** | **55.2** | 38.8 | **57.4** | **70.7** | **73.4** | 72.3 | **72.7** |

For transfer learning across 11 natural image benchmarks using ImageNet-LT pretrained backbones (Table 3), FBCL achieves the highest mean accuracy under both linear evaluation (**69.1%** vs. 68.7% for BCL, 68.6% for SCL, and 66.3% for GPaCo) and full fine-tuning (**84.5%** vs. 83.8% for BCL, 84.3% for GPaCo, and 83.5% for SCL).

### Ablation Study
Ablation of positive balancing (PB), negative balancing (NB), and structural balancing (SB) on ImageNet-LT (Table 4b), reporting normalized intra-class variance and Top-1 accuracy:

| Config | PB | NB | SB | Many Var | Med Var | Few Var | Top-1 Acc |
|--------|----|----|----|----------|---------|---------|-----------|
| PB (SCL) | ✓ | ✗ | ✗ | 0.189 | 0.298 | 0.357 | 55.78 ± 0.41 |
| PB+NB (BCL) | ✓ | ✓ | ✗ | 0.167 | 0.293 | 0.362 | 56.03 ± 0.07 |
| PB+SB | ✓ | ✗ | ✓ | 0.368 | 0.502 | 0.509 | 55.92 ± 0.19 |
| NB+SB | ✗ | ✓ | ✓ | 0.597 | 0.623 | 0.602 | 55.35 ± 0.17 |
| **PB+NB+SB (FBCL)** | ✓ | ✓ | ✓ | 0.196 | 0.281 | 0.339 | **56.64 ± 0.12** |

### Key Findings
- **All three balancing components are complementary**: Adding SB reduces the many-vs-few intra-class variance gap from 0.168 (SCL) and 0.195 (BCL) down to 0.143 (FBCL). However, equalizing variance alone is insufficient—removing PB (NB+SB) inflates overall intra-class variance to ~0.60 and drops accuracy to 55.35%, while removing NB (PB+SB) drops accuracy to 55.92%.
- **Consistent tail gains without sacrificing head accuracy**: Compared to BCL on ImageNet-LT, FBCL improves few-shot accuracy by +1.3% (36.2 → 37.5) while also improving many-shot accuracy by +0.6% (65.8 → 66.4); on iNaturalist, it delivers a +0.9% overall gain (71.3 → 72.2).
- **Outperforms conventional re-sampling and re-weighting**: On CIFAR-100-LT (IR=100, Appendix Table 16), BCL + CB-sampling (46.84%), BCL + prior re-weighting (51.45%), and BCL + CB-weighting (50.59%) all underperform plain BCL (51.65%), with prior re-weighting degrading further at IR=200, whereas BCL + SB reaches 52.14%.
- **Greater inter-class separation**: Appendix Tables 14–15 show that FBCL consistently achieves lower average cosine similarity between class centers than BCL on both CIFAR-100-LT and ImageNet-LT (0.103 vs. 0.124 overall on ImageNet-LT, and 0.079 vs. 0.104 on few-shot classes).

## Highlights & Insights
- **Sharply refuting a widely assumed theorem**: Prior literature assumed negative-balanced contrastive learning already recovered regular simplex optimality under imbalance; the paper's Lemma 1 + Lemma 2 framework pinpoints the overlooked outer anchor sum $B_y/B$ with minimal machinery.
- **Zero-parameter, plug-and-play objective fix**: Structural balancing changes only how anchor losses are aggregated (class-wise mean then macro-average), adding no learnable parameters or extra hyperparameters while boosting BCL, DBM+BCL, and ProCo alike.
- **Evaluating long-tailed representation transferability**: Beyond standard in-domain long-tailed classification, the 11-dataset linear-probe and fine-tuning benchmarks show that a better-balanced representation geometry directly improves downstream transferability.

## Limitations & Future Work
- **Gap between full-class theory and large-scale mini-batch training**: The proofs follow the standard analytical regime assuming every batch contains all $K$ classes and $K \le h + 1$; on iNaturalist ($K=8142, h=1024$) and memory-constrained mini-batches, neither holds, so the practical loss balances only over classes present in the current batch $\mathcal{Y}_{\mathcal{B}}$.
- **Fixed temperature in theory**: The geometric analysis sets $\tau = 1$, whereas practical training uses $\tau = 0.07$ or $0.1$; how temperature interacts with structural balancing and simplex attainability in large-batch regimes remains open.
- **Improving few-shot anchor coverage**: As noted in Appendix C.2, even large mini-batches rarely sample few-shot classes as anchors; using class-complement prototypes themselves as auxiliary anchors for tail classes is a promising next step.

## Related Work & Insights
- **vs BCL (Zhu et al., 2022)**: BCL balances negative terms inside each anchor loss to equalize repulsive forces across classes; this paper proves BCL still retains $B_y$ dependence in its outer anchor aggregation and closes that exact gap with Structural Balancing.
- **vs PaCo / GPaCo / ProCo (Cui et al., 2021/2023; Du et al., 2024)**: Parametric and probabilistic contrastive methods mitigate imbalance through learnable centers or distributional modeling, yet leave anchor-aggregation bias unaddressed; Structural Balancing is orthogonal and consistently improves ProCo on both ImageNet-LT and iNaturalist.
- **vs Classical Re-sampling & Re-weighting (Cui et al., 2019; Kang et al., 2020)**: Prior-based re-weighting and class-balanced sampling alter the sampling distribution or fail to cancel batch-level cardinality dependence, often hurting representation quality; Structural Balancing is derived directly from the contrastive aggregation structure and improves representations without distorting sampling.

## Rating
- Novelty: ⭐⭐⭐⭐ Cleanly disproves regular simplex optimality for BCL under imbalance and introduces a principled, minimal structural fix.
- Experimental Thoroughness: ⭐⭐⭐⭐ Covers ImageNet-LT, iNaturalist, CIFAR-100-LT, synthetic data, 11 transfer benchmarks, and thorough component/re-weighting ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear, well-structured exposition linking lower-bound theory, variance analysis, and empirical validation seamlessly.
- Value: ⭐⭐⭐⭐ Offers both a lasting theoretical clarification and an effortless drop-in upgrade for long-tailed contrastive learning pipelines.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Reframing Long-Tailed Learning via Loss Landscape Geometry](../../CVPR2026/self_supervised/reframing_long-tailed_learning_via_loss_landscape_geometry.md)
- [\[ICML 2025\] Generalization Analysis for Supervised Contrastive Representation Learning under Non-IID Settings](../../ICML2025/self_supervised/generalization_analysis_for_supervised_contrastive_representation_learning_under.md)
- [\[CVPR 2026\] Decision Boundary-aware Generation for Long-tailed Learning](../../CVPR2026/self_supervised/decision_boundary-aware_generation_for_long-tailed_learning.md)
- [\[ICLR 2027\] Global Average Precision for Representation Learning](global_average_precision_for_representation_learning.md)
- [\[CVPR 2026\] Trust-calibrated Collaborative Learning for Long-Tailed Visual Recognition](../../CVPR2026/self_supervised/trust-calibrated_collaborative_learning_for_long-tailed_visual_recognition.md)

</div>

<!-- RELATED:END -->
