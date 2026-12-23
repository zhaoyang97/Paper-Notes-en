---
title: >-
  [Paper Note] Beyond Class Balance: Concept-Aware Coreset Selection for Object Detection
description: >-
  [AAAI 2027][Object Detection][Coreset Selection] ConCore covers within-class visual concepts and spends the remaining image budget on difficult, underrepresented concepts, reaching 47.8 mAP50 on COCO with 10% of the training images.
tags:
  - AAAI 2027
  - Object Detection
  - Coreset Selection
  - Within-Class Visual Concepts
  - Submodular Optimization
content_hash: 7981982a9b171643
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/object_detection/beyond_class_balance_concept-aware_coreset_selection_for_object_detection/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/object_detection/beyond_class_balance_concept-aware_coreset_selection_for_object_detection/) for clean math rendering, diagrams, and cross-venue search.

# Beyond Class Balance: Concept-Aware Coreset Selection for Object Detection

**Conference**: AAAI 2027 (acceptance author-reported only)  
**arXiv**: [2612.10905](https://arxiv.org/abs/2612.10905)  
**Area**: Object Detection  
**Keywords**: coreset selection, within-class visual concepts, concept coverage, miss rate, submodular optimization  
**Web**: [https://en.papernotes.org/AAAI2027/object_detection/beyond_class_balance_concept-aware_coreset_selection_for_object_detection/](https://en.papernotes.org/AAAI2027/object_detection/beyond_class_balance_concept-aware_coreset_selection_for_object_detection/)  

## TL;DR

ConCore groups object instances into within-class visual concepts, covers those concepts first, and spends the remaining image budget on difficult concepts with limited support, reaching 47.8 mAP50 on COCO with a 10% image budget.

## Background & Motivation

Compressing an object detection training set saves the cost of processing entire images, but removing an image also removes all of its instance supervision. Even with balanced categories, common appearances can crowd out unusual viewpoints or occlusion patterns. CSOD averages features from instances of the same class in an image, which makes the representation convenient for image selection but makes it hard to credit two very different car appearances separately. OFDS already considers within-class diversity, but it aims to save annotation effort, whereas ConCore aims to reduce repeated training costs on an already annotated dataset.

Figure 1 makes the distinction concrete: under the same 10% COCO image budget, class-balanced sampling omits the second car concept, and 76.0% of the retained car instances belong to the third, easier concept. Giving the car category more slots does not guarantee that the missing appearance will be included. Conversely, allocating the budget solely by miss rate can mistake a few observations in a small group for persistent difficulty.

**Core idea: cover as many within-class visual modes as possible, then allocate the remaining budget according to how much each mode's miss rate exceeds expectations and how many selected images already support it.**

## Method

### Overall Architecture

ConCore takes annotated images, ground-truth boxes and class labels, and a whole-image budget $B=\lfloor rN\rfloor$. Adaptive concept discovery assigns each instance to a within-class concept, and frequency-normalized concept difficulty estimates concept difficulty with a fixed proxy detector. Concept-cover initialization prioritizes missing modes; difficulty-aware residual allocation uses support and difficulty to decide which image to add next. The output is a subset of images retaining all original annotations. At inference time, only the downstream detector runs, returning class labels, bounding boxes, and confidence scores.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Annotated images and budget"] --> B["Adaptive concept discovery"]
    B --> C["Frequency-normalized<br/>concept difficulty"]
    B --> D["Concept-cover initialization"]
    D -->|Full cover and budget left| E["Difficulty-aware<br/>residual allocation"]
    C -->|Concept weights| E
    D -->|Budget exhausted| F["Retained images and annotations"]
    E --> F
    F --> G["Train downstream detector"]
```

### Key Designs

**1. Adaptive concept discovery: within-class variation determines granularity**

ConCore extracts features at the ground-truth box level and clusters instances independently by class, instead of averaging the same-class instances within each image first. A frozen DINOv3 ViT-B/16 encodes each crop; mean-pooling its patch tokens, excluding the class token, yields a normalized 768-dimensional vector. The normalized participation ratio (NPR) summarizes the within-class covariance spectrum:

$$
\mathrm{NPR}_c=\frac{\left(\sum_{\ell=1}^{d_c}\lambda_{c,\ell}\right)^2}{d_c\sum_{\ell=1}^{d_c}\lambda_{c,\ell}^2},\qquad d_c=\min(D,N_c-1).
$$

Here $D$ is the feature dimension and $N_c$ is the number of instances in the class. A spectrum concentrated in fewer directions has a lower normalized effective dimension; this does not count the true number of clusters. The authors map the ascending NPR percentile across classes onto a range of 2 to 16 clusters, rounding and capping the result at the instance count. Spherical k-means groups instances by cosine similarity, and clusters with fewer than 10 instances are merged into the nearest valid cluster. A concept is identified by its class and cluster rather than by a human-assigned name, allowing different modes within a class to count separately during image selection.

**2. Frequency-normalized concept difficulty: identify excess misses after accounting for class and frequency**

Raw miss counts favor large clusters, while raw miss rates can amplify noise in very small clusters. The proxy detector records a miss if a ground-truth instance has no same-class prediction matched to it under one-to-one matching and the required confidence and intersection over union (IoU) thresholds. The authors fit a binomial model across concepts, using the instance count $n_u$ as the number of trials. Its logistic regression uses class-specific intercepts to absorb differences between classes and a shared log-frequency slope to pool evidence across them. Frequency-normalized concept difficulty (FNCD) scales the positive excess of the empirical miss rate $e_u$ over the fitted probability $\hat p_u$ by the binomial standard error $\sqrt{\hat p_u(1-\hat p_u)/n_u}$. The denominator in Equation (12) also uses a numerical stabilizer $\varepsilon$; the cached text does not preserve its placement relative to the square root.

A positive deviation signals more misses than expected given class and frequency; the same excess typically carries greater uncertainty with fewer instances. Ascending percentiles across all concepts map scores to $D_u\in[1,2]$, with all weights set to 1 if all scores are equal. Every concept therefore retains a base weight, and the hardest concept receives at most twice the weight at equal support. FNCD uses proxy errors on training data and does not establish a concept's intrinsic difficulty on new data.

**3. Concept-cover initialization: pick images that fill the most gaps first**

An image contributes one unit of image-level support for a concept as long as it contains any instance of that concept; repeated instances in the same image are not counted again. Starting from the empty set, each round adds the image that introduces the most previously unseen concepts, until all concepts are covered or the image budget is exhausted. An image with several new concepts can thus save budget, while a common concept gains no extra credit for repeated instances within the image. This is a greedy cover, not a guarantee of using the fewest images. If the budget runs out first, the current subset is returned directly.

**4. Difficulty-aware residual allocation: discount repeated examples through marginal gains**

Once coverage is complete, let $h_u(S)$ be the number of images in the current selection $S$ that contain concept $u$; each concept now has support of at least 1. Adding another image that contains $u$ reduces its residual risk from $D_u/h_u(S)$ to $D_u/(h_u(S)+1)$. The gain for candidate image $i$ sums only over concepts present in that image, as indicated by the binary variable $a_{iu}$:

$$
\Delta_i(S)=\sum_{u\in U}\frac{a_{iu} D_u}{h_u(S)\bigl(h_u(S)+1\bigr)}.
$$

The algorithm picks the highest-gain image and updates support after each round. At equal difficulty, it favors the concept supported by fewer images; at equal support, it favors the harder concept. The reciprocal risk gives diminishing returns, so a well-covered mode can lose out despite its higher weight. With the initial cover $S_0$ fixed, the gain from adding images is normalized, monotone, and submodular. Greedy selection therefore achieves at least $1-1/e$ of the optimal augmentation gain under the remaining cardinality budget. The guarantee neither compares alternative initial covers nor bounds validation detection performance.

### A Worked Example

This example illustrates the mechanism rather than reporting experimental data. Suppose there are three discovered concepts, and two candidate images cover two and one unseen concepts respectively. The first round favors the image covering two, and the next round fills the remaining gap. After coverage, suppose a hard concept has weight 2 and support 2, while an easier concept has weight 1 and support 1. A candidate containing only the harder concept yields $1/3$, whereas one containing only the easier concept yields $1/2$. Deciding what to cover and what to reinforce cannot be reduced to the same fixed difficulty ranking.

### Loss & Training

ConCore changes the training data, not the detector's loss function. A YOLO11s proxy is trained once on each full training split, then frozen and reused across budgets without initializing the downstream detector. The authors match detector initialization, training schedule, data augmentation, and input resolution, choose hyperparameters on COCO at the 10% budget, and report means over 3 runs.

## Key Experimental Results

### Main Results

The main metric is mAP50; differences are in points. Each row compares methods only within the same dataset and budget. External baselines exclude both full-data training and ClassCore, the paper's cover-only variant.

| Dataset and image budget | ConCore | Strongest external baseline | External gain | ClassCore |
|---|---:|---|---:|---:|
| COCO 2017, 1% | 40.3 | CSOD 30.4 | +9.9 | 38.8 |
| COCO 2017, 5% | 45.7 | Random / CSOD 37.2 | +8.5 | 40.2 |
| COCO 2017, 10% | 47.8 | Class-Balanced 41.2 | +6.6 | 43.0 |
| COCO 2017, 25% | 54.7 | CSOD 47.4 | +7.3 | 49.6 |
| LVIS v1.0, 1% | 18.6 | Random 11.4 | +7.2 | 18.8 |
| LVIS v1.0, 10% | 33.5 | CSOD 31.4 | +2.1 | 32.7 |

At the 10% COCO budget, ConCore reaches 47.8 mAP50 versus 41.2 for class-balanced sampling and 43.0 for the cover-only ClassCore. At 10% on LVIS, rare-category AP is 12.6 for ConCore, 7.0 for OFDS, and 9.9 for ClassCore. This is Table 1's grouped multi-threshold AP, not the mAP50 above. At 1% on LVIS, ConCore trails ClassCore by 0.2 points. The text states that full coverage requires 1,605 images and that the second stage does not run at this budget, but it does not explain the different table entries. The gap cannot be attributed to difficulty-aware allocation.

### Ablation Study

This stepwise ablation is from Table 2(a) on COCO at the 10% budget. Concept coverage rate (CCR) is the fraction of valid concepts represented in the subset. Hard-concept allocation lift (HCAL) compares the image-level retention rate for the top 15% of concepts by FNCD with the average retention rate over all concepts. A change in the concept set can also change what these metrics compare.

| Config | mAP50 | CCR | HCAL | Concepts |
|---|---:|---:|---:|---:|
| Class-balanced sampling | 41.2 | 94.9% | 0.99 | 80 |
| Concepts with a fixed 16 clusters | 39.7 | 100.0% | 0.93 | 1081 |
| NPR-based adaptive granularity | 43.0 | 100.0% | 1.01 | 744 |
| Add residual allocation with uniform weights | 46.6 | 100.0% | 1.14 | 744 |
| ConCore with FNCD | 47.8 | 100.0% | 1.42 | 744 |

### Key Findings

- Full coverage does not guarantee better detection. Fixed clustering and NPR both reach 100.0% CCR, but they differ by 3.3 mAP50 points. With the 744 concepts held fixed, the residual-risk objective adds 3.6 points, and replacing uniform weights with FNCD adds another 1.2 points.
- ClassCore in Table 1 and the NPR cover-only row in Table 2(a) both report 43.0 mAP50, but their HCAL values are 0.97 and 1.01, respectively. They are retained as reported rather than merged into one diagnostic. In Table 2(c), the absolute Spearman correlation with log frequency is 0.062 for FNCD weights and 0.246 for raw miss-rate weights. This suggests reduced frequency dependence, not complete independence.
- In Table 3(a), the same 10% COCO subset gives ConCore 54.4 on YOLOv8l and 43.7 on Faster R-CNN, versus ClassCore's 52.1 and 40.8. This supports reuse across detectors, but does not test direct reuse across datasets.

## Highlights & Insights

- Instances estimate difficulty; images measure support. Separating the counting units means repeated instances in one crowded frame need not have the same selection value as instances distributed across different scenes.
- Coverage-first selection does not maximize a manually weighted sum of several scores. It first establishes whether a mode has any examples, then uses marginal gains to decide whether another image is worthwhile. The discount for redundancy depends on support accumulated so far, not on a fixed image ranking.
- The idea could be tested on instance segmentation by building instance embeddings from annotated mask regions, still selecting whole images, and defining difficulty through a segmentation proxy's mask-matching errors. The relation between those errors and downstream metrics would need validation; the paper does not report such a result.

## Limitations & Future Work

- Feature extraction and proxy inference on COCO take about 2.3 GPU-hours, and two-stage selection takes about 62 seconds per budget. The authors' figure of 6.4% of one full-data training run excludes proxy training. The upfront cost must be amortized over multiple budgets or repeated runs; these numbers do not establish savings for a one-off run.
- Concept boundaries depend on the pretrained representation and clustering, and merging small clusters could erase genuinely useful rare modes. Comparing coverage across random seeds and checking miss patterns by scene or occlusion could help distinguish insufficient representation from proxy bias.
- This note relies only on the available main text. No verifiable appendix was available to supply the proxy matching thresholds or resolve the discrepancies between tables. At very small budgets, coverage can consume all the available slots, so the residual-allocation guarantee is of no help.

## Related Work & Insights

- **vs CSOD**: CSOD averages same-class region representations within each image before submodular selection. ConCore preserves box-level concepts before converting them to image-level coverage, distinguishing multiple appearances within a class at the cost of concept discovery and proxy scoring.
- **vs OFDS**: Both use foundation models to capture within-class visual diversity, but OFDS selects unlabeled images under an annotation budget, while ConCore compresses an already annotated training set. A comparison at matched image counts does not establish which method saves more labeling effort.

## Rating

- Novelty: 4/5. The contribution combines adaptive within-class granularity and conditional difficulty for whole-image selection rather than introducing a new clustering algorithm.
- Experimental Thoroughness: 4/5. Two datasets, several budgets, and multiple detectors are covered, but discrepancies across tables and behavior under very small budgets remain unresolved.
- Writing Quality: 4/5. The coverage and residual objectives are clearly separated, though the basis for some diagnostic values is underexplained.
- Value: 4/5. The method is most relevant when several detectors will be trained on the same pool of annotated data.
