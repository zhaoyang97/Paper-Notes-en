---
title: >-
  [Paper Note] Focus and Supplement: Dual-Enhanced Vision Transformer for Multi-Class Anomaly Classification
description: >-
  [AAAI 2027][Others][Industrial anomaly classification] MACO combines continuous anomaly guidance and auxiliary classification tokens with prototype-based class count estimation, reaching 0.386 NMI on MTD with an unknown class count.
tags:
  - AAAI 2027
  - Others
  - Industrial anomaly classification
  - Novel class discovery
  - Vision Transformer
content_hash: 6fba797f78fec214
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/object_detection/focus_and_supplement_dual-enhanced_vision_transformer_for_multi-class_anomaly_cl/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/object_detection/focus_and_supplement_dual-enhanced_vision_transformer_for_multi-class_anomaly_cl/) for clean math rendering, diagrams, and cross-venue search.

# Focus and Supplement: Dual-Enhanced Vision Transformer for Multi-Class Anomaly Classification

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2609.33353](https://arxiv.org/abs/2609.33353)  
**Code**: [https://github.com/HUST-SLOW/MACO](https://github.com/HUST-SLOW/MACO)  
**Area**: Object Detection  
**Keywords**: industrial anomaly classification, novel class discovery, Vision Transformer, soft-focused attention, class count estimation  
**Web**: [https://en.papernotes.org/AAAI2027/object_detection/focus_and_supplement_dual-enhanced_vision_transformer_for_multi-class_anomaly_cl/](https://en.papernotes.org/AAAI2027/object_detection/focus_and_supplement_dual-enhanced_vision_transformer_for_multi-class_anomaly_cl/)  

## TL;DR

MACO extracts industrial defect features using continuous anomaly maps and auxiliary classification tokens, then estimates an unknown defect class count from classifier prototypes at training time; on MTD, it reaches 0.391 ARI with a known count and 0.386 NMI with an unknown count.

## Background & Motivation

Locating an anomaly is only the first step in industrial inspection: discoloration, bending, and breakage on the same product can point to different process problems. AC pools patch features according to an anomaly map, while AnomalyNCD guides a Vision Transformer's classification token with a binary mask. The mask can screen out background, but it can also exclude real defects with low anomaly scores. Even when the map captures the relevant regions, a single classification token may mostly respond to the most conspicuous area and overlook details that distinguish one defect type from another.

The paper follows the novel class discovery (NCD) setting: labeled examples describe known defects, and the target batch contains novel defects without class labels. The model must assign classes to those images, and the number of target classes may also be unknown. Fixing the classifier output size can split one defect into several groups or merge defects that stem from different processes. Trying many cluster counts on all target samples makes estimation more expensive as the dataset grows.

**Core Idea: use the continuous anomaly map to suggest where to look without directly constraining every token, then use the separation of known defect prototypes to estimate how many novel classes the target batch needs.**

## Method

### Overall Architecture

The Dual-Enhanced Vision Transformer (DE-ViT) receives an image and its anomaly map. Soft-focused attention guides the information gathered by `[CLS]`, auxiliary classification tokens seek complementary evidence, and three-way feature fusion produces one image-level representation. The linear classifier outputs image-level class scores. If the count is unknown, correlation-based class count estimation shrinks the novel-class part of the classifier midway through training, which then resumes. At inference time, the model does not re-estimate the count for each image or output a box or mask as its final prediction.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Image and anomaly map"] --> S["Soft-focused attention"]
    S --> A["Auxiliary classification tokens"]
    A --> F["Three-way feature fusion"]
    F --> H["Linear classifier"]
    H --> O["Image-level defect class"]
    H -.->|Unknown-count training only| C["Correlation-based<br/>class count estimation"]
    C -.->|Prune classifier and resume training| H
```

### Key Designs

**1. Soft-focused attention: use the anomaly map as a bias, not a gate**

Average pooling aligns the anomaly map with the patch grid. The model flattens it into one score per patch and prepends a constant 1 for the `[CLS]` position. The authors match the bias vector's mean and standard deviation to those of the original attention scores. Before the auxiliary tokens enter in the final layer, the bias is added only to the pre-softmax scores for the `[CLS]` query; patch-to-patch attention is unchanged (Eq. 3). A low-scoring patch is not blocked outright: it can still contribute to the classification representation if its content is a strong match.

**2. Auxiliary classification tokens: cover high-response regions and look for missed evidence**

Before the final layer, DE-ViT ranks the patch tokens by their similarity to `[CLS]` and uses the top $k$ as auxiliary classification tokens `[A-CLS]`, inserted between `[CLS]` and the patch sequence. Since soft-focused attention in earlier layers has already directed `[CLS]` toward anomalies, similarity provides starting points likely to contain defect information rather than randomly drawing from the background. In the final layer, half of the auxiliary tokens, `[ac1]`, receive the same anomaly map bias as `[CLS]`; the other half, `[ac2]`, do not receive it (Eq. 4).

Removing the map bias does not automatically make the tokens diverse. At training time, the model normalizes the attention vectors from `[ac2]` to image patches and penalizes their pairwise cosine similarity (Eq. 5). This encourages tokens to look at different positions, not necessarily at defects in every case. The initial `[ac2]` tokens are still chosen using `[CLS]` from the preceding layers.

**3. Three-way feature fusion: form one image-level representation from different sources**

The model takes the final-layer `[CLS]`, the mean of all `[A-CLS]` tokens, and the patch features pooled with anomaly-map weights, then averages these three vectors equally. The first is the main classification summary, the second adds complementary summaries, and the third reads local evidence directly from likely anomalous regions. Because the three inputs have equal weight, increasing the number of auxiliary tokens does not by itself increase the auxiliary branch's weight. The resulting vector feeds a linear classifier whose weight rows serve as class prototypes.

**4. Correlation-based class count estimation: find representative prototypes in an oversized classifier**

When the count is unknown, the model warms up with an upper bound $C_{\max}$ as the number of novel-class slots. It splits classifier weights into known and novel classes and computes a matrix of pairwise prototype dot products for each group. The classifier prototypes are L2-normalized by default. The mean of all entries in the known-class matrix becomes the threshold for deciding whether novel-class prototypes are distinct enough. Starting from one novel-class prototype, the estimator repeatedly adds the best-separated candidate under its similarity rule and stops when no candidate falls below the threshold. The number of retained novel-class prototypes is the estimate; training then continues with the smaller classifier.

The main text scores each candidate by its **maximum** similarity to the selected set, chooses the lowest-scoring candidate, and describes a random starting point. Supplementary Algorithm 1 instead takes the **minimum** similarity to the selected set, starts from index 0, and tests for strict inequality at the threshold. The maximum and minimum can select different sets: the former requires sufficient separation from every selected prototype, while the latter requires separation from only one. The two accounts disagree, and the cached paper does not establish which was used for the experiments.

### A Worked Example

In the industrial example in Fig. 4(ii), the anomaly map highlights the defect on the right more strongly. `[CLS]` responds mainly to that side and weakly to the left. The final-layer `[ac1]` tokens still look for complementary evidence in high-response regions, whereas `[ac2]` without the map bias also attends to the left in this example. Fusion turns this evidence into one defect classification feature rather than assigning separate classes to the left and right regions. The default configuration uses 8 auxiliary tokens, 4 per group; Fig. 4 visualizes attention for only a subset.

### Loss & Training

Training uses an NCD teacher–student framework with pseudo-label supervision from augmented views of the same image. Labeled data uses supervised contrastive learning and ground-truth classification; unlabeled data uses self-supervised contrastive learning and low-temperature soft labels from the teacher, with mean-entropy regularization to discourage concentrated assignments. MACO adds `[ac2]` attention orthogonality and classifier weight orthogonality to the base NCD loss. The latter penalizes deviations of the prototype Gram matrix from the identity, distinct from reducing redundancy in spatial attention (Eqs. 5–7).

The backbone is a DINO-pretrained ViT-B/8 with $224\times224$ inputs. The last 9 layers use soft-focused attention, but only the last backbone layer is fine-tuned. MuSc generates anomaly maps for target unlabeled images by default, while the labeled set uses official masks. The supplement reports SGD with a learning rate of 0.003 and a batch size of 32 for 50 epochs. In the unknown-count setting, the default is $C_{\max}=20$, and estimation runs at epoch 10.

## Key Experimental Results

### Main Results

MVTec AD has 10 object categories and 5 texture categories; the evaluation protocol excludes combined defects. MTD contains 952 normal and 392 anomalous images, with defects divided into 5 classes; only 20% of normal images are used for testing. AeBAD-S supplies the labeled set, so unlabeled target data does not mean the system uses no defect labels. NMI and ARI measure clustering, F1 is the classification metric, and the evaluation uses Hungarian matching to align class IDs.

| Dataset | Target count | Metric | MACO | Comparison | Absolute difference |
|---|---|---|---:|---|---:|
| MVTec AD | Known | ARI | 0.591 | AnomalyNCD 0.526 | +0.065 |
| MTD | Known | ARI | 0.391 | AnomalyNCD 0.228 | +0.163 |
| MVTec AD | Unknown | ARI | 0.548 | AnomalyNCD 0.497 | +0.051 |
| MTD | Unknown | NMI | 0.386 | AnomalyNCD 0.274 | +0.112 |
| MVTec AD | Unknown | UPS | 0.817 | DTC 0.576 | +0.241 |
| MTD | Unknown | UPS | 1.000 | ProtoGCD 0.600 | +0.400 |

Table 1 compares known-count classification, supplementary Table 20 compares unknown-count classification, and Table 2 compares count estimators. The differences are absolute score gains, not relative improvements. MTD has a class count MAPE of 0.000 in Table 2, which does not imply that every image is classified correctly. In Table 20, MACO on MVTec AD has a higher UPS than AC with the Elbow method (0.817 vs. 0.589) but also a higher, worse MAPE (0.384 vs. 0.343); it does not win on every metric. With an unknown count, MTD NMI rises from 0.274 with AnomalyNCD to 0.386 with MACO.

The underestimation penalized score (UPS) embodies the assumption that merging distinct defects is more costly than leaving extra groups for manual review. For a true novel-class count $C_u>1$ and estimate $\hat C_u$, it is defined as:

$$
\operatorname{UPS}(\hat C_u,C_u)=
\begin{cases}
(\hat C_u-1)/(C_u-1), & \hat C_u<C_u,\\
C_u/\hat C_u, & \hat C_u\ge C_u.
\end{cases}
$$

The score is 1 for an exact match and 0 for an estimate of 1 class. Near an exact match, the slope is steeper in magnitude on the underestimation side. UPS and MAPE, which measures relative error symmetrically, answer different questions and should not be used interchangeably.

### Ablation Study

| Config | Source | MVTec AD ARI | MTD ARI | MTD F1 |
|---|---|---:|---:|---:|
| No attention guidance | Table 3 | 0.522 | 0.217 | 0.485 |
| Binary-mask guidance | Table 3 | 0.565 | 0.208 | 0.463 |
| No auxiliary classification tokens | Table 4 | 0.581 | 0.335 | 0.588 |
| `[ac1]` only | Table 4 | 0.578 | 0.350 | 0.588 |
| `[ac2]` only | Table 4 | 0.569 | 0.403 | 0.629 |
| Full model | Tables 3 and 4 | 0.591 | 0.391 | 0.631 |

### Key Findings

- On MTD, the binary mask yields lower ARI than no guidance (0.208 vs. 0.217), whereas continuous guidance reaches 0.391. The reported post-binarization miss rate is 40.46% on MTD versus 16.02% on MVTec AD. This offers an explanation for the difference between datasets but is not causal evidence from independently controlling mask quality.
- On MTD, `[ac2]` alone reaches 0.403 ARI versus 0.391 for the full model, but its F1 is lower (0.629 vs. 0.631). Guided tokens can carry misleading evidence when the anomaly map is weak; complementarity does not guarantee improvement in every metric.
- In supplementary Table 16, raising the initial upper bound from 20 to 100 lowers MTD ARI from 0.305 to 0.194; more slots are not necessarily safer. Table 14 reports 0.97 seconds for prototype-based estimation, excluding backbone training and anomaly map generation.

## Highlights & Insights

- A continuous anomaly map biases attention rather than deciding which locations are eligible. This distinction matters when the upstream detector misses a region, because image evidence can still compensate for a low anomaly score.
- Auxiliary tokens start from semantically related seeds but use different guidance and attention redundancy penalties to divide the work. Similar starting points need not lead to the same focus. In supplementary Table 11, adding only unguided tokens to Caltech-101 clustering, where anomaly maps are unavailable, raises ARI from 0.570 to 0.585. This supports transfer of the token design, not of MACO as a whole.

## Limitations & Future Work

- Supplementary Fig. 7 illustrates an imbalance between within-class and between-class variation: large and small bottle breaks differ mostly in scale, while contamination images vary widely in appearance. With an unknown count, splitting contamination into subgroups may improve NMI while increasing count error and lowering F1.
- A single global threshold assumes comparable prototype separation between known and novel defects, which may not hold across products. Future evaluations could calibrate thresholds by product or defect scale and show results across several seeds for both selection rules described in the paper.
- The protocol trains on unlabeled target data, so these results do not establish zero-shot classification on a production line that played no part in adaptation. Future tests could hold out production lines or time periods and report upstream anomaly map quality and end-to-end runtime.

## Related Work & Insights

- **vs AnomalyNCD**: MACO keeps the industrial novel class discovery setting but replaces binary-mask guidance with a continuous attention bias and exempts some tokens from direct guidance. Both depend on upstream anomaly signals; the change mainly reduces the propagation of misses caused by hard gating.
- **vs AC**: MACO retains anomaly-weighted local pooling but fuses it with learned main and auxiliary classification token features instead of clustering pretrained local features alone.
- **vs DTC**: MACO selects from warmed-up classifier prototypes instead of reclustering all samples for each candidate count. Estimation is lighter, but it depends on the prototypes becoming sufficiently distinct during warm-up.

## Rating

- Novelty: 4/5. Guided and unguided tokens and prototype-based count estimation address distinct problems.
- Experimental Thoroughness: 4/5. Two industrial datasets, different count settings, and targeted ablations are useful, but cross-line and multi-seed stability remain open.
- Writing Quality: 3/5. The module motivations and visualizations are clear, but the main text and pseudocode disagree on count estimation.
- Value: 4/5. The paper is relevant to inspection pipelines that already generate anomaly maps and need to distinguish novel defect types.
