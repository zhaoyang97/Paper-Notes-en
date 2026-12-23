---
title: >-
  [Paper Note] Unpaired Video-to-Point-Cloud Action Recognition via Topology-Guided Relational Alignment
description: >-
  [AAAI 2027][Video Understanding][Action Recognition] Topo-RA transfers class relations from unpaired RGB videos to a point-cloud action classifier and outperforms UML in all six reported settings.
tags:
  - AAAI 2027
  - Video Understanding
  - Action Recognition
  - Point Clouds
  - Relational Alignment
content_hash: abebfb4f5e8dbf45
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/video_understanding/unpaired_video-to-point-cloud_action_recognition_via_topology-guided_relational_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/video_understanding/unpaired_video-to-point-cloud_action_recognition_via_topology-guided_relational_/) for clean math rendering, diagrams, and cross-venue search.

# Unpaired Video-to-Point-Cloud Action Recognition via Topology-Guided Relational Alignment

**Conference**: AAAI 2027 (acceptance reported by the authors only)  
**arXiv**: [2612.07132](https://arxiv.org/abs/2612.07132)  
**Code**: [https://github.com/agenthong/Topo-RA](https://github.com/agenthong/Topo-RA)  
**Area**: Video Understanding  
**Keywords**: action recognition, point-cloud sequences, unpaired cross-modal transfer, class prototypes, relational alignment  
**Web**: [https://en.papernotes.org/AAAI2027/video_understanding/unpaired_video-to-point-cloud_action_recognition_via_topology-guided_relational_/](https://en.papernotes.org/AAAI2027/video_understanding/unpaired_video-to-point-cloud_action_recognition_via_topology-guided_relational_/)  

## TL;DR

Topo-RA uses unpaired RGB videos with shared labels to teach a point-cloud classifier how action classes relate, requires only point clouds at inference time, and outperforms UML with the same backbone on three datasets at both 8 and 16 frames.

## Background & Motivation

Methods such as P4Transformer and Mamba4D extract spatiotemporal cues directly from point-cloud sequences. RGB videos can add appearance and denser motion cues, but conventional cross-modal distillation needs to know which RGB video and which point-cloud clip record the same execution before matching features or predictions. If deployment only requires a point-cloud classifier, preserving synchronized pairs just to obtain this training signal limits the data that can be used.

Two datasets can share action labels while differing in viewpoint, timing, or motion amplitude. Treating random clips with the same label as pairs can force the model to account for observations that do not actually correspond. Conversely, a shared classifier does not explicitly identify which distinct classes should lie closer together in feature space. The paper retains common labels as cross-modal indices but transfers relations between classes rather than individual clips.

**Core idea: extract pairwise similarities from action-discriminative RGB class prototypes, then teach the point-cloud classifier which relations among the same classes are relatively stronger or weaker.**

## Method

### Overall Architecture

At training time, the two branches read labeled RGB videos and point-cloud sequences independently, without looking up sample correspondences. Asymmetric shared–private decomposition provides shared video features for classification, and class prototype memory maintains teacher prototypes from those features while the point-cloud branch builds student prototypes from the current batch. Class-relation alignment compares pairs among the same classes and sends gradients from that loss only to the point-cloud encoder. At inference time, only the point-cloud encoder and trained classifier are needed to predict the action class.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    V["RGB video<br/>frozen encoder"] --> D["Asymmetric shared–private<br/>decomposition"]
    D -->|Shared features| M["Class prototype memory"]
    D -.->|Training only| H["Shared classifier"]
    P["Point-cloud sequence"] --> E["Point-cloud encoder"]
    E --> H --> O["Action class"]
    E --> B["Batch point-cloud prototypes"]
    M -->|Teacher subgraph| R["Class-relation alignment"]
    B -->|Student subgraph| R
    R -.->|Training gradients| E
```

### Key Designs

**1. Asymmetric shared–private decomposition: use class-discriminative features to construct the teacher**

Frozen InternVideo2 encodes the videos offline, and a learned projection maps the features to the point-cloud feature dimension. Two learned linear branches read the same projected feature to produce a shared component and a complementary residual. The shared component and the point-cloud features feed the same linear classifier, with a separate cross-entropy loss against each branch's action labels. The head therefore provides common class anchors without requiring representations of individual RGB and point-cloud clips to match.

Classification alone does not determine what information to keep in the shared component. The authors use a uniform-prediction objective to discourage the shared classifier from reading action classes from the residual. For that objective, both the classifier weights and the input to the residual branch are detached, so only the private branch is updated. A mean-squared reconstruction loss also requires the sum of the two components to approximate the detached projected feature, giving the residual a role in preserving what the shared component leaves out. The uniformity constraint applies only to this classifier's readout; it does not prove that another model could not recover class information from the residual.

**2. Class prototype memory: compare cross-batch video statistics with differentiable batch point-cloud prototypes**

Each action class has a bounded queue of recent unit-normalized shared video features. An exponential moving average uses the queue mean to update the teacher prototype, which is normalized again. Enqueueing and memory updates do not track gradients. The teacher relations are prototype inner products. Unlike a mean taken directly from the current RGB mini-batch, the memory does not have to fluctuate with one batch draw and can supply relations for an action absent from the current RGB batch.

The student does not use a detached memory of its own. It normalizes the current point-cloud features of each class individually, averages them, and normalizes the result. A class is eligible only if it appears in the point-cloud batch and has a nonzero teacher prototype. Gradients can therefore pass through the student prototype to the features of the current examples, while labels alone determine which classes match across streams.

**3. Class-relation alignment: match relative edge strengths without regressing their absolute values**

Topo-RA forms the video teacher and point-cloud student prototype inner-product matrices in a common class order. It aligns their upper-triangular off-diagonal entries using Pearson correlation. With $K$ valid classes, each side has $K(K-1)/2$ distinct class pairs. The diagonal is omitted because self-similarity is not a relation between actions. Let $u_v,u_p$ denote the video and point-cloud relation vectors after subtracting their respective means. The central loss is:

$$
\mathcal{L}_{\mathrm{topo}} = 1 - \frac{u_v^\top u_p}{\lVert u_v\rVert_2\lVert u_p\rVert_2 + \varepsilon}.
$$

For nondegenerate vectors, ignoring the numerical stabilizer $\varepsilon$, a global shift or positive rescaling of a relation vector leaves the comparison unchanged. Arbitrary nonlinear transformations do not have this property. The objective constrains the overall linear pattern rather than regressing individual edges or merely matching their rank order. Each batch matches only one subgraph, and different batches expose different relations. The loss is skipped with fewer than 3 valid classes.

### A Worked Example

Suppose a point-cloud batch contains actions A, B, C, and D, but the teacher does not yet have a prototype for D. The classification loss still supervises the point-cloud clips for D. The relation loss compares just the 3 edges A–B, A–C, and B–C. Even if A is missing from the current RGB batch, the edges A–B and A–C remain available as long as A already has a prototype in memory.

If the teacher regards A–B as a relatively similar pair, the student can raise that edge relative to the other edges without making its inner product equal to the teacher's value. This example illustrates where the gradient comes from; the paper does not report these specific class similarities.

### Loss & Training

The full objective combines point-cloud classification, shared-video classification, residual uniformity, feature reconstruction, and class-relation loss. The video classification weight is 0.5. The queue holds up to 128 features per class, with exponential moving average momentum 0.9. After 1 warm-up epoch and once the exponential moving average of point-cloud training accuracy reaches 0.70, topology regularization turns on and ramps to 0.5 over 2 epochs.

The main experiments use a P4Transformer point-cloud backbone with 8 or 16 frames per clip and 1024 points per frame. Training uses AdamW for 50 epochs with initial learning rate $5\times10^{-4}$, cosine scheduling, batch size 8, and weight decay 0.05. UML and Topo-RA initialize their linear classifiers from normalized means of the shared video class features. The classifier-matched point-cloud-only baseline uses random initialization, and the original P4Transformer retains its MLP head.

## Key Experimental Results

### Main Results

NTU RGB+D and UTD-MHAD use point clouds back-projected from depth, whereas MM-Fi uses LiDAR. All three distinguish training and test subjects. In Table 1, the training data originally have synchronized modalities, but the streams are shuffled independently and the method only uses label correspondence. The comparison below uses the same P4Transformer backbone for both unpaired methods; gains are in percentage points.

| Dataset | Frames | UML accuracy | Topo-RA accuracy | Gain over UML |
|---|---:|---:|---:|---:|
| NTU RGB+D | 8 | 82.52% | 83.53% | +1.01 |
| MM-Fi | 8 | 91.98% | 94.60% | +2.62 |
| UTD-MHAD | 8 | 82.33% | 85.58% | +3.25 |
| NTU RGB+D | 16 | 85.05% | 86.47% | +1.42 |
| MM-Fi | 16 | 93.06% | 96.76% | +3.70 |
| UTD-MHAD | 16 | 86.05% | 87.91% | +1.86 |

Topo-RA also outperforms the point-cloud-only baselines listed in Table 1. Its accuracy is 95.69%–99.21% of the strongest paired reference in each column of Table 2, with the closest result on 16-frame MM-Fi. This is a relative ratio, not a percentage-point gap or a theoretical upper bound.

### Ablation Study

The table follows the 16-frame MM-Fi setting in Table 3. Both single-component variants build on label-shared transfer through a shared classifier. The no-RGB row matches the classifier used by Topo-RA and is not the original P4Transformer from Table 1.

| Config | MM-Fi accuracy | Training signal |
|---|---:|---|
| Point-cloud-only baseline | 90.28% | Point-cloud labels only |
| Label-shared transfer | 93.06% | RGB supervision through the shared classifier |
| Shared–private teacher | 93.83% | Label-shared transfer plus shared–private decomposition |
| Topology-guided transfer | 95.37% | Label-shared transfer plus class-relation alignment |
| Topo-RA | 96.76% | Both shared–private decomposition and class-relation alignment |

### Key Findings

- Adding alignment alone to label-shared transfer gives 2.31 percentage points; adding decomposition alone gives 0.77 percentage points. The full model scores higher, but this ablation covers only one dataset and frame count.
- On MM-Fi, Figure 3 shows class-relation Pearson correlation rising from 0.329 to 0.480. The contribution panel labels the increase as +0.152, slightly different from the +0.151 obtained by subtracting the displayed endpoints. The figure does not give the unrounded values.
- In the 16-frame modality-disjoint cross-subject MM-Fi setting, Topo-RA reaches 92.75%, compared with 88.43% for the classifier-matched point-cloud-only baseline, a gap of 4.32 percentage points.

## Highlights & Insights

- Class prototypes serve as semantic indices during training; the actual transfer signal is the relation between several prototypes. Unsynchronized RGB clips can thus provide supervision beyond individual class labels.
- The two sides deliberately use different statistics: teacher prototypes emphasize cross-batch stability, whereas student prototypes pass gradients to current point-cloud features. If both sides used detached memories, the relation loss could not directly update the point-cloud encoder.
- Decomposition changes the evidence the teacher uses, while alignment changes how the student uses it. Separating the two in the MM-Fi ablation and then examining the relation plots tests the intended mechanism more directly than accuracy alone.

## Limitations & Future Work

- The main experiments independently shuffle originally synchronized data. The stricter modality-disjoint evaluation still uses the same MM-Fi dataset and is not a substitute for testing across sources or sensor domains. The authors identify partially overlapping label spaces and severe domain shift as directions for future work.
- A single prototype per class may obscure distinct ways of performing the same action. One follow-up would compare multi-prototype and single-prototype teachers and check how well training covers relations between rare classes that seldom appear in the same batch.
- The main-text tables do not show variation across random seeds, and the full component ablation is not repeated on multiple datasets. Small baseline gaps should not be read as statistically significant differences.

## Related Work & Insights

- **vs UML**: Both approaches can use shared labels without paired instances. Topo-RA adopts the unpaired supervision setup but extends independent class anchors with explicit constraints on class-pair relations.
- **vs X4D-SceneFormer**: X4D-SceneFormer uses synchronized RGB and point-cloud observations to transfer cues, whereas Topo-RA uses class relations to reduce its reliance on pairing. Table 2 shows the gap under different training supervision, not a comparison under the same supervision budget.

## Rating

- Novelty: 4/5. Batch-induced class-relation matching directly addresses what unpaired transfer lacks.
- Experimental Thoroughness: 4/5. Three datasets and a modality-disjoint test are included, but cross-source validation and seed variation are missing.
- Writing Quality: 4/5. The architecture and gradient routes are clear, with a minor difference in the displayed precision of one figure.
- Value: 4/5. The approach makes RGB useful during training while keeping inference point-cloud-only.
