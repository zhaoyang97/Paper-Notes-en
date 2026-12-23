---
title: >-
  [Paper Note] Transferable Base Learning with Class-generic Representations for Incremental Few-Shot Semantic Segmentation
description: >-
  [AAAI 2027][Segmentation][Incremental few-shot learning] TBL adapts frozen CLIP with shared visual primitives and refines multi-source similarities, improving the reported harmonic mean over MSVP on PASCAL VOC and MS COCO.
tags:
  - AAAI 2027
  - Segmentation
  - Incremental few-shot learning
  - Visual primitives
  - Similarity refinement
content_hash: 5ad72002c9c71e3b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/segmentation/transferable_base_learning_with_class-generic_representations_for_incremental_fe/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/segmentation/transferable_base_learning_with_class-generic_representations_for_incremental_fe/) for clean math rendering, diagrams, and cross-venue search.

# Transferable Base Learning with Class-generic Representations for Incremental Few-Shot Semantic Segmentation

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.08551](https://arxiv.org/abs/2612.08551)  
**Code**: [https://github.com/Sparkling-Water/TBL](https://github.com/Sparkling-Water/TBL)  
**Area**: Segmentation  
**Keywords**: incremental few-shot semantic segmentation, base-stage overfitting, shared visual primitives, similarity refinement, class competition  
**Web**: [https://en.papernotes.org/AAAI2027/segmentation/transferable_base_learning_with_class-generic_representations_for_incremental_fe/](https://en.papernotes.org/AAAI2027/segmentation/transferable_base_learning_with_class-generic_representations_for_incremental_fe/)  

## TL;DR

TBL adapts frozen CLIP using shared visual primitives, recasts segmentation decoding as multi-source similarity refinement, and adds only class representations during incremental stages; its reported harmonic mean exceeds MSVP on PASCAL VOC and MS COCO in the 1-, 2-, and 5-shot settings.

## Background & Motivation

Incremental few-shot semantic segmentation (IFSS) is not binary segmentation for a single novel class. A model first learns base classes from abundant pixel annotations. Each later stage provides only a few labeled examples of novel classes and no access to earlier training data, yet the model must still label each pixel from the full set of encountered classes. Earlier work often targets the incremental stage: PIFS uses knowledge distillation to retain earlier knowledge, and CLIP-based approaches can use relatively stable language representations as references for novel classes.

The ability to segment novel classes can deteriorate before the first incremental stage. CLIP's global image–text alignment supplies class semantics but does not directly train local boundaries. Adapting local features on abundant base-class annotations can tie pixel discrimination to the identities of the training classes. In Figure 1, training-free CLIP attains 55.91 base-class and 52.32 novel-class mIoU; MSVP after base learning alone raises the former to 73.39 but lowers the latter to 35.90. Base-class scores alone therefore do not indicate whether adaptation will transfer to new classes.

**Core Idea**: Learn to improve local features with recombinable visual primitives and decode similarity evidence instead of fixed class features, so later stages can add evidence for novel classes without retraining the network.

## Method

### Overall Architecture

A CLIP image encoder with Primitive-guided Transferable Adaptation (PTA; called the Primitive-guided Transferable Adapter in the paper) produces patch features. Multi-source Similarity Aggregation (MSA) matches the patches to language, prototype, and primitive representations of candidate classes. The Competitive Similarity Decoder (CSD) jointly refines candidate scores at each spatial location and outputs a pixel mask over all encountered classes; adding a class requires only extending the representations in MSA.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["Input image"] --> P["Primitive-guided<br/>Transferable Adaptation<br/>PTA"]
    P -->|Patch features| M["Multi-source<br/>Similarity Aggregation<br/>MSA"]
    E["Class names and<br/>support examples"] -->|Build class representations| M
    M --> C["Competitive<br/>Similarity Decoder<br/>CSD"]
    C --> O["Pixel mask over<br/>encountered classes"]
    Y["Base-stage annotations"] -.->|Training supervision only| O
```

### Key Designs

**1. Primitive-guided Transferable Adaptation: change attention relationships rather than semantic content**

Freezing CLIP does not mean accepting its original ability to discriminate patches. PTA preserves the original query, key, and value projections in each attention block and adds low-rank residuals driven by shared visual primitives only to the queries and keys. The same primitive pool is projected into the feature space of each layer. Each visual token scores those primitives by cosine similarity, applies a softmax, and takes the weighted sum as the input to its adapters (Eqs. 1–3). The two residual branches thus receive a combination retrieved from the shared pool rather than the visual token directly.

These restrictions address different problems: primitive inputs constrain what the adapters can rely on, while placing them at the query and key projections constrains what they can change. The aim is to alter which patches relate to one another while the unchanged value projection continues to supply pretrained semantic content. Primitives are not assigned to predefined parts or classes. A diversity regularizer averages the squared off-diagonal inner products between normalized primitives (Eq. 4), discouraging duplicate or antiparallel vectors.

**2. Multi-source Similarity Aggregation: match each source before fusion**

MSA first builds three class representations. The language branch uses the frozen CLIP text encoder on foreground class templates and averages the language features of predefined potential background categories into one background representation. The prototype branch complements language with observed appearance: it averages target-class patches inside each annotated image and then gives each image mean equal weight (Eq. 6), rather than pooling target patches across all images in proportion to mask area. The primitive branch uses the sum of a class's language feature and visual prototype to retrieve a similarity-weighted combination of shared primitives; it does not train new class parameters on the support set.

Once the image's `[CLS]` token has been removed, each branch computes cosine similarities between patches and class representations and applies softmax along the class dimension (Eq. 5). The three maps are concatenated by source, and the same $3\times3$ convolution fuses the three channels independently for each class (Eq. 7). The convolution sees how strongly the sources support the current class at a patch without having to know which class its index represents. Adding a class changes the set used for normalization, not the convolution's input channel count.

**3. Competitive Similarity Decoder: compare classes explicitly at the same location**

The Competitive Similarity Decoder compares all classes at a patch location rather than refining each class mask independently. At each location $i$, class similarity features are projected into $Q_i$, $K_i$, and $V_i$. An antisymmetric matrix $A_i$ then aggregates the value vectors of other classes (Eqs. 8–10):

$$
A_i=\tanh\!\left(\frac{Q_iK_i^\top-K_iQ_i^\top}{\sqrt{D_f}}\right),\qquad
\widetilde S_i=S_i+\psi_o(A_iV_i).
$$

Here $D_f$ is the fused similarity feature dimension and $\psi_o$ is a linear projection. The diagonal is zero and each pair of reciprocal weights has opposite signs. This constrains the weights of cross-class messages, not the final score changes, which need not be exact opposites because class value vectors can differ. The model stacks two competition blocks, then restores spatial resolution with two convolutional upsampling modules. A segmentation head produces per-class logits, and the highest-scoring class is selected.

### A Worked Example

Consider a VOC 1-shot incremental step that introduces the class boat. The model extracts a visual prototype from the labeled boat region in one support image and builds a language representation from the class name. It retrieves a primitive representation using their sum. Existing class representations are retained; earlier training images are not needed and no gradient updates take place.

For a query showing a boat and nearby background, MSA scores how well each source supports boat and the other candidate classes. The new entry participates in similarity normalization and in CSD's within-location competition alongside previous entries. After upsampling, the segmentation head assigns each query pixel to an encountered class or the background. This illustrates the mechanism; it is not a measured result for an individual image in the paper.

### Loss & Training

CLIP is frozen in the base stage while the added parameters are optimized, including the shared primitives, adapters, fusion layer, and decoder. Segmentation supervision is the sum of Dice loss and focal loss, plus primitive diversity regularization at a weight of 0.1. Base-class prototypes are constructed online from the previous batch during training and recomputed using all base training samples afterward. In incremental stages, all parameters are frozen; class names and the few annotated examples in the current stage are used only to construct and append the three novel-class representations.

The implementation uses CLIP ViT-B/16, 256 primitives, and 2 competition blocks. AdamW uses an initial learning rate of $2\times10^{-4}$, two momentum coefficients of 0.9, a weight decay of 0.01, linear warmup, and polynomial decay. Batch size is 4. Training takes 10,000 iterations on VOC and 20,000 on COCO, with experiments run on a single RTX 4090.

## Key Experimental Results

### Main Results

Each VOC split starts with 15 base classes and adds 5 novel classes over 5 steps. Each COCO split starts with 60 base classes and adds 20 novel classes over 4 steps, 5 at a time. Both datasets rotate through 4 folds as the novel-class set. mIoU-B and mIoU-N are mean intersection over union on the base and novel classes, respectively; HM is their harmonic mean. Values come from main-text Table 1, and gains are in percentage points calculated from the displayed values.

| Dataset | Shots per novel class | TBL mIoU-B | TBL mIoU-N | TBL HM | MSVP HM | HM Gain |
|---|---:|---:|---:|---:|---:|---:|
| PASCAL VOC | 1 | 76.5 | 60.5 | 67.6 | 58.7 | +8.9 |
| PASCAL VOC | 2 | 76.7 | 62.1 | 68.7 | 60.9 | +7.8 |
| PASCAL VOC | 5 | 76.7 | 63.2 | 69.3 | 64.9 | +4.4 |
| MS COCO | 1 | 49.0 | 35.9 | 41.4 | 33.6 | +7.8 |
| MS COCO | 2 | 49.0 | 38.3 | 43.0 | 35.5 | +7.5 |
| MS COCO | 5 | 49.1 | 39.4 | 43.7 | 38.9 | +4.8 |

In VOC 1-shot, TBL reaches 60.5 novel-class mIoU versus 49.1 for MSVP, a difference of 11.4 percentage points. The corresponding COCO 1-shot difference is 10.3 percentage points (35.9 versus 25.6). The protocols differ in class count and classes added per step, so absolute differences between datasets should not be read as a measure of transfer loss.

### Ablation Study

The VOC 1-shot component ablation below comes from main-text Table 2. MSA is added to a model already containing PTA and CSD, so the table does not estimate the effect of MSA in isolation.

| Config | mIoU-B | mIoU-N | HM |
|---|---:|---:|---:|
| Frozen CLIP baseline | 55.91 | 52.32 | 54.06 |
| PTA only | 65.41 | 54.35 | 59.37 |
| CSD only | 62.30 | 55.49 | 58.70 |
| PTA + CSD | 73.49 | 57.02 | 64.22 |
| PTA + CSD + MSA | 76.52 | 60.49 | 67.57 |

Adding MSA improves mIoU-B by 3.03 percentage points based on the displayed values. The prose reports 3.04; the precision of the table does not establish the reason for the discrepancy. The corresponding mIoU-N and HM gains are 3.47 and 3.35 percentage points.

### Key Findings

- In main-text Table 3, full fine-tuning of the CLIP image encoder raises base-class mIoU from 55.91 to 69.38 but lowers novel-class mIoU from 52.32 to 14.23. PTA instead reaches 65.41 and 54.35, respectively. In this comparison, strong base-stage results are not a proxy for the ability to add classes.
- In main-text Table 4, decoding similarities with upsampling alone yields an HM of 62.08, compared with 64.22 for CSD. In Table 5, adding the primitive branch to the language and prototype branches raises HM from 65.66 to 67.57. Appendix Table 5 also reports an HM of 67.57 for similarity-level concatenation, versus 65.64 for feature-level concatenation.
- In Appendix Table 6, base-class mIoU under VOC 1-shot falls from 77.54 at the base stage to 76.52 at the final stage, a drop of 1.02 percentage points. Freezing the network prevents weight updates, but a larger candidate set can still change old-class predictions.

## Highlights & Insights

- Similarity becomes the interface between the segmenter and the class vocabulary, replacing a fixed mapping learned from base-class features to labels. The number of classes can grow without changing the number of sources fused per class.
- Shared primitives enter the model in two places: tokens select them in the encoder, and the combination of language and visual prototypes selects them for class representations. The first use improves local relationships; the second gives sparse prototypes another reference. The part-level responses in main-text Figure 4 are illustrative, not proof that every primitive has a unique, nameable meaning.
- For dense prediction with an evolving label set, it is useful to record old-class quality before expansion as well as score changes after expansion. These measurements separate how well base learning transfers from how much new labels disrupt earlier predictions.

## Limitations & Future Work

- The evidence comes from predefined VOC and COCO folds in the 1-, 2-, and 5-shot protocols. Five support-set resamples in the appendix quantify variation under the same protocol; they do not establish stability under domain shift, heavy label noise, or longer incremental sequences.
- The competition matrix covers every candidate-class pair at each spatial location. Its time and space costs warrant separate measurement as the candidate set grows. The efficiency advantage in main-text Table 6 is measured on VOC against MSVP, which uses both DINOv2 and CLIP image encoders; it is not a speed guarantee at arbitrary vocabulary sizes.
- Future work could test old-class errors over longer sequences and compare restricting competition to a shortlist of candidate classes, to see whether it retains gains on closely related classes.

## Related Work & Insights

- **vs MSVP**: Both methods use CLIP's language prior. MSVP uses switchable visual prompts and decodes semantic features, while TBL uses shared primitives for local adaptation and decodes similarities. Single-encoder efficiency and novel-class accuracy are reported strengths, but the end-to-end comparison cannot attribute the gap to a single change.
- **vs CAT-Seg**: Both refine similarities. CAT-Seg aggregates over space and classes, while TBL explicitly imposes antisymmetric weights on pairwise messages between classes. In the paper's decoder ablation, CAT-Seg reaches an HM of 62.90 versus 64.22 for CSD; this is an IFSS result, not a general ranking for open-vocabulary segmentation.

## Rating

- Novelty: 4/5. Primitive-guided adaptation and antisymmetric class competition both target transfer from the base stage.
- Experimental Thoroughness: 4/5. Two datasets, component ablations, and stage-wise results complement each other, but cross-domain and long-sequence tests are missing.
- Writing Quality: 4/5. The method, equations, and diagram align clearly, though one gain differs slightly between the table and prose.
- Value: 4/5. The paper exposes a blind spot in base-stage metrics and adds classes without retraining during incremental stages.
