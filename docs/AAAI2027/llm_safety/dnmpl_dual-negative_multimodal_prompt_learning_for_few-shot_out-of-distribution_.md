---
title: >-
  [Paper Note] DNMPL: Dual-Negative Multimodal Prompt Learning for Few-Shot Out-of-Distribution Detection
description: >-
  [AAAI 2027][LLM Safety][Out-of-Distribution Detection] DNMPL combines complementary visual representations with confusion-guided negative semantics to improve few-shot image rejection on near-OOD benchmarks.
tags:
  - AAAI 2027
  - LLM Safety
  - Out-of-Distribution Detection
  - Few-Shot Learning
  - Multimodal Prompt Learning
content_hash: 9225aeeea4f3499a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/llm_safety/dnmpl_dual-negative_multimodal_prompt_learning_for_few-shot_out-of-distribution_/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/llm_safety/dnmpl_dual-negative_multimodal_prompt_learning_for_few-shot_out-of-distribution_/) for clean math rendering, diagrams, and cross-venue search.

# DNMPL: Dual-Negative Multimodal Prompt Learning for Few-Shot Out-of-Distribution Detection

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.10632](https://arxiv.org/abs/2612.10632)  
**Code**: [https://github.com/jh-yang77/DNMPL](https://github.com/jh-yang77/DNMPL)  
**Area**: Safety  
**Keywords**: out-of-distribution detection, few-shot learning, vision-language models, multimodal prompt learning, negative semantics  
**Web**: [https://en.papernotes.org/AAAI2027/llm_safety/dnmpl_dual-negative_multimodal_prompt_learning_for_few-shot_out-of-distribution_/](https://en.papernotes.org/AAAI2027/llm_safety/dnmpl_dual-negative_multimodal_prompt_learning_for_few-shot_out-of-distribution_/)  

## TL;DR

DNMPL combines a complementary visual branch and confusion-guided negative semantics on top of frozen CLIP to detect out-of-distribution images, reducing FPR95 by 4.81 percentage points and increasing AUROC by 3.39 points on the ImageNet-1K near-OOD benchmark relative to the strongest compared few-shot baseline for each metric.

## Background & Motivation

Out-of-distribution (OOD) detection does not ask how to classify a picture more accurately within the known labels; it first asks whether the picture belongs to any known class. The pretrained vision-language model CLIP can match images directly against class descriptions, but an unseen species may still receive a high score for a visually similar in-distribution (ID) class. With few examples, estimating class-conditional feature distributions is also an unreliable way to map this boundary.

Methods such as NegLabel and NegPrompt add negative evidence on the text side, but adding more textual references is not the same as obtaining another informative representation of the image. When all text is scored against a representation optimized to discriminate known classes, a larger vocabulary need not separate inputs that already look alike in that representation. DNMPL preserves the original ID view while learning a controlled departure from it during adaptation. This alternate view does not require separate labels for unknown categories.

**Core Idea**: Compare each of two visual representations of the same image with both ID and negative semantics, then test whether the strongest ID match still dominates the response space formed by all four interactions.

## Method

### Overall Architecture

DNMPL takes a test image and returns an OOD score and a threshold-based ID/OOD decision. During adaptation, Dual Visual Prompt Learning first establishes ID alignment and then learns a complementary negative branch starting from the positive branch. Confusion-Guided Negative Semantics uses predictions from the positive branch and requires no further optimization. At inference, Four-Way Response Aggregation reuses the two cached text prototype banks and computes two visual states and their matching scores for the current image.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Few-shot ID supervision"] --> B["Dual Visual<br/>Prompt Learning"]
    B -->|Positive-branch ID predictions| C["Confusion-Guided<br/>Negative Semantics"]
    V["Labeled ID statistics set"] --> C
    B -->|Trained branches and ID prototypes| D["Four-Way<br/>Response Aggregation"]
    C -->|Cached negative prototypes| D
    X["Test image"] --> D
    D --> Y["OOD score and threshold decision"]
```

### Key Designs

**1. Dual Visual Prompt Learning: learn a complementary view without replacing the original**

MaPLe's multimodal prompts project intermediate-layer text prompts into corresponding image layers. DNMPL uses two sets of visual projection mappings for the same shared text prompts; both branches reuse the frozen CLIP image encoder. The text encoder provides a normalized prototype for each ID class. The image encoder produces normalized positive and negative features for the same image, and their cosine similarities to the text prototypes, scaled by the CLIP logit scale, yield the classification logits.

The positive branch uses few-shot ID labels to train the prompts and positive mappings, preserving discrimination among known classes. The negative branch copies the positive mappings, freezes the shared prompts, positive branch, and backbone, and reverses the direction of the ID cross-entropy update for the negative visual mappings alone. It does not learn prototypes for unknown classes; it learns a view that no longer serves the original ID classification objective in the same way. Training monitors the average cosine distance between the two states within a minibatch and stops at the deviation threshold. That rule neither bounds the distance for individual images nor serves as an inference threshold.

**2. Confusion-Guided Negative Semantics: locate the boundary using confusions among known classes**

Confusion-Guided Negative Semantics (CGNS) uses the positive branch's full class probability distributions on a labeled ID statistics set. For each image, the method adds the distribution to the row of the confusion matrix for its true class. It then zeros the diagonal and selects the three largest off-diagonal entries per row. Classes are ranked globally by how often they are selected, with accumulated confusion scores breaking ties. Even when a prediction is correct, relatively strong responses to other classes can reveal ambiguous directions; hard misclassification counts would discard that evidence.

The top $M$ concepts still come from the ID label space and do not stand in for unknown classes. Each concept is inserted into four fixed negation templates, which the frozen text encoder converts into $4M$ normalized negative prototypes. These are distinct from the learned positive prototypes. The default $M=128$ yields 512 negative prototypes. The original main table uses the labeled ID validation set to build the bank; the appendix separately tests a bank built from the training set alone.

**3. Four-Way Response Aggregation: normalize the strongest ID evidence against competing responses**

At inference, both visual representations are scored against both text prototype banks. Each response group sums the exponentials of its temperature-scaled logits, with temperature $T$. Let $Z_{pp}$, $Z_{pn}$, $Z_{np}$, and $Z_{nn}$ denote those four response masses. The first subscript names the visual state and the second names the semantic bank; $p$ denotes positive vision or ID semantics and $n$ denotes negative vision or negative semantics. The strongest ID logit, $\max_j \ell_j^+(x)$, comes only from the positive-vision/ID-text group. Equation (11) defines:

$$
S(x)=-\frac{\exp\!\left(\max_j \ell_j^+(x)/T\right)}{Z_{pp}(x)+Z_{pn}(x)+Z_{np}(x)+Z_{nn}(x)}.
$$

The numerator is the positive visual branch's strongest ID response, while the denominator includes competing responses from both visual states against both text prototype banks. A score closer to zero means the dominant ID response claims a smaller share of the total mass and thus supplies stronger OOD evidence. Equation (12) sets the threshold at the 95th percentile of ID validation scores and predicts OOD at or above that threshold.

Appendix C treats the negative branch as a reweighting of single-branch ID evidence. The ratio of the two evidence values is determined by the ratio of negative to positive visual response mass. If that response ratio is constant across images, the branch only rescales the evidence and cannot change its ranking; copying the positive branch is one such case. The appendix also bounds the response ratio using each image's observed cosine distance, but the minibatch stopping rule does not impose a common deviation bound on test images.

### A Worked Example

In Figure 1, an ID leopard and a near-OOD margay score 31.32 and 31.30, respectively, against the leopard prototype in the positive branch. In the negative branch, the leopard retains a score of 31.03, but the margay drops to 23.57 against the same prototype, and its highest-scoring ID class changes to jaguar. The two images look nearly identical to one view on this comparison but not to the other.

This class-response gap is not the final score. Rejection depends on the responses of both states against the complete ID and negative banks. Figure 1 does not report all of those responses, so the OOD decision cannot be recovered from these few logits.

### Loss & Training

The positive stage minimizes ID label cross-entropy. The negative stage uses the same cross-entropy with reversed gradients for the negative visual mappings. The backbone is CLIP ViT-B/16, with prompt depth 10 and two context tokens per prompt; the logit scale and response temperature are both 100. The ImageNet-1K positive stage uses SGD for 30 epochs with batch size 32 and learning rate $3.5\times10^{-3}$. Three independent splits of 16 images per class are trained separately and aggregated, not pooled.

The default deviation threshold is $\tau_{\mathrm{dev}}=0.09$. Section 3.2 says to stop when deviation strictly exceeds the threshold, whereas Appendix A and Algorithm S1 select the state once it reaches or exceeds it. Both describe a minibatch monitoring rule, not a per-image constraint.

## Key Experimental Results

### Main Results

Table 1 uses ImageNet-1K as ID. Standard uses iNaturalist, SUN, Places, and Textures. The OODV1.5 near-OOD group uses SSB-Hard and NINCO; the far-OOD group uses iNaturalist, Textures, and OpenImage-O. AUROC measures ranking across thresholds. FPR95 is the fraction of OOD images incorrectly accepted at 95% ID acceptance. Values are within-group macro-averaged percentages, with gains in percentage points. The strongest baseline is determined separately for each metric, excluding DNMPL variants.

| Dataset Group | Metric | Ours | Strongest Compared Few-Shot Baseline | Gain |
|---|---|---:|---|---:|
| Standard | FPR95 ↓ | 22.53 | OSPCoOp: 24.54 | 2.01 |
| Standard | AUROC ↑ | 95.09 | OSPCoOp: 94.68 | 0.41 |
| Near-OOD | FPR95 ↓ | 64.92 | FA: 69.73 | 4.81 |
| Near-OOD | AUROC ↑ | 81.02 | FA: 77.63 | 3.39 |
| Far-OOD | FPR95 ↓ | 19.56 | FA: 23.66 | 4.10 |
| Far-OOD | AUROC ↑ | 95.85 | Local-Prompt+LoCoOp: 94.87 | 0.98 |

On near-OOD, DNMPL obtains 64.92% FPR95 and 81.02% AUROC, outperforming the few-shot baselines in Table 1 but still accepting many near-OOD images at this operating point. In the original main table, visual adaptation uses 16 training images per class, while CGNS uses the 50,000 labeled validation images that also serve as the ID evaluation set. The entire pipeline in that table therefore does not use a strictly 16-shot label budget.

### Ablation Study

Table 4 adds components in sequence. Neither the single-state nor the dual-state row uses the negative semantic bank, so the effect of adding the negative visual state can be examined before the incremental effect of CGNS. This is not a full factorial comparison.

| Config | Standard FPR95 / AUROC (%) | Near-OOD FPR95 / AUROC (%) | Far-OOD FPR95 / AUROC (%) |
|---|---:|---:|---:|
| Positive visual state + ID text | 30.41 / 93.12 | 76.52 / 75.15 | 26.66 / 94.12 |
| Dual visual states + ID text | 23.94 / 94.69 | 67.46 / 79.58 | 19.93 / 95.68 |
| Dual visual states + ID text + CGNS | 22.53 / 95.09 | 64.92 / 81.02 | 19.56 / 95.85 |
| Dual visual states + ID text + CSP | 17.23 / 96.34 | 57.25 / 84.76 | 14.26 / 97.12 |

### Key Findings

- On near-OOD, adding the negative visual state reduces FPR95 by 9.06 percentage points, and CGNS reduces it by another 2.54 points (Table 4). With both visual branches and the semantic banks fixed, cosine distance alone yields 96.32% FPR95 and 32.42% AUROC on near-OOD, showing that the training monitor is not an effective substitute score (Table S5).
- Increasing the number of negative concepts from 32 to 512 lowers near-OOD FPR95 from 66.31% to 63.74%, but the Standard and far-OOD results do not improve in tandem. The authors choose 128 as a cross-group compromise (Table 5).
- Appendix Table S7 rebuilds CGNS from training images only, keeping the rest of the model and scoring setup unchanged, and obtains 63.95% FPR95 and 81.67% AUROC on near-OOD. This separate protocol check does not change the main table's use of validation labels.
- On the highest-confidence half of near-OOD examples, DNMPL has 1.64 percentage points higher AUROC than FA but higher FPR95 (98.47% versus 93.74%, Table S4). Aggregate gains do not mean the fixed-threshold problem is solved on hard examples.

## Highlights & Insights

- The value of two representations lies not in the deviation itself but in how it redistributes evidence against the same semantic references. The appendix's constant-ratio rank invariance offers a simple way to think about when two branches are redundant.
- The negative bank and visual adaptation can be modified independently. Table 4 shows that changing only the semantic bank can further improve results, allowing settings with and without external semantic resources to be compared without attributing all gains to the visual branch.

## Limitations & Future Work

- The authors implement the approach only for ViT-based CLIP. The two visual passes share weights but do not share all the computation of one encoding. Table S8 reports 84.39 ms per batch for one branch and 169.10 ms for DNMPL with cached text, FP32, RTX 4090D, batch size 64, and image loading excluded.
- The budgets and splits for labeled semantic bank construction, threshold calibration, and final ID evaluation should be separated. The appendix's training-only bank removes reliance on validation labels for that bank, but it does not redesign the entire calibration protocol around an independent split.
- Near-OOD here represents natural distribution shifts near the known image labels. The results do not establish that the detector generalizes to other visual backbones or non-image tasks.

## Related Work & Insights

- **vs MaPLe**: MaPLe jointly adapts vision and text through coupled prompts. DNMPL reuses that parameterization to obtain a complementary view of the same image for rejection against known classes.
- **vs MCM**: MCM uses the strongest ID match as its signal. DNMPL preserves the same kind of numerator but broadens the response space used for normalization. Comparing denominators explains the change better than treating the negative branch as a second classifier.
- **vs NegLabel / CSP**: Both strengthen negative semantic references directly. DNMPL can reuse these banks, but such combinations should be reported separately from the CGNS version that does not bring in external information.

## Rating

- Novelty: 4/5. The combination of a controlled negative visual state and cross-modal aggregation goes beyond expanding the semantic references alone.
- Experimental Thoroughness: 4/5. Component and protocol controls are included, but hard subsets and independent calibration remain open issues.
- Writing Quality: 4/5. The appendix complements the scoring equations, though the stopping inequality should be consistent.
- Value: 4/5. The work provides an auditable improvement in image rejection at the cost of an extra visual pass.
