---
title: >-
  [Paper Note] ReGMI: Refreshable Gradient-Matched Distilled Images for Class-Incremental Learning
description: >-
  [AAAI 2027 (acceptance reported by the authors; not independently verified)][Model Compression][class-incremental learning] ReGMI stores one refreshable distilled image per seen class to coordinate LoRA updates and retrain the classifier, obtaining the highest reported final and average incremental accuracy in the ImageNet-R comparisons with 5, 10, and 20 tasks.
tags:
  - "AAAI 2027 (acceptance reported by the authors; not independently verified)"
  - "Model Compression"
  - "class-incremental learning"
  - "dataset distillation"
  - "gradient matching"
  - "LoRA"
  - "exemplar replay"
content_hash: 1f129f2199047be8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/model_compression/regmi_refreshable_gradient-matched_distilled_images_for_class-incremental_learni/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/model_compression/regmi_refreshable_gradient-matched_distilled_images_for_class-incremental_learni/) for clean math rendering, diagrams, and cross-venue search.

# ReGMI: Refreshable Gradient-Matched Distilled Images for Class-Incremental Learning

**Conference**: AAAI 2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.06853](https://arxiv.org/abs/2612.06853)  
**Area**: Model Compression  
**Keywords**: class-incremental learning, dataset distillation, gradient matching, LoRA, exemplar replay  
**Web**: [https://en.papernotes.org/AAAI2027/model_compression/regmi_refreshable_gradient-matched_distilled_images_for_class-incremental_learni/](https://en.papernotes.org/AAAI2027/model_compression/regmi_refreshable_gradient-matched_distilled_images_for_class-incremental_learni/)  

## TL;DR

ReGMI stores one refreshable distilled image per seen class to coordinate LoRA updates and retrain the classifier, obtaining the highest reported final and average incremental accuracy in the ImageNet-R comparisons with 5, 10, and 20 tasks.

## Background & Motivation

Class-incremental learning requires a classifier to learn new classes in batches without receiving a task ID at test time: it must choose a label from all the classes seen so far. Methods such as iCaRL retain real examples for replay. Class prototypes and stored gradients are smaller, but they fix the representation or parameter coordinates as they were when those summaries were created. Even with most pretrained weights frozen, subsequent LoRA updates can change how the backbone encodes the same image.

Storing synthetic images separates what is stored from how the current model uses it to produce a training signal. Images can be re-encoded, but that does not make their gradients reliable across stages: pixels that induced a useful direction under one backbone state may no longer do so after adaptation. And even when individual images still provide useful signals, gradients from different tasks can cancel.

**Core idea: recompute and coordinate old-task gradients from fixed distilled images during each task, then refresh the images against the updated backbone and pass that replay memory to the next stage.**

## Method

### Overall Architecture

Stage $t$ takes real images from the new classes and distilled memory finalized at the previous stage. Gradient coordination first supplies old- and new-task signals to the same LoRA parameters. Once adaptation is complete, the backbone is frozen for two task-end operations: new-class image generation and old-class image refresh. The consolidated memory is used for classifier retraining and stored for the next stage. At inference time, the trained backbone and unified head score all seen classes for an input image without consulting the replay memory or a task ID.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["New real images and old memory"] --> B["Gradient coordination"]
    B --> C["New-class image generation"]
    B --> D["Old-class image refresh"]
    C --> M["Consolidated distilled memory"]
    D --> M
    M --> E["Classifier retraining"]
    M -.->|Replay in the next task| B
    E -->|Model only at inference| F["Scores for seen classes"]
```

### Key Designs

**1. Gradient coordination: measure task interference in the current LoRA coordinates**

Gradient coordination recomputes each old task's proxy gradient from its distilled images under the current backbone, then adds a weighted copy of the old-gradient convex hull's nearest point to the origin to the new-task gradient. Within a task, the images are fixed while the backbone's LoRA parameters change. The new task uses the current classifier head, and each old task uses its own retained head; both branches use CosFace. They all differentiate with respect to the same current set of LoRA parameters, not a separate set associated with each old head. The gradients can therefore be compared and combined directly, without aligning historical parameter spaces.

Let the columns of $G$ be the old-task proxy gradients and let $\Delta$ be the simplex of old-task weights. The worst-case alignment problem in Eq. (12) reduces to a minimum-norm combination; Eq. (13) then adds the current-task gradient:

$$
\alpha^\star\in\arg\min_{\alpha\in\Delta}\tfrac12\|G\alpha\|_2^2,\qquad
v^\star=G\alpha^\star,\qquad g_{\mathrm{final}}=g_{\mathrm{cur}}+\beta v^\star.
$$

The convex projection property makes nonzero $-v^\star$ a common first-order descent direction for the old-task proxy losses. With one old task, $v^\star$ is its proxy gradient; if the convex hull contains the origin, the preservation term is zero. At the first stage there are no old tasks, so training uses the current task alone. This geometric result applies only to the preservation term and proxy losses: the addition of the current gradient removes the guarantee of descent on every old-task loss, let alone on discarded real images.

**2. New-class image generation: preserve class learning signals with a random linear probe**

After adaptation, ReGMI freezes the feature extractor. At each step, it samples a temporary linear head and uses the same head to compute cross-entropy gradients on the real and synthetic images of a new class. Minimizing the cosine distance between the two gradients (one minus cosine similarity) updates only the synthetic pixels; the head itself takes no training step. Matching is performed on head gradient directions, not on backbone or LoRA gradients, and does not require the gradient norms to agree.

A single example's linear-head gradient is the outer product of its feature vector and classification residual. The mean gradient of the real images thus reflects both their features and how the same probe errs on different examples. Resampling the probe discourages the image from encoding just one head state without requiring an unrolled training trajectory. Generation starts from a $1\times1$ canvas and gradually adds higher-resolution residual levels. The active levels are upsampled and summed for decoding. Fitting coarse scales first is intended to reduce backbone-specific artifacts that can arise when full-resolution pixels are optimized directly.

**3. Old-class image refresh: match gradients, class centers, and local features across backbones**

The teacher pairs the old image with the previous backbone; the student pairs a trainable copy with the current backbone. Both branches apply the same sampled augmentation before producing gradients with a shared temporary head. The teacher gradient is detached; back-propagation through the student branch updates the pixels. Sharing the augmentation avoids forcing the two branches to compensate for unrelated view differences. The goal is to recover a similar classifier update under the new backbone, not to reconstruct discarded real images.

Gradient directions alone do not constrain local representations, so refresh also matches two kinds of features. For class centers, new classes use the current mean of their real features. For old classes, the mean feature shift measured on current-task real images across the two backbones is added to the stored center, giving a detached target in the current feature space. For normalized patch tokens at corresponding positions, the penalty on the old-to-new difference increases with the angle between the current patch token and current class token. The terms constrain the classifier learning direction, global class location, and local representation, respectively. The old-class center shift is estimated using the new task, not remeasured on old real images.

**4. Classifier retraining: correct old–new decision boundaries with one image per class**

New images and refreshed old images form the memory for the seen classes. ReGMI freezes the adapted backbone and retrains only the unified classifier on these images with mean cross-entropy. During adaptation, real images cover only the new classes; during retraining, each seen class has one example. This changes the decision boundary without changing the backbone. The retrained classifier is not the random probe used for distillation.

### Loss & Training

The paper uses ViT-B/16-IN21K with rank-32 LoRA on the key and value projections. Backbone adaptation runs for 20 epochs on the first task and 10 on each subsequent task, using SGD with an initial learning rate of 0.01 and cosine annealing. Gradient coordination uses $\beta=0.5$, and classifier retraining uses SGD with a learning rate of 0.01.

New-class image optimization uses a learning rate of 0.002, running for 5000 iterations in the 5-task protocol and 3500 in the 10- and 20-task protocols. The progressive pyramid reaches $256\times256$; the final memory stores one $224\times224$ RGB FP8 tensor per class. Old-image refresh runs for 60 iterations at a learning rate of $5\times10^{-4}$ with the gradient, class-center, and patch losses, and the stored pixels stay fixed once the next task begins. The three operations act on different variables: LoRA for coordinated adaptation, pixels for distillation, and the unified head for retraining.

## Key Experimental Results

### Main Results

Final average accuracy $A_{\mathrm{Last}}$ averages task accuracies after the last stage. Average incremental accuracy $A_{\mathrm{Avg}}$ first averages over all seen tasks at each stage, then averages across stages. Classes are disjoint between tasks on each dataset, and no task ID is supplied at test time. ReGMI reports means across three seeds. The table selects means from Tables 1–2 and gives final / average incremental accuracy in each cell. The strongest reported baseline is selected separately for each metric and can come from different methods.

| Dataset (tasks) | ReGMI (%) | Strongest reported baseline (%) | Difference (points) |
|---|---:|---|---:|
| ImageNet-R (5) | 82.78 / 87.35 | 81.01 SLCA / 84.25 SSIAT | +1.77 / +3.10 |
| ImageNet-R (10) | 82.22 / 86.18 | 81.17 ARCL-ViT / 85.10 CL-LoRA | +1.05 / +1.08 |
| ImageNet-R (20) | 79.83 / 84.40 | 79.40 ARCL-ViT / 83.45 CL-LoRA | +0.43 / +0.95 |
| ImageNet-A (10) | 63.88 / 73.35 | 62.65 / 71.14 SSIAT | +1.23 / +2.21 |
| CUB-200 (10) | 91.72 / 94.23 | 89.97 MOS / 93.67 SSIAT | +1.75 / +0.56 |
| CIFAR-100 (5) | 92.62 / 95.14 | 92.31 MOS / 94.46 InfLoRA+CA | +0.31 / +0.68 |
| CIFAR-100 (10) | 91.75 / 94.16 | 91.53 MOS / 94.27 SSIAT | +0.22 / -0.11 |
| CIFAR-100 (20) | 90.44 / 93.87 | 90.39 InfLoRA+CA / 93.52 SSIAT | +0.05 / +0.35 |

On 10-task ImageNet-A, final accuracy rose from 53.87% to 63.88% with classifier retraining, while both configurations used the same backbone adaptation procedure. In contrast, the method did not lead in average incremental accuracy on 10-task CIFAR-100. Small differences in the means do not establish statistical significance.

### Ablation Study

Paper Table 3 **adds components cumulatively** rather than removing them one at a time from the full model. The entries below are means. In Tables 1 and 3, the full model has the same final mean of 82.22% on 10-task ImageNet-R, but the reported spreads differ (±0.29 and ±0.07, respectively) and should not be interchanged.

| Cumulative config | ImageNet-R, 10 tasks: final / avg. incremental (%) | CIFAR-100, 5 tasks: final / avg. incremental (%) |
|---|---:|---:|
| Base | 79.36 / 84.58 | 86.19 / 89.22 |
| +New-class image generation | 80.81 / 85.47 | 88.24 / 91.09 |
| +Old-class image refresh | 81.20 / 85.52 | 90.33 / 92.12 |
| +Gradient coordination | 81.83 / 85.88 | 92.39 / 94.52 |
| +Classifier retraining | 82.22 / 86.18 | 92.62 / 95.14 |

### Key Findings

- **Refresh makes the memory more useful for linear classification.** The Distilled Memory Fidelity Benchmark (DMFB) freezes the learned backbone at the end of each stage, discards the original head, trains a new linear head only on distilled-image features, and measures top-1 accuracy on real test images from all seen classes. Average takes the mean over stages. This measures the utility of memory given a learned backbone, not the ability to train a model from scratch.
- **The refresh benefit can grow across stages.** For 5-task ImageNet-R in Table 5, the refreshed probe's lead over the unrefreshed probe grows from 5.37 points at Task 1 to 14.80 at Task 4. The final probe scores are 78.93% versus 64.13%, with the former 3.72 points below the full model's 82.65% in the same table. Table 2 gives 82.78% for the full model under the same protocol; the gap here uses Table 5's own reference. The corresponding final CIFAR-100 probe scores in Table 5 are 88.88% versus 83.10%.
- **Replacing replay images helps, but does not isolate a new training mechanism.** In Figure 3's CIFAR-100 experiment, replacing only the host learners' real replay images improves final accuracy by 1.81, 1.24, and 2.03 points for ER, ER-ACE, and DER++, respectively. Their task granularities differ, so the results support reuse of the distilled images but do not rank the three hosts.

## Highlights & Insights

- These images act both as training examples for recomputing gradients under a new backbone and as class-balanced examples for classifier retraining. One memory serves both uses, but the losses and optimized variables differ.
- Separating the old-task preservation gradient from the current-task gradient makes the scope of the minimum-norm result explicit. A common descent direction from the solver is not a guarantee about the full LoRA update.
- A fresh-head probe separates whether the memory can teach a decision boundary from whether the original head has already absorbed the relevant information. The same setup could compare alternative replay representations, provided the encoder and training protocol are held fixed.

## Limitations & Future Work

- The image replay payload for 200 ImageNet-R classes is 30.11 MB, versus 602.11 MB for iCaRL in Table 4. The accounting excludes retained classifier heads, class centers, the reference backbone, peak GPU memory, and temporary optimization state. It also says nothing about generation or refresh runtime. A follow-up could compare real replay, feature replay, and ReGMI under matched total memory and wall-clock budgets.
- The teacher itself approximates the old real data, so errors can accumulate across refreshes. The new task's average feature shift need not apply to every old class. Measuring long-term degradation per task and comparing fixed refresh, drift-triggered refresh, and multi-image memory under a fixed storage budget would test these assumptions.
- Table 5 gives 97.90% and 96.90% for CIFAR-100 Task 0 probes with and without refresh, although no historical images are available to refresh at the initial stage. The difference is unexplained and should not be attributed to historical refresh. The cache includes the caption for Appendix A but not the images themselves, so it does not support a judgment about their visual quality.

## Related Work & Insights

- **vs LGM**: Both match linear-head gradients over pretrained features and use a multiscale image parameterization. ReGMI additionally addresses cross-task backbone drift by transferring supervision from the old backbone and old distilled images to the current backbone and trainable image copies.
- **vs iCaRL and prior Pareto replay**: iCaRL retains real exemplars and classifies by nearest class mean; prior Pareto replay can estimate old-task gradients from real replay samples. ReGMI estimates proxy gradients from synthetic images in shared LoRA coordinates and predicts with a unified head, trading an extra distillation procedure and approximate historical supervision for compact image replay.

## Rating

- Novelty: 4/5. Cross-backbone refresh is integrated into class-incremental training; linear gradient matching and minimum-norm optimization have precedents.
- Experimental Thoroughness: 4/5. Four datasets, cumulative ablations, and memory probes provide complementary evidence, but an end-to-end cost comparison is missing.
- Writing Quality: 4/5. Transitions between task-internal and task-end states are clear; some cross-table and initial-stage probe discrepancies need clarification.
- Value: 4/5. The work offers a concrete replay design for continual adaptation without storing historical real images.
