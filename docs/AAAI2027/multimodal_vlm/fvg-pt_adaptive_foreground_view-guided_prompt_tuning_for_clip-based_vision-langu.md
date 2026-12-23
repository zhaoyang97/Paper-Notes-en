---
title: >-
  [Paper Note] FVG-PT: Adaptive Foreground View-Guided Prompt Tuning for CLIP-based Vision-Language Models
description: >-
  [AAAI 2027][Multimodal VLM][Prompt Tuning] FVG-PT uses adaptive foreground distillation and a separate CLIP prior to improve the balance of base- and new-class accuracy.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Prompt Tuning
  - Foreground Distillation
  - Prior Calibration
content_hash: 73052f213ad9361e
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/multimodal_vlm/fvg-pt_adaptive_foreground_view-guided_prompt_tuning_for_clip-based_vision-langu/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/multimodal_vlm/fvg-pt_adaptive_foreground_view-guided_prompt_tuning_for_clip-based_vision-langu/) for clean math rendering, diagrams, and cross-venue search.

# FVG-PT: Adaptive Foreground View-Guided Prompt Tuning for CLIP-based Vision-Language Models

**Conference**: AAAI 2027 (acceptance self-reported by the authors)  
**arXiv**: [2603.08708](https://arxiv.org/abs/2603.08708)  
**Code**: [https://github.com/JREion/FVG-PT](https://github.com/JREion/FVG-PT)  
**Area**: Multimodal VLM  
**Keywords**: prompt tuning, foreground distillation, image-text alignment, prior calibration, few-shot classification  
**Web**: [https://en.papernotes.org/AAAI2027/multimodal_vlm/fvg-pt_adaptive_foreground_view-guided_prompt_tuning_for_clip-based_vision-langu/](https://en.papernotes.org/AAAI2027/multimodal_vlm/fvg-pt_adaptive_foreground_view-guided_prompt_tuning_for_clip-based_vision-langu/)  

## TL;DR

FVG-PT improves base-class classification on frozen, prompt-tuned CLIP backbones with sample-weighted foreground distillation and gives new classes a separate blend of backbone and zero-shot CLIP scores; plugged into CoOp, it raises the reported harmonic mean of base and new accuracies across 11 datasets from 75.09 to 77.76.

## Background & Motivation

CLIP embeds an image and candidate class texts in a shared space and classifies by image-text similarity. CoOp and related methods adapt frozen CLIP by learning a small set of prompt vectors. Even if the image encoder is unchanged, changing the class text can alter which visual evidence drives the final similarity. Figure 1 compares Grad-CAM attribution for CLIP and CoOp on the same images and shows that misclassifications sometimes coincide with a shift from the subject to the background. This is a shift in class-conditioned attribution, not evidence that text prompts rewrite frozen visual encoder weights. Appendix A.2 also compares full-image and foreground predictions using $D_{fg}=\mathrm{KL}(p_{full}\|p_{fg})$. In examples from Caltech101 and Flowers102, lower divergence accompanies higher base-class accuracy; this is an association, not proof of causation.

Forcing a model to rely on the foreground creates two problems. First, a segmentation mask can omit distinctive parts or label almost the entire image as foreground. Removing pixels need not make a prediction more reliable. Second, even an accurate mask may retain evidence useful for training classes while discarding context useful for unseen classes. Context such as scene co-occurrence can be a useful zero-shot cue for CLIP, so stronger base-class foreground attribution can come at the expense of new-class generalization.

**Core idea: use the foreground view as a distillation teacher only to the extent that it helps on the sample, and let new-class predictions bypass the foreground adapters and decide separately how much of the zero-shot CLIP prior to retain.**

## Method

### Overall Architecture

FVG-PT attaches to a frozen, previously tuned backbone and takes the original image and candidate class texts as inputs. During training, the Foreground Reliability Gate estimates the usefulness of an externally segmented foreground view, and Foreground Distillation Compensation uses that score to weight two teacher distributions for training the base-class adapters. Prior Calibration learns in parallel on the same labeled base-class data without consuming the adapters' outputs. At inference time, both branches take the original image alone: the base branch uses compensated scores and the new branch uses calibrated scores, each selecting the highest-scoring class from its own candidate set.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["Image and class texts"] -->|Training: build foreground view| R["Foreground<br/>Reliability Gate"]
    X -->|Full-image and text features| D["Foreground Distillation<br/>Compensation"]
    R -.->|Training only: teacher weights| D
    X -->|Backbone and zero-shot scores| P["Prior Calibration"]
    D -->|Base-class inference| B["Base-class prediction"]
    P -->|New-class inference| N["New-class prediction"]
```

### Key Designs

**1. Foreground Reliability Gate: check whether removing the background helps**

The experiments use pretrained SEEM to generate binary masks offline. The mask is multiplied pixelwise with the original image rather than used to crop and enlarge the object. SEEM can take class-related text queries; for fine-grained datasets such as StanfordCars and OxfordPets, Appendix B.2 uses generic object names such as car and pet instead of asking the segmenter to identify individual models or breeds. The mask is not itself a reliability label: the frozen backbone evaluates both views on the same base-class candidate set, and the gate's binary target is 1 only when the foreground view has strictly lower cross-entropy against the ground-truth class. This measures utility for classification, not agreement with human segmentation annotations.

A two-layer MLP reads three scalars: full-image prediction entropy minus foreground prediction entropy, cosine similarity between the two class probability vectors, and the mask's area as a fraction of the full image. The entropy difference indicates whether masking sharpens the prediction, similarity indicates whether the class preferences diverge substantially, and the area ratio adds geometric information absent from the probabilities. Binary cross-entropy trains the gate to combine these signals into a continuous foreground trust score $r$. The label is used to construct the training target, not fed directly to the gate.

**2. Foreground Distillation Compensation: learn from the foreground while predicting from the full image**

The base branch keeps the original prompt learner and attaches separate two-layer bottleneck adapters to its final visual and textual embeddings. Each adapter predicts a residual that is added back to its input, followed by L2 normalization. The compensated scores are dot products between the resulting image and text embeddings. Residual adaptation avoids relearning the entire representation, and updating the text-side category prototypes means the visual branch does not have to bear the full burden of realignment.

The student always sees the full image. The teachers are two predictions from the frozen backbone, one on the foreground view and one on the full image. Foreground Distillation Compensation weights two KL divergences by the foreground trust score, allowing the base-class adapters to learn foreground evidence from the full image while falling back to the full-image teacher when the mask is unreliable.

$$
\mathcal{L}_{dist}=r\,\mathrm{KL}(p_{fg}\|p_{FDC})+(1-r)\,\mathrm{KL}(p_{full}\|p_{FDC}).
$$

All three distributions use softmax on logits scaled by the distillation temperature. The objective aligns class distributions rather than directly matching masks or Grad-CAM maps. A cross-entropy term on the ground-truth class keeps the student from simply reproducing erroneous teacher rankings. Base-class inference uses neither SEEM nor a newly computed foreground trust score.

**3. Prior Calibration: keep new classes independent of foreground compensation**

The new branch obtains two sets of scores from the same unmasked image: uncompensated logits from the prompt-tuned backbone and zero-shot logits from the original CLIP, which encodes candidate texts with a fixed template. The Backbone Reliability Gate (BRG) is a two-layer MLP that reads the entropy of each temperature-scaled probability vector and their cosine similarity, then outputs a sample-dependent CLIP weight $b$. For example, it can learn to trust CLIP more when CLIP's distribution is sharper than the backbone's; this behavior is not hard-coded.

$$
z_{PC}(x)=(1-b)\,z_{full}(x)+b\,z_{CLIP}(x).
$$

The gate mixes logits, not probabilities. Unlike the Foreground Reliability Gate, BRG does not have a hard target indicating which view won. It learns from base-class cross-entropy on the mixed scores and a KL regularizer from the CLIP distribution to the calibrated distribution. The former rewards discrimination; the latter discourages exclusive reliance on the already adapted backbone. At test time the learned mapping is applied to the new class set without reading the base branch's compensated scores.

### A Worked Example

Consider a photo with a car in the center and parking lines in the background. If SEEM retains the bodywork and the frozen backbone assigns lower ground-truth cross-entropy to the foreground view than to the full image, the sample supplies a positive target for the foreground gate. If another mask cuts off a detail that distinguishes the car model and yields higher foreground cross-entropy, it supplies a negative target. In both cases the student learns to classify the full image, but the foreground distribution receives different distillation weight.

At test time, for a candidate set of training car models, the system selects a class using compensated image-text scores. For an unseen candidate set, it scores the same unmasked image against the new classes with both the backbone and zero-shot CLIP, then lets BRG blend the scores. This is a mechanism illustration, not a reported test case, and there is no automatic step to decide which branch owns the candidate classes.

### Loss & Training

The base branch optimizes classification cross-entropy, binary cross-entropy for the foreground gate, and weighted distillation. Prior Calibration has its own classification cross-entropy and KL regularizer toward CLIP. The tuned backbone and original CLIP are frozen. Even with both sets of added modules trained concurrently, Prior Calibration does not back-propagate through the foreground adapters. The main setting uses 16 shots per class, 10 epochs, a learning rate of 0.0035, a distillation temperature of 2.0, and hidden dimensions of 64 for adapters and 32 for the gates.

The main text gives a distillation weight of 10.0; Appendix B.1 specifies 5.0 for MMRL. The standard cross-dataset setting in Appendix B.1 trains on all ImageNet classes for 5 epochs. Appendix D also mentions the 20-epoch CoOp–EuroSAT exception in connection with both Tables 1 and 2, but the Table 2 protocol trains on ImageNet only, so this wording does not establish that the model was retuned on a target dataset. The Table 1 exception can be checked directly against the numbers in Appendix Table 17.

## Key Experimental Results

### Main Results

The base-to-new evaluation in Table 1 uses only base-class training samples from each dataset and tests separately with base and new candidate sets. The figures below are the reported summaries over 11 datasets. HM is the harmonic mean of base and new accuracies, $2BN/(B+N)$, where $B$ and $N$ are the respective accuracies. The arrows compare each backbone before and after adding FVG-PT; changes are in percentage points. The last column uses a separate protocol (Table 2): train on ImageNet and perform zero-shot classification on the other 10 datasets.

| Backbone | Base accuracy | New accuracy | HM | HM gain | Mean cross-dataset target accuracy |
|---|---:|---:|---:|---:|---:|
| CoOp | 80.94 → 82.40 | 70.03 → 73.62 | 75.09 → 77.76 | +2.67 | 64.57 → 65.72 |
| KgCoOp | 80.28 → 82.06 | 73.75 → 74.51 | 76.88 → 78.10 | +1.22 | 65.41 → 65.82 |
| PromptSRC | 80.81 → 81.21 | 73.98 → 74.82 | 77.24 → 77.89 | +0.65 | 64.76 → 65.03 |
| MMRL | 85.51 → 86.04 | 75.33 → 76.06 | 80.10 → 80.75 | +0.65 | 66.47 → 66.99 |

All four prompt-tuned backbones improve in aggregate base accuracy, new accuracy, and HM across the 11 datasets, but not on every dataset. For instance, CoOp's HM on Food101 falls from 90.81 to 90.57. The cross-dataset mean gains likewise do not apply to every target: MMRL falls from 91.63 to 91.14 on OxfordPets.

### Ablation Study

Table 3 isolates the Foreground Reliability Gate (FRG), Foreground Distillation Compensation (FDC), and Prior Calibration (PC) on CoOp. Rows without PC are ablation configurations, not the full method's new-class inference path.

| Config | Base accuracy | New accuracy | HM | HM gain over CoOp |
|---|---:|---:|---:|---:|
| CoOp | 80.94 | 70.03 | 75.09 | Baseline |
| FDC only | 81.04 | 63.14 | 70.98 | −4.11 |
| PC only | 80.94 | 73.62 | 77.11 | +2.02 |
| FRG + FDC | 82.40 | 63.45 | 71.69 | −3.40 |
| FDC + PC | 81.04 | 73.62 | 77.15 | +2.06 |
| FRG + FDC + PC | 82.40 | 73.62 | 77.76 | +2.67 |

### Key Findings

- With PC enabled, adding FRG raises base accuracy from 81.04 to 82.40 while new accuracy stays at 73.62. With FDC alone, new accuracy falls from CoOp's 70.03 to 63.14. Foreground guidance and new-class generalization do not automatically improve together; decoupling the paths matters to the full result.
- Mean foreground trust scores in Table 5 are 0.415 on StanfordCars, 0.104 on DTD, and 0.181 on EuroSAT. This is consistent with the difficulty of defining a single foreground in textures and remote-sensing scenes, but trust is not an independently measured mask accuracy.
- In Appendix Table 17, FVG-PT with CoOp achieves 72.62 base accuracy on EuroSAT at 10 epochs, below CoOp's 88.43 at the same epoch count. At 20 epochs the scores are 89.76 and 88.90. The appendix reports a +10.27 HM gain for 70.67, but subtracting the tabulated 20-epoch CoOp score of 60.36 yields +10.31. The raw scores are retained here without treating the reported gain as an exact same-epoch comparison.

## Highlights & Insights

- The foreground view is a teacher that can be downweighted rather than a mandatory modification to the inference input. In fine-grained classification, the full-image teacher can preserve evidence from texture, proportions, or context without assuming the segmenter always knows best.
- The gates solve different problems: one checks whether removing the background helps with known classes; the other allocates weight between the backbone and a zero-shot prior. The separation makes it possible to see improvements on base and new classes individually in Table 3, not just as one HM score.

## Limitations & Future Work

- The method requires a text branch and does not directly attach to vision-only methods such as VPT. It also needs foreground masks during training. DTD and EuroSAT illustrate that lowering the trust score can reduce misleading guidance when there is no clear subject, but does not produce a better mask.
- The protocol supplies either a base or a new candidate set at test time. It does not evaluate routing or score comparability across branches when both types of class are candidates. A joint-candidate test could evaluate routing with shared calibration and report the cost of misrouting separately.
- In the Flowers102 base-class experiment, Table 6 reports a decrease in tuning throughput from 87.52 to 84.86 FPS, while the accompanying text claims a tuning-speed advantage. Appendix Table 16 reports a different measurement on ImageNet. These figures do not establish a universal speedup, and base-class inference throughput does not measure new-class inference cost.

## Related Work & Insights

- **vs CoOp**: CoOp learns textual context for class names. FVG-PT keeps the learned prompts and applies a training-view constraint to the final image and text embeddings. The same interface supports MMRL, which inserts modules in intermediate encoder layers.
- **vs ProGrad and DAPT-S**: ProGrad constrains prompt optimization through gradient direction; DAPT-S introduces explicit foreground cues. FVG-PT also uses explicit foreground cues, but learns per-image trust from full-image versus foreground classification performance and preserves an independent prior-calibration path for new classes.

## Rating

- Novelty: 4/5. The main contribution is to separate sample-level foreground reliability from new-class prior calibration.
- Experimental Thoroughness: 4/5. Multiple backbones, two transfer protocols, and failure cases are informative, but mixed candidate sets are not covered.
- Writing Quality: 4/5. The training and inference paths are clear, but some training settings and throughput claims need to be cross-checked against the appendix.
- Value: 4/5. The method provides a portable few-shot improvement for prompt learners that keep both image and text encoders.
