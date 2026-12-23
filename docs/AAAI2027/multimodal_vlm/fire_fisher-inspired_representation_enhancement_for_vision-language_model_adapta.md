---
title: >-
  [Paper Note] FIRE: Fisher-Inspired Representation Enhancement for Vision-Language Model Adaptation
description: >-
  [AAAI 2027][Multimodal VLM][Bounded Calibration] FIRE retrieves class semantics from frozen memory to bound logit corrections, reaching 81.68% average harmonic mean on base-to-novel recognition.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Empirical Fisher Information
  - Hierarchical Retrieval
  - Bounded Calibration
content_hash: d72e9d4fd8f0e086
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/multimodal_vlm/fire_fisher-inspired_representation_enhancement_for_vision-language_model_adapta/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/multimodal_vlm/fire_fisher-inspired_representation_enhancement_for_vision-language_model_adapta/) for clean math rendering, diagrams, and cross-venue search.

# FIRE: Fisher-Inspired Representation Enhancement for Vision-Language Model Adaptation

**Conference**: AAAI 2027 (acceptance author-reported, not independently verified)  
**arXiv**: [2612.04957](https://arxiv.org/abs/2612.04957)  
**Area**: Multimodal VLM  
**Keywords**: Vision-language model adaptation, empirical Fisher information, multimodal memory, hierarchical retrieval, bounded calibration  
**Web**: [https://en.papernotes.org/AAAI2027/multimodal_vlm/fire_fisher-inspired_representation_enhancement_for_vision-language_model_adapta/](https://en.papernotes.org/AAAI2027/multimodal_vlm/fire_fisher-inspired_representation_enhancement_for_vision-language_model_adapta/)  

## TL;DR

FIRE retrieves image-relevant semantics from a frozen multimodal memory and uses image–text agreement to bound a lightweight correction to class scores, reaching an average harmonic mean of 81.68% in base-to-novel evaluation across 11 datasets.

## Background & Motivation

CLIP embeds images and class text in a shared space, but it does not always capture the subtle visual differences that matter for downstream tasks. CoOp learns continuous prompts for base classes, and MaPLe extends prompt learning to both the visual and textual pathways. Another option, used by APEX, is to bring in external descriptions that supply appearance and context missing from short class names. The difficulty is that labeled images are available for base classes but not novel ones. A correction that works on base classes may not transfer if applied indiscriminately to every query.

The authors examine the local loss sensitivity of trained models, averaging per-example squared gradients and normalizing by the number of parameters in each pathway. In Fig. 1, MMA uses no external text and has relatively similar sensitivity across pathways on base classes, but the gap widens on novel classes. APEX, which uses external descriptions, shows a larger gap on both splits. This comparison does not isolate text injection as the cause of the imbalance, nor does it reveal which modality matters more for a prediction.

The question is not how much text enters the system, but how it changes a prediction for a particular image. The class descriptions can remain available even when the retrieved semantics disagree with the image and the adapted branch should make only a small correction. **Core Idea: store external semantics in frozen memory, retrieve evidence relevant to the image, and constrain the calibration weight according to how closely that evidence agrees with the image.**

## Method

### Overall Architecture

FIRE builds a frozen multimodal memory for the active label set and uses a frozen CLIP image embedding for coarse-to-fine retrieval. Retrieved evidence feeds consistency-guided bounded calibration: the retrieved text determines how two scoring branches are combined, and the model still produces scores for the entire active label set. Only base-class supervision updates the channel-wise calibration parameters; at inference time, the memory and index are rebuilt offline for the evaluation label set without updating those parameters.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Class descriptions and<br/>available labeled images"] --> B["Frozen Multimodal Memory"]
    B --> C["Coarse-to-Fine Retrieval"]
    Q["Frozen CLIP<br/>image embedding"] --> C
    C -->|Retrieved textual values| D["Consistency-Guided<br/>Bounded Calibration"]
    B -->|All class textual values| D
    Q --> D
    D --> E["Class scores and prediction"]
    E -.->|Training only| L["Base-class supervision"]
```

### Key Designs

**1. Frozen Multimodal Memory: use image and text to find entries, but read only text**

Class names are often short, but storing each description separately gives classes with more descriptions more slots in the retrieval bank. Following CuPL, FIRE uses GPT-3 offline to generate descriptions of appearance, attributes, or context. It encodes them with the frozen text encoder, then averages and normalizes them into one textual value per class. Appendix A.5 notes that description counts can vary by dataset and that missing descriptions fall back to a hand-crafted template. The descriptions are prepared in advance; no language model is called at test time.

For a class with labeled training images, FIRE averages and normalizes their frozen encodings to obtain a visual prototype. It adds that prototype to the textual value and normalizes the sum to form the retrieval key. Classes without labeled training images use the textual value directly as their key. Separating keys from values lets base-class images help locate neighbors without mixing their features into the retrieved textual semantics. It also lets novel classes use the same retrieval procedure with descriptions alone. Rebuilding the bank offline for the active label set does not require labeled target images: in cross-dataset transfer, for example, target classes use text-only keys, and the calibration parameters—not the retrieval bank—carry over from the source domain.

**2. Coarse-to-Fine Retrieval: screen semantic groups before comparing class-level keys**

The frozen image embedding is used for both classification and evidence retrieval. Offline, FIRE partitions keys into nonoverlapping groups using K-means and represents each group by the normalized mean of its keys. For an image, it ranks group centroids by cosine similarity, retains the top $R$ groups, and pools their entries into a candidate set. It then scores the original keys individually and retrieves at most $K$ entries, or all candidates if fewer are available. Group screening reduces key-level comparisons but need not preserve the globally closest key, unlike an exact search over the full bank.

The fine stage returns entry indices, not aggregation weights or a shortlist of permissible predictions. FIRE reads the corresponding textual values, averages them uniformly, and normalizes the result. A high score for a fused key therefore does not amplify its textual value a second time. Even if the correct class is screened out during retrieval, it can still win when the model scores all active classes.

**3. Consistency-Guided Bounded Calibration: use image–text agreement to control the logit residual**

FIRE forms an instance-conditioned semantic reference from the retrieved textual values and uses its cosine similarity with the frozen image embedding to set the calibration weight, rather than treating a retrieved class as the prediction. Let $q_i$ be the normalized image embedding and $\hat t_i$ the normalized textual reference. The consistency coefficient is $\rho_i=(1+q_i^\top\hat t_i)/2$. It maps cosine similarity into $[0,1]$ and measures agreement between the retrieved semantics and the image, not the probability of a correct prediction.

The frozen scoring branch compares the original image embedding with the description-based textual values of all classes. This anchor receives no parameter updates, but it is not identical to the zero-shot CLIP baseline based on hand-crafted prompts. The calibrated branch separately scales and shifts the image and text features channel-wise, renormalizes them, and computes dot-product logits using the same frozen CLIP logit scale. The four modulation vectors each have $D$ dimensions and are shared across examples and classes. With frozen and calibrated scores $z^0_{i,c}$ and $z^{\mathrm{cal}}_{i,c}$, respectively, the output is:

$$
z_{i,c}=z^0_{i,c}+\alpha\rho_i\bigl(z^{\mathrm{cal}}_{i,c}-z^0_{i,c}\bigr),\qquad \alpha\in[0,1].
$$

All classes for a given image share the same mixing weight $\alpha\rho_i$. Low consistency moves the scores closer to the frozen branch; even at maximum consistency, the calibrated branch receives weight no greater than $\alpha$. This bounds the residual mixing coefficient, not the loss of accuracy: a small correction can still reverse two nearly tied scores.

### A Worked Example

Consider an image of an aircraft from a novel class (an illustration, not a result from the paper). If the aircraft type has no labeled training images, its class descriptions provide a text-only key. After encoding the input image, the default setup retains the 2 closest groups and reads textual values from at most 4 entries. If these descriptions capture wing and fuselage features consistent with the image, the calibrated scores can receive more weight. If they conflict and their average agrees poorly with the image, the scores stay closer to the frozen branch. Retrieval only controls the blend; the prediction is still the highest-scoring class among all candidate aircraft types.

### Loss & Training

Cross-entropy on base classes is applied to the final mixed logits, rather than training two classifiers separately. Scaling vectors start at 1 and shift vectors at 0, so both branches initially produce identical logits. Appendix A.1 uses frozen CLIP ViT-B/16 ($D=512$) and updates $4D=2{,}048$ scalars using AdamW, cosine learning-rate scheduling, one epoch of constant warmup, and mixed precision. Defaults are $G=10$, $R=2$, $K=4$, and $\alpha=0.7$. Base-to-novel training uses 16 images per base class, and results are averaged over 3 random seeds.

Empirical Fisher information is not used in training, retrieval, or inference. For diagnosis, the authors compute per-example cross-entropy gradients from the deployed logits on labeled images. For each pathway, the squared gradient norm is averaged over examples and divided by the number of trainable parameters in that pathway. With the resulting mean gradient energies $\bar F_v$ and $\bar F_t$, the diagnostic is:

$$
\delta=\log_{10}\frac{\bar F_t+\epsilon}{\bar F_v+\epsilon},\qquad
\Delta|\delta|=|\delta_{\mathrm{novel}}|-|\delta_{\mathrm{base}}|.
$$

$\epsilon$ is only for numerical stability. Positive $\delta$ indicates greater per-parameter gradient energy in the textual pathway, and its magnitude reflects asymmetry between the two pathways. Appendix B uses 512 shuffled test images per dataset and split for full-precision diagnosis, computing novel-class gradients only after training. Parameterization, scaling, and mixing differ across methods, so this statistic is neither a comparison of absolute gradients across methods nor a causal attribution.

## Key Experimental Results

### Main Results

Base and novel figures are top-1 accuracies on their respective splits; HM is their harmonic mean. Across 11 datasets, FIRE records average base accuracy, novel accuracy, and HM of 85.92%, 78.12%, and 81.68%, respectively. The comparison below uses Tables 1–3 and gives differences in percentage points. Cross-dataset and domain-generalization averages cover only the 10 target datasets and 4 ImageNet variants, respectively.

| Dataset / Protocol | Metric | Ours | Strongest Baseline in Table | Gain |
|---|---|---:|---|---:|
| Base-to-novel, 11-dataset mean | Base accuracy | 85.92% | 2SFS 85.55% | +0.37 |
| Base-to-novel, 11-dataset mean | Novel accuracy | 78.12% | RMAdapter 77.36% | +0.76 |
| Base-to-novel, 11-dataset mean | HM | 81.68% | MMA++ 80.81% | +0.87 |
| EuroSAT | HM | 91.55% | APEX 85.88% | +5.67 |
| FGVC Aircraft | HM | 42.49% | MMA++ 42.70% | −0.21 |
| Cross-dataset transfer | Mean target accuracy | 67.84% | HPT 67.74% | +0.10 |
| Domain generalization | Mean target accuracy | 60.97% | HPT / RMAdapter 60.71% | +0.26 |

Some strongest-baseline claims in §4.2 differ from Table 1, and the Aircraft comparison in Appendix C.1 omits MMA++ from Table 1. The table above does not mix these baseline sets. For cross-dataset transfer, Table 2 gives 67.84%, while §4.3 gives 68.22% without explaining the discrepancy. Cross-dataset adaptation does not use target images, but the candidate class names are known and used to generate descriptions offline.

### Ablation Study

Table 4 adds components sequentially on EuroSAT, DTD, FGVC Aircraft, and UCF101, not on all 11 datasets. The authors identify these four as particularly sensitive to the fusion strategy.

| Config | Base Accuracy | Novel Accuracy | HM | Note |
|---|---:|---:|---:|---|
| CLIP | 51.86% | 59.44% | 55.34% | Zero-shot baseline |
| Add memory | 68.53% | 62.78% | 65.53% | HM +10.19 percentage points over baseline |
| Add cross-modal calibration | 71.73% | 65.39% | 68.41% | Further HM gain of 2.88 percentage points in Table 4 |
| Add coarse-to-fine retrieval (full model) | 79.24% | 67.73% | 72.94% | Further HM gain of 4.53 percentage points |

Section 4.6 reports 77.73% / 65.93% / 71.35% for the intermediate calibration configuration, which differs from Table 4. The table above does not attempt to reconcile the two. A sequential ablation measures increments in a given order, not the independent effect of each component in arbitrary combinations.

### Key Findings

- Fig. 1(b) displays mean $|\delta|$ changing from base to novel as follows: FIRE 0.094 → 0.142, MMA 0.210 → 0.314, and APEX 2.572 → 2.189. FIRE is lower on both splits; APEX narrows the gap but still has greater absolute imbalance. The diagnostic does not establish that lowering $|\delta|$ improves accuracy.
- Table 5 reports 72.94% HM at $K=4$ and $\alpha=0.7$ on the four-dataset subset. Increasing to $K=6$ or $\alpha=1.0$ results in 72.71% and 72.61% HM, respectively. Stronger or more extensive evidence injection does not keep improving novel-class performance.
- Appendix C.2 reports mean accuracies of 73.53%, 76.26%, 79.14%, 81.75%, and 84.47% with 1, 2, 4, 8, and 16 labeled examples per class, respectively, above the comparisons shown in Fig. 6. The few-shot comparison excludes APEX, RMAdapter, HPT, and ProLoG, which did not report results for the same setting.
- In Table 6, FIRE reaches 1,469 FPS at batch size 100, below PromptSRC at 1,764 FPS but above MMA++ at 654 FPS. Both branches share a single image-encoding pass, but few trainable parameters do not eliminate the cost of retrieval, calibration, or a second score computation.

## Highlights & Insights

- **Retrieval and prediction are separate decisions.** Fused keys help locate supporting evidence, while frozen descriptions provide a common interface that extends to novel classes. Treating retrieval results as evidence rather than a prediction shortlist means a missed retrieval does not directly remove the correct label.
- **Lightweight calibration leaves a clear fallback.** The trainable vectors determine how to change the comparison space, while frozen agreement determines how much correction to allow; the two need not be learned together. For a new label space, the evidence bank can be rebuilt offline while holding calibration fixed to see whether source-domain gains transfer.
- **Diagnosis is a check, not an extra objective.** The gradient-sensitivity plots and classification results answer different questions: the former reports local differences in gradient energy between pathways; the latter shows how well the adapted model recognizes the actual labels.

## Limitations & Future Work

- The authors only validate CLIP-based image classification. For large vision-language models or generative tasks, class descriptions, full-label logits, and a shared gate may not map directly onto the generation process.
- The anchor depends on description quality, and cosine agreement is not confidence. A controlled comparison with matched description coverage and training budgets could replace some descriptions deliberately and quantify the separate effects of misleading text and missed retrievals.
- Appendix A.1 specifies a default of $G=10$ but does not state how to form nonempty groups when the active label set has fewer than 10 classes. For example, EuroSAT has only 10 classes in total, and base and novel classes are subsets. This edge case needs verification before treating the default as universally applicable.
- The Flowers102 t-SNE plots describe a two-dimensional view. To test structure preservation in the original space, one could measure neighborhood agreement between frozen and calibrated high-dimensional features alongside novel-class accuracy.

## Related Work & Insights

- **vs APEX / MMA**: MMA adapts both pathways; APEX additionally injects external text globally. FIRE keeps the descriptions and index frozen, selects evidence for each input, and limits the score correction. Fig. 1 motivates a controlled comparison but does not isolate the effect of global injection.
- **vs CuPL**: CuPL expands class names into descriptions suitable for visual recognition. FIRE inherits that source of semantics, adds visual prototypes for labeled classes to help retrieve evidence, and uses the retrieved descriptions to set an input-dependent calibration weight.
- **vs test-time cache adaptation**: A cache built on the test stream can grow using pseudo-labels; FIRE fixes its memory for the label set before evaluation and does not add test images online. This avoids dependence on test order but cannot use accumulating same-domain examples to fill visual evidence gaps.

## Rating

- Novelty: 4/5. The main contribution is the combination of separated keys and values with bounded score mixing, not a new optimizer.
- Experimental Thoroughness: 4/5. The paper covers four evaluation protocols, diagnostics, efficiency, and ablations, although some prose and tables conflict.
- Writing Quality: 3/5. The core method and appendix diagnostic are clear, but the small-label-set edge case and some result descriptions are not.
- Value: 4/5. The design offers a concrete comparison point for adapting CLIP with few labels while retaining transfer to novel classes.
