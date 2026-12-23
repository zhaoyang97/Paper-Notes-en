---
title: >-
  [Paper Note] Latent Semantic Stress in Behaviorally Correct Vision-Language Decisions
description: >-
  [AAAI 2027][Multimodal VLM][Latent semantic stress] S3E uses matched controls and held-out interventions to diagnose hidden-state sensitivity in correct vision-language decisions.
tags:
  - AAAI 2027
  - Multimodal VLM
  - Latent semantic stress
  - Representation analysis
  - Activation intervention
content_hash: ad8def01ff25f2db
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/multimodal_vlm/latent_semantic_stress_in_behaviorally_correct_vision-language_decisions/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/multimodal_vlm/latent_semantic_stress_in_behaviorally_correct_vision-language_decisions/) for clean math rendering, diagrams, and cross-venue search.

# Latent Semantic Stress in Behaviorally Correct Vision-Language Decisions

**Conference**: AAAI 2027 (acceptance self-reported by the authors; not independently verified)  
**arXiv**: [2612.01531](https://arxiv.org/abs/2612.01531)  
**Area**: Multimodal VLM  
**Keywords**: latent semantic stress, vision-language models, representation analysis, option order, activation intervention  
**Web**: [https://en.papernotes.org/AAAI2027/multimodal_vlm/latent_semantic_stress_in_behaviorally_correct_vision-language_decisions/](https://en.papernotes.org/AAAI2027/multimodal_vlm/latent_semantic_stress_in_behaviorally_correct_vision-language_decisions/)  

## TL;DR

S3E uses text and image controls to uncover latent semantic stress just before the answer on image–text decisions that remain correct after swapping the options, then uses held-out activation interventions to test whether that change affects the correct option’s score advantage.

## Background & Motivation

Compositional image–text benchmarks often pair a correct caption with a false caption that changes just one attribute, object, or relation. If a model selects the supported caption in both orders, it passes a stricter check than single-run accuracy. But what stays correct is the caption, not the A/B token; agreement in behavior does not show that the model processes the captions in the same way.

Comparing two hidden states directly does not answer that question either. Punctuation, answer position, and ordinary textual variation can all change representations. The test is whether, with the image and supported caption fixed, a false alternative moves the state more than ordinary text variation does; whether that displacement changes with visual evidence; and whether it is merely measurable or contributes to the answer computation.

**Core idea: hold behavior fixed through correctness in both orders, then use paired controls to separate semantic displacement, visual modulation, and functional effects on the answer margin.**

## Method

### Overall Architecture

Structural Diagnosis starts from an image and a caption pair and measures control-adjusted pre-answer displacement on items answered correctly in both orders. Source Controls separate the effect of introducing another valid caption for the same image from the effect of changing the visual input; the Functional Test uses a separate discovery set to estimate a direction and measures its impact on the A/B score margin only on held-out items. These are complementary tests in one evaluation protocol, not stages of model training.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Image and caption pair"] --> B["Structural Diagnosis"]
    B --> C["Source Controls"]
    B --> D["Functional Test"]
    C --> E["Visual modulation evidence"]
    D --> F["Held-out margin effect"]
```

### Key Designs

**1. Structural Diagnosis: separate correct caption selection from representational invariance**

Each prompt calls for a single A/B token. Swapping the two captions also swaps the correct slot. S3E first retains items answered correctly in both orders under the structured false alternative, then extracts the hidden state of the last prompt token at each decoder layer, immediately before the answer. Filtering does not equalize confidence or assume the expected slot won under both the preserve and lexical prompts; the paper reports a separate, stricter slot check.

The preserve state is a common anchor. The paper subtracts the distance caused by a punctuation-only change from the distance caused by the structured false alternative. Here $i$, $o$, and $\ell$ index the item, order, and layer, $h$ is the pre-answer state, and $d(u,v)=1-\cos(u,v)$:

$$
\delta^o_{i,\ell}=d(h^{\mathrm{stress},o}_{i,\ell},h^{\mathrm{pres},o}_{i,\ell})-d(h^{\mathrm{lex},o}_{i,\ell},h^{\mathrm{pres},o}_{i,\ell}).
$$

A positive value means the stress state is farther from the preserve anchor than the lexical control is. It is not a distance to an independently encoded correct caption: the cache has no such state. In SugarCrepe, the lexical and preserve conditions match after alphanumeric normalization, so the control addresses punctuation, not every difference in linguistic form.

For each item, the paper averages over a pre-specified upper-half band and then across the two orders. The swapped-minus-original difference is reported separately as an order effect. Qwen3-VL uses layers 18–35, Gemma-3 uses 17–33, and InternVL3 uses 14–27. Confidence intervals use 5,000 paired bootstrap resamples; the primary structural analysis treats source items, not the layers or orders of a single question, as the units of resampling.

**2. Source Controls: distinguish ordinary caption variation from visual modulation**

A punctuation control cannot establish that an incorrect caption differs from another ordinary caption. Among Qwen3-VL-8B’s strict-correct SugarCrepe items, the authors found 6,563 eligible same-image positive alternatives and took a deterministic subset of 1,000. They replaced the lexical condition with another valid human-written caption, keeping the anchor and aggregation unchanged. The new caption need not express the same proposition, so this is not a paraphrase test.

The image test instead fixes the captions and prompts and compares the same displacement measure across aligned, mismatched, and neutral gray inputs. For each comparison, the authors recompute correctness from the A/B logits of both inputs and retain only items correct in both orders with both inputs. Aligned minus mismatched tests image–caption correspondence; aligned minus gray tests modulation by aligned visual evidence. The two comparisons can use different subsets. Displacement can persist with gray input, so a positive difference does not show that vision is necessary for stress to arise.

**3. Functional Test: remove a discovery-set direction on held-out images**

Geometric displacement alone does not establish that the model uses the corresponding information. The authors hash image IDs to split strict-correct items 80/20 into discovery and evaluation partitions, with no image crossing the boundary. Layer selection uses discovery data only: the E4 criterion combines stress–preserve distance, first-principal-component variance, and effective-rank contrasts across pre-specified candidate layers. This selection is separate from the fixed band used for Structural Diagnosis.

In the selected layer, the authors take the stress-minus-lexical state difference for each discovery item and order, normalize each difference, average them, and normalize the result to obtain the stress direction. Evaluation does not refit that direction: it removes the component of a held-out state along the direction relative to the discovery lexical centroid for the matching order. The confirmatory test uses full removal. Controls include a preserve-residual direction, the centered first principal component of the lexical condition, and three random directions, plus a no-op implementation check and trial-wise controls matched for the norm of the removed component. The outcome is how much the intervention reduces the correct-slot logit minus the incorrect-slot logit, not the error rate.

To test whether the effect simply comes from directly depressing the correct slot, the authors estimate one local margin-gradient axis per order using 512 discovery items and project their joint span out of the stress direction. When retesting with the renormalized remainder, they preserve the norm of the intervened state and match control removal energy trial by trial. This check addresses the two estimated local linear readout axes, not every possible readout mechanism.

### A Worked Example

In the skiing example in Figure 1, the supported caption describes a red jacket and the false alternative changes only the color to green. Selecting A in the original order and B in the swapped order counts as selecting the red jacket both times. Internal comparisons are made within each order; one must not subtract the swapped-order preserve state from the original-order stress state.

If the stress state is farther from the preserve anchor than the punctuation-only state is, the layer-wise displacement is positive. If the image belongs to the held-out set, its state can be used to measure the change in margin after direction removal, but not to select the layer or define the direction. The example illustrates how the same semantic decision can accompany different internal responses; it does not estimate a population effect from one item.

## Key Experimental Results

The main paper covers 7,511 SugarCrepe cases and 800 Winoground source rows and analyzes the datasets separately. Results below come from the main paper. The local cache excludes the supplement, so its exact prompts and extended audit tables were not checked.

### Main Results

Table 3 reports displacement averaged over the pre-specified upper-half band. The balanced column averages the original and swapped orders within each item first. Positive values are not gains in accuracy.

| Dataset | Model | Strict-correct items | Original | Swapped | Balanced mean and 95% CI | Positive in both |
|---|---|---:|---:|---:|---|---:|
| SugarCrepe | Qwen3-VL-4B | 7,115 | 0.00495 | 0.03735 | 0.02115 [0.02089, 0.02141] | 64.30% |
| SugarCrepe | Qwen3-VL-8B | 7,086 | 0.00456 | 0.04267 | 0.02362 [0.02337, 0.02387] | 61.61% |
| SugarCrepe | Gemma-3-4B | 5,733 | −0.00096 | 0.00545 | 0.00224 [0.00219, 0.00230] | 26.88% |
| Winoground | Qwen3-VL-8B | 629 | 0.01829 | 0.03719 | 0.02774 [0.02684, 0.02862] | 96.66% |
| SugarCrepe | InternVL3-8B | 7,137 | 0.00393 | 0.01580 | 0.00987 [0.00968, 0.01006] | 66.27% |

### Ablation Study

These are control and intervention analyses, not module ablations with retraining. The image controls measure displacement, whereas the functional controls measure changes in logit margins; the units are not directly comparable.

| SugarCrepe control | Model | Items | Difference or margin damage and 95% CI |
|---|---|---:|---|
| Same-image human positive replaces lexical control | Qwen3-VL-8B | 1,000 | 0.003923 [0.003275, 0.004571] |
| Aligned minus gray | Qwen3-VL-8B | 123 | 0.01120 [0.00936, 0.01313] |
| Aligned minus mismatched | Qwen3-VL-8B | 302 | 0.00883 [0.00757, 0.01011] |
| Aligned minus gray | InternVL3-8B | 367 | 0.00263 [0.00194, 0.00332] |
| Aligned minus mismatched | InternVL3-8B | 24 | 0.00589 [0.00335, 0.00842] |
| After readout removal, original and swapped | Qwen3-VL-8B | 500 | 1.017 [0.958, 1.074]; 1.716 [1.677, 1.756] |
| After readout removal, original and swapped | InternVL3-8B | 500 | 0.159 [0.144, 0.175]; 0.158 [0.133, 0.180] |

### Key Findings

- On SugarCrepe, Qwen3-VL-8B and InternVL3-8B have positive displacement intervals for attribute, object, and relation edits (Table 2). Gemma-3-4B replicates only the positive balanced effect; the sign is not consistent across orders in every model.
- The same-image human-positive result shows that Qwen’s displacement is not just relative to punctuation changes. Both model families support a visual-alignment effect, but InternVL’s mismatched-image comparison contains only 24 matched items and is not broad-coverage evidence.
- After both local answer-readout axes are projected out, the stress direction retains more than 99.5% of its original norm in each model; removing the remaining direction still reduces held-out correct-answer margins in both orders. The order-averaged excess damage over energy-matched random directions is 1.366 [1.324, 1.407] for Qwen and 0.044 [0.025, 0.064] for InternVL. Absolute logit scales are not compared across models.

## Highlights & Insights

- Holding behavior fixed before comparing representations is better suited to asking whether correct answers are internally stable than collecting questions whose answers flip more often. The strict-correct set is conditional, however, and cannot establish how common the phenomenon is across all questions.
- The fixed band describes the phenomenon; discovery-set layer selection makes the intervention possible. A high-signal layer used for a functional test cannot retroactively determine the main structural result.
- Preserving almost all of the direction’s norm does not imply preserving almost all of its functional effect. InternVL’s intervention effect weakens after readout removal; geometric retention and the remaining margin effect should be reported separately.

## Limitations & Future Work

- The study is limited to forced-choice decoder states in four open-weight vision-language models (VLMs). The functional test covers just two models on SugarCrepe and does not establish the same mechanism in free-form generation or earlier cross-modal fusion.
- The same-image positive control covers only Qwen; punctuation alone is not a comprehensive text control, and behavior matching changes image-control coverage. Future work could add controlled meaning-preserving rewrites and report paired estimates separately from coverage.
- Removing local-gradient projections cannot rule out nonlinear, item-specific, or higher-dimensional readout structure. Confidence calibration or deployment-risk prediction would require incorrect items and independent validation; this measure is not a probability.

## Related Work & Insights

- **vs SugarCrepe / Winoground**: These benchmarks supply hard negatives and compositional image–text matches. S3E reuses their items to examine the already-correct subset rather than introducing a harder dataset or comparing leaderboard scores.
- **vs Wani et al. on hidden instability**: Both examine internal changes under unchanged answers. Wani et al. apply meaning-preserving visual changes; this paper primarily changes the false alternative for a fixed image, then uses image controls to separate sources.
- **vs HALP**: HALP uses hidden representations to detect hallucination risk. S3E does not train an error predictor; it examines paired displacement and margin dependence in correct decisions.

## Rating

- Novelty: 4/5. It brings two-order correctness, visual controls, and held-out functional evidence to the same question.
- Experimental Thoroughness: 4/5. The main paper includes negative results and controls, though some subsets have limited coverage.
- Writing Quality: 4/5. The evidence chain is clear; exact prompts for replication require the supplement.
- Value: 4/5. It provides a concrete internal diagnostic for behaviorally consistent multimodal decisions.
