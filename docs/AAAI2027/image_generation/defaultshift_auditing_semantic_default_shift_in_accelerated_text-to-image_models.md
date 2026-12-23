---
title: >-
  [Paper Note] DefaultShift: Auditing Semantic Default Shift in Accelerated Text-to-Image Models
description: >-
  [AAAI2027][Image Generation][Semantic Default Shift] A paired audit detects shifts in unspecified image attributes and tests reference-guided offline selection.
tags:
  - AAAI2027
  - Image Generation
  - Text-to-Image
  - Semantic Default Shift
  - Offline Selection
content_hash: c5c5273e4db8732b
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/image_generation/defaultshift_auditing_semantic_default_shift_in_accelerated_text-to-image_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/image_generation/defaultshift_auditing_semantic_default_shift_in_accelerated_text-to-image_models/) for clean math rendering, diagrams, and cross-venue search.

# DefaultShift: Auditing Semantic Default Shift in Accelerated Text-to-Image Models

**Conference**: AAAI2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2608.21784](https://arxiv.org/abs/2608.21784)  
**Code**: [https://github.com/xuanhuayin/DefaultShift](https://github.com/xuanhuayin/DefaultShift)  
**Area**: Image Generation  
**Keywords**: text-to-image, few-step generation, semantic default shift, cross-fitting, offline selection  
**Web**: [https://en.papernotes.org/AAAI2027/image_generation/defaultshift_auditing_semantic_default_shift_in_accelerated_text-to-image_models/](https://en.papernotes.org/AAAI2027/image_generation/defaultshift_auditing_semantic_default_shift_in_accelerated_text-to-image_models/)  

## TL;DR

DefaultShift repeatedly samples reference and few-step replacement generators under the same prompts, finding adjusted color discrepancies of 0.054–0.303 across 14 pairs; offline selection reduces the human-measured discrepancy by 10.3%–35.1% relative to random selection for three high-drift recipes.

## Background & Motivation

Few-step text-to-image (T2I) models aim to replace slower generators with fewer denoising or flow integration steps. If a prompt asks for a car but says nothing about color, gray and red cars are both valid. A collection with fewer gray cars and more red ones can still pass per-image quality and prompt-alignment evaluations. That does not mean the replacement supplies the same material.

Diversity answers only part of the question. Swapping the frequencies of gray and red leaves color entropy unchanged but changes which color is scarce in the training data. A team producing synthetic training images needs to know which attribute and category changed, and whether the change exceeds finite-sample fluctuations, rather than a quality score detached from the deployment scenario. The reference defines pre-replacement behavior, not real-world frequencies or an ideal distribution.

**Core idea: Compare the two generators' category distributions for unspecified attributes under identical prompts, report direction, descriptive ranking, and statistical evidence separately, and use the reference distribution to guide offline selection.**

## Method

### Overall Architecture

The inputs are a declared reference and few-step replacement generator and prompts that leave the audited attribute unspecified. Paired Attribute Measurement provides observations for Shift Description and Inference, which reports discrepancy, direction, and uncertainty. If calibration is needed, Reference-Guided Selection uses the reference histogram and replacement candidates to produce a releasable subset. This is evaluation and post-generation selection: it neither trains the generator nor feeds the audit signal into the sampling trajectory.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Prompts and generator pair"] --> B["Paired Attribute Measurement"]
    B --> C["Shift Description and Inference"]
    C --> D["Shift audit report"]
    B -->|Reference histogram| E["Reference-Guided Selection"]
    F["Replacement candidate pool"] --> E
    E --> G["Selected images"]
```

### Key Designs

**1. Paired Attribute Measurement: Turn unspecified attributes into comparable frequencies**

Each side generates $q$ images per prompt, with paired random seeds where the interfaces permit. Pairing aligns prompts and controllable sampling conditions as far as possible; it does not require the composition or color of individual images to correspond. The authors fix the attribute vocabularies in advance: 11 color categories and separate vocabularies for background, lighting, and viewpoint. The primary assessor is the Qwen2.5-VL-3B-Instruct vision-language model (VLM), with BLIP-2, LLaVA, and Qwen-VL used for cross-checks. For a given prompt and attribute, the empirical frequency $\hat P_m(k)$ for model $m$ is the count of category $k$ divided by all valid labels on that side, not by all images.

Ambiguous or unparsable cases are marked unknown. They do not enter the histogram but remain in the coverage denominator. This supports a comparison of category frequencies among identified images, but the histogram cannot replace a coverage report: if one side more often fails to label a particular type of image, the valid samples need not be comparable. The paper checks alternative treatments that include unknown as a category or adjust for valid-label coverage, and uses independent human labels to check whether the VLM distorts the ordering of generation sources.

**2. Shift Description and Inference: Separate ranking, direction, and evidence**

Within a prompt cell, raw total variation (TV) is half the sum of absolute differences between the two sets of frequencies. It is the probability mass that would need to be reassigned to turn one distribution into the other. Even when the population distributions are identical, finite sampling usually gives positive raw TV. The paper repeatedly draws two bootstrap samples of the same size from the reference side, uses their mean TV as a reference noise floor $\eta_T$, and computes:

$$
\mathrm{TV}_{\mathrm{adj}}=\tfrac12\sum_k\lvert\hat P_S(k)-\hat P_T(k)\rvert-\eta_T.
$$

Negative adjusted scores are not clipped to zero: they indicate an observed distance below the estimated reference noise floor, not a negative population distance. Category direction is separately reported as $\Delta(k)=\hat P_S(k)-\hat P_T(k)$: a positive value is a gain in probability mass for the replacement, and a negative value is a loss. Two pairs with similar scalar distances can still have opposing category movements.

Reference-to-reference sampling bias need not equal reference-to-replacement sampling bias, so adjusted TV at $q=32$ is useful for screening but its intervals do not establish population drift. Signed cross-fitting estimates the sign of each category contrast on one sample half, weights the other half's observed contrast by that sign, aggregates, then swaps halves and averages. Estimating the sign and magnitude on different data reduces the inflation from taking absolute values and estimating effects on the same data. The sign can still be wrong in finite samples, so this is not guaranteed to be unbiased. Confirmatory analyses use $q=64$ and check whether Jensen–Shannon divergence, Hellinger distance, and categorical maximum mean discrepancy (MMD) give consistent orderings. Recipe averages weight 192 object–template cells equally; intervals use 2,000 object-cluster bootstrap repetitions rather than treating templates or seeds for a single object as independent objects.

**3. Reference-Guided Selection: Change the delivered set without changing the model**

For each held-out object, DefaultShift-Select estimates target frequencies from 32 reference labels and generates 32, 64, or 128 replacement candidates. It retains 32 candidates with valid labels that pass a fixed CLIP quality floor. The objective is to minimize TV between the selected subset's histogram and the reference target. The procedure starts with an empty set and adds one eligible image at a time to bring the current histogram closest to that target. Ranking individual images by quality alone does not control set composition; here, selection depends on how adding an image changes the full set's frequencies.

Selection methods are compared with the same candidate pools and quality floor. To avoid counting fit to reference sampling noise as a gain, the primary evaluation splits reference labels 16/16, fits the target on one half, scores on the other, and swaps the halves. A second VLM and human relabeling check whether gains depend on the primary assessor. If a reference category is absent from the pool, or none of its images pass the quality floor, selection cannot restore it. A larger pool can improve the match at additional generation and labeling cost.

### A Worked Example

Supplementary Figure 10 illustrates selection with the prompt “a photo of a helicopter.” The color histogram of 32 FLUX.1-dev images is the target, and 32 images are selected from 128 FLUX.1-schnell candidates. Raw TV drops from 0.406 to 0.000. This example matches the fitted target exactly; it is not a held-out result across objects and does not establish that the models have identical population color distributions. Deployment decisions should use the independent relabeling and held-out analyses.

## Key Experimental Results

### Main Results

The main evaluation uses 48 objects, 4 templates, and 14 generator pairs. At $q=64$ per side and cell, each model-side bank has 12,288 label slots. The rows below are drawn from main-text Table 1. The listed 95% intervals apply only to the cross-fit estimates; adjusted TV is for descriptive ranking.

| Reference → Replacement | Adjusted color TV | Signed cross-fit | 95% interval |
|---|---:|---:|---|
| SDXL → NitroFusion-4 | 0.303 | 0.271 | [0.222, 0.321] |
| SDXL → Turbo | 0.254 | 0.228 | [0.190, 0.266] |
| SDXL → DMD2 | 0.235 | 0.209 | [0.172, 0.246] |
| FLUX.1-dev → FLUX.1-schnell | 0.203 | 0.181 | [0.149, 0.214] |
| SDXL → Lightning | 0.060 | 0.049 | [0.034, 0.065] |
| SDXL → LCM | 0.054 | 0.044 | [0.030, 0.059] |

In the main color panel, the mean cross-fit effect for NitroFusion-4, Turbo, and DMD2 exceeds that for Lightning and SDXL-LCM by 0.190, with a paired 95% interval of [0.155, 0.224]. The Lightning-minus-SDXL-LCM difference is 0.005 with interval [−0.011, 0.021], leaving the adjacent ranking unresolved. An independent human audit of 1,000 images covers six of these pairs. The Spearman correlation between human and VLM recipe rankings is 0.943 [0.543, 1.000]. Human labels are coarser, so the rankings are comparable but the absolute scores need not agree.

### Ablation Study

These comparisons concern estimators and selection strategies rather than generator component ablations. The first table uses frozen multinomial simulations at $q=64$ from supplementary Table 11. Type I error and rank correlation measure different properties.

| Estimator | Null bias | Type I error | Null coverage | Rank correlation under the alternative |
|---|---:|---:|---:|---:|
| Raw TV | 0.197 | 0.980 | 0.000 | 0.991 |
| Adjusted TV | 0.008 | 0.560 | 0.440 | 0.996 |
| Signed cross-fit | 0.001 | 0.052 | 0.947 | 0.981 |
| Dirichlet shrinkage | 0.034 | 0.071 | 0.918 | 0.989 |

At fourfold candidate budget, the following table reports TV reduction relative to random selection, defined as $100(1-\mathrm{TV}_{\mathrm{method}}/\mathrm{TV}_{\mathrm{random}})$ and expressed as a percentage (supplementary Table 22). The intervals apply to human relabeling and should not be read as cross-fit effect intervals from the first table.

| Replacement | Primary VLM | Independent VLM | Human | Human 95% interval (%) |
|---|---:|---:|---:|---|
| Turbo | 14.8% | 12.1% | 10.3% | [2.9, 17.8] |
| DMD2 | 16.8% | 13.9% | 11.7% | [3.8, 20.6] |
| FLUX.1-schnell | 44.8% | 38.2% | 35.1% | [24.3, 46.2] |

All three label sources support a TV reduction on these recipes, but Select does not reach the same-pool ceiling. The main text calls the 16.2%, 18.9%, and 46.7% figures integer quota matching; supplementary Table 21 calls that row integer-program subset and lists quota sampling separately (12.7%, 15.1%, and 38.9%). The two baselines are distinguished here as in Table 21. The CLIP change is +0.001 [−0.003, 0.005], with a lower limit above the prespecified noninferiority margin of −0.010. This does not imply quality is unchanged.

### Key Findings

- Turbo and DMD2 lose gray mass and gain warm-color mass, while FLUX.1-schnell moves in the opposite direction. In supplementary Table 20, gray and warm changes are −0.124 and +0.159 for DMD2, and +0.019 and −0.070 for FLUX.1-schnell. The evidence is strongest for color. The high- versus low-drift group contrast is 0.051 [0.030, 0.073] for lighting and 0.016 [−0.001, 0.033] for viewpoint; the latter is inconclusive.
- Explicitly specifying color reduces discrepancy by 73.8%–89.7% across five recipes. Among 1,152 cells for six pairs, 67 have absolute normalized color-entropy changes no greater than 0.05 but raw TV of at least 0.30. The direction vector preserves category identity lost to entropy, but this does not establish independence from diversity change.
- For logistic regression trained on frozen DINOv2 features, Select raises balanced-test accuracy from 72.1% with random replacement data to 76.4% (+4.3 percentage points, [2.2, 6.4]) and worst-color accuracy from 59.8% to 67.3% (+7.5 points, [3.4, 11.6]). The gain under natural frequencies is only 1.1 points [−0.8, 3.0], leaving a general benefit unconfirmed.

## Highlights & Insights

- Separating descriptive ranking from confirmatory inference matters: adjusted TV removes nearly all null bias in simulation, yet has a Type I error rate of 0.560. A point estimate close to zero does not establish that its interval is suitable for confirming a population effect.
- Keeping category direction tells an offline selection system what to replenish, not just which recipe moves most. Held-out reference labels and independent label sources help distinguish better matching from fit to the target sample or primary assessor.
- Define the reference by the deployment switch. DMD2 is the direct teacher of NitroFusion-Realism, so the SDXL-to-NitroFusion result measures the whole chain and cannot be attributed to one distillation stage.

## Limitations & Future Work

- Closed vocabularies measure predefined marginal attributes and cannot establish preservation of joint distributions such as color and background. Background is particularly sensitive to unknown-label handling, and multilingual label coverage is only 79%. Frozen bins and source-stratified human checks could support audits of correlated or long-tail attributes.
- Distinguishing recipes does not explain their mechanisms. DMD2's direction more closely tracks the direction induced by stronger reference classifier-free guidance (CFG), but training objective, sampler, and configuration are not independently controlled. The association does not establish a complete causal explanation.
- At fourfold budget, normalized cost per delivered image is 0.652, versus 1.000 for reference inference and 0.148 for random replacement. The reference bank must also be built separately. Single-batch, low-drift, and rare-category settings require weighing candidate costs against the benefit; offline calibration is not a free online correction.

## Related Work & Insights

- **vs GRADE and DIMCIM**: These works describe default attribute diversity within generators. DefaultShift declares a deployment pair and identifies where category mass moves under the same prompt. The evaluations are complementary; category movement does not replace diversity analysis.
- **vs CLIPScore and PickScore**: Per-image metrics can assess alignment or preference, but an entire set can pass while still lacking an eligible category. The selection experiment treats image quality as a constraint and set composition as a separate objective.
- **vs teacher-first hybrid inference**: The hybrid calls the teacher during generation and changes the sampling trajectory. Select filters replacement outputs and can reuse the reference bank. The hybrid has higher point estimates in the balanced classifier experiment, but the two methods face different deployment constraints.

## Rating

- Novelty: 4/5. A paired deployment reference, signed category differences, and selection define a clear evaluation problem.
- Experimental Thoroughness: 4/5. Simulations, human relabeling, and downstream tests complement each other, but the natural-frequency result remains uncertain.
- Writing Quality: 4/5. The paper distinguishes ranking and inference clearly, but names one selection baseline differently in the main text and supplement.
- Value: 4/5. The audit can diagnose category coverage when switching synthetic data generators.
