---
title: >-
  [Paper Note] PaCoLA: Guiding Low-Rank Adaptation with Paired-Prototype Completion for Visual Recognition with Missing Modalities
description: >-
  [AAAI2027][Multimodal VLM][Missing modalities] PaCoLA retrieves paired prototypes to complete missing image or text features and improves CLIP classification across the reported missingness settings.
tags:
  - AAAI2027
  - Multimodal VLM
  - Missing modalities
  - Paired prototypes
  - Low-rank adaptation
content_hash: 505d44c12d3b978f
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/AAAI2027/multimodal_vlm/pacola_guiding_low-rank_adaptation_with_paired-prototype_completion_for_visual_r/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/AAAI2027/multimodal_vlm/pacola_guiding_low-rank_adaptation_with_paired-prototype_completion_for_visual_r/) for clean math rendering, diagrams, and cross-venue search.

# PaCoLA: Guiding Low-Rank Adaptation with Paired-Prototype Completion for Visual Recognition with Missing Modalities

**Conference**: AAAI2027 (acceptance reported by the authors; not independently verified)  
**arXiv**: [2612.10402](https://arxiv.org/abs/2612.10402)  
**Code**: [https://github.com/Jandsome/PaCoLA](https://github.com/Jandsome/PaCoLA)  
**Area**: Multimodal VLM  
**Keywords**: missing modalities, vision-language models, paired prototypes, low-rank adaptation  
**Web**: [https://en.papernotes.org/AAAI2027/multimodal_vlm/pacola_guiding_low-rank_adaptation_with_paired-prototype_completion_for_visual_r/](https://en.papernotes.org/AAAI2027/multimodal_vlm/pacola_guiding_low-rank_adaptation_with_paired-prototype_completion_for_visual_r/)  

## TL;DR

PaCoLA retrieves paired prototypes when CLIP must classify without an image or text, trains low-rank adapters with masking-based calibration and branch decoupling, and outperforms the compared parameter-efficient fine-tuning methods in all 27 main-table settings across three image–text benchmarks.

## Background & Motivation

CLIP's image and text encoders supply complementary cues, but acquisition failures and incomplete annotation can leave only one modality at training or deployment time. MMP can mark missingness patterns with different prompts, but the prompts do not explicitly retain which image features co-occurred with which text features in the training set. A learned cross-modal mapping can fill in features, but it can also compress several kinds of image–text correspondence within a class into the same parameters. Given only a poster, the relevant cues are those that fit that poster, not the average description of its genre.

Another problem arises within the adapters. MoRA already allocates different low-rank branches to shared semantics and modality-specific information, but separate branches need not learn different signals. Complete examples provide relatively clear class supervision, whereas single-modality examples vary in how reliably they support shared semantics. Treating both alike lets weak matches shape the shared representation.

**Core Idea**: Use complete image–text pairs both as sample-specific retrieval references and as pre-masking prediction references, then use retrieval similarity to control how much incomplete examples influence shared semantics.

## Method

### Overall Architecture

The model takes complete image–text pairs or examples with at least one modality available and returns class scores. The main path fills missing inputs with empty text or an image placeholder and sends the adapted CLIP features to the classifier; Paired-Prototype Completion replaces the missing side at the feature level and runs the same classifier for an auxiliary prediction. During training, Masked Prediction Calibration constrains completed predictions, and Shared–Specific Branch Decoupling constrains adapter responses. At test time, the model uses either the main or fused prediction, as chosen beforehand on validation data.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Image–text input<br/>Complete or one side missing"] --> B["CLIP and low-rank adapters<br/>Encode both inputs"]
    B --> C["Paired-Prototype Completion"]
    B --> M["Main prediction"]
    C --> U["Auxiliary prediction"]
    U -.->|Training only: artificial masking| D["Masked Prediction<br/>Calibration"]
    M -.->|Training only: complete examples| D
    C -.->|Training only: retrieval similarity| E["Shared–Specific<br/>Branch Decoupling"]
    B -.->|Training only: branch responses| E
    M --> F["Test: validation-selected<br/>main or fused prediction"]
    U --> F
```

### Key Designs

**1. Paired-Prototype Completion: use the observed side to find a reference for the missing side**

PaCoLA clusters the joint image–text features of complete training examples within each class, then pairs the image mean and text mean from each cluster. The correspondence comes from common membership, not from matching centers after independent clustering. MM-IMDb examples can contribute to multiple positive-label clusters, and clusters of fewer than two examples are excluded. The bank is rebuilt before each epoch using an exponential moving average (EMA) model with a decay of 0.999 and stays fixed without back-propagation for that epoch. After checkpoint selection, it is rebuilt once more from complete training pairs, without validation or test examples (Appendices A.3 and B).

When text is missing, the model compares the real image feature with the image side of each candidate pair by cosine similarity, takes the top $S$ pairs, and aggregates their corresponding text prototypes with Softmax weights over the selected similarities. It reverses the roles when the image is missing (Eqs. 5–6). This completes a feature rather than reconstructing raw text or images, and does not treat any single neighbor as the ground truth. Appendix A.3 clarifies a distinction omitted in the main description: training retrieval is limited to ground-truth classes (all positive labels for multilabel examples, including artificially masked views), whereas validation and test retrieval consider all valid prototype pairs without accessing query labels.

**2. Masked Prediction Calibration: check completion against the same example's complete prediction**

Retrieval similarity tells how closely the observed side matches, not whether the retrieved vector helps classification. Counterfactual Modality Calibration (CMC) runs only on complete training examples. Masking and completing the text and image in turn produces two auxiliary predictions. The original complete prediction is detached and used as a target for both KL consistency terms, while the ground-truth label supervises both completed predictions (Eqs. 7–9). The first signal preserves the distribution seen with complete inputs; the second prevents errors in that distribution from being the only teaching signal. Neither requires recovering a specific original text or image.

Here, “counterfactual” refers to a deliberately constructed missing-input view, not a causally identifiable counterfactual (Appendix A.2). Detachment applies only to the consistency target in CMC; complete examples still contribute to ordinary classification training.

**3. Shared–Specific Branch Decoupling: constrain shared semantics according to retrieval reliability**

Shared–Specific Branch Decoupling (SSBD) acts on the attention projections in the final adapted blocks of both encoders. After pooling and normalization, $p_{i,l}$ denotes the shared response and $q_{i,l}$ the specific response. Complete examples contribute responses from both sides with reliability weight 1. Incomplete examples contribute only observed-side responses; their weight is the average of the top $S$ cosine similarities mapped to $[0,1]$, using the same Softmax weights as completion (Eq. 10). The weight is not a probability that recovery is correct, and completed features do not stand in for observed responses.

The shared compactness loss forms a normalized, reliability-weighted class center in each adapted block and draws shared responses toward their class centers. The separation loss penalizes the squared inner product between the two normalized responses for each example, discouraging overlap in both parallel and antiparallel directions (Eqs. 11–14). One constraint shapes within-class structure; the other discourages the specific branch from reusing shared directions. Better directional separation does not prove statistical independence.

### A Worked Example

Consider a Food-101 dish image without recipe text. The main path uses an empty text placeholder. The completion path uses the image to retrieve 3 prototype pairs, aggregates their text sides, and classifies the resulting text feature together with the real image feature. Given a complete dish image and recipe during training, the method can hide the recipe, repeat the process, and supervise the completed prediction with the unmasked prediction and the dish label. Neither supervision nor a query label is needed at test time: the classifier produces two sets of class scores, and the decision to fuse them has already been made on validation data.

### Loss & Training

Training adds two auxiliary objectives to the main classification loss (Eq. 15):

$$
\mathcal{L}=\mathcal{L}_{\mathrm{cls}}+\lambda_{\mathrm{CMC}}\mathcal{L}_{\mathrm{CMC}}+\lambda_{\mathrm{SSBD}}\mathcal{L}_{\mathrm{SSBD}}.
$$

Food-101 and Hateful Memes use Softmax, categorical cross-entropy, and categorical KL. MM-IMDb uses per-label Sigmoid, binary cross-entropy, and label-averaged Bernoulli KL (Appendix A.2). The main runs use CLIP ViT-B/16 for all three datasets and train only the adapters in the last two blocks of both encoders and the classifier. The per-class cluster cap $K$ and retrieval count $S$ are $(8,3)$, $(4,3)$, and $(64,5)$ for MM-IMDb, Food-101, and Hateful Memes, respectively (Table S3).

In Eq. 16, the fused prediction (Global) mixes the main and auxiliary scores with weights fixed by missingness type, leaving complete examples unchanged. The main table reports the final prediction (Final), which is not necessarily Global. For each setting, the authors use 2,000 paired bootstrap resamples on the validation split. They choose Global only when the lower bound of its 95% gain interval over Main is above 0; otherwise, they use Main for every test example (Appendix C.2).

## Key Experimental Results

### Main Results

The overall missing ratio $\eta$ is 50%, 70%, or 90%, each with text-missing, image-missing, and mixed-missing patterns. The two missingness types are mutually exclusive in the mixed setting. These Table 1 rows cover 70% mixed missingness, where image and text retention are each 65%. Gains are in metric points.

| Dataset | Metric | Ours | Strongest baseline (MoRA) | Gain |
|---|---|---:|---:|---:|
| MM-IMDb | F1-Macro | 55.38 | 52.97 | +2.41 |
| Food-101 | Accuracy | 84.48 | 83.77 | +0.71 |
| Hateful Memes | AUROC | 72.13 | 70.15 | +1.98 |

Under 70% mixed missingness, PaCoLA's final prediction beats the strongest baseline by 2.41, 0.71, and 1.98 points across the three benchmarks. All 27 Table 1 settings show single-run results, with average gains of 1.60, 0.38, and 0.82 points over the nine settings per dataset. Table S15 separately compares PaCoLA and MoRA over three seeds; it does not provide a multi-seed test against every Table 1 baseline.

### Ablation Study

Table 2 adds components progressively in the same 70% mixed-missing setting. The three columns use the main-results metrics.

| Config | MM-IMDb | Food-101 | Hateful Memes | Note |
|---|---:|---:|---:|---|
| MoRA | 52.97 | 83.77 | 70.15 | None of the three additions |
| + C2MPB | 53.40 | 83.81 | 70.17 | Paired-Prototype Completion only |
| + C2MPB + CMC | 54.03 | 84.14 | 71.32 | Adds Masked Prediction Calibration |
| Full model | 55.38 | 84.48 | 72.13 | Adds Shared–Specific Branch Decoupling |

### Key Findings

- Under mixed missingness, adding SSBD last raises MM-IMDb by 1.35 points, a marginal difference specific to this addition order. In the two single-missing Hateful Memes ablations, adding CMC decreases the score; only after adding SSBD does the result exceed the corresponding MoRA baseline (Table S6).
- For Food-101 examples with missing text, cosine similarity between the recovered and original missing-side responses rises from 0.316 to 0.391 between the lowest and highest retrieval-similarity quartiles. The corresponding values for Hateful Memes are 0.934 and 0.931, with no increase (Table 4).
- For Hateful Memes at 70% mixed missingness, Final selects Main. Main scores 72.13 and Auxiliary scores 70.92, so the improvement cannot be attributed to test-time fusion (Table S7). In the same setting on Food-101, PaCoLA and MoRA each have 0.16M trainable parameters and take 90.87 and 88.58 ms per sample, respectively (Fig. S2).

## Highlights & Insights

- The bank stores local image–text correspondences rather than raw features from every example. It reduces redundancy relative to instance storage without training a global mapper. Table S8 reports trainable parameters and bank storage separately.
- Completion can help during training without helping at test time. The validation gate separates these gains: even when it rejects the auxiliary prediction, the main path retains representations trained with auxiliary objectives.

## Limitations & Future Work

- The prototypes rely on labeled complete training pairs. The experiments do not establish comparable robustness under sparse class coverage, shifts in the missingness mechanism between training and deployment, or simultaneous loss of both modalities. Class- or input-quality-dependent missingness would test when retrieval and calibration remain effective.
- Training uses class-restricted retrieval but inference does not, and fusion is selected on validation data per setting. It would be useful to compare a common gate against setting-specific gates under changing missing rates and to report bank rebuilding costs alongside trainable parameter counts.

## Related Work & Insights

- **vs MMP**: MMP uses missingness-aware prompts to adapt a frozen model, whereas PaCoLA uses the observed modality to retrieve sample-relevant prototypes for the missing side.
- **vs MoRA**: MoRA already separates shared and modality-specific low-rank branches. PaCoLA adds prototype references and training constraints at the same trainable parameter count, with extra costs primarily from lookup and rebuilding rather than larger model weights.

## Rating

- Novelty: 4/5. Paired retrieval informs both feature completion and representation constraints.
- Experimental Thoroughness: 4/5. The study has several controlled comparisons but does not cover simultaneous missingness or natural missingness shifts.
- Writing Quality: 4/5. The core mechanisms are clear, but the training retrieval scope and final prediction rule require the appendix.
- Value: 4/5. The approach has empirical support for image–text classification when some complete training pairs are available.
