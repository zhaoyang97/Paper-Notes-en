---
title: >-
  [Paper Note] FADE: Fine-Grained Erasure in Text-to-Image Diffusion-based Foundation Models
description: >-
  [CVPR 2025][Image Generation][Concept Erasure] Proposed FADE (Fine-grained Attenuation for Diffusion Erasure), which addresses the adjacency issue of concept erasure in text-to-image diffusion models for the first time—precisely erasing the target concept while preserving the generation capability of semantically adjacent concepts, improving preservation performance by at least 12% compared to SOTA.
tags:
  - "CVPR 2025"
  - "Image Generation"
  - "Concept Erasure"
  - "Fine-Grained Erasure"
  - "Adjacent-Aware"
  - "Diffusion Model Safety"
  - "LoRA"
date: 2026-05-08
content_hash: f0accbadf63ca797
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/CVPR2025/image_generation/fade_fine_grained_erasure_diffusion/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/CVPR2025/image_generation/fade_fine_grained_erasure_diffusion/) for clean math rendering, diagrams, and cross-venue search.

# FADE: Fine-Grained Erasure in Text-to-Image Diffusion-based Foundation Models

**Conference**: CVPR 2025  
**arXiv**: [2503.19783](https://arxiv.org/abs/2503.19783)  
**Code**: [https://iab-rubric/unlearning/FG-Un](https://iab-rubric/unlearning/FG-Un)  
**Area**: Image Generation  
**Keywords**: Concept Erasure, Fine-Grained Erasure, Adjacent-Aware, Diffusion Model Safety, LoRA  
**Web**: [https://en.papernotes.org/CVPR2025/image_generation/fade_fine_grained_erasure_diffusion/](https://en.papernotes.org/CVPR2025/image_generation/fade_fine_grained_erasure_diffusion/)  

## TL;DR

Proposed FADE (Fine-grained Attenuation for Diffusion Erasure), which addresses the adjacency issue of concept erasure in text-to-image diffusion models for the first time—precisely erasing the target concept while preserving the generation capability of semantically adjacent concepts, improving preservation performance by at least 12% compared to SOTA.

## Background & Motivation

**Background**: Text-to-image diffusion models need to selectively remove specific concepts (such as harmful content). Existing erasing methods (ESD, UCE, SPM) focus on locality but ignore adjacency.

**Limitations of Prior Work**: After erasing "Golden Retriever", the generation of other retriever breeds is also compromised; erasing a specific flower species prevents similar species from being correctly generated.

**Key Challenge**: The target concept and adjacent concepts are close in the feature space, leading coarse-grained erasure to spill over to adjacent concepts.

**Core Idea**: Identify the set of semantically adjacent concepts via a Concept Neighborhood, and achieve precise erasure while protecting adjacent concepts using Mesh Modules (LoRA).

## Method

### Overall Architecture

Three components: (1) Concept Neighborhood, which uses image embedding similarity to find the top-K adjacent concepts of the target concept; (2) Mesh Modules (LoRA adapters), which precisely modify the model via three loss functions; (3) ERB evaluation metric, which measures both the erasure performance and adjacent preservation.

### Key Designs

1. **Concept Neighborhood**:

    - Function: Automatically identify the set of concepts semantically adjacent to the target concept.
    - Mechanism: Use the original model to generate $m$ images for each concept, use a pre-trained image encoder to compute the mean feature vector, and select the top-K most similar concepts based on cosine similarity. It is theoretically proven that under certain conditions, the k-NN classifier in the latent space converges to the optimal Bayes classifier.
    - Design Motivation: Automatically construct the adjacent set when semantic annotations (such as WordNet) are unavailable.

2. **Mesh Modules with Three Loss Functions**:

    - Function: Balance the erasure of the target concept and the preservation of adjacent concepts.
    - Mechanism: Erasing Loss uses a triplet form to pull apart the noise prediction distance between the target concept and its adjacent concepts; Guidance Loss directs the noise prediction of the target concept toward the null concept; Adjacency Loss constrains the noise prediction of adjacent concepts to remain unchanged: $\mathcal{L}_{FADE} = \lambda_{er}\mathcal{L}_{er} + \lambda_{adj}\mathcal{L}_{adj} + \lambda_{guid}\mathcal{L}_{guid}$
    - Design Motivation: The three losses are respectively responsible for erasing, guiding, and preserving, achieving a fine-grained balance.

3. **ERB Evaluation Metric**:

    - Function: Uniformly evaluate erasing effectiveness and adjacency preservation.
    - Mechanism: The Erasing-Retention Balance Score simultaneously quantifies the erasure degree of the target concept and the retention degree of adjacent concepts.
    - Design Motivation: Existing metrics only focus on erasing performance, neglecting the crucial dimension of adjacency preservation.

### Loss & Training

Only the LoRA parameters (Mesh Modules) are trained, while keeping the original model weights frozen. The training data is generated by the model itself.

## Key Experimental Results

### Main Results

On Stanford Dogs, Oxford Flowers, CUB, I2P, Imagenette, and ImageNet-1k:
- Adjacent preservation performance improves by $\geq 12\%$ compared to SOTA.
- Target concept erasure performance is comparable to or better than SOTA.

### Key Findings

- Adjacency Loss is crucial for protecting adjacent concepts.
- A neighborhood set size of $K=5$ performs best in most scenarios.
- The advantages are more pronounced on fine-grained datasets (such as Stanford Dogs).

## Highlights & Insights

- Formally defines and addresses the "adjacency" problem of concept erasure for the first time.
- The Concept Neighborhood method is simple yet theoretically grounded.
- The proposed ERB metric fills the gap in evaluation dimensions.

## Limitations & Future Work

- Concept Neighborhood relies on the quality of the image encoder.
- The expressive capacity of LoRA adapters might limit complex erasure scenarios.
- Handling compositional concepts (such as "a Golden Retriever wearing a skirt") remains to be investigated.

## Rating

- Novelty: 8/10 — First formalization of adjacency-aware erasure.
- Technical Depth: 8/10 — The three-loss design is theoretically grounded.
- Experimental Thoroughness: 8/10 — Extensively validated across 6 datasets.
- Writing Quality: 8/10 — Clear problem definition.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] Fine-Grained Erasure in Text-to-Image Diffusion-based Foundation Models](fine-grained_erasure_in_text-to-image_diffusion-based_foundation_models.md)
- [\[CVPR 2025\] Precise, Fast, and Low-cost Concept Erasure in Value Space: Orthogonal Complement Matters](precise_fast_and_low-cost_concept_erasure_in_value_space_orthogonal_complement_m.md)
- [\[CVPR 2025\] Six-CD: Benchmarking Concept Removals for Text-to-Image Diffusion Models](six-cd_benchmarking_concept_removals_for_text-to-image_diffusion_models.md)
- [\[CVPR 2025\] FineLIP: Extending CLIP's Reach via Fine-Grained Alignment with Longer Text Inputs](finelip_clip_long_text_fine_grained.md)
- [\[CVPR 2025\] SleeperMark: Towards Robust Watermark against Fine-Tuning Text-to-Image Diffusion Models](sleepermark_towards_robust_watermark_against_fine-tuning_text-to-image_diffusion.md)

</div>

<!-- RELATED:END -->
