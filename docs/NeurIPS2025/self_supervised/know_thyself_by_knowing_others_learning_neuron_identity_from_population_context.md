---
title: >-
  [Paper Note] Know Thyself by Knowing Others: Learning Neuron Identity from Population Context
description: >-
  [NeurIPS 2025][Self-Supervised Learning][neuron identity] This paper proposes NuCLR, a self-supervised framework that learns neuron-level representations enriched with population context via contrastive learning—pulling together different temporal windows of the same neuron and pushing apart different neurons within a population. NuCLR achieves new state-of-the-art performance on cell type and brain region decoding, and is the first to demonstrate cross-animal zero-shot gener…
tags:
  - "NeurIPS 2025"
  - "Self-Supervised Learning"
  - "neuron identity"
  - "contrastive learning"
  - "spatiotemporal Transformer"
  - "cell type decoding"
date: 2026-05-08
content_hash: b36daa84e20350b1
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2025/self_supervised/know_thyself_by_knowing_others_learning_neuron_identity_from_population_context/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2025/self_supervised/know_thyself_by_knowing_others_learning_neuron_identity_from_population_context/) for clean math rendering, diagrams, and cross-venue search.

# Know Thyself by Knowing Others: Learning Neuron Identity from Population Context

**Conference**: NeurIPS 2025
**arXiv**: [2512.01199](https://arxiv.org/abs/2512.01199)  
**Code**: [GitHub](https://github.com/nerdslab/nuclr)  
**Area**: Self-Supervised Learning
**Keywords**: neuron identity, self-supervised learning, contrastive learning, spatiotemporal Transformer, cell type decoding  
**Web**: [https://en.papernotes.org/NeurIPS2025/self_supervised/know_thyself_by_knowing_others_learning_neuron_identity_from_population_context/](https://en.papernotes.org/NeurIPS2025/self_supervised/know_thyself_by_knowing_others_learning_neuron_identity_from_population_context/)  

## TL;DR
This paper proposes NuCLR, a self-supervised framework that learns neuron-level representations enriched with population context via contrastive learning—pulling together different temporal windows of the same neuron and pushing apart different neurons within a population. NuCLR achieves new state-of-the-art performance on cell type and brain region decoding, and is the first to demonstrate cross-animal zero-shot generalization and data scaling laws in this domain.

## Background & Motivation

### Limitations of Prior Work

1. **Background**: Understanding neuron identity (cell type, brain region, connectivity) is fundamental to neuroscience, yet traditional approaches (molecular markers, morphology) are costly and of limited coverage.
2. **Key Challenge**: Inferring identity from neural activity is challenging—existing methods rely solely on single-neuron features (waveforms, ISI) and ignore population context, and require retraining for each new animal.
3. **Core Idea**: Neuron identity is temporally stable, and population activity encodes rich contextual information. Contrastive learning can be applied to pull representations of the same neuron at different times closer together while pushing apart representations of different neurons.

## Method

### Overall Architecture
Self-supervised pretraining (contrastive learning) → frozen encoder → linear probe evaluation for cell type / brain region.

### Key Design 1: Spatiotemporal Transformer Architecture
- **Input**: Spike trains from a population of $N$ neurons, binned and divided into patches.
- **Temporal Transformer layers** ($L_T$ layers): Each neuron's temporal sequence is processed independently, with relative temporal positions encoded via RoPE.
- **Spatiotemporal Transformer layers** ($L_{ST}$ layers): Spatial attention (cross-neuron interaction at each time point) and temporal attention are applied in an interleaved fashion.
- **Permutation equivariance**: No fixed neuron ordering is assumed, naturally accommodating variable-size populations.
- Each neuron's representation vector is obtained by averaging over the temporal dimension.

### Key Design 2: Contrastive Learning Objective (NuCLR)
- Two temporal windows are sampled from the same recording session as two views.
- Random dropout of up to 50% of neurons is applied for robustness.
- **InfoNCE loss**: The same neuron across the two views forms a positive pair; different neurons within the same population form negative pairs.
- **Key distinction**: Negative pairs are not constructed across different animals or sessions, avoiding an excess of trivially easy negatives.

### Evaluation Protocols
- **Transductive**: The test population participates in pretraining; a classifier is trained on a subset of labeled neurons.
- **Transductive zero-shot**: The test population participates in pretraining but no labels are used.
- **Inductive zero-shot**: The test population is entirely unseen; no retraining is performed.

## Key Experimental Results

### Cell Type Decoding (Macro F1)

### Main Results

| Dataset | Setting | NuCLR | NeuPRINT | NEMO | LOLCAT |
|--------|------|-------|----------|------|--------|
| Allen VC (3 classes) | Ind. zero-shot | **0.720** | N/A | 0.419 | 0.412 |
| Bugeon E vs I | Transductive | **0.811** | 0.666 | N/A | 0.721 |
| Bugeon 5-class | Transductive | **0.610** | 0.495 | N/A | 0.290 |

### Brain Region Decoding (Macro F1)

### Ablation Study

| Dataset | Setting | NuCLR | NEMO |
|--------|------|-------|------|
| IBL 10 regions | Ind. zero-shot | **0.530** | 0.379 |
| Steinmetz 4 regions | Transductive | **0.959** | 0.699 |

### Scaling Analysis
- Doubling the number of pretraining animals yields greater gains in cell type decoding than doubling the number of supervised labels.
- Using only 12.5% of labels to train the classifier surpasses baselines trained with 100% of labels.

## Highlights & Insights
1. **Population context is critical**: Methods relying solely on single-neuron features (NEMO/LOLCAT) fall substantially behind.
2. **Zero-shot generalization**: The same pretrained model transfers directly to entirely new animals without retraining.
3. **First scaling analysis**: More unlabeled data (i.e., more animals) consistently improves performance.
4. **Cross-modality applicability**: The same framework applies to both electrophysiology and calcium imaging data.

## Limitations & Future Work
1. Decoding inhibitory neuron subtypes (5-class) achieves only F1 = 0.39 under the inductive setting, leaving room for improvement.
2. Spatial attention scales as $O(N^2)$ in population size, which may limit applicability to very large-scale recordings.
3. Validation is currently restricted to mouse data; generalization to primate or human brain data remains to be verified.
4. Each probe insertion is treated as an independent population, leaving cross-probe information unexploited.

## Related Work & Insights
- **vs. NEMO**: NEMO uses a CLIP-style approach with autocorrelograms and waveform templates, lacking population context.
- **vs. NeuPRINT**: Uses population-level statistical summaries but cannot generalize inductively.
- **vs. LOLCAT**: A supervised method that requires labels and relies on ISI distributions.
- **vs. POYO+**: A multi-session decoding method whose neuron embeddings substantially underperform NuCLR on cell type decoding.

## Related Work & Insights
- Contrastive learning in neuroscience as a paradigm: temporal invariance as a self-supervised signal.
- The permutation-equivariant spatiotemporal Transformer design is transferable to other set-structured data.
- The observed scaling laws suggest that the value of large-scale neural datasets (e.g., Allen Brain Atlas) will continue to grow.

## Rating
- **Novelty**: ⭐⭐⭐⭐ Self-supervised learning with population context for neuron identity represents a new paradigm.
- **Experimental Thoroughness**: ⭐⭐⭐⭐⭐ Four datasets, three evaluation protocols, scaling analysis, and ablation studies.
- **Writing Quality**: ⭐⭐⭐⭐⭐ Problem-driven narrative, rigorous structure, and clear figures.
- **Value**: ⭐⭐⭐⭐ An important tool for computational neuroscience.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] In Context Semi-Supervised Learning](../../ICLR2026/self_supervised/in_context_semi-supervised_learning.md)
- [\[CVPR 2026\] Reconstructing Spiking Neural Networks Using a Single Neuron with Autapses](../../CVPR2026/self_supervised/reconstructing_spiking_neural_networks_using_a_single_neuron_with_autapses.md)
- [\[NeurIPS 2025\] Self-Supervised Contrastive Learning is Approximately Supervised Contrastive Learning](self-supervised_contrastive_learning_is_approximately_supervised_contrastive_lea.md)
- [\[ICML 2025\] Test-Time Training Provably Improves Transformers as In-Context Learners](../../ICML2025/self_supervised/test-time_training_provably_improves_transformers_as_in-context_learners.md)
- [\[NeurIPS 2025\] SEAL: Semantic-Aware Hierarchical Learning for Generalized Category Discovery](seal_semantic-aware_hierarchical_learning_for_generalized_category_discovery.md)

</div>

<!-- RELATED:END -->
