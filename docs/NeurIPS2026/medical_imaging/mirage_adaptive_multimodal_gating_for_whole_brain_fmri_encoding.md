---
title: >-
  [Paper Note] MIRAGE: Adaptive Multimodal Gating for Whole-Brain fMRI Encoding
description: >-
  [NeurIPS 2026][Medical Imaging] Introduces MIRAGE, a brain encoding framework using frozen Qwen3-Omni features, adaptive layer gating via learnable latent queries, and a temporal Transformer to achieve state-of-the-art whole-brain fMRI prediction and out-of-distribution generalization.
tags:
  - NeurIPS 2026
  - Medical Imaging
  - Whole-Brain fMRI Encoding
  - Multimodal Foundation Model
  - Adaptive Layer Gating
  - Native Multimodal Fusion
date: 2026-10-30
content_hash: e2755f695ebc9297
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/medical_imaging/mirage_adaptive_multimodal_gating_for_whole_brain_fmri_encoding/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/medical_imaging/mirage_adaptive_multimodal_gating_for_whole_brain_fmri_encoding/) for clean math rendering, diagrams, and cross-venue search.

# MIRAGE: Adaptive Multimodal Gating for Whole-Brain fMRI Encoding

**Conference**: NeurIPS 2026  
**arXiv**: [2605.29850](https://arxiv.org/abs/2605.29850)  
**Code**: [https://github.com/epflneuroailab/mirage](https://github.com/epflneuroailab/mirage)  
**Area**: Medical Imaging  
**Keywords**: Whole-Brain fMRI Encoding, Multimodal Foundation Model, Adaptive Layer Gating, Native Multimodal Fusion, Naturalistic Movie Stimuli  
**Web**: [https://en.papernotes.org/NeurIPS2026/medical_imaging/mirage_adaptive_multimodal_gating_for_whole_brain_fmri_encoding/](https://en.papernotes.org/NeurIPS2026/medical_imaging/mirage_adaptive_multimodal_gating_for_whole_brain_fmri_encoding/)  

## TL;DR
Presents MIRAGE, a whole-brain fMRI encoding framework that pairs frozen Qwen3-Omni multimodal foundation models with learnable cross-attention layer gating poolers and a shared temporal Transformer, setting a new state-of-the-art in naturalistic brain response prediction and out-of-distribution generalization on Algonauts 2025.

## Background & Motivation
Human perception integrates continuous, parallel streams of multimodal information rather than processing isolated sensory channels in silos. A primary frontier in computational neuroscience is developing quantitative neural encoding models that leverage computational representations from artificial neural networks to predict cortical activity induced by natural sensory experiences. With the emergence of rich naturalistic movie-watching functional magnetic resonance imaging (fMRI) datasets, researchers can now capture the complex temporal dynamics across video imagery, environmental sounds, dialogue, and narrative language. However, standard multimodal brain encoding workflows still treat sensory integration as a downstream readout problem: features are extracted independently from unimodal vision, audio, and language models and fused only at the terminal temporal encoder or linear ridge regression stage (termed post-hoc fusion).

This prevailing pipeline exposes two fundamental tensions. First, it remains unresolved whether the cross-modal interactions formed during unified multimodal pretraining are inherently aligned with the human brain's cortical organization, or whether multimodal integration is truly better deferred to downstream neural mapping. Second, existing encoding pipelines enforce rigid layer selection—typically relying on a single handpicked layer or a coarse average across preselected blocks. Because different cortical regions (ranging from early sensory cortices to higher-order association hubs) exhibit drastically disparate representational depths, such rigid depth constraints substantially impair the model's capacity to adaptively map representations across diverse functional networks.

To rigorously isolate the contribution of native multimodal fusion and overcome rigid depth assumptions, this paper formulates the locus of multimodal integration as an explicit experimental variable. **Core idea: employ a single multimodal foundation model as a frozen stimulus encoder to supply native-fusion representations, coupled with per-modality adaptive layer gating poolers driven by learnable latent queries to dynamically harvest depth-stratified features for a shared temporal Transformer brain encoder.**

## Method

### Overall Architecture
MIRAGE adopts a modular, four-stage architecture designed to map continuous audiovisual movie stimuli into parcel-wise cortical BOLD responses. First, time-aligned stimulus sequences encompassing video frames, audio waveforms, and timestamped transcripts are fed into a frozen multimodal backbone, Qwen3-Omni-30B-A3B-Thinking, which exposes the full hidden states across all $L=48$ layers of its Language Module. Next, visual, auditory, and linguistic streams are routed to modality-dedicated Layer Gating Poolers; each pooler employs a bank of learnable latent queries to perform multi-head cross-attention over the layer stack, outputting a time-aligned sequence that preserves multiple specialized representational depths. The modality streams are linearly projected to a shared embedding dimension, concatenated along the hidden axis, and regularized with modality dropout ($p=0.3$). Subsequently, an 8-layer temporal Transformer brain encoder models long-range temporal dependencies and hemodynamic response delays. Finally, a per-subject linear projection head maps contextualized tokens to the Schaefer 1000 cortical parcels, followed by adaptive average pooling along the time axis to match the fMRI repetition time (TR) grid.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Naturalistic Multimodal Stimulus<br/>Aligned Video + Audio + Transcript"] --> B["Frozen Multimodal Foundation Model<br/>Qwen3-Omni 48-Layer Native-Fusion Representations"]
    B --> C["Adaptive Layer Gating Poolers<br/>24 Learnable Latent Queries via Cross-Attention"]
    C --> D["Linear Projection & Modality Dropout<br/>Map to Shared Space + Modality Dropout p=0.3"]
    D --> E["Temporal Transformer Brain Encoder<br/>8-Layer Transformer for Hemodynamic Dynamics"]
    E --> F["Subject-Specific Linear Head & Pooling<br/>Output 1000 Cortical Parcel BOLD Predictions"]
```

### Key Designs

**1. Native Multimodal Fusion Features: Disentangling Pretrained Interaction from Late Readout**

Conventional pipelines follow the TRIBE recipe by extracting unimodal features from isolated models (such as Llama-3.2-3B for text, Wav2Vec-BERT-2.0 for audio, and V-JEPA 2 for video), leaving all cross-modal interactions to the downstream brain readout. MIRAGE breaks this limitation by deploying the unified Qwen3-Omni-30B-A3B-Thinking backbone, interleaving video, audio, and text tokens directly within its internal multimodal mixer. The model extracts post-fusion representations $H^m \in \mathbb{R}^{L_m \times T \times d_m}$ across all 48 layers for each sensory channel. This architecture provides a strictly controlled benchmark against isolated tower features from the identical model, empirically establishing that the cross-modal synergies formed inside foundation models produce fundamentally superior, brain-aligned representations compared to late combinations of unimodal features.

**2. Latent Query Adaptive Layer Gating: Learning Flexible Depth-Resolved Mixtures**

Because distinct functional networks across the human cortex specialize at varying levels of representational abstraction, forcing a uniform depth across the whole brain is inherently suboptimal. MIRAGE assigns an independent cross-attention pooler to each modality, equipped with a bank of $n_q=24$ learnable query embeddings $Q^{(m)} \in \mathbb{R}^{n_q \times d_m}$. At each stimulus time step $t$, these latent queries cross-attend to the key-value states across all $L_m=48$ layers:

$$\tilde{a}_{t}^{m,q} = \sum_{\ell=1}^{L_m} \pi_{t,\ell}^{m,q} V_{\ell,t}^m, \quad \pi_{t,\ell}^{m,q} = \mathrm{softmax}_{\ell}\left( \frac{(Q_q^{(m)})^\top K_{\ell,t}^m}{\sqrt{d_m / h}} \right)$$

Rather than collapsing the layer stack into a single scalar weighted average, the outputs of all $n_q$ queries are concatenated along the hidden dimension: $a_t^m = [\tilde{a}_{t}^{m,1} \| \dots \| \tilde{a}_{t}^{m,n_q}] \in \mathbb{R}^{n_q d_m}$. This multi-query formulation allows distinct queries to autonomously specialize in different processing depths (such as early perceptual features versus late semantic abstractions). Furthermore, the attention weights $\pi_{t,\ell}^{m,q}$ provide an inspectable, transparent window into the layer-wise depth preferences favored by each modality.

**3. Shared Temporal Brain Encoder with Subject-Specific Readout: Decoupling Dynamics from Anatomy**

After projecting each modality to a common hidden dimension and applying random modality dropout ($p=0.3$) to guarantee robust inference under missing sensory streams, the unified sequence is processed by an 8-layer Transformer encoder (hidden dimension $D=3072$, 8 attention heads, $4\times$ feed-forward expansion). The entire temporal trunk is shared across all subjects and incorporates rotary positional embeddings (RoPE) alongside absolute temporal position embeddings to capture long-range temporal hemodynamic delay dynamics. Subject identity enters the model strictly through an individual per-subject linear projection head that maps contextualized states to the 1000 cortical parcels. This separation of shared temporal dynamics from individual anatomical variation prevents overfitting on small subject cohorts ($N_S=4$).

### Loss & Training
The framework is optimized end-to-end with the foundation model frozen, training only the layer gating poolers, projection layers, temporal encoder, and subject readout heads. The objective function is the parcel-wise mean-squared error (MSE) between predicted and measured BOLD responses:

$$\mathcal{L}_{\mathrm{MSE}} = \frac{1}{K \cdot P} \sum_{k=1}^K \sum_{p=1}^P (y_{k,p} - \hat{y}_{k,p})^2$$

Training uses AdamW with peak learning rate $10^{-4}$, decoupled weight decay $10^{-2}$, a OneCycleLR cosine annealing schedule with 10% warmup, and gradient norm clipping at 1.0. Final competitive benchmark submissions employ a validation-weighted ensemble over 15 high-performing checkpoints, weighting each checkpoint for each subject $s$ and parcel $p$ via a temperature-scaled softmax ($\tau=0.3$) over validation Pearson correlation $\rho_{s,p}^{(k)}$:

$$w_{s,p}^{(k)} = \frac{\exp(\rho_{s,p}^{(k)} / \tau)}{\sum_j \exp(\rho_{s,p}^{(j)} / \tau)}$$

## Key Experimental Results

### Main Results
Evaluations are conducted on the Courtois NeuroMod (CNeuroMod) dataset benchmarked in the Algonauts 2025 challenge across 4 subjects watching the TV series Friends (Season 6 for validation, Season 7 for in-distribution testing) and a curated out-of-distribution (OOD) movie benchmark (Movie10). Performance is measured by the mean Pearson correlation $r$ across all cortical parcels and subjects.

| Model Class | Model Variant | Val (S06) $r$ | Test (S07) $r$ | OOD Movies $r$ | OOD Sub-01 | OOD Sub-02 | OOD Sub-03 | OOD Sub-05 |
|---|---|---|---|---|---|---|---|---|
| Linear | Linear [14] (Baseline) | – | 0.203 | 0.090 | 0.099 | 0.086 | 0.102 | 0.071 |
| Linear | Linear (Post-hoc Fusion) | 0.211 | 0.204 | 0.104 | 0.115 | 0.103 | 0.111 | 0.087 |
| Linear | Linear (Native Fusion) | 0.227 | 0.223 | 0.134 | 0.152 | 0.131 | 0.141 | 0.112 |
| Single Model | TRIBE v1 [9] (Prev. SOTA) | – | 0.303 | 0.196 | 0.221 | 0.191 | 0.214 | 0.157 |
| Single Model | TRIBE v2 [23] | 0.195 | 0.187 | 0.116 | 0.130 | 0.112 | 0.125 | 0.097 |
| Single Model | Brain Encoder (Post-hoc) | 0.292 | 0.282 | 0.174 | 0.192 | 0.171 | 0.193 | 0.141 |
| Single Model | Brain Encoder (Native) | 0.301 | 0.291 | 0.195 | 0.212 | 0.194 | 0.213 | 0.162 |
| Single Model | **MIRAGE (Ours, Single)** | **0.319** | **0.310** | **0.217** | **0.244** | **0.210** | **0.235** | **0.179** |
| Ensemble | MedARC [24] | – | 0.288 | 0.209 | 0.230 | 0.200 | 0.230 | 0.174 |
| Ensemble | ModalityRNN [16] | – | 0.313 | 0.209 | 0.223 | 0.207 | 0.227 | 0.180 |
| Ensemble | TRIBE v1 Ensemble | – | 0.320 | 0.215 | 0.238 | 0.210 | 0.238 | 0.172 |
| Ensemble | VIBE [15] | – | 0.320 | 0.210 | 0.235 | 0.205 | 0.227 | 0.172 |
| Ensemble | **MIRAGE (Ours, 15-Model)** | **0.335** | **0.323** | **0.227** | **0.253** | **0.221** | **0.246** | **0.189** |

### Ablation Study
Ablations examine architectural component progression, input modality combinations, and the number of latent queries $n_q$ per modality.

| Experiment Scope | Configuration / Variant | Val Pearson $r$ | Gain / Note |
|---|---|---|---|
| **Architectural Attribution** | Raw cached features + Linear Probe | 0.227 | Linear ridge baseline without deep temporal modeling |
| | Post Cross-Attention Gating | 0.253 | Adaptive layer pooling yields $+0.026$ jump |
| | Post Brain Encoder | 0.305 | Temporal Transformer yields the largest gain ($+0.052$) |
| | Full End-to-End Model Output | 0.322 | Joint end-to-end alignment reaches peak accuracy |
| **Input Modality Ablation** | Text only (T) | 0.268 | Strong in language areas, weak in sensory cortex |
| | Vision only (V) | 0.281 | Dominates occipitotemporal visual regions |
| | Audio only (A) | 0.254 | Dominates superior temporal auditory cortex |
| | Vision + Text (V + T) | 0.301 | Substantially outperforms best single modality |
| | Vision + Audio (V + A) | 0.298 | Robust audiovisual multisensory synergy |
| | Audio + Text (A + T) | 0.289 | Complementary acoustic-linguistic integration |
| | Full Trimodal Input (V + A + T) | 0.319 | Demonstrates strictly non-redundant complementary value |
| **Latent Queries $n_q$** | $n_q = 1$ (Single weighted average) | 0.3134 | Severe information bottleneck, noticeably noisier across seeds |
| | $n_q = 4$ | 0.3165 | Recovers ~55% of the total multi-query gain ($\Delta r \approx 0.0031$) |
| | $n_q = 12$ | 0.3184 | Approaches plateau within $\sim 0.001$ of peak |
| | $n_q = 24$ (Default setting) | 0.3190 | Optimal balance of representational capacity and compute |
| | $n_q = 32$ | 0.3197 | Marginal gain ($\Delta r \approx 0.0007$) with $33\%$ parameter overhead |

### Key Findings
- **Decisive Superiority of Native Multimodal Fusion**: At every architectural complexity level (linear ridge, basic temporal encoder, and MIRAGE), native multimodal fusion from Qwen3-Omni systematically outperforms post-hoc fusion of independently extracted features. Furthermore, this advantage widens substantially under out-of-distribution shift: linear post-hoc models drop $\sim 40\%$ of their test accuracy on OOD Movies ($0.223 \to 0.134$), whereas MIRAGE retains generalizable cross-modal structures, dropping only $\sim 30\%$ ($0.310 \to 0.217$).
- **Component-Wise Progression**: Probing successive stages indicates that the temporal Brain Encoder drives the single largest performance jump ($+0.052$), proving that modeling hemodynamic delay and sequence context is vital for naturalistic brain encoding. The adaptive layer pooler adds another $+0.026$, corroborating the benefit of dynamic depth pooling over rigid layer heuristics.
- **Topographical Cortical Network Alignment**: Parcel-wise gain maps reveal that MIRAGE's improvements over matched linear models are strongest in the Visual network ($\Delta r \approx 0.13$) and Dorsal Attention network ($\Delta r \approx 0.12$), while smallest in the Limbic network ($\Delta r \approx 0.04$). This pattern aligns with the heavy engagement of social-visual processing (gaze, character motion) and top-down attentional tracking elicited by naturalistic movies.
- **Interpretable Modality Depth Specialization**: Inspecting cross-attention weights uncovers marked differences across modalities. Vision exhibits sharp layer selectivity, concentrating almost entirely in mid-depth layers (25–30); text engages both mid-depth layers (25–30) and deeper semantic abstraction stages (35–40); audio displays a diffuse profile spanning broader mid-depth layers. Across all three streams, early token-embedding layers (0–10) contribute negligible weight to cortical predictions.

## Highlights & Insights
- **Shifting the Multimodal Encoding Paradigm**: Rather than treating multimodal brain encoding as a late concatenation problem, the paper demonstrates that representations shaped by multimodal foundation model pretraining directly mirror biological multisensory processing principles, establishing a new feature extraction standard.
- **Multi-Query Pooling Avoids Depth Collapse**: In contrast to standard mean-pooling or single-scalar weighting, deploying 24 latent queries allows the model to preserve distinct depth mixtures simultaneously, enabling the downstream encoder to access fine-grained perceptual and high-level semantic features concurrently.
- **Orthogonal Four-Tier Architecture**: The decoupling into frozen foundation backbone, adaptive layer gating, shared temporal modeling, and individual anatomical readout establishes a modular blueprint adaptable to other functional neuroimaging modalities like EEG, MEG, or intracranial ECoG.

## Limitations & Future Work
- **Small Cohort Generalization**: The experimental validation relies on 4 subjects from the CNeuroMod dataset; while within-subject accuracy is exceptional, generalizing across broader diverse populations remains statistically constrained.
- **Storage and I/O Bottleneck from Full-Stack Caching**: Extracting and caching all 48 layers for every modality window requires substantial disk storage and intensive data loading bandwidth (amounting to $\sim 700$ GPU-hours for Qwen-Omni feature extraction across training sets).
- **Future Directions**: Exploring low-rank subject embeddings or hypernetworks for zero-shot subject adaptation, and refining attention attribution down to individual cortical parcels.

## Related Work & Insights
- **vs TRIBE / TRIBE v2**: TRIBE utilizes independent unimodal backbones (Llama, Wav2Vec, V-JEPA) with late trimodal Transformer fusion; MIRAGE leverages unified native-fusion features from Qwen3-Omni, outperforming TRIBE by a wide margin (single-model OOD $r=0.217$ vs $0.196$).
- **vs VIBE / MedARC / ModalityRNN**: These top Algonauts 2025 challenge entrants explored recurrent ensembles and multimodal LLM probes; a single MIRAGE model matches or exceeds their multi-model ensembles, while the 15-model MIRAGE ensemble establishes a new state-of-the-art across all splits ($r=0.227$ on OOD).
- **vs Fixed-Layer Linear Encoders**: Conventional encoding models rely on grid searches to select a single fixed layer; MIRAGE’s data-driven layer cross-attention eliminates heuristic manual tuning and provides interpretable neuroscientific depth diagnostics.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Systematically demonstrates the intrinsic cortical relevance of native multimodal foundation model representations and introduces an elegant, interpretable latent-query layer gating pooler.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluations across in-distribution and OOD benchmarks, full architectural and modality ablations, linear probe attributions, and Yeo-7 cortical network mapping.
- Writing Quality: ⭐⭐⭐⭐⭐ Impeccably structured, conceptually clear, mathematically precise, and richly contextualized within computational neuroscience.
- Value: ⭐⭐⭐⭐⭐ Establishes a definitive new SOTA for whole-brain naturalistic fMRI encoding and provides an actionable, modular methodology for the field.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] BrainWorld: A Structural-Prior-Conditioned Generative Model for Whole-Brain 4D fMRI Dynamics](brainworld_a_structural_prior_conditioned_generative_model_for_whole_brain_4d_fm.md)
- [\[NeurIPS 2026\] Fine-Tuning Language Encoding Models on Slow fMRI Improves Prediction for Fast ECoG](https://en.papernotes.org/NeurIPS2026/medical_imaging/fine_tuning_language_encoding_models_on_slow_fmri_improves_prediction_for_fast_e/)
- [\[ECCV 2026\] FlexiBrain: Resolution-Agnostic Voxel-Level Encoding for Native fMRI](https://en.papernotes.org/ECCV2026/medical_imaging/flexibrain_resolution-agnostic_voxel-level_encoding_for_native_fmri/)
- [\[NeurIPS 2026\] Cephalonauts-One: A Deep fMRI Dataset for Decoding Naturalistic Speech in the Human Brain](https://en.papernotes.org/NeurIPS2026/medical_imaging/cephalonauts_one_a_deep_fmri_dataset_for_decoding_naturalistic_speech_in_the_hum/)
- [\[NeurIPS 2026\] Information Bottleneck-Guided Adaptive Hypergraph Transformer for Brain Disease Diagnosis](https://en.papernotes.org/NeurIPS2026/medical_imaging/information_bottleneck-guided_adaptive_hypergraph_transformer_for_brain_disease_/)

</div>

<!-- RELATED:END -->
