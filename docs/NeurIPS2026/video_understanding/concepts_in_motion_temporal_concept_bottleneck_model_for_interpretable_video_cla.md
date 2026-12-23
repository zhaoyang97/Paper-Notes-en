---
title: >-
  [Paper Note] Concepts in Motion: Temporal Concept Bottleneck Model for Interpretable Video Classification
description: >-
  [NeurIPS 2026][Video Understanding][Concept Bottleneck Models] MoTIF introduces diagonal temporal self-attention and VLM concept discovery to enable interpretable, intervenable video classification without channel mixing.
tags:
  - NeurIPS 2026
  - Video Understanding
  - Concept Bottleneck Models
  - Interpretability
  - Temporal Attention
date: 2026-10-26
content_hash: 5d109cb21f3327ba
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/video_understanding/concepts_in_motion_temporal_concept_bottleneck_model_for_interpretable_video_cla/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/video_understanding/concepts_in_motion_temporal_concept_bottleneck_model_for_interpretable_video_cla/) for clean math rendering, diagrams, and cross-venue search.

# Concepts in Motion: Temporal Concept Bottleneck Model for Interpretable Video Classification

**Conference**: NeurIPS 2026  
**arXiv**: [2509.20899](https://arxiv.org/abs/2509.20899)  
**Code**: [https://github.com/patrick-knab/MoTIF](https://github.com/patrick-knab/MoTIF)  
**Area**: Video Understanding  
**Keywords**: Concept Bottleneck Models, Video Classification, Interpretability, Diagonal Temporal Attention, Concept Intervention  
**Web**: [https://en.papernotes.org/NeurIPS2026/video_understanding/concepts_in_motion_temporal_concept_bottleneck_model_for_interpretable_video_cla/](https://en.papernotes.org/NeurIPS2026/video_understanding/concepts_in_motion_temporal_concept_bottleneck_model_for_interpretable_video_cla/)  

## TL;DR
Addressing the core dilemma that standard video transformers entangle concept channels and obscure attribution while static concept bottlenecks discard temporal dynamics, MoTIF introduces per-concept diagonal temporal self-attention and VLM-based concept discovery to achieve interpretable and intervenable video classification while bridging the gap to black-box baselines.

## Background & Motivation
Concept Bottleneck Models (CBMs) enforce an intermediate representation layer composed of human-understandable concepts prior to final classification, providing transparent decision pathways and post-hoc test-time intervention capabilities. While CBMs have been thoroughly investigated in static image classification, extending this paradigm to the video domain introduces profound architectural and conceptual challenges. Unlike static imagery, video understanding fundamentally hinges on temporal progression: atomic actions unfold across successive time steps, recurrent patterns define event categories, and isolated frames are often ambiguous without temporal context.

The central tension of temporal concept modeling lies in the conflict between temporal aggregation power and concept-level attribution. Modeling complex, variable-length video dependencies requires transformer-style attention architectures; however, standard multi-head self-attention relies on dense channel mixing within its projection layers. Once distinct semantic concept dimensions become entangled across time within the transformer backbone, concept-level purity is irrevocably compromised, destroying any ability to attribute predictions to specific concept dynamics. Prior video CBM attempts either collapsed temporal sequences via naive global mean-pooling (erasing all temporal dynamics) or relied on constrained, domain-specific primitives such as body pose keypoints.

This paper's angle of attack is that temporal context can be modeled entirely within each concept's independent trajectory, deferring semantic composition to the final transparent linear prediction layer. **The core idea is to introduce MoTIF (Moving Temporal Interpretable Framework), a video CBM that couples class-conditioned VLM concept discovery with strictly isolated per-channel diagonal temporal self-attention, delivering global, localized, and temporal dependency explanations without any cross-concept channel mixing.**

## Method

### Overall Architecture
MoTIF processes video through three sequential stages: temporal concept activation extraction, isolated per-channel temporal modeling, and smoothed temporal logit pooling with multi-view attribution. Given an input video split into $T$ temporal windows $w_t$, a class-conditioned VLM discovery module extracts an expressive dictionary of textual object and action concepts $\mathcal{C}$ from training videos. Each window is embedded via a frozen vision backbone and matched against the concept bank using cosine similarity, forming an unentangled concept activation matrix $X \in \mathbb{R}^{T \times C}$. MoTIF then applies diagonal temporal self-attention independently within each concept channel, passes the sequence through a learnable nonnegative affine transformation and Softplus activation $Z$, computes window-level logits, and aggregates them into a video prediction via Log-Sum-Exp (LSE) pooling.

The complete dataflow and reasoning pipeline is illustrated below:

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Video (T Temporal Windows)"] --> B["VLM Concept Discovery & Window Matching<br/>Extract Object & Action Concept Matrix X"]
    B --> C["Per-Channel Diagonal Temporal Attention<br/>Sinusoidal Positional Encoding + Depthwise QKV"]
    C --> D["Per-Concept Nonnegative Affine Transform<br/>Learnable Scale-Shift + Softplus Activation Z"]
    D --> E["Temporal Linear Head & LSE Logit Pooling<br/>Video-Level Prediction & Time-Importance Profile"]
    E --> F["Three-View Explanations & Interventions<br/>Global Attribution + Local Windows + Temporal Maps"]
```

### Key Designs

**1. Per-Channel Diagonal Temporal Self-Attention: Pure Concept Isolation**
To capture long-range temporal dependencies without allowing cross-concept feature leakage, MoTIF replaces standard transformer linear projections with depthwise concept projections. Given the concept activation matrix $X \in \mathbb{R}^{T \times C}$, fixed sinusoidal positional encodings are added to encode sequence ordering. Each concept dimension $c \in \{1, \dots, C\}$ is projected using channel-specific scalar weights across time, corresponding to depthwise $1 \times 1$ convolutions:
$$Q_{:,c} = x_{:,c}\,\theta_Q^{(c)}, \quad K_{:,c} = x_{:,c}\,\theta_K^{(c)}, \quad V_{:,c} = x_{:,c}\,\theta_V^{(c)}$$
Temporal attention scores are calculated strictly per concept: $W_{c,t,u} = Q_{t,c} K_{u,c}$, followed by a softmax normalization over key time steps $u$, yielding concept-specific attention weights $W \in \mathbb{R}^{C \times T \times T}$. The refined representation is computed as:
$$X_{t,c}^{(L)} = \sum_{u=1}^T W_{c,t,u} V_{u,c}$$
Because attention computation is strictly confined to diagonal concept blocks, evidence from one concept channel cannot flow into another. Any learned temporal motif is attributable entirely to the corresponding concept, resolving the attribution entanglement of standard self-attention.

**2. Learnable Per-Concept Affine Calibration and Log-Sum-Exp Pooling**
To accommodate varying semantic thresholds and activation magnitudes across heterogeneous visual concepts while preserving differentiability and strict non-negativity, MoTIF applies a per-concept affine layer followed by Softplus:
$$Z_{t,c} = \mathrm{Softplus}(\gamma_c X_{t,c}^{(L)} + \delta_c)$$
where $\gamma_c$ and $\delta_c$ are learnable scale and shift parameters for concept $c$. The Softplus function guarantees non-negative activations, eliminating ambiguous negative cancellations and avoiding dead neurons.
To aggregate window-level predictions $\ell_t = W_k Z_{t,:} + b$ across variable video lengths, MoTIF employs smooth Log-Sum-Exp (LSE) pooling parameterized by temperature $\tau$:
$$\hat{\ell} = \tau \log \sum_{t=1}^T m_t \exp\left(\frac{\ell_t}{\tau}\right)$$
where $m_t$ denotes padding masks. LSE serves as a smooth surrogate for max-pooling: as $\tau \to 0$ it sharpens toward hard max-pooling, whereas larger $\tau$ approximates mean-pooling. Crucially, it propagates non-zero gradients across all highly activated temporal windows, enabling the model to adaptively integrate salient multi-window evidence.

**3. Three-View Attribution and Closed-Loop Concept Intervention**
MoTIF derives an interpretable decomposition that mathematically mirrors LSE pooling. For a target class $k$, the window-level concept contribution is $c_t^{(k)} = Z_{t,:} \odot W_{k,:}$ with score $s_t^{(k)} = \sum_{c=1}^C c_{t,c}^{(k)} + b_k$. The temporal importance distribution $\pi_t^{(k)} = \frac{\exp(s_t^{(k)}/\tau)}{\sum_u \exp(s_u^{(k)}/\tau)}$ naturally emerges as the derivative of the LSE pooled logits. This produces three complementary views:
- Global View: aggregated concept attributions $\bar{c}^{(k)} = \sum_{t=1}^T \pi_t^{(k)} c_t^{(k)}$ over the entire video.
- Local View: fine-grained concept activations within high-weight windows (large $\pi_t^{(k)}$).
- Temporal Dependency View: per-concept attention maps $W_{c,t,u}$ revealing contextual support across time (e.g., vertical stripes denote key temporal anchors, while uniform patterns reflect persistent activity).
Because concept pathways remain unmixed, the model naturally supports test-time interventions: destructive zeroing of key concepts confirms causal prediction reliance, while corrective manual editing of mispredicted concept dimensions directly repairs classification errors.

### Loss & Training
The overall training loss combines weighted cross-entropy with sparsity regularizers on classifier weights and concept activations:
$$\mathcal{L} = \mathrm{CE}(\hat{\ell}, y) + \lambda_{\ell_1} \|W\|_1 + \lambda_{\mathrm{sparse}} \frac{1}{\left(\sum_t m_t\right) C} \sum_{t,c} m_t |Z_{t,c}|$$
The $\ell_1$ penalty encourages concise, sparse class-concept associations in $W$, while activation sparsity penalizes spurious activations in $Z$. The network is trained for 100 epochs using AdamW with learning rate $10^{-3}$ ($10^{-4}$ for UCF101 and SSv2) and regularizer weights $\lambda_{\ell_1} = \lambda_{\mathrm{sparse}} = 10^{-3}$. Nonnegativity of classifier weights $W \ge 0$ is enforced via post-update projection (except on SSv2).

## Key Experimental Results

### Main Results
MoTIF was evaluated across four diverse video action benchmarks: Breakfast Actions (long procedural activities), HMDB51, UCF101, and Something-Something V2 (SSv2, fine-grained temporal relations). Results compare MoTIF against zero-shot baselines, a temporally collapsed Global CBM, and reference black-box video classifiers:

| Method Type | Method & Backbone | Breakfast (%) | HMDB51 (%) | UCF101 (%) | SSv2 (%) |
|---|---|---|---|---|---|
| Zero-shot Baseline | Zero-shot (PE-G/14) | $47.4 \pm 5.4$ | $60.7 \pm 1.0$ | $74.6 \pm 0.9$ | 2.2 |
| Interpretable Global CBM | Global CBM (PE-G/14) | $75.8 \pm 7.1$ | $77.8 \pm 0.8$ | $97.5 \pm 0.4$ | 33.6 |
| **Proposed CBM** | **MoTIF (ViT-L/14)** | $71.0 \pm 6.2$ | $76.1 \pm 0.5$ | $94.8 \pm 0.5$ | 25.8 |
| **Proposed CBM** | **MoTIF (PE-L/14)** | $83.2 \pm 6.2$ | $81.8 \pm 0.6$ | $97.0 \pm 0.3$ | 37.3 |
| **Proposed CBM** | **MoTIF (PE-G/14)** | **87.5 ± 4.9** | **83.0 ± 0.6** | **98.0 ± 0.2** | 40.4 |
| **Proposed Space-Time** | **MoTIF-ST (PE-G/14)** | $87.3 \pm 7.1$ | $82.1 \pm 1.0$ | **98.4 ± 0.3** | **41.9** |
| Black-box Video Model | TSM [Lin et al., 2019] | 59.1 | 73.5 | 95.9 | 61.7 |
| Black-box Video Model | NoFrame [Liu et al., 2021] | 62.0 | 73.4 | 96.4 | 62.7 |
| Black-box Video Model | VideoMAE V2 [Wang et al., 2023] | – | 88.1 | 99.6 | 76.8 |

Compared to explainable video baselines like DANCE, MoTIF achieves superior results: on UCF101 it scores 98.0% (vs 87.5% for DANCE), on HAA-100 it reaches 89.9% (vs 70.7% for DANCE), and attains 84.1% on HAA-500.

### Concept Intervention & Sensitivity Analysis
To verify whether MoTIF's decisions faithfully depend on sparse concept activations, the authors conducted destructive interventions (normalized prediction overlap after zeroing top-$k$ concepts, lower indicates higher causal dependence) and corrective interventions (repair rate on misclassified instances whose ground truth was in top-5 logits, higher is better):

| Dataset | Step $k$ | Destructive: Global Top-$k$ (↓) | Destructive: Global Rand. (↓) | Destructive: Window Top-$k$ (↓) | Corrective: Global Edit (↑) | Corrective: Local Edit (↑) |
|---|---|---|---|---|---|---|
| Breakfast | 0 (Unperturbed) | 1.000 | 1.000 | 1.000 | – | – |
| Breakfast | $k=1$ | 0.496 | 0.972 | 0.866 | 0.20 | 0.03 |
| Breakfast | $k=2$ | 0.229 | 0.950 | 0.775 | 0.47 | 0.10 |
| Breakfast | $k=3$ | 0.085 | 0.937 | 0.754 | 0.57 | 0.17 |
| Breakfast | $k=4$ | **0.028** | 0.909 | 0.732 | **0.80** | 0.20 |
| HMDB51 | 0 (Unperturbed) | 1.000 | 1.000 | 1.000 | – | – |
| HMDB51 | $k=1$ | 0.603 | 0.975 | 0.875 | 0.47 | 0.10 |
| HMDB51 | $k=2$ | 0.374 | 0.959 | 0.801 | 0.60 | 0.23 |
| HMDB51 | $k=3$ | 0.238 | 0.942 | 0.731 | 0.70 | 0.27 |
| HMDB51 | $k=4$ | **0.142** | 0.926 | 0.674 | **0.83** | 0.30 |

### Key Findings
- **Temporal modeling is indispensable for complex actions**: On the procedural Breakfast Actions benchmark, MoTIF outperforms the static Global CBM by 11.7% (87.5% vs 75.8%) and surpasses competitive black-box models including TSM (59.1%) and NoFrame (62.0%).
- **Controlled synthetic verification confirms sequence reliance**: In a synthetic test where class identity depends strictly on temporal shape trajectories (ascending, U-shape, etc.) and appearance is pure noise, MoTIF attains 86.97% accuracy, collapsing to 21.06% under random frame shuffling (near 20% chance level). The static Global CBM achieves only 35.5%.
- **High fidelity in concept intervention**: Zeroing the top-4 global concepts collapses prediction overlap to 0.028 on Breakfast and 0.142 on HMDB51 (versus >0.90 for random concept removal). In corrective mode, editing just 4 concepts repairs 80% to 83% of top-5 misclassified cases.

## Highlights & Insights
- **Depthwise diagonal attention reconciles transformers with concept attribution**: Isolating QKV projections into depthwise channel operations guarantees that concept representations are never mixed across channels, proving that attention-based temporal modeling does not inherently require sacrificing concept interpretability.
- **Temporal dependency maps provide structural context**: Attention weights $W_{c,t,u}$ reveal how a concept updates itself by attending to anchor keyframes across time, moving beyond single-frame presence to expose multi-frame contextual dependencies.
- **Broad cross-modal applicability**: The paradigm of "per-channel temporal self-attention + smooth pooling + VLM concept extraction" readily generalizes to other sequential domains, such as audio event detection, medical physiological time series, and robotic manipulation trajectory audit.

## Limitations & Future Work
- **Memory scaling with concept dictionary size**: While avoiding cross-channel matrix multiplication, computing an independent $T \times T$ attention matrix for every concept channel scales memory complexity to $\mathcal{O}(C T^2)$ (compared to $\mathcal{O}(H T^2)$ for standard multi-head attention), incurring noticeable GPU overhead on very long videos with large concept sets.
- **Fixed temporal windowing**: Fixed frame sampling per window (e.g., 16 frames) may inadequately capture high-speed atomic actions; adaptive or hierarchical multi-scale temporal windowing represents an important next step.
- **Dependency on VLM concept quality**: On SSv2, where classes involve abstract relational interactions ("putting something onto something"), a performance gap to large self-supervised models persists (VideoMAE V2 76.8% vs MoTIF 41.9%), indicating that extracting fine-grained dynamic relational concepts from VLMs remains challenging.

## Related Work & Insights
- **vs Global CBM [Koh et al., ICML 2020 / Jeyakumar et al., 2022]**: Global CBMs average temporal activations into a static vector before classification, discarding temporal order. MoTIF maintains localized window-level representations through diagonal self-attention, markedly outperforming global bottlenecks on complex temporal tasks.
- **vs DANCE [Lee et al., NeurIPS 2025]**: While DANCE disentangles textual and pose concepts, it lacks explicit per-concept temporal trajectory modeling. MoTIF models temporal dynamics via attention maps and achieves significant gains across UCF101 and HAA action benchmarks.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First concept bottleneck architecture to formalize unmixed diagonal temporal self-attention for video classification.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive evaluation across four benchmarks, synthetic temporal controls, and thorough destructive/corrective intervention experiments.
- Writing Quality: ⭐⭐⭐⭐⭐ Well-structured narrative with rigorous mathematical derivations and intuitive visual explanations.
- Value: ⭐⭐⭐⭐⭐ Bridges the performance-interpretability gap in safety-critical video domains, offering an actionable blueprint for high-stakes video AI.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2025\] HuMoCon: Concept Discovery for Human Motion Understanding](../../CVPR2025/video_understanding/humocon_concept_discovery_for_human_motion_understanding.md)
- [\[NeurIPS 2026\] TT-VidT: Decoupling the Temporal Axis for Efficient Motion-Centric Video Pretraining](https://en.papernotes.org/NeurIPS2026/video_understanding/tt-vidt_decoupling_the_temporal_axis_for_efficient_motion-centric_video_pretrain/)
- [\[NeurIPS 2026\] Training-Free Temporal Abstraction for General Video Understanding](https://en.papernotes.org/NeurIPS2026/video_understanding/training_free_temporal_abstraction_for_general_video_understanding/)
- [\[AAAI 2026\] ReaSon: Reinforced Causal Search with Information Bottleneck for Video Understanding](../../AAAI2026/video_understanding/reason_reinforced_causal_search_with_information_bottleneck_for_video_understand.md)
- [\[NeurIPS 2026\] Conditional Multi-Event Temporal Grounding in Long-Form Video](https://en.papernotes.org/NeurIPS2026/video_understanding/conditional_multi_event_temporal_grounding_in_long_form_video/)

</div>

<!-- RELATED:END -->
