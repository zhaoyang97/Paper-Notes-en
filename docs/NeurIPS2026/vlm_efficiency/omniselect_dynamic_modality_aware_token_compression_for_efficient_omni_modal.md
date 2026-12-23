---
content_hash: 32328874a84f0d41
reviewed: true
description: '[NeurIPS 2026][Multimodal Efficiency][Omni-modal Large Language Models]
  Addressing the issues of audio-video token explosion and static modality-guided
  pruning failures in Omni-LLMs, OmniSelect employs a lightweight AudioCLIP to dynamically
  evaluate query relevance and switch compression regimes, combining fine-grained
  temporal group pruning to achieve 1.19×–1.33× inference speedup while preserving
  94%–99% of full-token accuracy in a training-free manner.'
tags:
- NeurIPS 2026
- Multimodal Efficiency
- Omni-modal Large Language Models
- Training-free Token Pruning
- Dynamic Modality-Aware Compression
- Cross-modal Relevance
- Temporal Group Pruning
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/vlm_efficiency/omniselect_dynamic_modality_aware_token_compression_for_efficient_omni_modal/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/vlm_efficiency/omniselect_dynamic_modality_aware_token_compression_for_efficient_omni_modal/) for clean math rendering, diagrams, and cross-venue search.

# OmniSelect: Dynamic Modality-Aware Token Compression for Efficient Omni-modal Large Language Models

**Conference**: NeurIPS 2026  
**arXiv**: [2605.18041](https://arxiv.org/abs/2605.18041)  
**Code**: [https://github.com/Yangmrl-nlp/OmniSelect](https://github.com/Yangmrl-nlp/OmniSelect)  
**Area**: Multimodal Efficiency  
**Keywords**: Omni-modal Large Language Models, Training-free Token Pruning, Dynamic Modality-Aware Compression, Cross-modal Relevance, Temporal Group Pruning  
**Web**: [https://en.papernotes.org/NeurIPS2026/vlm_efficiency/omniselect_dynamic_modality_aware_token_compression_for_efficient_omni_modal/](https://en.papernotes.org/NeurIPS2026/vlm_efficiency/omniselect_dynamic_modality_aware_token_compression_for_efficient_omni_modal/)  

## TL;DR
Addressing the issues of audio-video token explosion and static modality-guided pruning failures in Omni-LLMs, OmniSelect employs a lightweight AudioCLIP to dynamically evaluate query relevance and switch compression regimes, combining fine-grained temporal group pruning to achieve 1.19×–1.33× inference speedup while preserving 94%–99% of full-token accuracy in a training-free manner.

## Background & Motivation
Omni-modal Large Language Models (Omni-LLMs) integrate visual, auditory, and textual signals within a unified autoregressive architecture, substantially boosting holistic perception and cross-modal reasoning in complex environments. However, processing continuous high-resolution video frames alongside streaming audio leads to an overwhelming sequence of multimodal tokens. Because self-attention exhibits quadratic computational and memory complexity with respect to sequence length, processing these extensive token sequences introduces severe computational bottlenecks during inference. While token reduction techniques have matured for isolated modalities such as images, single videos, or raw audio, they cannot directly accommodate the tightly coupled, cross-modal nature of omni-modal reasoning.

Existing token compression methods tailored for Omni-LLMs predominantly rely on fixed, unidirectional guidance mechanisms. For instance, OmniZip leverages salient audio cues as anchors to guide video token pruning, whereas OmniSIFT applies spatio-temporal video pruning coupled with vision-guided audio selection. The fundamental limitation of such static guidance is the implicit assumption that modality contributions remain constant. In reality, the relative significance of visual versus auditory information fluctuates drastically across queries. Audio-guided pruning can discard crucial visual context in vision-heavy scenarios like action recognition, while vision-guided pruning fails on acoustic-dominated queries such as speaker or musical instrument identification.

Employing an inflexible guidance modality inevitably causes catastrophic information loss and semantic collapse across diverse benchmarks. Therefore, the compression strategy should never be hardcoded to a single modality a priori, but must dynamically adapt to the query context. **Core idea: Dynamically estimate query-modality relevance via a lightweight cross-modal encoder to categorize inputs into adaptive pruning regimes, combining smooth budget reallocation across temporal chunks with asymmetric group-wise token pruning for training-free, high-fidelity omni-modal token compression.**

## Method

### Overall Architecture
OmniSelect operates as a training-free, two-stage framework: Stage 1 performs **Modality-Aware Dynamic Ratio Allocation**, where a lightweight AudioCLIP encoder calculates cosine similarity scores between the query and downsampled audio-visual features. Based on the score differences, it switches between three distinct regimes (Video-Centric, Audio-Centric, and Uniform Pruning) and smooths group-level retention ratios under a global budget constraint. Stage 2 executes the **Temporal Group Pruning Pipeline (TGP2)**, performing asymmetric intra-group token pruning according to modality-specific redundancy characteristics: applying Top-K on last-layer self-attention weights for audio tokens, and Bottom-K on local cosine similarity matrices for visual tokens to eliminate spatial redundancy.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Multimodal Input<br/>Video frames V + Audio stream A + Query q"] --> B["Modality-Aware Relevance Estimation<br/>AudioCLIP extracts embeddings & computes cross-modal cosine similarity"]
    B --> C["Strategy Decision & Dynamic Budget Allocation<br/>Categorize into 3 regimes & iteratively match global budget via Sigmoid mapping"]
    C --> D["Temporal Group Asymmetric Pruning (TGP2)<br/>Audio Attention Top-K + Video Cosine Bottom-K"]
    D --> E["Compressed Multimodal Tokens<br/>Concatenated and fed to Omni-LLM backbone for autoregressive generation"]
```

### Key Designs

**1. Modality-Aware Relevance Estimation & Dynamic Strategy Selection: Eliminating Semantic Drift from Static Guidance**
Prior methods rely on static unidirectional guidance (e.g., exclusively using audio to guide vision), which frequently selects the wrong modality prior when query demands shift. OmniSelect addresses this by adopting a lightweight AudioCLIP model (~200M parameters) that maps text, vision, and audio into a shared latent space. Video frames are temporally downsampled to minimize overhead, and linguistic filtering isolates nouns and adjectives from the query to eliminate non-informative syntactic tokens. Cross-modal cosine similarities are computed for each temporal chunk:

$$s_{i}^{(v)}=\frac{\mathbf{v}_{i}\cdot\mathbf{t}}{\|\mathbf{v}_{i}\|\,\|\mathbf{t}\|},\quad s_{i}^{(a)}=\frac{\mathbf{a}_{i}\cdot\mathbf{t}}{\|\mathbf{a}_{i}\|\,\|\mathbf{t}\|}$$

After averaging similarities across all frames to obtain $\bar{s}^{(v)}$ and $\bar{s}^{(a)}$, an adaptive threshold $\theta$ governs regime categorization: if $|\bar{s}^{(v)}-\bar{s}^{(a)}|\leq\theta$, both modalities are deemed balanced, triggering **Uniform Pruning**; if $\bar{s}^{(v)}-\bar{s}^{(a)}>\theta$, visual context dominates, activating **Video-Centric Pruning**; otherwise, **Audio-Centric Pruning** is deployed. For the secondary modality, standard uniform pruning is retained to prevent excessive contextual loss.

**2. Dynamic Intra-Group Budget Reallocation: Preserving Salient Temporal Chunks under Global Budget Constraints**
Simply assigning binary retain/prune decisions from raw similarities breaks global token budget constraints and risks extreme temporal over- or under-pruning. OmniSelect standardizes group-level similarities using their mean $\mu_s$ and standard deviation $\sigma_s$, transforming them via a temperature-scaled negative Sigmoid function into base pruning probabilities:

$$p_{i}=\sigma\left(-\frac{\hat{s}_{i}-\mu_{s}}{\tau\cdot\sigma_{s}}\right)$$

To satisfy the target pruned token count $N_{exp}=\rho_{v/a}\sum n_i$, base probabilities are iteratively rescaled and clipped over the active index set $\mathcal{A}=\{i\mid 0<\rho_i^{(k)}<1\}$:

$$\rho_{i}^{(k+1)}=\text{clip}\left(\rho_{i}^{(k)}+\frac{N_{exp}-\sum_{j=1}^{G}\rho_{j}^{(k)}n_{j}}{\sum_{j\in\mathcal{A}}n_{j}},0,1\right)$$

This iterative mechanism allows temporal segments with higher semantic relevance to receive larger token retention budgets, while strictly maintaining the designated global compression ratio.

**3. Temporal Group Pruning Pipeline (TGP2): Asymmetric Pruning Tailored to Modality-Specific Redundancy**
Following temporal budget allocation, substantial redundancy remains localized within each chunk. Recognizing the divergent representational traits of audio and vision, OmniSelect introduces an asymmetric pruning design. For audio tokens, self-attention maps in the final encoder layer strongly capture acoustic energy and temporal alignment; hence, the attention matrix $\mathbf{A}^{(a)}$ is extracted, pooled to match token indices, and filtered via Top-K:

$$\mathcal{I}_{i,a}=\text{TopK}\left(\mathbf{A}_{avg}^{(a)},\ k=\lfloor(1-\rho_{i,a}\%)\cdot\lceil\frac{n_{i,a}}{2}\rceil\rfloor\right)$$

For visual tokens, full self-attention computation is computationally prohibitive and prone to attention-sink bias. Because inter-group allocation has already handled temporal keyframe identification, intra-group visual redundancy predominantly manifests as dense clustering of background and adjacent spatial patches. OmniSelect counters this by calculating the token cosine similarity matrix $\mathbf{S}=\bar{\mathbf{V}}_i\bar{\mathbf{V}}_i^\top$ and employing a **Bottom-K selection strategy** to retain tokens with the lowest average inter-token similarity:

$$\mathcal{I}_{i,v}=\text{BottomK}\left(\frac{1}{N_{v}}\sum_{j=1}^{N_{v}}\mathbf{S}_{v,j},\ k=\lfloor(1-\rho_{i,v}\%)\cdot n_{i,v}\rfloor\right)$$

This strategy filters out densely correlated spatial clusters, maximizing semantic diversity and representative coverage within each temporal window.

### Loss & Training
OmniSelect is completely training-free and introduces zero learnable parameters, eliminating the expensive end-to-end retraining required by methods that use Straight-Through Estimators. For hyperparameter configuration, threshold $\theta$ is set using a piecewise rule: $\theta=0$ when $|\bar{s}^{(v)}-\bar{s}^{(a)}|\leq 2$, and $\theta=5$ when the gap exceeds 2. Inference across all benchmarks leverages FlashAttention for optimal GPU memory efficiency.

## Key Experimental Results

### Main Results
Evaluations on Qwen2.5-Omni (3B and 7B variants) across OmniVideoBench, VideoMME, and DailyOmni compare OmniSelect against full-token inference, random pruning, DyCoke (V&A), and OmniZip.

| Model | Method | Retained Ratio | OmniVideoBench Avg. | VideoMME Avg. | DailyOmni Avg. |
|---|---|---|---|---|---|
| **Qwen2.5-Omni-3B** | Full Tokens | 100% | 52.8 | 63.89 | 62.82 |
| | Random | 55% | 52.4 | 61.00 | 53.55 |
| | DyCoke (V&A) | 50% | 52.4 | 62.11 | 55.89 |
| | OmniZip | 45% | 52.7 | 63.74 | 56.14 |
| | OmniZip | 30% | 52.7 | 61.48 | 53.05 |
| | **OmniSelect (Ours)** | 45% | **53.3\*** | **63.93\*** | **58.06** |
| | **OmniSelect (Ours)** | 30% | **53.2** | **61.59** | **54.39** |
| **Qwen2.5-Omni-7B** | Full Tokens | 100% | 55.4 | 66.44 | 64.16 |
| | Random | 55% | 55.3 | 65.07 | 56.89 |
| | DyCoke (V&A) | 50% | 55.1 | 65.15 | 59.48 |
| | OmniZip | 45% | 55.4 | 66.03 | 59.98 |
| | OmniZip | 30% | 55.4 | 65.29 | 55.97 |
| | **OmniSelect (Ours)** | 45% | **56.4\*** | **66.33** | **60.65** |
| | **OmniSelect (Ours)** | 30% | **56.3** | **65.48** | **57.39** |

*Note: `*` indicates results outperforming Full Tokens. Frame budgets: 128 for OmniVideoBench and 512 for VideoMME.*

### Ablation Study
On the WorldSense benchmark with a 30% retained ratio, an ablation of modality-specific pruning operators highlights the efficacy of the asymmetric design (accuracy in %):

| Configuration | Operator Combination | Overall | Music | Games | Tech/Sci | Daily Life | Note |
|---|---|---|---|---|---|---|---|
| **Ours** | $V_{\mathrm{sim}} + A_{\mathrm{attn}}$ | **44.42** | **46.80** | **41.20** | **49.80** | **43.92** | Vision Cosine Bottom-K + Audio Attention Top-K |
| **Similarity Only** | $V_{\mathrm{sim}} + A_{\mathrm{sim}}$ | 43.25 | 43.84 | 39.48 | 48.37 | 41.95 | Switching audio to similarity drops Music (-2.96) |
| **Attention Only** | $V_{\mathrm{attn}} + A_{\mathrm{attn}}$ | 40.70 | 44.33 | 34.33 | 47.14 | 40.58 | Switching vision to attention collapses Games (-6.87) |

Regarding hardware efficiency (WorldSense, Qwen2.5-Omni-7B, 128 frames, 30% retention), OmniSelect cuts peak GPU memory from 25.08GB to 22.28GB (saving 2.80GB), accelerates prompt prefilling from 1119ms to 317ms (3.53× speedup), and reduces average end-to-end latency from 3.66s to 2.76s (1.33× speedup), outperforming OmniZip at 2.94s.

### Key Findings
- **Necessity of Asymmetric Operators**: Applying Cosine Bottom-K to vision prevents spatial patch clustering and avoids attention sink noise; applying Attention Top-K to audio accurately captures transient acoustic cues. Inverting either operator leads to substantial degradation.
- **Dynamic Strategy Categorization Overcomes Heuristics**: Tri-way categorization (Video-Centric, Audio-Centric, Uniform) outperforms any single static strategy on DailyOmni. On complex long videos (e.g., OmniVideoBench), removing distracting tokens occasionally allows the compressed model to outperform full-token inference.
- **Lightweight Estimator Trade-off**: AudioCLIP (~200M params, 0.191s overhead, 22.28GB memory) achieves 44.17% accuracy, outperforming the ~1B parameter ImageBind (43.88% accuracy, 2.701s latency, 26.45GB memory), proving that an ultra-lightweight estimator is optimal for training-free deployment.

## Highlights & Insights
- **Dynamic Query-Modality Alignment**: Breaks away from rigid unidirectional guidance assumptions, showing that omni-modal token compression must dynamically adjust modality precedence according to the user query.
- **Bottom-K Intra-Window Pruning**: Counter-intuitively demonstrates that selecting visual tokens with the lowest inter-token similarity effectively strips local spatial redundancy and enhances semantic diversity.
- **Budget-Constrained Probabilistic Mapping**: Translates raw semantic similarity into normalized pruning ratios via an iterative clipping algorithm, strictly honoring global budget constraints without causing temporal starvation.

## Limitations & Future Work
- **Heuristic Threshold Partitioning**: Strategy categorization relies on piecewise threshold rules ($\theta$), which cannot smoothly model ambiguous or heavily entangled audio-visual queries.
- **Discriminative Ceiling of Lightweight Estimators**: AudioCLIP occasionally misjudges subtle cross-modal relevance, causing suboptimal regime routing; any-correct oracle analysis indicates headroom remains for better selection heads.
- **Model Diversity**: Validations focus on the Qwen2.5-Omni family; verifying broader generalization across diverse omni-modal architectures and learned estimators remains valuable.

## Related Work & Insights
- **vs OmniZip**: OmniZip strictly enforces audio-guided video pruning, dropping vital visual tokens on visual-centric queries; OmniSelect dynamically balances modality dominance per query.
- **vs OmniSIFT**: OmniSIFT requires end-to-end training via Straight-Through Estimators; OmniSelect operates completely training-free with plug-and-play efficiency.
- **vs DyCoke**: DyCoke focuses primarily on temporal merging of adjacent tokens; OmniSelect integrates inter-group dynamic budget allocation and intra-group asymmetric pruning for superior multimodal reasoning.

## Rating
- Novelty: ⭐⭐⭐⭐ [Insightful critique of static modality guidance leading to an effective dynamic taxonomy]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Evaluated across 4 benchmarks, 3B/7B scales, ablation of operators, and hardware latency]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear structural flow, rigorous mathematical formulation, and well-organized insights]
- Value: ⭐⭐⭐⭐ [Training-free nature makes it highly practical for accelerating real-world Omni-LLM deployments]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] MASQuant: Modality-Aware Smoothing Quantization for Multimodal Large Language Models](../../CVPR2026/vlm_efficiency/masquant_modality-aware_smoothing_quantization_for_multimodal_large_language_mod.md)
- [\[CVPR 2026\] OmniZip: Audio-Guided Dynamic Token Compression for Fast Omnimodal Large Language Models](../../CVPR2026/vlm_efficiency/omnizip_audio-guided_dynamic_token_compression_for_fast_omnimodal_large_language.md)
- [\[NeurIPS 2026\] Breaking Modality Heterogeneity in Low-bit Quantization for Large Vision-Language Models](https://en.papernotes.org/NeurIPS2026/vlm_efficiency/breaking_modality_heterogeneity_in_low_bit_quantization_for_large_vision_languag/)
- [\[ECCV 2026\] DASH: Dynamic Audio-Driven Semantic Chunking for Efficient Omnimodal Token Compression](https://en.papernotes.org/ECCV2026/vlm_efficiency/dash_dynamic_audio-driven_semantic_chunking_for_efficient_omnimodal_token_compre/)
- [\[ACL 2026\] MACS: Modality-Aware Capacity Scaling for Efficient Multimodal MoE Inference](../../ACL2026/vlm_efficiency/macs_modality-aware_capacity_scaling_for_efficient_multimodal_moe_inference.md)

</div>

<!-- RELATED:END -->
