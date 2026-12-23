---
title: >-
  [Paper Note] From Consistency to Complementarity: Aligned and Disentangled Multi-Modal Learning for Time Series Understanding and Reasoning
description: >-
  [EMNLP 2026][VLM Reasoning][Time Series Understanding and Reasoning] Addressing fine-grained cross-modal misalignment and redundant semantic entanglement between numerical series and visual plots in time series understanding and reasoning, MADI introduces patch-level contrastive alignment to establish physical grounding, hierarchical vector quantization to decouple shared redundancies from modality-unique signals, and critical-token highlighting to bolster inductive and causa…
tags:
  - "EMNLP 2026"
  - "VLM Reasoning"
  - "Time Series Understanding and Reasoning"
  - "Multimodal Large Language Models"
  - "Patch-level Multimodal Alignment"
  - "Discrete Disentangled Interaction"
  - "Critical-token Highlighting"
content_hash: 11456ffaa785ded5
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/EMNLP2026/vlm_reasoning/from_consistency_to_complementarity_aligned_and_disentangled_multi_modal_learnin/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/EMNLP2026/vlm_reasoning/from_consistency_to_complementarity_aligned_and_disentangled_multi_modal_learnin/) for clean math rendering, diagrams, and cross-venue search.

# From Consistency to Complementarity: Aligned and Disentangled Multi-Modal Learning for Time Series Understanding and Reasoning

**Conference**: EMNLP 2026  
**Paper**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.713/)  
**Code**: [https://github.com/usail-hkust/MADI](https://github.com/usail-hkust/MADI)  
**Area**: VLM Reasoning  
**Keywords**: Time Series Understanding and Reasoning, Multimodal Large Language Models, Patch-level Multimodal Alignment, Discrete Disentangled Interaction, Critical-token Highlighting  
**Web**: [https://en.papernotes.org/EMNLP2026/vlm_reasoning/from_consistency_to_complementarity_aligned_and_disentangled_multi_modal_learnin/](https://en.papernotes.org/EMNLP2026/vlm_reasoning/from_consistency_to_complementarity_aligned_and_disentangled_multi_modal_learnin/)  

## TL;DR
Addressing fine-grained cross-modal misalignment and redundant semantic entanglement between numerical series and visual plots in time series understanding and reasoning, MADI introduces patch-level contrastive alignment to establish physical grounding, hierarchical vector quantization to decouple shared redundancies from modality-unique signals, and critical-token highlighting to bolster inductive and causal reasoning.

## Background & Motivation
The rapid advancement of multimodal large language models (MLLMs) has inspired the burgeoning field of time series understanding and reasoning (TSUR). Unlike classical time series analysis tasks (e.g., forecasting, anomaly detection, or classification) that process isolated numerical inputs to generate fixed-format outputs, TSUR aims to interpret open-ended natural language queries alongside temporal observations to deliver interpretable textual explanations and causal deductions. To bridge time series signals into LLM representations, existing paradigms have evolved along two distinct trajectories: numerical-centric approaches (tokenizing raw numerical values or training specialized time series adapters) and visual-centric approaches (rendering time series as line plots to leverage pretrained vision encoders). However, numerical-centric methods struggle to discern high-level temporal structures such as global trends and periodicity due to the text-only pretraining gap, while visual-centric methods sacrifice localized numerical precision (such as subtle spikes, exact amplitudes, and noise statistics), impeding rigorous quantitative reasoning.

To overcome the trade-offs of single-modality formulations, hybrid frameworks attempt to concatenate numerical values with rendered line plots. Nevertheless, naively fusing these observational modalities exposes two fundamental bottlenecks: first, **fine-grained cross-modal representation misalignment**. Although numerical sequences and visual line plots depict identical underlying physical signals, they are typically projected by isolated encoders into disparate embedding spaces without explicit physical correspondence, compounding MLLM hallucinations when interpreting local temporal variations; second, **severe entanglement between shared and modality-specific semantics**. Because numerical and visual modalities originate from the same observation, their representations share substantial macro-level redundancies. Naive fusion strategies—such as token concatenation, additive blending, or unconstrained cross-attention—allow redundant shared signals to dominate the attention space, severely diluting the complementary contributions of modality-unique cues (such as precise numerical boundaries and abstract visual topologies).

Resolving these compounding challenges requires establishing strict spatial-temporal physical grounding while filtering shared redundancies to unleash synergistic cross-modal interaction. **Core idea: propose MADI, a multimodal LLM framework that establishes fine-grained physical grounding via patch-level contrastive alignment across numerical, visual, and textual modalities, isolates compact modality-common semantics through hierarchical vector quantization to extract clean modality-unique residuals for cross-attention interaction, and prepends query-aware critical tokens to achieve robust, high-precision temporal reasoning.**

## Method

### Overall Architecture
MADI is built upon a pretrained multimodal LLM (e.g., Qwen2.5-VL), preserving its vision encoder and transformer backbone while introducing three progressive modules:
1. **Patch-level Alignment (PA)**: Partitions the raw numerical sequence into non-overlapping patches, generates an adaptive-resolution line plot stripped of decorative elements, and constructs patch-wise descriptive statistical captions; a contrastive objective pulls numerical representations into the vision-language manifold.
2. **Discrete Disentangled Interaction (DDI)**: Operates on aligned representations using shared hierarchical residual vector quantization (RVQ) to compress multi-scale modality-common semantics into a compact discrete latent space; residual subtraction yields purified modality-unique features, which are then fused via cross-modal attention under explicit orthogonality constraints.
3. **Critical-token Highlighting (CTH)**: Employs a question-conditioned branch and a modality-intrinsic branch to identify task-relevant and structurally salient tokens, prepending them to the multimodal sequence.
Finally, statistics-preserved textual prompts are concatenated with the multimodal tokens to retain absolute numerical scale before feeding into the LLM backbone for autoregressive generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Raw Time Series X<br/>Numerical sequence x_i"] --> B["Patch-level Alignment PA<br/>Clean line plot + statistical captions + contrastive alignment"]
    B --> C["Discrete Disentangled Interaction DDI<br/>Hierarchical RVQ for common latents + unique residual cross-attention"]
    C --> D["Critical-token Highlighting CTH<br/>Question-conditioned + modality-intrinsic query attention"]
    D --> E["Statistics-Preserved Prompt Injection<br/>Prepend global stats + position-aware concatenation"]
    E --> F["Autoregressive LLM Decoding<br/>Generate structured explanations & causal deductions"]
```

### Key Designs

**1. Patch-level Alignment: Physically grounded numerical-visual-textual contrastive grounding**
To overcome the semantic discrepancy between numerical series and pretrained vision-language representations, PA discards coarse sequence-level projections in favor of localized, patch-wise correspondence. A time series $x_i$ of length $T_i$ is partitioned into $\tilde{T}_i = \lceil T_i / p_n \rceil$ patches. The visual line plot is rendered with adaptive resolution $\tilde{T}_i \cdot p_v \times p_v$ with all decorative plotting elements (axes, labels, ticks, and legends) stripped, guaranteeing an exact one-to-one spatial mapping between numerical patch $p^n_{i,j}$ and visual patch $p^v_{i,j}$. Concurrently, structured textual captions $s_{i,j}$ summarizing local timestamp boundaries, maximum, minimum, mean, and standard deviation are encoded by the backbone LLM's embedding layer and mean-pooled into $E^s_i$. Using numerical embeddings as anchors and temporally corresponding visual and textual tokens as positives within a contrastive InfoNCE formulation:

$$\mathcal{L}_{\text{PA}} = \mathcal{L}_{\text{n-v}}^{\text{align}} + \mathcal{L}_{\text{n-s}}^{\text{align}} = -\sum_{i,j} \log \frac{\exp(\text{sim}(e^n_{i,j}, \text{sg}[e^v_{i,j}])/\tau)}{\sum_{j'} \exp(\text{sim}(e^n_{i,j}, \text{sg}[e^v_{i,j'}])/\tau)} - \sum_{i,j} \log \frac{\exp(\text{sim}(e^n_{i,j}, \text{sg}[e^s_{i,j}])/\tau)}{\sum_{j'} \exp(\text{sim}(e^n_{i,j}, \text{sg}[e^s_{i,j'}])/\tau)}$$

Applying the stop-gradient operator $\text{sg}[\cdot]$ to the visual and textual branches forces the lightweight numerical encoder to align toward the well-structured vision-language manifold, anchoring numerical dynamics into an MLLM-compatible semantic space.

**2. Discrete Disentangled Interaction: Multi-scale residual quantization and orthogonalized fusion**
Continuous disentanglement methods often struggle with unbounded embedding spaces and noisy cross-modal correlations. DDI establishes a compact discrete latent space using hierarchical residual vector quantization across $M$ codebook levels $\{C^{(m)}\}_{m=1}^M$. At each quantization level $m$, residual tokens are average-pooled across non-overlapping windows of length $W = 2^{M-m}$ to capture multi-scale patterns ranging from coarse global trends to fine-grained local variations:

$$q_{n,i,j}^{(m)} = \arg\min_{c \in C^{(m)}} \|\tilde{r}_{n,i,j}^{(m-1)} - c\|_2^2, \quad r_{n,i,j}^{(m)} = r_{n,i,j}^{(m-1)} - q_{n,i,j}^{(m)}$$

Accumulating quantized vectors yields modality-common representations $Z^n_i$ and $Z^v_i$. Modality-unique semantics are obtained via residual decomposition: $U^n_i = E^n_i - Z^n_i$ and $U^v_i = E^v_i - Z^v_i$. To enforce clean separation, a bidirectional contrastive objective aligns common semantics, while a cosine orthogonality penalty discourages shared information from leaking into the residual components:

$$\mathcal{L}_{\text{orth}} = \frac{1}{2} \sum_{i,j} \left( |\text{sim}(z^n_{i,j}, u^n_{i,j})| + |\text{sim}(z^v_{i,j}, u^v_{i,j})| \right)$$

Finally, unique signals are cross-injected via asymmetric cross-attention: $\hat{E}^n_i = E^n_i + \text{CrossAttn}(E^n_i, U^v_i, U^v_i)$, allowing high-precision numerical dynamics and visual structural topologies to synergize without interference from redundant shared features.

**3. Critical-token Highlighting & Statistics-Preserved Prompts: Mitigating signal dilution and scale loss**
Directly supplying extended multimodal sequences to the LLM can dilute query-specific focal points. CTH integrates dual parallel cross-attention pathways to extract $H$ informative prefix tokens: the question-conditioned branch attends over modality tokens using compressed question queries $\tilde{Q}_q$, whereas the modality-intrinsic branch extracts prominent structural landmarks (e.g., abrupt shifts or inflection points) via learnable queries. The fused highlighted tokens $H^o_i$ are prepended to the modality sequences. Additionally, because standard input normalization erases absolute magnitudes essential for exact arithmetic queries (e.g., estimating peak amplitudes), a structured text prompt `[offset=... |scaling=... |length=... |max=... |min=... |left=... |right=...]` is prepended to the sequence, empowering the LLM to reconstruct absolute scales seamlessly.

### Loss & Training
Optimization follows a two-stage curriculum: during the initial warmup stage (first 2% of training steps), the LLM backbone and vision encoder are frozen while training the lightweight numerical encoder, hierarchical codebooks, and CTH modules; subsequently, all parameters are unfrozen for end-to-end full fine-tuning. The composite loss combines autoregressive language modeling with representation regularization:

$$\mathcal{L} = \mathcal{L}_{\text{LLM}} + \lambda_1 \cdot \mathcal{L}_{\text{PA}} + \lambda_2 \cdot \mathcal{L}_{\text{DDI}}$$

where $\mathcal{L}_{\text{DDI}} = \mathcal{L}_{\text{vq}} + \alpha \cdot \mathcal{L}_{\text{com}} + \beta \cdot \mathcal{L}_{\text{orth}}$. Hyperparameters are set to $\alpha=5$, $\beta=1$, $\lambda_1=0.02$, $\lambda_2=0.2$, embedding dimension $D=3584$, latent dimension $d=512$, and hierarchical levels $M=3$. Training is conducted on 4× NVIDIA A800 GPUs using LLaMA-Factory with DeepSpeed acceleration and FlashAttention, using AdamW with a learning rate of $1 \times 10^{-5}$ under a cosine decay schedule.

## Key Experimental Results

### Main Results
Evaluation encompasses synthetic datasets and a diverse hybrid real-world benchmark spanning AIOps system metrics, meteorology, finance, and traffic flow, evaluating categorical understanding (Accuracy/F1), numerical value extraction (Relative Accuracy $Acc_{rel}$), and high-order reasoning (inductive, deductive, causal, and comparative QA).

**Table 1: Performance on time series understanding tasks across synthetic and real-world datasets (%)**

| Dataset | Modality Type | Model | Noise (Cate. / Num.) | Local (Cate. / Num.) | Season (Cate. / Num.) | Trend (Cate. / Num.) | Corr. (Cate.) | Clus. (Cate.) | Overall (Cate. / Num.) |
|---|---|---|---|---|---|---|---|---|---|
| **Synthetic** | Numerical | DeepSeek-V3.2 | 74.39 / 47.15 | 31.70 / 23.13 | 78.35 / 67.16 | 78.57 / 85.04 | 36.64 | 30.20 | 43.81 / 37.74 |
| | Numerical | GPT-5.2 | 73.17 / 43.03 | 41.41 / 34.88 | 96.91 / 72.09 | 78.57 / 93.01 | 47.20 | 37.27 | 52.27 / 47.88 |
| | Numerical | ChatTS | 93.90 / 47.20 | 84.38 / 76.02 | 100.0 / 86.64 | 96.43 / 96.34 | 81.07 | 79.27 | 85.32 / 79.54 |
| | Visual | GPT-5.2 | 75.61 / 66.64 | 52.28 / 44.12 | 96.91 / 74.54 | 78.57 / 84.61 | 61.03 | 52.49 | 62.55 / 54.07 |
| | Visual | Gemini 3 Pro | 91.46 / 60.52 | 53.84 / 46.49 | 94.85 / 89.58 | 80.95 / 79.89 | 65.39 | 55.38 | 66.01 / 56.06 |
| | Num.+Visual | GEM | 96.34 / 56.25 | 80.81 / 70.08 | 100.0 / 85.01 | 91.67 / 95.77 | 82.15 | 78.45 | 84.36 / 75.27 |
| | Num.+Visual | **MADI (Ours)** | **98.78 / 78.39** | **91.45 / 84.73** | **100.0 / 93.27** | **94.05 / 96.60** | **86.89** | **84.35** | **89.99 / 87.22** |
| **Real-world** | Numerical | GPT-5.2 | 92.86 / 31.88 | 57.86 / 45.06 | 97.30 / 0.00 | 60.98 / 96.02 | 81.11 | 56.90 | 69.47 / 52.33 |
| | Numerical | ChatTS | 88.10 / 47.09 | 86.78 / 78.40 | 97.30 / 84.60 | 92.68 / 90.01 | 68.52 | 62.94 | 82.39 / 77.01 |
| | Visual | GPT-5.2 | 95.24 / 43.38 | 83.21 / 71.77 | 97.30 / 0.00 | 65.85 / 90.66 | 87.78 | 75.43 | 82.33 / 70.39 |
| | Visual | Gemini 3 Pro | 97.62 / 43.27 | 86.31 / 73.28 | 97.30 / 30.28 | 75.61 / 90.42 | 92.96 | 81.23 | 86.58 / 71.95 |
| | Num.+Visual | GEM | 90.48 / 45.76 | 90.48 / 80.30 | 94.59 / 78.10 | 87.80 / 92.06 | 70.00 | 70.43 | 84.04 / 78.29 |
| | Num.+Visual | **MADI (Ours)** | **97.62 / 55.95** | **93.81 / 86.30** | **100.0 / 94.42** | **87.80 / 88.48** | **77.78** | **70.14** | **88.54 / 83.78** |

**Table 2: Performance on high-level reasoning tasks on the hybrid evaluation benchmark (%)**

| Modality Type | Model | Inductive | Deductive | Causal | Comparison (MCQ2) | Overall Reasoning |
|---|---|---|---|---|---|---|
| Numerical | DeepSeek-V3.2 | 33.66 | 69.77 | 72.83 | 56.00 | 40.99 |
| Numerical | GPT-5.2 | 30.32 | 0.00 | 73.91 | 43.00 | 34.23 |
| Numerical | ChatTS | 55.66 | 51.16 | 58.70 | 53.00 | 55.50 |
| Visual | GPT-4o | 28.86 | 62.79 | 68.48 | 51.00 | 36.03 |
| Visual | Gemini 3 Pro | 36.57 | 62.79 | 70.65 | 68.00 | 43.87 |
| Num.+Visual | GPT-5.2 | 29.93 | 34.88 | 75.00 | 46.00 | 35.74 |
| Num.+Visual | GEM | 58.73 | 67.44 | 66.30 | 53.00 | 59.30 |
| Num.+Visual | **MADI (Ours)** | **57.68** | **67.44** | **76.09** | **62.00** | **61.98** |

### Ablation Study
Systematic ablations validate the respective necessity of Patch-level Alignment (PA), Discrete Disentangled Interaction (DDI), Critical-token Highlighting (CTH), and vector quantization (VQ).

**Table 3: Ablation study of MADI core components**

| Configuration | Categorical Understanding (Acc) | Numerical Understanding (Accrel) | Reasoning (Acc) | Note |
|---|---|---|---|---|
| **MADI (Full Model)** | **~0.90** | **~0.87** | **~0.62** | Complete aligned and disentangled architecture |
| w/o PA | ~0.865 | ~0.81 | ~0.575 | Removes patch-level multimodal contrastive alignment |
| w/o NVA | ~0.87 | ~0.82 | ~0.585 | Removes numerical-visual contrastive grounding |
| w/o NCA | ~0.885 | ~0.85 | ~0.60 | Removes numerical-caption contrastive grounding |
| w/o DDI | ~0.86 | ~0.805 | ~0.57 | Removes discrete disentanglement and residual interaction |
| w/o MD | ~0.875 | ~0.83 | ~0.59 | Removes modality disentanglement losses ($\mathcal{L}_{\text{com}}, \mathcal{L}_{\text{orth}}$) |
| w/o VQ | ~0.87 | ~0.82 | ~0.58 | Replaces hierarchical discrete RVQ with continuous encoders |
| w/o CTH | ~0.885 | ~0.845 | ~0.585 | Removes critical-token highlighting module |
| w/o Num. | ~0.86 | ~0.80 | ~0.565 | Disables numerical branch, retaining only visual inputs |

### Key Findings
- **Alignment and disentanglement operate as mutually reinforcing pillars**: Removing either PA or DDI leads to severe performance degradation (3% to 5% across both understanding and reasoning metrics), verifying that unaligned features impair disentanglement fidelity while non-disentangled alignment suffers from redundant interference.
- **Discrete latent spaces outperform continuous representations**: In the `w/o VQ` ablation, replacing discrete codebooks with continuous MLP projections drastically lowers numerical precision and reasoning accuracy. Cosine similarity distributions (KDE analysis) reveal that discrete VQ cleanly concentrates shared semantics near higher similarity values while pushing modality-unique residuals close to zero correlation.
- **Superior token efficiency and inference trade-off**: As documented in Table 5, general-purpose LLMs ingest 7,000 to 10,000 tokens when processing raw digit strings, and standard multimodal models exceed 10,000 tokens via naive concatenation. MADI achieves state-of-the-art accuracy with an average of only 1,517 tokens per query, drastically reducing deployment latency and compute overhead.

## Highlights & Insights
- **From naive whole-token fusion to purified complementary interaction**: Prior time series MLLMs routinely apply global self-attention across concatenated visual plots and numerical tokens, allowing shared macro features to overshadow fine-grained differences. MADI introduces a principled "grounding $\rightarrow$ shared filtering $\rightarrow$ unique residual interaction" pipeline that resolves attention dilution.
- **Unadorned visualization paired with statistical prompt injection**: Removing plotting decorations (axes, legends, grids) yields clean one-to-one spatial correspondence between visual and numerical patches. Simultaneously, injecting structured global normalization parameters via text prompts allows the LLM to reconstruct physical magnitudes with zero added model parameters.
- **Hierarchical residual vector quantization for multi-scale dynamics**: By adapting RVQ to time series with multi-scale pooling windows, MADI captures coarse trend sharedness at wider windows and local fluctuation sharedness at tighter granularities, providing an elegant template for time series representation learning.

## Limitations & Future Work
- **Reliance on line plot visualizations**: MADI currently relies solely on 2D line plots; for very long sequences or dense multi-sensor streams, overlapping line plots can lead to severe visual clutter. Integrating scalograms, spectrograms, or Gramian Angular Fields warrants exploration.
- **Lack of generative forecasting evaluation**: The present framework focuses on open-ended language reasoning and qualitative/quantitative QA rather than autoregressively generating future continuous temporal values.
- **Vulnerability to irregular sampling and missingness**: The patch-level discretization presupposes regular temporal grids. Irregularly sampled series with substantial missing values may disrupt one-to-one geometric patch alignment, necessitating neural ODEs or interpolation preprocessing.

## Related Work & Insights
- **vs ChatTS / ChatTime**: Pure numerical-centric architectures rely on value tokenization or dedicated 1D temporal encoders. While maintaining high local value fidelity, they struggle with global visual gestalt and cross-series trend comparisons; MADI complements numerical precision with aligned visual abstractions.
- **vs GEM**: GEM simply concatenates ECG signals and plots within an MLLM without explicit fine-grained physical grounding or feature disentanglement, restricting its scope to single-lead clinical data; MADI establishes patch-wise contrastive alignment and discrete RVQ decoupling, demonstrating robust cross-domain generalization on TSRBench.

## Rating
- Novelty: ⭐⭐⭐⭐ [Pioneering the use of hierarchical discrete VQ for multimodal time series disentanglement and patch-wise physical alignment]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive evaluations across synthetic and real-world benchmarks, rigorous ablations, visualization distributions, and token cost analyses]
- Writing Quality: ⭐⭐⭐⭐⭐ [Clear mathematical formalization, compelling architectural diagrams, and incisive analysis of multimodal representation challenges]
- Value: ⭐⭐⭐⭐⭐ [Provides an impactful blueprint for applying multimodal LLMs to industrial monitoring, financial reasoning, and scientific discovery]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2026\] Reasoning-Aligned Perception Decoupling for Scalable Multi-modal Reasoning](../../ICLR2026/vlm_reasoning/reasoning-aligned_perception_decoupling_for_scalable_multi-modal_reasoning.md)
- [\[ICML 2026\] Vision-aligned Latent Reasoning for Multi-modal Large Language Model](../../ICML2026/vlm_reasoning/vision-aligned_latent_reasoning_for_multi-modal_large_language_model.md)

</div>

<!-- RELATED:END -->
