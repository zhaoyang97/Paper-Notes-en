---
title: >-
  [Paper Note] On the Nature of Attention Sink that Shapes Decoding Strategy in Omni-LLMs
description: >-
  [NeurIPS 2026][LLM (Other)][Attention Sink] This paper systematically investigates attention sinks in Omni-LLMs, reveals their functional nature as a shared global bias, refutes the assumption that sink heads are purely redundant, and proposes OutRo—a training-free inference-time strategy that achieves consistent cross-modal reasoning gains across 7 video QA benchmarks with only 1.11× decoding latency overhead.
tags:
  - "NeurIPS 2026"
  - "LLM (Other)"
  - "Attention Sink"
  - "Omni-LLM"
  - "Omnimodal Decoding"
  - "Training-Free Inference Modulation"
  - "Causal Mask Relaxation"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni-llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni-llms/) for clean math rendering, diagrams, and cross-venue search.

# On the Nature of Attention Sink that Shapes Decoding Strategy in Omni-LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2603.14337](https://arxiv.org/abs/2603.14337)  
**Code**: [https://github.com/kaistmm/Outro](https://github.com/kaistmm/Outro)  
**Area**: LLM (Other)  
**Keywords**: Attention Sink, Omni-LLM, Omnimodal Decoding, Training-Free Inference Modulation, Causal Mask Relaxation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni-llms/](https://en.papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni-llms/)  

## TL;DR
This paper systematically investigates attention sinks in Omni-LLMs, reveals their functional nature as a shared global bias, refutes the assumption that sink heads are purely redundant, and proposes OutRo—a training-free inference-time strategy that achieves consistent cross-modal reasoning gains across 7 video QA benchmarks with only 1.11× decoding latency overhead.

## Background & Motivation
Omnimodal Large Language Models (Omni-LLMs) represent a significant leap forward by jointly processing video, audio, and textual streams within a unified transformer architecture. However, processing continuous video frames and high-frequency audio segments injects an overwhelming volume of modality tokens that dominate the input sequence, imposing severe challenges on attention routing and cross-modal representation balance. A pervasive phenomenon observed across transformers is the attention sink, wherein models route an exorbitant share of attention mass toward a handful of semantically uninformative tokens (such as initial BOS tokens, punctuation, or uninformative background patches). Prior literature remains polarized regarding their operational role: one perspective considers sink-attending heads redundant inactive components due to their near-zero value norms, motivating aggressive head pruning or gating; conversely, another view suggests that attention sinks capture coarse-grained context or act as implicit representation anchors.

In the complex multimodal regime of Omni-LLMs, the exact geometric structure and functional behavior of attention sinks remain largely unexplored. Existing criteria developed for Vision-Language Models (VLMs) suffer from severe collapse when applied to Omni-LLMs, falsely classifying the majority of tokens—including semantically critical visual entities—as sinks. Furthermore, head-level ablation reveals that pruning sink-attending heads causes erratic performance fluctuations (either notable improvements or catastrophic drops), demonstrating that high sink attention does not equate to redundancy. Meanwhile, existing inference-time enhancement techniques, such as multimodal contrastive decoding or explicit attention-map editing, require multiple forward passes or disrupt hardware-accelerated kernels (like FlashAttention), thereby incurring prohibitive latency and memory overheads.

Addressing this tension, this paper presents a fine-grained geometric and functional analysis of attention sinks, discovering that the sink value vector behaves as a shared global bias term across all token outputs, while sink key vectors exhibit strong directional alignment with queries. **Core idea: treat attention sinks as shared global bias carriers, aligning non-sink head representations with the sink value direction via lightweight ReLU-tanh gated rotation while sharpening this bias through a single early-layer causal mask relaxation, boosting omnimodal reasoning without modifying attention maps or requiring multiple forward passes.**

## Method

### Overall Architecture
The proposed OutRo (Output Rotation) framework is a lightweight, training-free inference-time intervention deployed across transformer decoder layers. It leverages the structured direction encoded in attention sinks to guide cross-modal decoding without computing dense attention maps or running iterative forward evaluations. First, at each layer $\ell$, OutRo identifies sparse sink token indices $\mathcal{S}^{(\ell)}$ using the robust LLM-based activation criterion $\Phi_{\text{LLM}}$, and calculates the average sink value vector $\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}$ for each attention head $h$.

Following standard multi-head attention computation, OutRo executes two complementary mechanisms: for non-sink token positions, it utilizes cosine similarity as a directional proxy to parameterize a smooth ReLU-tanh gate, rotating the head output towards the sink value direction while strictly preserving the original output norm; for sink positions at a specific shallow transition layer ($\approx 1/7$ of total network depth), it selectively relaxes the causal attention mask, allowing sink queries to aggregate bidirectional visual and auditory context across the entire sequence. Finally, the modulated head outputs are concatenated and linearly projected via $\mathbf{W}_O$, seamlessly integrating with subsequent feed-forward networks.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input Sequence X<br/>Video, Audio, and Text Tokens"] --> B["Multi-Head Attention Computation<br/>Standard Q, K, V Projections & Causal Attention"]
    B --> C["Sink Identification & Mean Value Calculation<br/>Identify S via Φ_LLM & Compute Mean Sink Value Vector"]
    C --> D{"Layer & Position Dispatcher"}
    D -->|Shallow Mask Relaxation Layer L_enh| E["Sink Information Enhancement<br/>Sink Queries Bidirectionally Aggregate Full Context"]
    D -->|Standard Non-Sink Positions| F["Gated Head Output Rotation<br/>ReLU-tanh Gated Projection & Norm-Preserving Scaling"]
    E --> G["Head Concatenation & Linear Output Projection W_O<br/>Pass to FFN & Residual Addition"]
    F --> G
    G --> H["Autoregressive Generation of Next Token"]
```

### Key Designs

**1. Robust Sink Identification via Massive Activation Criteria**

Accurate identification of sink tokens is essential before applying representation modulation. The dimension-based sink criterion $\Phi_{\text{VLM}}$ commonly utilized in vision-language models—which flags tokens whose activation on pre-selected outlier dimensions exceeds a normalized threshold $\tau=20$—exhibits catastrophic collapse in Omni-LLMs. As network depth progresses, the vast majority of tokens are misclassified as sinks, obscuring true semantic content. The authors find that pre-selected sink dimensions heavily overlap with intrinsic outlier feature dimensions, rendering threshold tuning untransferable across model scales.

Instead, OutRo adopts the language-model activation criterion $\Phi_{\text{LLM}}$, operating on hidden states $\mathbf{X}=\{\mathbf{x}_1, \dots, \mathbf{x}_N\}$:
$$\Phi_{\text{LLM}}(\mathbf{x}_i) = \max_{d \in \{1,\dots,D\}} |\mathbf{x}_i[d]| > \max\left(100,\; 1000 \times \operatorname{median}_{\mathbf{z}\in\mathbf{X}}(|\mathbf{z}|)\right)$$
Across both Qwen2.5-Omni and video-SALMONN2+, $\Phi_{\text{LLM}}$ consistently isolates a sparse, structurally stable set of sink tokens (typically a single anchor token like the initial BOS token) per layer, completely avoiding semantic token contamination.

**2. ReLU-tanh Gated Head Output Rotation**

Based on the attention output decomposition:
$$\mathbf{O}_{h,i} = \sum_{j\in\mathcal{S}} A_{h,i,j} \mathbf{v}_{h,j} + \sum_{j\notin\mathcal{S}} A_{h,i,j} \mathbf{v}_{h,j}$$
the strong attention allocated across the sequence towards the sink implies that the sink value update functions as a shared bias vector added across all token representations. Geometric analysis shows that while sink key and value vectors have smaller magnitudes, their activations are structured rather than uniformly decayed. Providing this shared direction explicitly to non-sink tokens reduces the model's reliance on attending to sink tokens, freeing attention capacity that naturally redistributes towards under-attended modalities.

To circumvent the computational bottleneck of reading dense attention matrices, OutRo introduces a directional alignment proxy using the cosine similarity between non-sink head outputs $\mathbf{O}_{h,ns}$ and the average sink value $\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}$: $c_{h,ns} = \cos(\mathbf{O}_{h,ns}, \bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)})$, which strongly correlates with sink attention scores (Pearson $r \approx 0.7$). It then modulates rotation via a bounded soft gate:
$$g_{h,ns} = \tanh\left(\frac{\operatorname{ReLU}(c_{h,ns})}{t}\right), \quad t=0.1$$
The head output is updated via directional projection and strictly rescaled to preserve the original norm:
$$\hat{\mathbf{O}}_{h,ns} = \mathbf{O}_{h,ns} + \gamma g_{h,ns} \frac{\mathbf{O}_{h,ns} \cdot \bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}}{\|\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}\|^2} \bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}, \qquad \mathbf{O}_{h,ns}^{\text{rotated}} = \frac{\|\mathbf{O}_{h,ns}\|}{\|\hat{\mathbf{O}}_{h,ns}\|} \hat{\mathbf{O}}_{h,ns}$$
where $\gamma > 0$ controls rotation strength (e.g., $\gamma=3.0$ for Qwen2.5-Omni, $\gamma=0.5$ for video-SALMONN2+). The norm-preserving constraint guarantees that downstream layer activations remain within their natural dynamic scale.

**3. Sink Information Enhancement via Causal Mask Relaxation**

Because the sink token serves as the global representation bias, enhancing its contextual awareness directly enriches the orientation of the bias vector. Autoregressive causal masking artificially prevents early sink tokens from observing upcoming video and audio tokens.

OutRo intervenes at an early transition layer $\ell_{\text{enh}}$ (approximately $1/7$ of total depth: Layer 4 for 28-layer Qwen2.5-Omni7B, Layer 5 for 36-layer models) by removing the causal mask strictly for sink queries $s \in \mathcal{S}^{(\ell_{\text{enh}})}$:
$$\mathbf{A}_{h,s,:}^{\text{relaxed}} = \operatorname{Softmax}\left(\frac{\mathbf{Q}_{h,s} \mathbf{K}_h^\top}{\sqrt{D_h}}\right), \qquad \mathbf{O}_{h,s}^{\text{relaxed}} = \mathbf{A}_{h,s,:}^{\text{relaxed}} \mathbf{V}_h$$
This allows sink queries to aggregate bidirectional cross-modal context across the entire sequence. Because this relaxation occurs once at a single layer for only the sink positions and replaces only sink head outputs, it maintains strict autoregressive generation for all other tokens while injecting a substantially sharper contextual bias with negligible computation.

### Loss & Training
OutRo is an **entirely training-free** inference-time decoding strategy requiring no backpropagation, weight fine-tuning, or parameter updates.

Hyperparameters include the rotation strength $\gamma \in [0.5, 4.0]$ tuned via validation search and fixed per model architecture, and the enhancement depth fixed at $\lfloor L/7 \rfloor$. All evaluations run efficiently on a single NVIDIA RTX A6000 GPU using standard greedy or stochastic decoding.

## Experimental Results

### Main Results
OutRo is evaluated across seven video QA benchmarks spanning audio-visual understanding (OmniBench, AVUT, AVHBench, DailyOmni) and visual-only understanding (VideoHolmes, VideoMME, ActivityNetQA). Performance accuracy (%) under greedy decoding is summarized below:

| Model | Method | OmniBench | AVUT | AVHBench | DailyOmni | VideoHolmes | VideoMME | ActivityNetQA |
|-------|--------|-----------|------|----------|-----------|-------------|----------|---------------|
| Qwen2.5-Omni-3B | Baseline | 41.33 | 61.79 | 70.91 | 55.38 | 43.54 | 58.00 | 41.82 |
| Qwen2.5-Omni-3B | **+ OutRo** | **42.03** | **62.87** | **71.67** | **55.56** | **43.54** | **58.11** | **41.86** |
| Qwen2.5-Omni-7B | Baseline | 47.37 | 65.79 | 71.60 | 54.14 | 47.46 | 62.44 | 43.59 |
| Qwen2.5-Omni-7B | **+ OutRo** | **48.25** | **66.57** | **73.78** | **54.64** | **47.63** | **62.96** | **44.01** |
| video-SALMONN2+-3B | Baseline | 36.69 | 56.73 | 62.07 | 51.71 | 42.68 | 73.67 | 44.31 |
| video-SALMONN2+-3B | **+ OutRo** | **36.95** | **57.31** | **62.33** | **52.05** | **42.90** | **73.89** | **44.41** |

### Ablation Studies
Ablation analysis on Qwen2.5-Omni evaluating the core components of OutRo on AVHBench yields the following insights:

| Configuration / Variant | AVHBench A→V | AVHBench V→A | AVHBench Matching | Overall Acc. (%) | Description |
|-------------------------|--------------|--------------|-------------------|------------------|-------------|
| Baseline | 80.11 | 75.41 | 59.86 | 70.91 | Standard greedy decoding baseline |
| + Mask Relaxation (@ L5) | 80.37 | 75.81 | 60.18 | 71.25 | Sink information enhancement only |
| + Gated Rotation (Cosine) | 80.81 | 75.72 | 60.50 | 71.44 | Gated head output rotation only |
| **Full OutRo (Both)** | **81.42** | **76.54** | **61.20** | **71.67** | Dual mechanisms combined |
| Alternative: Random Video Token | - | - | - | 61.04 | Severe degradation, invalid geometry |
| Alternative: Random Audio Token | - | - | - | 60.57 | Severe degradation, breaks alignment |
| Alternative: Head Mean Vector | - | - | - | 55.22 | Catastrophic drop; mean direction harmful |
| Relaxation Depth: L3 (Onset Layer) | - | - | - | 70.67 | Early tokens lack aggregated semantics |
| Relaxation Depth: Every Layer | - | - | - | 71.08 | Redundant contextual leakage |

### Decoding Efficiency Comparison
Inference latency (seconds per token) and peak GPU memory evaluated on 100 samples from AVHBench are compared below:

| Decoding Method | GPU Mem. (GiB) | Latency (sec/token) | Relative Slowdown | Characteristics & Compatibility |
|-----------------|----------------|---------------------|-------------------|--------------------------------|
| FlashAttention Baseline | 11.48 | 0.98 | 1.00× | Standard base inference |
| **OutRo (Ours)** | **11.48** | **1.09** | **1.11×** | **Zero memory overhead; FlashAttention compatible** |
| VCD (Visual Contrastive) | 13.54 | 1.98 | 2.02× | 2× forward passes per step |
| Eager Attention | 17.87 | 2.00 | 2.04× | Unoptimized standard attention |
| VAR (Visual Attention Sink) | 19.02 | 2.71 | 2.77× | Explicit attention matrix manipulation |
| AVCD (Audio-Visual Contrastive) | 27.65 | 7.88 | 8.04× | Up to 4× forward passes per step |

### Key Findings
- **High Sink Attention Does Not Mean Redundancy**: Individual head-pruning experiments indicate that removing heads with comparably high sink scores produces conflicting outcomes—some heads improve accuracy upon ablation (e.g., L15H3 yields +1.36%), while others degrade performance significantly (e.g., L24H10 causes a -3.91% drop), confirming that sink representations encode critical functional features.
- **Attention Redistribution Normalizes Modality Imbalance**: Gated rotation consistently lowers attention allocated to sink tokens. Crucially, the released attention mass shifts preferentially toward the under-attended modality (in Qwen2.5-Omni, video tokens gain +0.0127 attention mass compared to +0.0022 for audio tokens), actively mitigating cross-modal imbalance.
- **Orthogonal Compatibility with Contrastive Decoding**: OutRo integrates seamlessly with existing contrastive decoding techniques (e.g., AVCD and VCD), delivering additive gains on benchmarks like OmniBench (raising Qwen2.5-Omni3B + AVCD from 39.58% to 40.81%).

## Highlights & Insights
- **Paradigm Inversion for Attention Sinks**: Shifts the view of attention sinks from passive "dump tokens" or softmax artifacts to active carriers of a global bias vector, demonstrating that aligning hidden representations with the sink direction substantially enhances reasoning without pruning.
- **Hardware-Friendly Intervention**: Replaces explicit attention map manipulation with a lightweight cosine similarity proxy applied directly to head outputs before linear projection, preserving complete compatibility with FlashAttention and adding only 1.11× decoding overhead.
- **Broad Multi-Domain Generalizability**: While tailored to Omni-LLMs, extensive experiments demonstrate that OutRo generalizes effectively to visual-only VLMs (Qwen2.5-VL, VideoLLaMA3), image-text hallucination benchmarks (POPE), and even text-only mathematical reasoning (GSM8K on Llama-3.1-8B and Qwen2.5-7B).

## Limitations & Future Work
- **Manual Calibration of Rotation Strength**: The rotation scaling parameter $\gamma$ currently requires offline tuning per model family (varying from 0.5 to 3.0), lacking an automated, layer-adaptive dynamic scheduling mechanism.
- **Modest Absolute Improvement Margins**: While OutRo yields consistent, statistically sound improvements across all evaluated benchmarks and models, the absolute accuracy gains typically range between 0.5% and 2.2%, suggesting room for exploring multi-scale or hierarchical sink modulation in future work.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] When Attention Closes: How LLMs Lose the Thread in Multi-Turn Interaction](when_attention_closes_how_llms_lose_the_thread_in_multi-turn_interaction.md)
- [\[NeurIPS 2026\] Confidence-Based Decoding is Provably Efficient for Diffusion Language Models](confidence_based_decoding_is_provably_efficient_for_diffusion_language_models.md)
- [\[NeurIPS 2026\] Theory on Attention Dynamics for Out-of-Distribution In-Context Learning](https://en.papernotes.org/NeurIPS2026/llm_nlp/theory_on_attention_dynamics_for_out-of-distribution_in-context_learning/)
- [\[NeurIPS 2026\] Depth Exploration for LLM Decoding](https://en.papernotes.org/NeurIPS2026/llm_nlp/depth_exploration_for_llm_decoding/)
- [\[NeurIPS 2026\] Prompt–Activation Duality: Improving Activation Steering via Attention-Level Interventions](promptactivation_duality_improving_activation_steering_via_attention-level_inter.md)

</div>

<!-- RELATED:END -->
