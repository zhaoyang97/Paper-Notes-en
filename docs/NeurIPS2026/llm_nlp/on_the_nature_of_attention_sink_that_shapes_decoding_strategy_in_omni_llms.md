---
content_hash: bb059450a7cbee91
description: '[NeurIPS 2026][LLM (Other)][omnimodal LLMs] This paper presents the
  first systematic analysis of attention sink representations in Omnimodal LLMs, uncovering
  that sink value vectors serve as a shared global bias across token outputs, and
  introduces OutRo—a training-free, FlashAttention-compatible inference-time modulation
  method that incurs only 1.1× decoding overhead.'
tags:
- NeurIPS 2026
- LLM (Other)
- omnimodal LLMs
- attention sink
- decoding strategy
- gated rotation
- causal mask relaxation
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni_llms/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni_llms/) for clean math rendering, diagrams, and cross-venue search.

# On the Nature of Attention Sink that Shapes Decoding Strategy in Omni-LLMs

**Conference**: NeurIPS 2026  
**arXiv**: [2603.14337](https://arxiv.org/abs/2603.14337)  
**Code**: [https://github.com/kaistmm/Outro](https://github.com/kaistmm/Outro)  
**Area**: LLM (Other)  
**Keywords**: omnimodal LLMs, attention sink, decoding strategy, gated rotation, causal mask relaxation  
**Web**: [https://en.papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni_llms/](https://en.papernotes.org/NeurIPS2026/llm_nlp/on_the_nature_of_attention_sink_that_shapes_decoding_strategy_in_omni_llms/)  

## TL;DR
This paper presents the first systematic analysis of attention sink representations in Omnimodal LLMs, uncovering that sink value vectors serve as a shared global bias across token outputs, and introduces OutRo—a training-free, FlashAttention-compatible inference-time modulation method that incurs only 1.1× decoding overhead.

## Background & Motivation
Omnimodal Large Language Models (Omni-LLMs, such as Qwen2.5-Omni and video-SALMONN2+) jointly process video, audio, and text sequences end-to-end. In multimodal reasoning scenarios, the vast majority of sequence tokens originate from dense video frames and continuous audio segments. Consequently, the routing of attention across these extensive multimodal contexts governs both inference behavior and cross-modal alignment quality. Within the study of attention mechanisms, the attention sink phenomenon has drawn extensive attention: models consistently allocate disproportionate attention mass to structurally defined tokens with near-zero semantic information (e.g., `<BOS>` or punctuation tokens).

Prior work presents two conflicting views regarding the nature and role of attention sinks. One prevailing school of thought holds that sink tokens serve an exclusively structural purpose under softmax normalization; because their value representations exhibit near-zero norms, heads heavily attending to sinks are considered inactive or dormant, motivating sink-based head pruning and gating. The alternative view argues that sinks aggregate meaningful contextual representations. In the multimodal context of Omni-LLMs, which interpretation holds? Furthermore, can sink identification criteria established in vision-language models (VLMs) or text LLMs be directly transferred?

Investigating these questions reveals that directly applying VLM outlier-dimension criteria ($\Phi_{\text{VLM}}$) to Omni-LLMs suffers severe degeneration, erroneously classifying an overwhelming fraction of semantically meaningful tokens as sinks in deeper layers. Furthermore, head-by-head ablation shows that pruning sink-heavy heads yields inconsistent performance shifts—improving accuracy in some cases while severely degrading it in others. Decomposing the multi-head attention output indicates that because almost all tokens attend heavily to the sink, the sink value vector acts as an additive shared bias across every token's output. **The core idea is that attention sinks in Omni-LLMs are not redundant components but structured global biases; adaptively rotating non-sink head outputs toward this sink value direction and relaxing the causal mask once at an early structural transition layer sharpens this global bias and substantially enhances multimodal reasoning without additional training or forward passes, incurring only a 1.1× decoding overhead.**

## Method

### Overall Architecture
OutRo is an inference-time decoding modulation method designed specifically for Omni-LLMs that requires no parameter updates, no additional forward passes, and no explicit computation or storage of full attention maps. During layerwise autoregressive generation, OutRo first leverages the LLM massive activation criterion $\Phi_{\text{LLM}}$ to identify the sparse set of genuine sink token indices $\mathcal{S}^{(\ell)}$, and averages their value vectors across each head to obtain the shared bias direction $\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}$.

The modulation operates through two complementary mechanisms: for non-sink token positions, OutRo calculates the directional alignment between the head output and the sink value vector, applying a lightweight ReLU-tanh soft gate to adaptively rotate the head output toward the shared bias while strictly preserving its original vector norm; for sink positions, OutRo relaxes the autoregressive causal mask once at an early layer (approximately one-seventh of total depth, $\ell_{\text{enh}}$), allowing sink queries to attend bidirectionally across the full multimodal context and sharpen the global bias representation. Because all operations execute directly on the head output representations ($\mathbf{O}_h$), OutRo is fully compatible with hardware-accelerated kernels such as FlashAttention.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Multimodal Input Sequence<br/>Video / Audio / Text Tokens"] --> B["Layerwise Multi-Head Attention<br/>MHA Computes Head Outputs O_h"]
    B --> C["Sink Identification & Bias Extraction<br/>Identify S via Φ_LLM & Average Value Vectors v_bar"]
    C --> D{"Token Position & Layer Depth Check"}
    D -->|Non-Sink Position ns| E["ReLU-tanh Gated Head Rotation<br/>Cosine Alignment & Norm-Preserving Rotation"]
    D -->|Sink Position at Depth ℓ_enh| F["One-Time Causal Mask Relaxation<br/>Bidirectional Multimodal Context Aggregation"]
    E --> G["Cross-Modal Attention Rebalancing<br/>Released Sink Attention Redirects to Under-Attended Modalities"]
    F --> G
    G --> H["Head Concatenation & Linear Projection W_O<br/>Produce Layer Hidden States for FFN"]
```

### Key Designs

**1. Robust Sink Identification via Massive Activation and Shared Bias Extraction**

In multimodal sequences dominated by audio-visual features, identifying true attention sinks requires separating genuine structural anchors from high-magnitude modality features. Applying the visual attention sink criterion $\Phi_{\text{VLM}}$—which flags tokens based on pre-selected LLM sink outlier dimensions $D_{\text{sink}}$ exceeding a relative threshold $\tau=20$—collapses in Omni-LLM settings: as layer depth increases, over 20% to 30% of all tokens (including critical visual entities like moving objects or helicopters) are erroneously classified as sinks. Ablation reveals that zeroing out outlier dimensions on $\Phi_{\text{VLM}}$-detected tokens leaves performance virtually unaffected, proving they are false positives.

OutRo instead adopts the LLM massive activation criterion $\Phi_{\text{LLM}}$. Given hidden states $\mathbf{X}=\{\mathbf{x}_1,\dots,\mathbf{x}_N\}$ at layer $\ell$, a token is classified into the sink set $\mathcal{S}^{(\ell)}$ only when its maximum activation across dimensions satisfies:

$$\Phi_{\text{LLM}}(\mathbf{x}_i) = \max_{d\in\{1,\dots,D\}} |\mathbf{x}_i[d]| > \max\Big(100,\; 1000 \times \text{median}_{\mathbf{z}\in\mathbf{X}}(|\mathbf{z}|)\Big)$$

This criterion reliably and sparsely isolates a single structurally defined anchor token (typically the initial sequence token). Once $\mathcal{S}^{(\ell)}$ is identified, each head $h$ computes the average sink value vector $\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)} = \frac{1}{|\mathcal{S}^{(\ell)}|}\sum_{s\in\mathcal{S}^{(\ell)}}\mathbf{v}_{h,s}^{(\ell)}$, establishing the baseline direction of the global shared bias.

**2. Adaptive Head Output Rotation via ReLU-Tanh Soft Gating**

Decomposing the attention output into sink positions $\mathcal{S}$ and non-sink positions demonstrates that the sink update $\sum_{j\in\mathcal{S}} A_{h,i,j}\mathbf{v}_{h,j}$ functions as a uniform bias vector added to all token outputs. Rather than forcing the model to expend substantial attention mass simply to absorb this bias, OutRo injects this geometric alignment directly into the head output space.

To avoid extracting explicit attention matrices (which would break fused kernel implementations like FlashAttention), OutRo uses the cosine similarity between the head output $\mathbf{O}_{h,ns}$ and the average sink value vector $\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}$ as an efficient directional proxy (displaying a strong Pearson correlation of $\sim 0.7$ with actual sink attention). The raw similarity $c_{h,ns}$ is converted into an adaptive gate $g_{h,ns}$ using a smooth ReLU-tanh formulation:

$$c_{h,ns} = \cos\Big(\mathbf{O}_{h,ns},\;\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}\Big),\qquad g_{h,ns} = \tanh\left(\frac{\operatorname{ReLU}(c_{h,ns})}{t}\right)$$

with temperature $t=0.1$. The head output is rotated toward the sink value vector via gated projection, rescaled to preserve its original $L_2$ norm:

$$\hat{\mathbf{O}}_{h,ns} = \mathbf{O}_{h,ns} + \gamma g_{h,ns} \frac{\mathbf{O}_{h,ns}\cdot\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}}{\|\bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)}\|^2} \bar{\mathbf{v}}_{h,\mathcal{S}}^{(\ell)},\qquad \mathbf{O}^{\mathrm{rotated}}_{h,ns} = \frac{\|\mathbf{O}_{h,ns}\|}{\|\hat{\mathbf{O}}_{h,ns}\|} \hat{\mathbf{O}}_{h,ns}$$

where $\gamma > 0$ regulates rotation strength. By supplying this shared bias direction directly in the representation space, non-sink tokens no longer need to allocate heavy attention to the sink, releasing attention mass to rebalance toward under-attended input modalities (such as video or audio).

**3. Causal Mask Relaxation at Early Modality Structuring Depth**

Empirical analysis indicates that while the sink bias direction is stably encoded early in the model, standard autoregressive causal masking prevents initial sink tokens from directly perceiving subsequent audio-visual context. However, relaxing causal masking across all transformer layers introduces redundancy and disrupts deep task-specific semantic abstraction.

Because transformer architectures undergo an early phase of modality structuring during roughly the first one-seventh of their total depth, OutRo selectively relaxes the causal mask exclusively at depth $\ell_{\text{enh}}$ (e.g., Layer 4 in 28-layer Qwen2.5-Omni-7B; Layer 5 in 36-layer 3B models and video-SALMONN2+):

$$\mathbf{A}^{\mathrm{relaxed}}_{h,s,:} = \operatorname{Softmax}\left(\frac{\mathbf{Q}_{h,s}\mathbf{K}_h^\top}{\sqrt{D_h}}\right),\qquad \mathbf{O}^{\mathrm{relaxed}}_{h,s} = \mathbf{A}^{\mathrm{relaxed}}_{h,s,:}\mathbf{V}_h$$

By removing the causal constraint for sink queries at this single transition layer, sink positions aggregate rich global contextual representations across audio and video sequences, sharpening the shared bias direction before deep generation proceeds.

### Loss & Training
OutRo is an inference-time decoding strategy requiring no parameter updates, fine-tuning stages, or loss functions. The rotation strength hyperparameter $\gamma$ is selected via validation sweep over $[0.5, 4.0]$ and kept constant per architecture ($\gamma=3.0$ for Qwen2.5-Omni, $\gamma=0.5$ for video-SALMONN2+ and Qwen3-VL, $\gamma=1.5$ for VideoLLaMA3). The gating temperature is fixed at $t=0.1$, and mask relaxation is applied once at layer $\ell_{\text{enh}} \approx \frac{1}{7} L_{\text{total}}$.

## Key Experimental Results

### Main Results
OutRo is evaluated across seven video QA benchmarks spanning audio-visual question answering (OmniBench, AVUT, AVHBench, DailyOmni) and visual-only temporal reasoning (VideoHolmes, VideoMME Medium, ActivityNet-QA).

| Model Backbone | OmniBench (AV) | AVUT (AV) | AVHBench (Hallucination) | DailyOmni (AV) | VideoHolmes (V) | VideoMME (V) | ActivityNet (V) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Omni-3B | 41.33 | 61.79 | 70.91 | 55.38 | 43.54 | 58.00 | 41.82 |
| + OutRo (Ours) | **42.03** (+0.70) | **62.87** (+1.08) | **71.67** (+0.76) | **55.56** (+0.18) | 43.54 (+0.00) | **58.11** (+0.11) | **41.86** (+0.04) |
| Qwen2.5-Omni-7B | 47.37 | 65.79 | 71.60 | 54.14 | 47.46 | 62.44 | 43.59 |
| + OutRo (Ours) | **48.25** (+0.88) | **66.57** (+0.78) | **73.78** (+2.18) | **54.64** (+0.50) | **47.63** (+0.17) | **62.96** (+0.52) | **44.01** (+0.42) |
| video-SALMONN2+-3B | 36.69 | 56.73 | 62.07 | 51.71 | 42.68 | 73.67 | 44.31 |
| + OutRo (Ours) | **36.95** (+0.26) | **57.31** (+0.58) | **62.33** (+0.26) | **52.05** (+0.34) | **42.90** (+0.22) | **73.89** (+0.22) | **44.41** (+0.10) |

### Ablation Study
Ablations on sink key dimensions (Zero-K), rotation direction variants, gating mechanisms, and enhancement layers provide deep empirical validation:

| Configuration / Variant | Benchmark (Metric) | Result | Mechanistic Finding |
|---|---|---|---|
| Qwen2.5-Omni Baseline | AVHBench Accuracy | 70.91% | Base greedy decoding score |
| Zeroing Top-1 Sink Key Dimension (Zero-K) | AVUT / DailyOmni Acc. | 61.31% / 48.62% | Severe collapse vs. baseline (65.79% / 54.14%), proving sink keys carry essential attention-routing cues |
| Rotation toward Random Modality Token | AVHBench (3B) | 60.57%–61.75% | Degrades below baseline (64.39%), demonstrating the unique role of the sink value vector |
| Rotation toward Head-Mean Vector | AVHBench (3B) | 55.22% | Severe performance drop (>9%), indicating arbitrary pooling cannot replace sink bias |
| Gate: Uniform Rotation | AVHBench | 71.33% | Improves over baseline but lags behind nonlinear gating |
| Gate: Cubic Polynomial | AVHBench | 70.67% | Degrades below baseline due to aggressive over-suppression |
| Gate: Tanh Soft Gating (OutRo) | AVHBench | **71.44%** | Optimal performance via smooth saturation behavior |
| Enhancement: Early Layer L3 | AVHBench | 70.67% | Underperforms baseline; features lack structured global information at L3 |
| Enhancement: Repeated across All Layers | AVHBench | 71.08% | Redundant context aggregation diminishes gains |
| Enhancement: Single Step at L5 (OutRo) | AVHBench | **71.25%** | Maximizes context sharpening at the natural modality transition depth |

Computational cost comparison against contrastive decoding and attention manipulation methods:

| Decoding Method | Additional Forward Passes | GPU Memory (GiB) | Latency (sec/token) | Relative Latency |
|---|---|---|---|---|
| Flash-Attention (Baseline) | 0 | 11.48 | 0.98 | 1.00× |
| OutRo (Ours) | 0 | 11.48 | 1.09 | **1.11×** |
| VCD (Visual Contrastive Decoding) | 1 (2 forward passes) | 13.54 | 1.98 | 2.02× |
| Eager Attention | 0 | 17.87 | 2.00 | 2.04× |
| VAR (Visual Attention Reallocation) | 0 (Modifies attn maps) | 19.02 | 2.71 | 2.77× |
| AVCD (Audio-Visual Contrastive) | 3 (Up to 4 forward passes) | 27.65 | 7.88 | 8.04× |

### Key Findings
- **High sink attention does not indicate head redundancy**: Individual head pruning demonstrates that heads with near-identical high sink scores can yield entirely opposite impacts upon removal (e.g., pruning L15H3 increases accuracy by +1.36%, whereas pruning L24H10 causes a -3.91% degradation), disproving the assumption that sink heads are dormant components.
- **Rotation prompts automatic modality rebalancing**: Aligning head outputs with the sink value vector reduces overall attention allocated to sinks; the freed attention mass spontaneously shifts toward whichever modality was initially under-attended (e.g., video tokens in Qwen2.5-Omni, audio tokens in VideoLLaMA2).
- **Sink queries encode structured semantic priorities**: Pruning modality tokens based on their attention scores with the Layer 5 sink query allows retaining only 20% of tokens while reducing decoding latency by 25% and boosting accuracy from 70.91% to 71.38%, proving that early sink queries attend selectively to informative tokens.

## Highlights & Insights
- **Reframing the mathematical role of multimodal sinks**: Moves beyond the view of sinks as mere attention dumping grounds, demonstrating that the sink value vector serves as an additive global bias shaping decoding across all tokens.
- **Bypassing explicit attention manipulation**: By substituting cosine similarity for raw attention scores and executing interventions strictly in head output vector space, OutRo completely preserves FlashAttention compatibility without kernel re-engineering.
- **Broad generalization across multimodal and language regimes**: Beyond video-audio Omni-LLMs, OutRo generalizes successfully to image-text grounding (POPE) and pure-text mathematical reasoning (GSM8K on Qwen2.5-7B and Llama-3.1-8B).

## Limitations & Future Work
- **Manual tuning of rotation scale**: The rotation strength parameter $\gamma$ requires architecture-specific calibration ($\gamma=3.0$ for Qwen2.5 vs. $0.5$ for SALMONN2+), which is not yet determined dynamically.
- **Modest absolute gains on long videos**: Accuracy improvements across complex benchmarks average between 0.5% and 2.2%; incorporating adaptive token-level pacing could further amplify reasoning gains.

## Related Work & Insights
- **vs VAR (Kang et al., ICLR 2025)**: VAR identifies visual sinks using outlier criteria and reallocates attention maps directly, incurring a 2.77× latency overhead due to losing FlashAttention optimization; OutRo shows that outlier criteria collapse in Omni-LLMs and operates entirely in head output space with only a 1.11× slowdown.
- **vs AVCD / VCD (Jung et al., NeurIPS 2025; Leng et al., CVPR 2024)**: Contrastive decoding paradigms require multiple forward passes per decoding step; OutRo executes within a single forward pass, while remaining fully complementary and yielding compound gains when combined with contrastive decoding.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First study revealing the shared global bias nature of attention sinks in Omni-LLMs.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluated on 7 video QA benchmarks, extensive ablations, geometric analyses, and text-only extensions.
- Writing Quality: ⭐⭐⭐⭐⭐ Clearly articulated research questions (Q1–Q3) supported by disciplined empirical evidence.
- Value: ⭐⭐⭐⭐⭐ Highly practical, training-free, and hardware-efficient method for real-time Omni-LLM deployment.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Depth Exploration for LLM Decoding](https://en.papernotes.org/NeurIPS2026/llm_nlp/depth_exploration_for_llm_decoding/)
- [\[NeurIPS 2026\] DMax: Aggressive Parallel Decoding for dLLMs](dmax_aggressive_parallel_decoding_for_dllms.md)
- [\[NeurIPS 2026\] When Attention Closes: How LLMs Lose the Thread in Multi-Turn Interaction](when_attention_closes_how_llms_lose_the_thread_in_multi-turn_interaction.md)
- [\[NeurIPS 2026\] Confidence-Based Decoding is Provably Efficient for Diffusion Language Models](confidence_based_decoding_is_provably_efficient_for_diffusion_language_models.md)
- [\[NeurIPS 2026\] Dependency-Guided Parallel Decoding in Discrete Diffusion Language Models](dependency_guided_parallel_decoding_in_discrete_diffusion_language_models.md)

</div>

<!-- RELATED:END -->
