---
title: >-
  [Paper Note] LensVLM: Selective Context Expansion for Compressed Visual Representation of Text
description: >-
  [NeurIPS 2026][model_compression][Visual-Text Compression] Renders text into low-resolution images for global scanning and employs a learned Expand tool to selectively decompress critical regions into lossless text, preserving full-text accuracy at 4.3x effective compression.
tags:
  - NeurIPS 2026
  - model_compression
  - Visual-Text Compression
  - Selective Context Expansion
  - Tool-Augmented Reasoning
  - Long-Context Efficiency
date: 2026-10-30
content_hash: 732e8690ba6afd74
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/model_compression/lensvlm_selective_context_expansion_for_compressed_visual_representation_of/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/model_compression/lensvlm_selective_context_expansion_for_compressed_visual_representation_of/) for clean math rendering, diagrams, and cross-venue search.

# LensVLM: Selective Context Expansion for Compressed Visual Representation of Text

**Conference**: NeurIPS 2026  
**arXiv**: [2605.07019](https://arxiv.org/abs/2605.07019)  
**Code**: [https://github.com/apple-aiml-research/ml-lensvlm](https://github.com/apple-aiml-research/ml-lensvlm)  
**Area**: Model Compression  
**Keywords**: Visual-Text Compression, Selective Context Expansion, Tool-Augmented Reasoning, Reinforcement Learning, Long-Context Efficiency  
**Web**: [https://en.papernotes.org/NeurIPS2026/model_compression/lensvlm_selective_context_expansion_for_compressed_visual_representation_of/](https://en.papernotes.org/NeurIPS2026/model_compression/lensvlm_selective_context_expansion_for_compressed_visual_representation_of/)  

## TL;DR
LensVLM compresses long documents into low-resolution rendered images for efficient global scanning and trains the VLM to selectively expand critical regions into uncompressed text via an Expand tool, matching full-text QA accuracy at 4.3x effective compression while outperforming retrieval and token pruning baselines.

## Background & Motivation
In practical long-context deployments of large language models, the quadratic computational and memory scaling of self-attention poses a severe barrier to handling multi-document contexts. Existing compression paradigms suffer from rigid structural trade-offs: retrieval-augmented generation (RAG) commits to a discrete set of top-$k$ chunks chosen a priori before the query is fully reasoned over, irrevocably discarding global overview and failing on distributed multi-hop evidence; token pruning methods like LLMLingua-2 irreversibly drop tokens without a recovery mechanism; and expanding tokenizer vocabularies incurs steep retraining costs while fixing the compression factor.

Visual-text compression offers a compelling alternative: rendering text into images allows vision-language models (VLMs) to process text within a fixed visual token budget. Because the rendering parameters provide a fine-grained, continuous compression knob without altering the underlying model architecture or tokenizer, it retains comprehensive spatial coverage of the input. However, this approach rapidly hits a "fidelity wall": as compression increases, characters shrink below the vision encoder's effective resolving power, rendering text illegible. Direct visual reading collapses catastrophically under aggressive compression, dropping from a 72.4% full-text upper bound to 31.3% at 5x compression, and deteriorating further at higher rates.

Rather than expecting a VLM to read illegible pixels directly, this work posits that compression should not be an irreversible, lossy destruction of context, but a dynamic capability the model can selectively invert when needed. While low-resolution visual tokens cannot convey token-level details, they preserve coarse topological and contextual signals sufficient to pinpoint relevant regions. **Core idea: Reframe visual-text compression as a two-stage "global coarse scanning + on-demand selective inversion" pipeline, enabling the VLM to scan highly compressed page images and invoke a learned Expand tool to dynamically recover key images into uncompressed text across multi-turn reasoning.**

## Method

### Overall Architecture
LensVLM integrates an inference framework driven by deterministic rendering and tool use with a specialized post-training recipe encompassing synthetic trajectory bootstrap (SFT) and on-policy reinforcement learning (RL).

At inference time, an input document is converted via a deterministic CPU renderer into a sequence of $K$ compressed images $\mathcal{V} = (v_1, \ldots, v_K)$. The frozen vision encoder tokenizes each image into $n_k$ visual tokens, yielding an input compression rate (ICR) defined as:
$$C_{\mathrm{in}} = \frac{N}{\sum_{k=1}^K n_k}$$

The language model consumes these compressed visual tokens alongside the query $q$ and executes multi-turn generation. In each turn, the model articulates reasoning, issues an $\textsc{Expand}(k)$ call targeting image index $k$, receives the uncompressed representation $\tau_k$, and continues reasoning conditioned on the newly injected evidence until it yields the final answer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Long Text Input<br/>Raw Document (≤32K tokens)"] --> B["Deterministic Text Rendering<br/>CPU Layout into K Compressed Images"]
    B --> C["Visual Global Scanning<br/>Low Visual-Token Footprint to VLM"]
    C --> D["Selective Dynamic Expansion<br/>Autonomous Expand Tool Invocations"]
    D --> E["Multi-Turn Reasoning<br/>Uncompressed Content Context Injection"]
    E -->|Need More Evidence| D
    E --> F["Answer Generation<br/>Factually Grounded Response"]
```

### Key Designs

**1. Deterministic Text Rendering: Enabling Continuous and Hardware-Aligned Compression**

To eliminate vocabulary expansion or architecture retraining, the method applies deterministic font layout and line wrapping to convert text into fixed-dimension page images. Image widths are constrained to exact multiples of 32 pixels to align with the vision encoder's patch stride of 16 and 2x2 spatial merging, ensuring an integer number of visual tokens without rounding distortion. Three standard presets are established: 5x (72 visual tokens/image), 10x (48 visual tokens/image), and 15x (24 visual tokens/image), establishing a clean 3:2:1 visual token ratio across presets. This design turns compression into an easily configurable run-time knob where a 10,000-token document compresses into just 648 to 1,800 visual tokens.

**2. Selective Dynamic Expansion: Reversing Lossy Visual Compression via Tool Inversion**

Instead of forcing the model to decipher micro-scale typography, LensVLM conceptualizes the compressed image sequence as a coarse spatial index and designates $\textsc{Expand}(k)$ as the functional inverse of the lossy renderer. When the model invokes $\textsc{Expand}(k)$, it receives the uncompressed representation $\tau_k$—the exact source text for rendered documents, or high-resolution visual crops (Zoom) for native multimodal pages. To fairly benchmark against static baselines, the paper defines the Effective Compression Rate (ECR):
$$C_{\mathrm{eff}} = \frac{N}{T_{\mathrm{reader}}}$$
where $T_{\mathrm{reader}}$ accounts for both initial compressed visual tokens and all tokens appended across tool expansion turns, capturing the true end-to-end token efficiency.

**3. Hard-Sample Privileged Trajectory Synthesis: Sidestepping Degradation Distillation Noise**

Attempting to distill tool-use behaviors directly from frontier VLMs operating over heavily compressed images yields noisy, hallucinated traces because standard models cannot resolve blurred text. To solve this, the pipeline adopts a privileged synthesis strategy. An initial evaluation filters out "easy" samples that the base model answers without tools, isolating the challenging "hard" subset. A powerful synthesis model (Qwen3.5-397B) is then provided with the question, the gold answer, and the ground-truth evidence text in its uncompressed form. This privileged setup allows the teacher to generate coherent multi-turn reasoning chains and correct $\textsc{Expand}$ invocations without suffering from visual degradation errors.

**4. Answer-Gated Reward Reinforcement Learning: Correcting Off-Policy Shift and Tool Redundancy**

While SFT instills the basic syntax and mechanics of tool calls, the model inherits the teacher's trajectory distribution and struggles to recover when its own early selections drift. To resolve this distribution shift, on-policy RL with DAPO is applied directly on the VLM using only final answer correctness, without exposing gold evidence page annotations. To encourage tool utilization when visual evidence is uncertain while preventing gratuitous calls, an answer-gated reward function is formulated:
$$R(y, a^\star) = 0.7 \cdot c + 0.3 \cdot c \cdot u$$
where $c \in \{0, 1\}$ denotes answer correctness verified by an LLM judge, and $u = \mathbb{I}[\textsc{Expand} \in y]$ indicates whether at least one tool call was executed. Gating the tool bonus by correctness prevents the model from gaming the objective via unhelpful expansions, training it to self-regulate to an average of only 1.3 tool calls per trajectory.

### Loss & Training
During both SFT and RL phases, the vision encoder and projector are completely frozen, updating only the 9B language model parameters to maximize training throughput and minimize memory footprints. SFT minimizes the standard autoregressive negative log-likelihood on the hard subset, with expanded tool responses masked from the loss calculation:
$$\mathcal{L}_{\mathrm{SFT}}(\theta) = -\sum_{i \in \mathcal{A}} \log \pi_\theta(y_i^\star \mid \mathcal{V}, q, y_{<i}^\star)$$

RL optimizes the policy $\pi_\theta$ initialized from the SFT checkpoint using DAPO on 15K mixed samples with a learning rate of $10^{-7}$, a batch size of 32, 16 rollouts per prompt, and a sampling temperature of 0.8 over a maximum episode budget of $T=6$ turns.

## Key Experimental Results

### Main Results
Evaluations are conducted on Qwen3.5-9B-Base across seven diverse long-context text QA benchmarks spanning single-hop and multi-hop reasoning (NQ, HotpotQA, MuSiQue, HELMET, Qasper, LongBench v1, and RULER) under a 32K token budget. Performance is evaluated on macro-average QA Accuracy (evaluated by an LLM judge), Effective Compression Rate (ECR), and Evidence Selection Accuracy (Sel. Acc.).

| Method | Nominal CR | ECR | QA Accuracy (%) | Sel. Acc. (%) | Preprocessing Footprint |
|---|---|---|---|---|---|
| Text (Full-Text Upper Bound) | 1x | 1.0x | 72.4 | – | None |
| Comp. Image (Direct Reading) | 5x | 5.0x | 31.3 | 25.8 | Lightweight CPU Render |
| Glyph (GLM-4.1V-9B) | 5x | 4.5x | 47.2 | – | Specialized Layout |
| LLMLingua-2 (Token Pruning) | 5x | 5.5x | 47.2 | – | CPU Perplexity Pruning |
| Base + Expand (Untrained Tool) | 5x | 4.5x | 39.2 | 34.0 | Lightweight CPU Render |
| ColPali (Visual Retrieval) | 5x | 4.7x | 56.1 | – | Offline GPU Embeddings |
| BGE-M3 (Dense Text Retrieval) | 5x | 4.5x | 65.1 | – | Offline GPU Embeddings |
| **LensVLM (Ours)** | **5x** | **4.3x** | **68.9** | **76.8** | **Lightweight CPU Render** |
| Comp. Image (Direct Reading) | 10x | 10.0x | 21.0 | 18.0 | Lightweight CPU Render |
| Glyph (GLM-4.1V-9B) | 10x | 8.6x | 36.4 | – | Specialized Layout |
| BGE-M3 (Dense Text Retrieval) | 10x | 8.3x | 57.1 | – | Offline GPU Embeddings |
| **LensVLM (Ours)** | **10x** | **7.4x** | **62.1** | **71.0** | **Lightweight CPU Render** |
| Comp. Image (Direct Reading) | 15x | 15.0x | 18.1 | 18.3 | Lightweight CPU Render |
| Glyph (GLM-4.1V-9B) | 15x | 10.8x | 32.8 | – | Specialized Layout |
| BGE-M3 (Dense Text Retrieval) | 15x | 11.9x | 51.9 | – | Offline GPU Embeddings |
| **LensVLM (Ours)** | **15x** | **10.1x** | **52.1** | **52.1** | **Lightweight CPU Render** |

### Ablation Study

**1. Training Stage Ablation (SFT vs. RL)**

| Model Stage | 5x QA Acc. | 10x QA Acc. | 15x QA Acc. | 5x Sel. Acc. | 10x Sel. Acc. | 15x Sel. Acc. | Key Observation |
|---|---|---|---|---|---|---|---|
| Base Model | 31.3 | 21.0 | 18.1 | 25.8 | 18.0 | 18.3 | Lacks expansion capability |
| + SFT | 63.7 | 56.9 | 45.7 | 75.4 | 64.7 | 45.9 | Learns tool format & coarse localization |
| + SFT + RL (LensVLM) | **68.9** | **62.1** | **52.1** | **76.8** | **71.0** | **52.1** | Sharpens selection under extreme compression |

**2. Tool Modality and Reasoning Strategy Comparison**

| Tool Modality Variant | 5x QA Acc. (%) | 10x QA Acc. (%) | Core Finding |
|---|---|---|---|
| Direct Answer (No Tool) | 31.3 | 21.0 | Visual reading fails under high compression |
| CoT Reasoning (No Tool) | 31.5 | 20.8 | Reasoning over illegible visual input yields no gain |
| High-Res Image Zoom | 48.2 | 39.5 | Visual tokens underperform text tokens on rendered text |
| OCR Extracted Text | 65.4 | 58.7 | Effective alternative when raw source text is unavailable |
| **Original Text Expansion** | **68.9** | **62.1** | Best fidelity and natural fit for language model reasoning |

### Key Findings
- **Elimination of Rendering Sensitivity**: Unadapted base models fluctuate by up to 18 to 32 percentage points across different rendering fonts and aspect ratios. Post-training allows LensVLM to rely on expanded source text rather than pixel-level legibility, shrinking cross-configuration performance variance from 18.0 points to just 0.5 points and eliminating the need for expensive rendering hyperparameter search.
- **Dynamic Attention Redirection**: Attention weight tracking across the 8 standard self-attention layers shows that post-training reduces attention allocated to distractor images by 4–6 percentage points while redirecting 15–16 percentage points directly to expanded tool responses, with this shift intensifying as compression increases (reaching 41.0% at 15x).
- **Superiority Over RAG on Multi-Hop Queries**: While dense retrievers match LensVLM on single-hop tasks like NQ, LensVLM outscores the best retriever on multi-hop MuSiQue by 10.6 points at 5x and 14.2 points at 10x, demonstrating that retaining a global visual view protects against dropping fragmented evidence.
- **End-to-End Serving Efficiency on Long Contexts**: In contexts between 32K and 140K tokens, LensVLM reduces KV cache footprints by 5.9x to 14.1x compared to full-text execution. At 15x compression, cached LensVLM delivers a 3.7x throughput increase and lowers serving cost per thousand requests by 68%.

## Highlights & Insights
- **Invertible Visual-Text Compression Paradigm**: Rather than treating compression as an irreversible lossy transform, LensVLM conceptualizes low-resolution images as an efficient navigation index and treats expansion tools as the functional inverse of rendering.
- **Privileged Teacher Synthesis for Multimodal Tool Use**: By supplying gold evidence and answers directly to the synthesis teacher, the pipeline bypasses the hallucinations that arise when prompting frontier models to reason directly over degraded images.
- **Context-Dependent Tool Modality Rule**: On rendered text, expanding into uncompressed text tokens achieves superior accuracy and token efficiency compared to visual zoom; however, on native multimodal documents with tables and figures, visual zoom surpasses OCR by preserving layout topology.

## Limitations & Future Work
- **Latency Overhead on Short Contexts**: In short-context regimes (7K–32K tokens) where full-text attention computation is fast, the overhead of CPU image rendering and additional re-prefill passes can make LensVLM slower than standard full-text ingestion.
- **Localization Degradation Under Extreme Blur**: At 15x compression (24 visual tokens/image), severe pixel degradation causes evidence selection accuracy to drop to 52.1%, leading to potential cascading errors when the model misses the correct image.
- **Future Directions**: Implementing hierarchical multi-scale expansion (e.g., intermediate thumbnails prior to text recovery) and developing fused GPU rendering kernels to eliminate host-device transfer latency.

## Related Work & Insights
- **vs. Glyph / PIXEL (Direct Visual-Text Compression)**: While Glyph pushes VLM reading limits on fixed compressed images, accuracy inevitably degrades as compression climbs past 10x; LensVLM breaks this resolution barrier by coupling coarse visual scanning with dynamic text expansion.
- **vs. ColPali / BGE-M3 (Retrieval-Augmented Generation)**: Standard retrievers discard unselected chunks permanently and require expensive GPU embedding passes; LensVLM preserves global coverage via lightweight CPU rendering and iteratively refines selection across multi-turn reasoning.
- **vs. DeepEyes / Search-R1 (Tool-Using Agents)**: Generic visual crop/zoom agents degrade significantly on dense micro-text; LensVLM provides a targeted post-training recipe that aligns tool use specifically as the functional inverse of visual compression.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ [Pioneering integration of lossy visual compression with learned tool-based context recovery]
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ [Extensive validation across 7 text QA benchmarks, code and document transfer, 20 rendering configurations, and hardware-level profiling]
- Writing Quality: ⭐⭐⭐⭐⭐ [Exceptionally clear motivation, rigorous mathematical definitions, and illuminating mechanistic analyses]
- Value: ⭐⭐⭐⭐⭐ [Offers a practical, high-throughput deployment architecture for long-context reasoning under severe memory and budget constraints]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Visual Text Compression as Measure Transport](https://en.papernotes.org/NeurIPS2026/model_compression/visual_text_compression_as_measure_transport/)
- [\[NeurIPS 2026\] MemCoRe: Recovering Evidence from Progressively Compressed Factual Knowledge for Agent Memory](https://en.papernotes.org/NeurIPS2026/model_compression/memcore_recovering_evidence_from_progressively_compressed_factual_knowledge/)
- [\[NeurIPS 2026\] C-LoRA: Continual Low-Rank Adaptation for Pre-trained Visual Models](c-lora_continual_low-rank_adaptation_for_pre-trained_visual_models.md)
- [\[NeurIPS 2026\] GeneZip: Region-Aware Compression for Long-Context DNA Modeling](https://en.papernotes.org/NeurIPS2026/model_compression/genezip_region_aware_compression_for_long_context_dna_modeling/)
- [\[NeurIPS 2026\] Tunable Latent Generative Priors for Compressed Sensing](https://en.papernotes.org/NeurIPS2026/model_compression/tunable_latent_generative_priors_for_compressed_sensing/)

</div>

<!-- RELATED:END -->
