---
title: >-
  [Paper Note] The Many Senses of Visual Similarity: A Text-Prompted Image Perceptual Metric
description: >-
  [NeurIPS 2026][Multimodal VLM][Perceptual Similarity] Introducing a 1M human perceptual judgment dataset and TPIPS, a text-prompted image perceptual similarity metric.
tags:
  - NeurIPS 2026
  - Multimodal VLM
  - Perceptual Similarity
  - Vision-Language Models
  - Image Retrieval
date: 2026-10-30
content_hash: 4a500b9ec5efec7a
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/the_many_senses_of_visual_similarity_a_text-prompted_image_perceptual_metric/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/the_many_senses_of_visual_similarity_a_text-prompted_image_perceptual_metric/) for clean math rendering, diagrams, and cross-venue search.

# The Many Senses of Visual Similarity: A Text-Prompted Image Perceptual Metric

**Conference**: NeurIPS 2026  
**arXiv**: [2607.18237](https://arxiv.org/abs/2607.18237)  
**Code**: [https://peterwang512.github.io/TPIPS](https://peterwang512.github.io/TPIPS)  
**Area**: Multimodal VLM  
**Keywords**: Image Perceptual Similarity, Text-Prompted Metric, Vision-Language Models, Fine-Grained Attribute Alignment, Multimodal Retrieval  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/the_many_senses_of_visual_similarity_a_text-prompted_image_perceptual_metric/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/the_many_senses_of_visual_similarity_a_text-prompted_image_perceptual_metric/)  

## TL;DR
Addressing the limitation of classic perceptual metrics (such as LPIPS and DreamSim) that collapse visual similarity into an ambiguous scalar, this paper introduces a dataset of 1 million human relative perceptual judgments across free-form visual aspects and proposes TPIPS, a text-prompted perceptual metric that significantly narrows the gap to human consensus.

## Background & Motivation
Human visual similarity judgments are inherently context-dependent: two images may share an identical object geometry or category, yet differ entirely in color palette, surface texture, illumination condition, or background context. However, for decades, perceptual similarity metrics in computer vision—spanning early structural measures like SSIM to learned deep feature distances such as LPIPS and DreamSim—have collapsed visual similarity into a single, unconditional scalar distance. When comparing images that exhibit multi-faceted variations, an unconditional scalar produces ambiguous rankings that often directly conflict with human perceptual intentions.

While recent efforts explore conditional visual representations or query-guided comparisons (such as GeneCIS and FocalLens), the field has lacked a large-scale perceptual benchmark grounded in actual human relative choices across multiple decoupled visual aspects. Benchmarking frontier vision-language models (e.g., GPT-5.4, Gemini 3.1 Pro, and Qwen3-VL) reveals that even the most capable general-purpose VLMs exhibit a substantial gap of 9.1% to 15.8% compared to human consensus on aspect-conditioned comparisons. Furthermore, standard vision-language datasets rely on coarse captions that do not capture fine-grained relative perceptual differences.

This paper tackles the problem by pairing controllable text-to-image synthesis with LLM/VLM prompt proposals to generate challenging relative image triplets, collecting rigorous human crowdsourced relative judgments, and fine-tuning a vision-language model into an aspect-conditioned perceptual metric. **Core idea: curate a large-scale dataset of one million human relative perceptual judgments over text-conditioned image triplets and develop the Text-Prompted Image Perceptual Similarity (TPIPS) metric, using symmetric, identity-preserving fusion architectures to steer perceptual comparison along arbitrary free-form text prompts.**

## Method

### Overall Architecture
TPIPS aims to learn a pairwise image similarity function $f_{\theta}(\mathbf{x}_1, \mathbf{x}_2 \mid \mathbf{c}) \in \mathbb{R}$ conditioned on an arbitrary free-form text condition $\mathbf{c}$. The framework builds upon a high-difficulty synthetic odd-one-out (OOO) triplet dataset with human relative annotations. It converts triplet odd-one-out choices into complementary pairwise similarity predictions via a softmax choice formulation, supervising the multi-modal backbone end-to-end under cross-entropy loss. Architecturally, the paper systematically develops and evaluates Late Fusion (cacheable text-guided embeddings), Mid-Fusion (internal activation distances with dynamic channel weights), and Early Fusion (full joint patch-level attention with symmetric register readouts).

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Image Pair (x1, x2)<br/>& Text Condition c"] --> B["Stage 1: Multi-Facet Perceptual Representation<br/>Late / Mid / Early Fusion Architecture"]
    B --> C["Stage 2: Symmetry & Identity Enforcement<br/>Shared Position Encoding & Dedicated Masking"]
    C --> D["Stage 3: Triplet Choice Probability Mapping<br/>Complementary Pairwise Softmax Conversion"]
    D --> E["Output: Text-Prompted Pairwise Similarity Score<br/>Supervised by Human Judgment Loss"]
```

### Key Designs

**1. Multi-Facet Perceptual Representation: Three Fusion Paradigms Balancing Retrieval Efficiency and Dense Interaction**
To derive aspect-conditioned perceptual similarity from a vision-language backbone (Qwen3-VL-Embedding-8B), the method formulates three distinct fusion designs. Late Fusion encodes each image $\mathbf{x}$ and text condition $\mathbf{c}$ independently into a unit-normalized final token embedding $\mathbf{z} = \widehat{g}_{\theta}(\mathbf{x}, \mathbf{c})$, computing similarity as cosine distance $f_{\theta}(\mathbf{x}_1, \mathbf{x}_2 \mid \mathbf{c}) = \widehat{g}_{\theta}(\mathbf{x}_1, \mathbf{c})^\top \widehat{g}_{\theta}(\mathbf{x}_2, \mathbf{c})$; this allows precomputing and caching embeddings for million-scale image retrieval. Mid-Fusion adapts LPIPS by extracting token activations $\boldsymbol{\phi}_{\ell}(\mathbf{x}, \mathbf{c})$ across transformer layers and applying dynamic, text-conditioned channel weights $\mathbf{w}_{\ell}(\mathbf{c})$ generated by an MLP to compute weighted negative $\ell_2$ distance. Early Fusion concatenates image patches and text prompt tokens into a single sequence, unlocking dense patch-to-patch cross-attention across all transformer layers for fine-grained correspondence.

**2. Symmetry & Identity Enforcement: Built-In Geometric Invariance without Auxiliary Penalties**
While Early Fusion enables cross-image attention, standard transformer architectures are inherently sensitive to token order, failing to satisfy symmetry ($f_{\theta}(\mathbf{x}_1, \mathbf{x}_2 \mid \mathbf{c}) = f_{\theta}(\mathbf{x}_2, \mathbf{x}_1 \mid \mathbf{c})$) and identity ($f_{\theta}(\mathbf{x}, \mathbf{x} \mid \mathbf{c}) = 1$). Rather than adding soft regularizers, TPIPS guarantees both properties by construction through positional encoding and structural attention masks. In M-RoPE, vision tokens of both images are assigned identical spatial grid positions $(0, h, w)$ and identical temporal coordinates $t=0$. Two parameter-tied, indistinguishable learnable register tokens $\mathbf{r}_1, \mathbf{r}_2$ are appended to the sequence. The attention mask permits image patches to attend bidirectionally to each other and to the text, while restricting $\mathbf{r}_1$ to attend exclusively to $\mathbf{x}_1$ and text, and $\mathbf{r}_2$ to attend exclusively to $\mathbf{x}_2$ and text. Outputting the cosine similarity of their final states $\mathbf{h}_1, \mathbf{h}_2$:
$$f_{\theta}(\mathbf{x}_1, \mathbf{x}_2 \mid \mathbf{c}) = \frac{\mathbf{h}_1^\top \mathbf{h}_2}{\|\mathbf{h}_1\| \|\mathbf{h}_2\|}$$
Swapping image order simply swaps $\mathbf{h}_1$ and $\mathbf{h}_2$, guaranteeing exact symmetry; when $\mathbf{x}_1 = \mathbf{x}_2$, token representations and mask paths are structurally identical, strictly ensuring $\mathbf{h}_1 = \mathbf{h}_2$ and $f_{\theta}(\mathbf{x}, \mathbf{x} \mid \mathbf{c}) = 1$.

**3. Triplet Choice Probability Mapping: Converting Relative Human Choices to Metric Supervision**
While absolute numeric similarity ratings from human annotators suffer from high subjectivity and inconsistency, relative odd-one-out selections over image triplets $\mathbf{X}=\{\mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3\}$ provide highly consistent perceptual signals. Selecting image $\mathbf{x}_k$ as the odd-one-out under condition $\mathbf{c}$ implies that the remaining pair $\{\mathbf{x}_i, \mathbf{x}_j\} = \mathbf{X} \setminus \{\mathbf{x}_k\}$ is strictly more similar than any pair containing $\mathbf{x}_k$. TPIPS maps pairwise similarity scores $s_{ij} = f_{\theta}(\mathbf{x}_i, \mathbf{x}_j \mid \mathbf{c})$ directly to odd-one-out logits $\bar{s}_k = s_{ij}$. Scaled by temperature $\tau$, the predicted distribution is trained against the human vote distribution $\mathbf{y} \in \Delta^3$ using cross-entropy:
$$\hat{y}_k = p_{\theta}(k \mid \mathbf{X}, \mathbf{c}) = \frac{\exp(\bar{s}_k / \tau)}{\sum_{m=1}^3 \exp(\bar{s}_m / \tau)}, \quad \mathcal{L}(\theta) = -\mathbb{E}_{(\mathbf{X}, \mathbf{c}, \mathbf{y}) \sim \mathcal{D}} \left[ \sum_{k=1}^3 y_k \log \hat{y}_k \right]$$

### Loss & Training
The model uses Qwen3-VL-Embedding-8B as its base foundation, freezing the vision tower and applying LoRA adaptation ($r=16, \alpha=32$, dropout 0.05) to the language model. Optimization is performed using AdamW with weight decay 0.01 and gradient clipping 1.0, following a linear warmup over 3% of steps and cosine decay (learning rate $1 \times 10^{-4}$ for Early Fusion, $5 \times 10^{-5}$ for Late Fusion). The temperature parameter is set to $\tau=0.05$. Training is conducted on 8 NVIDIA A100 80GB GPUs over 22,157 image triplets (covering 234,662 triplet-aspect instances) for 1 epoch, taking ~4.5 hours for Late Fusion and ~8 hours for Early Fusion.

## Key Experimental Results

### Main Results
The models are evaluated across two benchmarks: the in-distribution Odd-One-Out (OOO) test set (chance level 33.3%) and the out-of-distribution 2AFC evaluation set compiled from 17 unseen vision algorithms spanning image editing, compositing, novel view synthesis (NVS), and single-image 3D generation. Performance is reported as agreement with individual human raters (%), with human-to-human consensus providing the empirical upper ceiling.

| Model Category / Architecture | Model Name / Backbone | Parameters | OOO Test Set (%) | 2AFC Total (%) | 2AFC Image Editing (%) | 2AFC 3D Generation (%) |
|---|---|---|---|---|---|---|
| Human Reference | Human Consensus | — | 67.5 | 89.3 | — | — |
| Classic Perceptual Metric | LPIPS | 62M | 46.2 | 69.5 | 62.2 | 65.9 |
| Classic Perceptual Metric | DreamSim | 258M | 50.5 | 72.9 | 63.7 | 75.8 |
| Frontier Proprietary VLM | GPT-5.4 (Pairwise Score) | — | 55.5 | 73.7 | 67.0 | 71.3 |
| Frontier Proprietary VLM | Gemini-3.1-Pro (Pairwise Score) | — | 58.4 | 70.7 | 65.5 | 70.1 |
| Open-Weight General Embedder | Qwen3-VL-Emb. | 8B | 58.3 | 73.5 | 62.9 | 78.1 |
| **Ours (Late Fusion)** | **TPIPS-Late** | **8B** | **64.1** | **77.9** | **71.2** | **80.0** |
| **Ours (Mid-Fusion)** | **TPIPS-Mid** | **8B** | **63.8** | **75.9** | **71.2** | **78.1** |
| **Ours (Early Fusion)** | **TPIPS-Early** | **8B** | **64.7** | **79.3** | **72.5** | **81.2** |

### Ablation Study
Ablations investigate backbone model scale, training data fraction, and mid-fusion channel weighting designs using TPIPS Late Fusion (8B, 100% data) and Mid-Fusion as baselines:

| Experiment Group | Ablation Variant Config | OOO Test Agreement (%) | 2AFC Total Agreement (%) | Key Observation / Takeaway |
|---|---|---|---|---|
| Main Baseline | Late Fusion (8B, 100% data) | 64.1 | 77.9 | Default primary model configuration |
| Backbone Scaling | Late Fusion (2B backbone) | 63.7 | 77.4 | Minimal drop (-0.4% / -0.5%), highly cost-effective |
| Data Scaling | 20% Training Data | 62.8 | 76.6 | Outperforms strong VLM baselines with minimal data |
| Data Scaling | 40% Training Data | 63.7 | 78.0 | 2AFC performance fully saturates at 40% data |
| Data Scaling | 60% Training Data | 64.0 | 77.4 | OOO test performance plateaus at 60% data |
| Mid-Fusion Head | Frozen Backbone (Channel Weights Only) | 45.6 | 72.9 | Learning static channel weights on frozen features fails |
| Mid-Fusion Head | No Aspect Conditioning on Channel Weights | 59.8 | 75.1 | Constant channel weights cannot capture multi-aspect shifts |
| Mid-Fusion Head | Mid-Fusion Default Config | 63.8 | 75.9 | Dynamic weights + LoRA restore competitive performance |

### Key Findings
- **Substantial Closure of the Human Consensus Gap**: Without aspect-specific fine-tuning, top-tier models like GPT-5.4 and Gemini-3.1-Pro only achieve 55.5%~58.4% agreement on OOO, far below human consensus (67.5%). TPIPS dramatically narrows this gap from 9.1% down to 2.8% (Early Fusion reaches 64.7%), proving that generalist VLMs require calibrated relative perceptual tuning.
- **Robust Generalization to Unseen External Algorithms**: On 2AFC benchmarks evaluating 17 external algorithms, TPIPS achieves 79.3% total agreement, significantly outperforming LPIPS (69.5%) and the untuned Qwen3-VL-Emb backbone (73.5%), establishing its utility as an objective evaluation suite for generative models.
- **Fast Saturation Under Data Scaling**: Metric performance saturates at 40% to 60% of training data, indicating that the relative odd-one-out supervision provides an exceptionally dense and sample-efficient learning signal.

## Highlights & Insights
- **Architectural Guarantee of Mathematical Invariance**: By aligning spatial coordinates in M-RoPE and routing readouts through parameter-tied register tokens, TPIPS strictly guarantees symmetry and identity by construction, eliminating the need for heuristic symmetry losses.
- **Transitioning from Monolithic to Multi-Faceted Perceptual Metrics**: It shifts visual perceptual evaluation from a rigid single-scalar paradigm to a text-guided continuum, enabling fine-grained control over which visual dimensions are scrutinized.
- **Composable Multimodal Image Retrieval**: The late-fusion variant allows computing independent aspect similarities that can be linearly combined, enabling multi-attribute compositional search (e.g., retrieving an image matching the subject of image A, the brushwork of image B, and the color tone of image C).

## Limitations & Future Work
- **Concept Entanglement**: The metric struggles to achieve complete orthogonality between specified visual attributes and object semantic identity. For instance, when comparing "number of objects", the model still assigns higher similarity to images sharing the same object category than to different categories with matching object counts.
- **Inference Compute Overhead**: Unlike lightweight patch-based or convolutional metrics like LPIPS that execute in milliseconds, running an 8B VLM requires substantial GPU memory and compute, preventing its direct use as a real-time loss during generative model training.
- **Data Sourcing and Prompt Diversity**: Synthetic triplets originate from aesthetically biased FLUX images and VLM-proposed aspects, which may miss extreme photorealistic corruptions, structural rendering artifacts, or microscopic textures.

## Related Work & Insights
- **vs LPIPS / DreamSim**: Classic perceptual metrics collapse all visual differences into a single global scalar, unable to differentiate color, texture, geometry, or background; TPIPS introduces text-prompted conditioning to steer perceptual comparisons along user-defined axes.
- **vs GeneCIS / FocalLens**: Existing conditional representations rely on weak supervision mined from caption differences or synthetic image editing datasets; TPIPS directly collects 1M human perceptual choice votes under controlled fine-grained variations.
- **vs Frontier Zero-Shot VLMs (GPT-5.4 / Gemini 3.1 Pro)**: Generalist VLMs lack calibration on subtle visual trade-offs and exhibit high inference latency; fine-tuned TPIPS achieves substantially higher agreement with human consensus at a compact 8B footprint.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Pioneering concept of text-prompted visual perceptual similarity with a massive 1M relative judgment dataset.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Thorough evaluation spanning in-distribution OOO, 17 external algorithm evaluations, generic perceptual transfer, and compositional retrieval.
- Writing Quality: ⭐⭐⭐⭐⭐ Rigorous methodology, crystal-clear motivation, and elegant mathematical formulation of symmetric registers.
- Value: ⭐⭐⭐⭐⭐ Provides an indispensable evaluation tool and retrieval mechanism for generative modeling, graphics, and multimodal understanding.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Relational Visual Similarity](../../CVPR2026/multimodal_vlm/relational_visual_similarity.md)
- [\[NeurIPS 2026\] From Senses to Decisions: The Information Flow of Auditory and Visual Perception in Multimodal LLMs](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/from_senses_to_decisions_the_information_flow_of_auditory_and_visual_perception/)
- [\[NeurIPS 2026\] SynDORBench: Evaluating LVLM Perceptual Robustness Under Physically Constrained Visibility Conditions](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/syndorbench_evaluating_lvlm_perceptual_robustness_under_physically_constrained_v/)
- [\[CVPR 2026\] Text-Printed Image: Bridging the Image-Text Modality Gap by "Printing" Text into Images](../../CVPR2026/multimodal_vlm/text-printed_image_bridging_the_image-text_modality_gap_for_text-centric_trainin.md)
- [\[NeurIPS 2026\] Not Another Text Benchmark: Putting the “Visual” Back in Visual Question Answering for Large Video Models](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/not_another_text_benchmark_putting_the_visual_back_in_visual_question_ans/)

</div>

<!-- RELATED:END -->
