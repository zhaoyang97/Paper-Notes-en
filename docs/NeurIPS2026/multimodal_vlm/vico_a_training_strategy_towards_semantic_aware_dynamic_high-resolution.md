---
title: >-
  [Paper Note] ViCO: A Training Strategy towards Semantic Aware Dynamic High-Resolution
description: >-
  [NeurIPS 2026][Multimodal VLM][Dynamic High-Resolution] ViCO proposes Visual Consistency Learning and a lightweight Visual Resolution Router (ViR) that dynamically allocates compression rates to image patches based on semantic complexity, reducing vision tokens by up to 50% with negligible performance drop and doubling first-token inference throughput.
tags:
  - "NeurIPS 2026"
  - "Multimodal VLM"
  - "Dynamic High-Resolution"
  - "Visual Token Compression"
  - "Visual Consistency Learning"
  - "Semantic Aware Routing"
  - "Efficient MLLM Inference"
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/vico_a_training_strategy_towards_semantic_aware_dynamic_high-resolution/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/vico_a_training_strategy_towards_semantic_aware_dynamic_high-resolution/) for clean math rendering, diagrams, and cross-venue search.

# ViCO: A Training Strategy towards Semantic Aware Dynamic High-Resolution

**Conference**: NeurIPS 2026  
**arXiv**: [2510.12793](https://arxiv.org/abs/2510.12793)  
**Area**: Multimodal VLM  
**Keywords**: Dynamic High-Resolution, Visual Token Compression, Visual Consistency Learning, Semantic Aware Routing, Efficient MLLM Inference  
**Web**: [https://en.papernotes.org/NeurIPS2026/multimodal_vlm/vico_a_training_strategy_towards_semantic_aware_dynamic_high-resolution/](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/vico_a_training_strategy_towards_semantic_aware_dynamic_high-resolution/)  

## TL;DR

ViCO proposes Visual Consistency Learning and a lightweight Visual Resolution Router (ViR) that dynamically allocates compression rates to image patches based on semantic complexity, reducing vision tokens by up to 50% with negligible performance drop and doubling first-token inference throughput.

## Background & Motivation

Multimodal Large Language Models (MLLMs) have demonstrated impressive capabilities across image understanding, document analysis, and video reasoning. However, high-resolution visual inputs introduce an excessive number of visual tokens, resulting in high inference latency and substantial memory consumption. In representative architectures such as InternVL3.5, an image is dynamically partitioned into up to 13 patches (including a global thumbnail), each encoded into 256 visual tokens, yielding up to 3,328 tokens per image. When handling multi-image documents or long video sequences, visual tokens rapidly dominate the context window, becoming the primary bottleneck for inference throughput and serving capacity.

Existing approaches to reducing visual token overhead generally fall into two categories, both exhibiting critical deficiencies. Standard dynamic resolution mechanisms adjust the number of patches purely based on image physical dimensions, assigning an identical, dense token quota to every patch regardless of its actual semantic density. On the other hand, training-free token pruning or merging techniques (such as FastV, SparseVLM, and ToMe) discard tokens based on heuristic attention weights or feature clustering. These heuristics frequently prune critical fine-grained visual details, causing catastrophic performance degradation on vision-sensitive benchmarks such as OCRBench, DocVQA, and InfoVQA.

The core tension lies in the extreme spatial non-uniformity of visual semantics: large uniform backgrounds require minimal representation capacity, whereas dense text and foreground objects demand high token fidelity, yet existing models cannot reliably ingest mixed-density token sequences without output degradation. **Core idea: train the model to generate consistent response distributions under varying visual token compression rates via response-level KL divergence, and deploy a sensitivity-supervised Visual Resolution Router (ViR) to dynamically select patch-wise compression based on semantic complexity.**

## Method

### Overall Architecture

ViCO adopts a two-stage training scheme: Consistency Training and Router Training. During inference, each input image is sliced into multiple patches and processed by a ViT encoder. A lightweight Visual Resolution Router (ViR) assesses the semantic complexity of each patch, directing it either to a high-resolution 4× downsampling MLP connector (256 tokens) or to an aggressive 16× downsampling MLP connector (64 tokens). The resulting mixed-resolution visual tokens are concatenated with text tokens and fed into the LLM for autoregressive generation.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["Input Image and Text Instructions<br/>Partitioned into N image patches"] --> ViT["ViT Vision Encoder<br/>Extract patch-level feature maps"]
    ViT --> Des3["Sensitivity-Guided Visual Resolution Router<br/>ViR predicts patch routing probabilities"]
    Des3 -->|Complex Regions / Fine Text| P_High["256 Tokens High-Resolution Path<br/>4× downsampling MLP connector"]
    Des3 -->|Flat Background / Simple Semantics| P_Low["64 Tokens Low-Resolution Path<br/>16× downsampling MLP connector"]
    P_High --> Concat["Dual-Rate Connectors and Concatenation<br/>Mixed-resolution visual token sequence"]
    P_Low --> Concat
    Concat --> Des2["Response-Level Consistency Distillation & LLM Inference<br/>LLM generates target response"]
```

### Key Designs

**1. Dual-Rate Connectors: Expanding the Representational Space to Multi-Granularity Tokens**

Standard MLLMs rely on a single MLP connector or Pixel Unshuffle layer to compress patch features at a fixed ratio (e.g., 4× spatial downsampling yielding 256 tokens). ViCO constructs a multi-granularity representation space by introducing an auxiliary 16× spatial downsampling MLP connector that compresses a patch into 64 tokens. Both connectors share the same ViT output representation, enabling the network to bridge different spatial densities and supply variable token sequences tailored to content complexity.

**2. Response-Level Consistency Distillation: Aligning Distributions across Heterogeneous Compression Ratios**

Feeding arbitrarily compressed token sequences directly into an off-the-shelf MLLM causes severe prediction degradation due to representation mismatch. To address this, ViCO introduces a frozen reference model $\pi_{\theta_{ref}}$ operating on uncompressed 256-token representations. The policy model $\pi_{\theta_{policy}}$ receives image patches $I_\xi$ where a random fraction $\xi \sim \mathcal{R}=[0, 1]$ of patches is compressed to 64 tokens. By minimizing the KL divergence between their output token distributions, the policy model learns to maintain invariant generative behavior regardless of local visual compression levels.

**3. Sensitivity-Guided Visual Resolution Router (ViR): Data-Driven Dynamic Patch Allocation**

While consistency training enables robust understanding under high compression, inherently complex regions still experience minor fidelity loss if aggressively downsampled. ViCO introduces the Visual Resolution Router (ViR), comprised of ViT feature extraction, attention pooling, and a lightweight MLP classifier. To supervise ViR without handcrafted heuristics, ViCO calculates an empirical loss ratio $r_i$ for each patch:

$$r_i = \frac{\mathcal{L}_{\text{ViCO}}\big(y_i \mid I_{\frac{1}{16}}\big)}{\mathcal{L}_{\text{ViCO}}\big(y_i \mid I_{\frac{1}{4}}\big)}$$

A high $r_i$ indicates that compressing the $i$-th patch leads to severe degradation in model prediction, signifying rich, irreplaceable semantic information; conversely, a low $r_i$ denotes negligible compression impact. ViCO maintains a sliding window of historical $r_i$ values and sets the dynamic threshold $\tau$ as the $k$-th percentile (the 60th percentile in practice), yielding binary ground-truth labels:

$$y_i^{\text{router}} = \begin{cases} 0, & r_i < \tau \quad \text{(low compression impact, route to 64 tokens)} \\ 1, & r_i \ge \tau \quad \text{(high compression impact, route to 256 tokens)} \end{cases}$$

### A Worked Example

Consider a complex invoice document from DocVQA split into 12 local patches and 1 thumbnail (13 patches total):
1. Feature Extraction & Scoring: ViT extracts feature maps for all 13 patches; ViR applies attention pooling and predicts routing scores $p_i$.
2. Dynamic Routing:
    - 5 patches containing dense text lines, itemized billing tables, and official seals, along with the global thumbnail, receive high sensitivity scores ($p_i < \tau$), routing to the 256-token connector ($6 \times 256 = 1536$ tokens).
    - 7 patches covering blank borders and homogeneous white margins receive low sensitivity scores ($p_i \ge \tau$), routing to the 64-token connector ($7 \times 64 = 448$ tokens).
3. Token Concatenation & Generation: The total visual token count drops from $13 \times 256 = 3328$ to $1536 + 448 = 1984$ (a 40.4% reduction). The LLM accurately answers queries regarding specific transaction amounts while achieving a 1.76× first-token generation speedup.

### Loss & Training

ViCO implements a decoupled two-stage training strategy:

1. Consistency Training:
   $$\mathcal{L}_{\text{ViCO}} = \mathbb{E}_{\xi \sim \mathcal{R}}\left[\frac{1}{N}\sum_{i=1}^N \mathrm{KL}\Big(\pi_{\theta_{ref}}\!(y_i \mid y_{<i}, I) \;\big\|\; \pi_{\theta_{policy}}\!(y_i \mid y_{<i}, I_\xi)\Big)\right]$$
   The global batch size is 256 with a maximum text sequence length of 32K. Optimization uses AdamW with cosine learning rate decay from $4 \times 10^{-6}$ to $1 \times 10^{-7}$, accompanied by warm-up for the newly initialized 16× downsampling MLP.
2. Router Training:
   The MLLM backbone and vision encoder are frozen, and only the lightweight ViR module is updated:
   $$p_i = \text{Softmax}\Big(\text{MLP}\big(\text{AttnPool}\big(\text{ViT}(I_i)\big)\big)\Big)$$
   ViR is trained using standard cross-entropy loss against pseudo-labels $y_i^{\text{router}}$ with an effective batch size of 8 on H200 GPUs.

## Key Experimental Results

### Main Results

The table below presents ViCO evaluated across the full suite of InternVL3.5 models (from 4B to 241B-MoE) on general multimodal benchmarks and OCR-heavy datasets (MME normalized to 0-100; RWQA denotes RealWorldQA):

| Model | OCRBench | ChartQA | TextVQA | MMStar | POPE | MME | MMBench V1.1 | RWQA | MMMU | Avg. Retention | Compressed Patch Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| InternVL3.5-4B | 82.2 | 86.4 | 77.8 | 65.2 | 88.9 | 2272 | 80.3 | 66.3 | 66.6 | 100.0% | - |
| + ViCO | 83.0 | 85.2 | 77.6 | 65.5 | 88.6 | 2239 | 80.5 | 66.5 | 65.9 | 99.7% | 69.7% |
| InternVL3.5-8B | 84.0 | 86.5 | 77.6 | 68.5 | 88.7 | 2380 | 79.5 | 67.5 | 73.4 | 100.0% | - |
| + ViCO | 83.9 | 86.7 | 77.8 | 67.5 | 88.4 | 2381 | 79.8 | 66.8 | 71.9 | 99.6% | 69.1% |
| InternVL3.5-14B | 83.2 | 86.1 | 77.3 | 67.7 | 87.7 | 2398 | 81.5 | 70.5 | 73.3 | 100.0% | - |
| + ViCO | 84.3 | 86.2 | 77.7 | 67.7 | 87.7 | 2392 | 81.0 | 71.0 | 73.2 | 100.2% | 69.7% |
| InternVL3.5-30B-MoE | 88.1 | 87.5 | 80.2 | 71.6 | 89.6 | 2461 | 84.8 | 72.3 | 75.6 | 100.0% | - |
| + ViCO | 87.7 | 87.4 | 79.6 | 70.6 | 89.7 | 2462 | 83.8 | 71.8 | 75.9 | 99.6% | 69.8% |
| InternVL3.5-38B | 88.0 | 88.9 | 82.8 | 71.6 | 90.4 | 2492 | 87.3 | 75.9 | 76.9 | 100.0% | - |
| + ViCO | 87.8 | 88.8 | 82.4 | 71.6 | 91.4 | 2496 | 86.8 | 74.8 | 75.0 | 99.6% | 62.0% |
| InternVL3.5-241B-MoE | 91.1 | 88.6 | 84.6 | 74.3 | 90.7 | 2525 | 87.4 | 75.2 | 77.7 | 100.0% | - |
| + ViCO | 90.7 | 88.3 | 84.2 | 73.7 | 90.5 | 2527 | 87.2 | 74.6 | 76.9 | 99.6% | 64.4% |

### Ablation Study

The table below reports ablation comparisons on InternVL3.5-8B evaluating token reduction alternatives and the contributions of ViCO components (DocVQA and InfoVQA evaluated on validation splits):

| Model Configuration | DocVQA | ChartQA | InfoVQA | TextVQA | OCRBench | AI2D | MMStar | BLINK | Avg. Score | Compressed Ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| Vanilla Baseline | 91.3 | 86.5 | 79.1 | 77.6 | 84.0 | 84.0 | 68.5 | 59.5 | 100.0% | 0.0% |
| Vanilla + ViR (w/o Consistency) | 57.9 | 78.0 | 69.4 | 71.1 | 75.1 | 83.5 | 64.7 | 54.7 | 87.9% | - |
| Vanilla w/o Dynamic Res. | 56.2 | 75.0 | 38.6 | 64.0 | 68.7 | 83.0 | 64.1 | 56.0 | 80.2% | - |
| FastV (Pruning Baseline) | 87.5 | 84.0 | 71.6 | 76.9 | 81.0 | 83.0 | 64.2 | 56.8 | 95.9% | - |
| SparseVLM (Sparsification Baseline) | 75.9 | 84.9 | 55.2 | 76.5 | 77.7 | 84.1 | 66.4 | 54.5 | 91.2% | - |
| ViCO (All Compressed 16×) | 85.8 | 84.5 | 68.9 | 74.8 | 80.6 | 83.2 | 66.3 | 55.4 | 95.1% | 100.0% |
| ViCO (Random Routing) | 88.8 | 85.9 | 73.3 | 76.8 | 83.0 | 83.3 | 66.6 | 57.4 | 97.6% | 55.0% |
| ViCO (Image-level ViR) | 89.2 | 86.5 | 79.1 | 76.7 | 82.9 | 84.2 | 67.4 | 56.8 | 98.8% | 56.9% |
| ViCO (Patch-level ViR) | 90.8 | 86.7 | 78.6 | 77.8 | 83.9 | 83.7 | 67.5 | 58.9 | 99.6% | 55.0% |

In realistic serving benchmarked using LMDeploy, compressing 50% of visual tokens delivers substantial acceleration across model scales: for 10 image patches paired with 64 text tokens, first-token throughput speedups reach 1.97× (8B), 1.99× (30B), 1.99× (38B), and 2.00× (241B); under 75% compression, speedup surpasses 3.76×.

### Key Findings

- Consistency training is indispensable: Applying ViR directly to the unaligned baseline drops DocVQA by 33.4 points (91.3 to 57.9) and overall score to 87.9%, demonstrating that standard MLLMs cannot digest interleaved visual tokens of varying downsampling rates without explicit alignment.
- Semantic routing outperforms uniform downsampling: Indiscriminate 16× compression degrades performance by 4.9%, while random routing drops 2.4%. ViCO's loss-ratio-guided router achieves 99.6% performance retention and dramatically outperforms FastV (95.9%) and SparseVLM (91.2%) on OCR tasks.
- Patch-level granularity provides necessary spatial adaptivity: Image-level routing exhibits high variance across dataset distributions (compressing only 12% on InfoVQA vs. 88% on BLINK), whereas patch-level routing selectively suppresses local background patches while keeping informative areas intact.

## Highlights & Insights

- Loss-Ratio Sensitivity Supervision: Directly utilizing the relative loss degradation $r_i$ under different compression ratios provides clean, task-aligned pseudo-labels for training the router, avoiding fragile manual heuristics.
- Response-Level Invariance Distillation: Distilling responses from an uncompressed reference model enables the multimodal LLM to become scale-agnostic, seamlessly integrating heterogeneous token granularities.
- Minimal Architectural Overhead: ViR incurs only ~50M parameters for 1B-30B models and ~490M parameters for 38B-241B models, with linear-complexity attention pooling adding negligible compute latency.

## Limitations & Future Work

- Discrete Bimodal Resolution Choices: ViCO currently switches between only two discrete token budgets (64 vs. 256 tokens per patch); supporting a continuous spectrum or multiple finer stages (e.g., 32, 64, 128, 256) represents a natural next step.
- Multi-Pass Supervision Overhead: Computing loss degradation ratios $r_i$ during router training requires multiple forward passes under varying compression levels, incurring moderate data preparation compute.
- Multi-Family Generalization: While extensively validated on the InternVL3.5 series from 1B to 241B, validating ViCO on other multimodal families (such as Qwen2-VL and LLaVA-OneVision) remains important future exploration.

## Related Work & Insights

- vs FastV / SparseVLM: Prior training-free pruning algorithms rely on attention maps or clustering, severely degrading on fine-grained textual and OCR tasks (DocVQA falling to 75.9-87.5); ViCO blends consistency distillation with adaptive routing to maintain 90.8 DocVQA accuracy.
- vs Conventional Dynamic High-Resolution (e.g., UReader, InternVL default): Conventional approaches allocate tokens strictly based on canvas aspect ratio and pixel dimensions; ViCO shifts dynamic resolution from geometric resolution to semantic complexity.

## Rating

- Novelty: 4.5/5 Integrates response-level consistency learning with degradation-driven semantic routing for dynamic token allocation.
- Experimental Thoroughness: 5.0/5 Thorough evaluations across 1B to 241B models on general, OCR, multi-image, video benchmarks, and LMDeploy throughput serving.
- Writing Quality: 4.5/5 Rigorous formulations, well-organized experiments, and clean narrative flow.
- Value: 5.0/5 Achieves 50% token reduction and doubles serving throughput at 99.6% accuracy preservation, providing high practical deployment value.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] Dynamic Resolution Routing for Efficient Egocentric Grounding](https://en.papernotes.org/NeurIPS2026/multimodal_vlm/dynamic_resolution_routing_for_efficient_egocentric_grounding/)
- [\[ACL 2026\] CARES: Context-Aware Resolution Selector for VLMs](../../ACL2026/multimodal_vlm/cares_context-aware_resolution_selector_for_vlms.md)
- [\[ICLR 2026\] ERGO: Efficient High-Resolution Visual Understanding for Vision-Language Models](../../ICLR2026/multimodal_vlm/ergo_efficient_high-resolution_visual_understanding_for_vision-language_models.md)
- [\[ECCV 2026\] Dynamic Cluster Data Sampling for Efficient and Long-Tail-Aware Vision-Language Pre-training](https://en.papernotes.org/ECCV2026/multimodal_vlm/dynamic_cluster_data_sampling_for_efficient_and_long-tail-aware_vision-language_/)
- [\[ECCV 2024\] FlexAttention for Efficient High-Resolution Vision-Language Models](../../ECCV2024/multimodal_vlm/flexattention_for_efficient_high-resolution_vision-language_models.md)

</div>

<!-- RELATED:END -->
