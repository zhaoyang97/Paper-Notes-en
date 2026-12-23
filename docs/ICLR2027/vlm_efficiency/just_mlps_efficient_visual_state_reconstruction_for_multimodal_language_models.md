---
title: >-
  [Paper Note] Just MLPs: Efficient Visual State Reconstruction for Multimodal Language Models
description: >-
  [ICLR 2027][VLM Efficiency][Visual State Reconstruction] Proposes delta-Vision, replacing repeated Transformer evolution of visual tokens with lightweight low-rank residual MLP adapters that supply read-only KV context for all visual tokens, cutting Video-MME FLOPs to 17.90% while beating 5% token pruning by 9.1 points on Qwen3-VL-4B.
tags:
  - ICLR 2027
  - VLM Efficiency
  - Visual State Reconstruction
  - Low-Rank Adapter
  - Multimodal Inference
date: 2026-12-19
content_hash: afcc181f18a460e0
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/vlm_efficiency/just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/vlm_efficiency/just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models/) for clean math rendering, diagrams, and cross-venue search.

# Just MLPs: Efficient Visual State Reconstruction for Multimodal Language Models

**Conference**: ICLR 2027  
**arXiv**: [2609.34972](https://arxiv.org/abs/2609.34972)  
**OpenReview**: [https://openreview.net/forum?id=WctDNkSMuc](https://openreview.net/forum?id=WctDNkSMuc)  
**Area**: Multimodal Efficiency  
**Keywords**: visual state reconstruction, multimodal large language models, inference efficiency, low-rank adapters, visual memory prediction  
**Web**: [https://en.papernotes.org/ICLR2027/vlm_efficiency/just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models/](https://en.papernotes.org/ICLR2027/vlm_efficiency/just_mlps_efficient_visual_state_reconstruction_for_multimodal_language_models/)  

## TL;DR
This paper introduces $\delta$-Vision, which replaces repeated layer-wise Transformer updates of visual tokens with lightweight low-rank residual MLP adapters that construct read-only visual KV memories while preserving every visual token, cutting Video-MME FLOPs to 17.90% and outperforming 5%-retention visual token pruning baselines by over 9 points on Qwen3-VL-4B.

## Background & Motivation
Long visual token sequences from high-resolution images and videos dominate the inference cost of multimodal large language models (MLLMs) because every visual token participates in self-attention and feed-forward computation at every Transformer layer of the LLM backbone. Existing acceleration methods—spanning training-free pruners such as FastV, VisionZip, DivPrune, DART, and SparseVLM as well as training-based compressors like LLaVA-Mini and EPIC—shorten the sequence by discarding redundant visual tokens. However, token pruning is irreversible: once a visual token is dropped in an early layer, downstream layers can never recover that fine-grained visual evidence if it becomes necessary later in reasoning.

The underlying tension comes from the dual role visual tokens play in standard MLLMs: they act both as key–value context queried by text tokens and as active Transformer hidden states updated at every layer. It is the second role—repeatedly computing visual queries, visual attention outputs, and visual FFN updates—that drives the bulk of multimodal compute. Through two diagnostic analyses, the authors show that this full-dimensional evolution is heavily over-parameterized. First, low-rank PCA projections and singular-value spectral analyses reveal that visual attention effects concentrate in a low-dimensional hidden subspace, where restoring a small number of directions (e.g., $r=128$) recovers almost full accuracy even after blocking visual-to-text attention. Second, layer-specific visual hidden states are highly predictable from the initial visual embeddings, as lightweight per-layer MLPs reconstruct them with high cosine similarity and low MSE.

Rather than asking which visual tokens can be safely discarded, this paper tackles the complementary question of how layer-specific visual states can be constructed more cheaply while keeping all tokens accessible. **Core idea: keep the MLLM backbone frozen, eliminate visual queries, visual attention outputs, and visual FFN layers altogether, and use lightweight per-layer low-rank residual MLP adapters to predict or recurrently update visual memories that serve as read-only KV context for text queries—retaining 100% of visual tokens at the compute budget of 5% token pruning.**

## Method

### Overall Architecture
$\delta$-Vision keeps the vision encoder, multimodal projector, and LLM backbone completely frozen, replacing only how visual representations are generated across layers. Given an image or video, the vision encoder and projector first produce $N_v$ initial visual embeddings $E \in \mathbb{R}^{N_v \times d}$. At each Transformer layer $l$, instead of propagating visual tokens through self-attention and FFN blocks, a lightweight low-rank residual visual memory adapter constructs a layer-specific visual memory $M_l$. This memory is then mapped through the original frozen LayerNorm and key–value projections to form read-only visual context $(K_l^v, V_l^v)$ attended by textual queries $Q_l^t$, while all visual queries, visual attention outputs, and visual FFN updates are omitted. The adapters are trained via teacher-forced supervised knowledge distillation (Supervised-KD) against the unmodified MLLM, and insensitive early/late layers can be skipped at inference time for extra speedup.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Visual Input + Text Prompt"] --> B["Frozen Vision Encoder & Projector<br/>Initial Visual Embeddings E"]
    B --> C["Low-Rank Residual Visual Memory Adapter<br/>Embedding or Recurrent Update for M_l"]
    C --> D["Read-Only Visual KV Context Decoupling<br/>Frozen LN & W_K/W_V Projections<br/>Drop Visual Q, Attn Output & FFN"]
    D --> E["Frozen LLM Text Stream Attention<br/>Q_l^t Attends to [K_l^v; K_l^t] and [V_l^v; V_l^t]"]
    E --> F["Supervised-KD & Layer-Wise Skipping<br/>Teacher-Forced KL + Skip Insensitive Layers"]
    F --> G["Efficient Output with 100% Visual Tokens"]
```

### Key Designs

**1. Low-Rank Residual Visual Memory Adapter: replacing full Transformer evolution with compact hidden-channel displacements**

Propagating all $N_v$ visual tokens through every attention and FFN block is expensive, yet spectral and PCA intervention experiments show that layer-specific visual state changes reside mostly in a low-dimensional subspace. $\delta$-Vision therefore parameterizes each layer's visual memory update as a bottleneck residual MLP of rank $r \ll d$ (default $r=128$):

$$
A_l(X) = X + \Delta_l(X), \quad \Delta_l(X) = \phi(X D_l) U_l
$$

where $D_l \in \mathbb{R}^{d \times r}$ and $U_l \in \mathbb{R}^{r \times d}$ are down- and up-projection matrices, $\phi(\cdot)$ is the SiLU activation, and $U_l$ is zero-initialized so each adapter starts as an identity mapping. Crucially, this formulation restricts only the rank of the residual update ($\operatorname{rank}(\Delta_l(X)) \le r$), while the residual shortcut preserves a full $d$-dimensional representation for every visual token.

The authors instantiate this design in two variants. The **Embedding Adapter** predicts each layer's memory directly from the initial embeddings, $M_l = A_l(E)$, making memories conditionally independent across layers given $E$ so they can be constructed without sequential Transformer propagation. The **Recurrent Adapter** instead accumulates successive low-rank corrections across depth, starting from $M_0 = E$ and updating $M_l = A_l(M_{l-1})$, which preserves an explicit cross-layer trajectory at minimal cost and lifts single-image average accuracy by another 1.0 point over the embedding variant.

**2. Read-Only Visual KV Context Decoupling: preserving full visual evidence while removing visual-side Transformer compute**

Visual token pruning loses accuracy on fine-grained or compositional queries because dropping tokens permanently removes access to parts of the image. $\delta$-Vision separates visual-state construction from visual retrieval: the predicted memory $M_l$ passes only through the frozen layer normalization and key–value projections to produce $K_l^v$ and $V_l^v$, while only the $N_t$ text tokens execute standard query–key–value projections and attend jointly over visual and textual context:

$$
O_l^t = \operatorname{Attn}\left(Q_l^t, [K_l^v; K_l^t], [V_l^v; V_l^t]\right)
$$

No visual queries $Q_l^v$, visual attention outputs, or visual FFN updates are ever computed. Once consumed as read-only KV context at layer $l$, $M_l$ is discarded rather than overwritten by textual attention, and layer $l+1$ obtains $M_{l+1}$ directly from its adapter. The same formulation extends cleanly to hybrid-attention backbones such as Qwen3.5-4B (which combines Gated DeltaNet linear attention and full attention): predicted visual memories replace the visual positions and write into the native frozen Gated DeltaNet recurrent state for downstream text readout, while full-attention layers retrieve from them as read-only KV context.

**3. Supervised-KD & Layer-Wise Skipping: aligning adapters to the frozen teacher cheaply and exploiting depth-wise non-uniformity**

With the entire MLLM backbone frozen, the training objective must teach lightweight adapters to mimic the teacher's multimodal behavior without destabilizing general VQA performance. Standard supervised fine-tuning (SFT) degrades badly on tasks like GQA, whereas on-policy distillation (OPD) requires expensive autoregressive rollouts that take roughly $8\times$ longer to train. $\delta$-Vision adopts teacher-forced Supervised-KD, conditioning both the frozen original MLLM teacher and the $\delta$-Vision student on the same multimodal input and ground-truth answer prefix and minimizing forward KL divergence over answer token positions $\Omega$:

$$
\mathcal{L}_{\mathrm{KD}} = \frac{1}{|\Omega|} \sum_{t \in \Omega} D_{\mathrm{KL}}\left(p_T(\cdot \mid I, x_{1:T}, y_{<t}) \,\|\, p_S(\cdot \mid I, x_{1:T}, y_{<t})\right)
$$

Furthermore, sequential layer-group interventions reveal that MLLMs rely non-uniformly on visual information across depth: Qwen3-VL-4B depends heavily on middle layers (layers 13–22) while early and final layers are largely insensitive, and Qwen3.5-4B concentrates visual reliance in just two full-attention layers (layers 11 and 15) rather than its 24 linear-attention layers. Leveraging this finding, $\delta$-Vision can selectively skip adapters in insensitive early and late layers to further cut FLOPs to 15.64% and push prefill speedup to $1.60\times$ with only a 1.1-point drop in average score.

### Loss & Training
All backbone components (vision encoder, multimodal projector, and LLM) remain frozen; only the per-layer low-rank visual memory adapters ($r=128$ by default) are optimized, with DeepStack disabled on Qwen3-VL across all compared methods for fairness. For single-image experiments, adapters are trained on `allenai/pixmo-ask-model-anything` for 2,000 steps across 8 GPUs with global batch size 32 (~34m53s). For multi-image and video experiments, the training mix combines 20,000 samples from `Molmo2-MultiImageQA`, 44,000 from `M4-Instruct-Data`, and 64,000 from `Video-R1-data` for 4,000 steps at the same batch size. Optimization uses AdamW with learning rate $5 \times 10^{-5}$, weight decay 0.01, gradient clipping 1.0, and a cosine schedule with 3% warmup and 0.1 minimum LR ratio.

## Key Experimental Results

### Main Results
Single-image comparison on Qwen3-VL-4B across 9 multimodal benchmarks (Table 1):

| Method | Category / Retention | MMStar | RWQA | GQA | MMB | MMB-CN | MME | POPE | SQA | VQA-v2 | Avg. |
|--------|----------------------|--------|------|-----|-----|--------|-----|------|-----|--------|------|
| Qwen3-VL-4B | Upper Bound (100%) | 64.9 | 71.2 | 61.6 | 87.5 | 87.7 | 84.7 | 89.3 | 93.3 | 80.9 | 80.1 |
| FastV (ECCV24) | Training-Free (5%) | 34.8 | 43.2 | 39.9 | 59.4 | 56.6 | 67.5 | 60.9 | 72.4 | 50.6 | 53.9 |
| VisionZip (CVPR25) | Training-Free (5%) | 39.1 | 47.8 | 44.6 | 71.6 | 67.9 | 73.5 | 66.9 | 75.2 | 59.6 | 60.7 |
| DART (EMNLP25) | Training-Free (5%) | 42.5 | 52.0 | 43.5 | 73.6 | 73.8 | 68.0 | 71.0 | 79.4 | 63.7 | 63.1 |
| DivPrune (CVPR25) | Training-Free (5%) | 42.8 | 57.1 | 45.0 | 75.9 | 76.0 | 74.5 | 73.4 | 77.0 | 65.7 | 65.3 |
| DivPrune (CVPR25) | Training-Free (20%) | 53.2 | 63.9 | 55.5 | 84.2 | 83.5 | 81.9 | 86.3 | 84.4 | 75.3 | 74.2 |
| LLaVA-Mini (ICLR25) | Training-Based (5%) | 40.8 | 51.1 | 47.3 | 78.2 | 78.4 | 70.7 | 78.0 | 76.1 | 64.3 | 65.0 |
| EPIC (NeurIPS25) | Training-Based (5%) | 38.4 | 58.8 | 49.2 | 77.8 | 76.2 | 74.7 | 81.2 | 79.6 | 66.0 | 66.9 |
| **$\delta$-Vision (Emb. Adapter)** | **Ours (100% tokens)** | **54.4** | **62.9** | **56.7** | **84.5** | **82.8** | **80.1** | **87.6** | **82.3** | **78.0** | **74.4** |
| **$\delta$-Vision (Rec. Adapter)** | **Ours (100% tokens)** | **56.9** | **64.4** | **58.4** | **85.0** | **84.6** | **80.7** | **87.8** | **82.3** | **78.5** | **75.4** |

Efficiency on Video-MME (Table 2, pruning baselines at 5% visual-token retention) and multi-image / video accuracy (Table 4):

| Method | FLOPs (%) | Peak Mem. (GB) | Total Speedup | Prefill Speedup | MuirBench | Video-MME | MVBench | Multi-Img/Vid Avg. |
|--------|-----------|----------------|---------------|-----------------|-----------|-----------|---------|--------------------|
| Qwen3-VL-4B (Upper Bound) | 100.00 | 12.94 | 1.00× | 1.00× | 53.5 | 52.0 | 61.6 | 55.7 |
| FastV (5%) | 21.49 | 11.26 | 1.22× | 1.41× | 42.1 | 45.3 | 41.2 | 42.9 |
| DART (5%) | 21.23 | 11.12 | 1.13× | 1.24× | 45.1 | 51.3 | 53.3 | 49.9 |
| VisionZip (5%) | 16.62 | 10.58 | 1.30× | 1.45× | 43.6 | 48.2 | 46.5 | 46.1 |
| DivPrune (5%) | 16.58 | 10.60 | 1.30× | 1.47× | 46.1 | 51.3 | 53.3 | 50.2 |
| LLaVA-Mini (5%) | - | - | - | - | 43.8 | 47.5 | 45.2 | 45.5 |
| EPIC (5%) | - | - | - | - | 42.7 | 48.4 | 48.8 | 46.6 |
| **$\delta$-Vision (Single-Img.)** | **17.90** | **12.97** | **1.30×** | **1.50×** | 40.7 | 50.5 | 57.4 | 49.5 |
| **$\delta$-Vision (Multi-Img./Vid.)** | **17.90** | **12.97** | **1.30×** | **1.50×** | **45.5** | **51.0** | **59.5** | **52.0** |

Cross-backbone evaluations (Table 3, vs. 5% pruning) confirm consistent generalization, retaining 94%–96% of vanilla performance on LLaVA-1.5-7B (61.9 vs. DivPrune 59.8), Qwen3-VL-30B-A3B (78.6 vs. 71.3), and hybrid-attention Qwen3.5-4B (71.6 vs. 62.7), with similar gains on LLaVA-1.5-13B and Qwen3-VL-8B.

### Ablation Study
Ablations on training objectives (Table 10), layer-wise adapter skipping (Tables 14–15), and compatibility with token pruning (Table 13) on Qwen3-VL-4B (Embedding Adapter):

| Config | 9-Bench Avg. | FLOPs (%) | Prefill Speedup | Training Time / Note |
|--------|--------------|-----------|-----------------|----------------------|
| Emb. Adapter (Init, untrained) | 60.7 | 17.90 | 1.50× | Lower bound; shared initial embedding $E$ across layers |
| Emb. Adapter + SFT | 68.9 | 17.90 | 1.50× | 23m51s; severe drop on GQA (28.6) |
| Emb. Adapter + OPD | 74.0 | 17.90 | 1.50× | 4h38m08s; costly autoregressive rollouts |
| **Emb. Adapter + Supervised-KD** | **74.4** | **17.90** | **1.50×** | **34m53s; ~8× faster than OPD with highest accuracy** |
| w/o First 5 & Last 10 Adapters | 73.3 | 15.64 | 1.60× | Peak mem drops to 11.86 GB; 1.35× total speedup |
| w/o First 10 & Last 10 Adapters | 71.9 | 14.89 | 1.64× | Peak mem drops to 11.49 GB; 1.37× total speedup |
| Emb. Adapter + DART (50% retention) | 73.2 | - | - | Only -1.2 pts when combined with moderate pruning |
| Emb. Adapter + DivPrune (50% retention) | 73.1 | - | - | Confirms orthogonality of channel vs. sequence compression |

### Key Findings
- **Large accuracy lead at 5%-pruning compute, matching 20% pruning**: On Qwen3-VL-4B, $\delta$-Vision's Embedding (74.4) and Recurrent (75.4) adapters operate at 17.90% FLOPs (matching the 16.58%–23.90% range of 5% pruners) while beating the strongest 5% baseline DivPrune (65.3) by 9.1–10.1 points and surpassing 20%-retention DivPrune (74.2).
- **Strong low-rank concentration and non-uniform depth reliance**: Spectral analysis (Table 5) shows visual attention outputs need only 38.0–103.5 directions on Qwen3-VL-4B (29.6–37.6 on LLaVA-1.5-7B) to capture 95% of energy. Under sequential all-layer intervention (Table 6), restoring just $r=128$ directions recovers Qwen3-VL-4B from 46.1/25.6 to 70.7/64.6 on RWQA/MMStar (nearly matching vanilla 71.2/64.9).
- **Teacher-forced distillation beats both SFT and OPD**: SFT stalls at 68.9 (collapsing to 28.6 on GQA), whereas Supervised-KD reaches 74.4 in under 35 minutes—about $8\times$ faster than OPD (74.0 in 4h38m).
- **Orthogonal to visual token pruning**: Stacking 50%-retention DART or DivPrune onto $\delta$-Vision costs only 1.2–1.3 average points, demonstrating that compressing hidden-channel state evolution and shortening token sequences target distinct sources of redundancy.

## Highlights & Insights
- **Shifting from "which tokens to drop" to "how visual states are constructed"**: By decoupling visual tokens' role as external memory from their costly role as active Transformer states, $\delta$-Vision eliminates visual self-attention and FFN compute without losing any visual evidence, establishing a clean efficiency axis orthogonal to token pruning.
- **Tight empirical-to-method narrative**: The authors substantiate their hypothesis with uncentered PCA projections, effective rank measurements, and sequential depth-wise interventions before introducing zero-initialized low-rank adapters and layer skipping, leaving little guesswork about why the method works.
- **Fast, plug-and-play transfer across diverse MLLM architectures**: Optimizing only lightweight adapters for ~35 minutes generalizes across dense Transformers, MoE models (Qwen3-VL-30B-A3B), and hybrid linear-attention models (Qwen3.5-4B). The broader idea of predicting layer-specific read-only KV memories via low-rank adapters can transfer naturally to long-document RAG, audio-language models, and long-context multimodal caching.

## Limitations & Future Work
- **No automatic KV-cache memory reduction**: Because 100% of visual tokens remain in the KV cache, Video-MME peak memory is 12.97 GB (vs. 12.94 GB vanilla), higher than 5% pruners like VisionZip/DivPrune (10.58–10.60 GB). Memory-bound long-video decoding still benefits from combining $\delta$-Vision with layer skipping (11.49 GB), light pruning, or KV quantization.
- **Per-backbone lightweight training and multi-image distribution shift**: Unlike training-free pruners, $\delta$-Vision requires ~35 minutes of distillation per backbone. Moreover, single-image-trained adapters drop sharply on multi-image MuirBench (40.7 vs. 53.5 vanilla), requiring multi-image/video data to recover to 45.5 (still trailing 20%-retention pruning).
- **Uniform rank and manual layer skipping**: Currently every layer uses a fixed rank $r=128$ and skipped layers are chosen manually from intervention diagnostics; automatically allocating heterogeneous ranks across depth and jointly optimizing light token merging with low-rank memory prediction are promising next steps.

## Related Work & Insights
- **vs DivPrune / DART / VisionZip / FastV (visual token pruning)**: Token pruners cut compute and KV memory by shrinking sequence length $N_v$, but suffer severe accuracy drops at 5% retention due to irreversible information loss. $\delta$-Vision keeps all $N_v$ tokens and compresses their per-layer state evolution instead, gaining ~9–10 points at comparable FLOPs and composing cleanly with moderate pruning, at the trade-off of requiring brief distillation and full KV cache memory.
- **vs ShortV / EE-MLLM (layer- or operator-level visual skipping)**: Prior works freeze visual tokens in ineffective layers or remove visual self-attention directly inside the original forward pass. $\delta$-Vision learns a dedicated low-rank residual pathway to reconstruct layer-wise visual memories across all layers, retaining 93%–96% of vanilla accuracy.
- **vs KV Prediction**: KV Prediction trains an auxiliary small model to directly predict a larger LLM's KV cache, whereas $\delta$-Vision predicts pre-projection visual memories with lightweight per-layer adapters and reuses the frozen LayerNorm and $W_K, W_V$ projections for tighter alignment with the backbone.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Breaks out of the visual token pruning paradigm with a crisp, well-grounded formulation of low-rank visual state reconstruction as read-only KV context.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Evaluates 6 backbones across 12 image/multi-image/video benchmarks, reports real FLOPs/memory/latency speedups, and backs claims with spectral, intervention, distillation, skipping, and pruning-compatibility studies.
- Writing Quality: ⭐⭐⭐⭐⭐ Clean progression from diagnostic measurements to architecture design and ablations, with clear tables and focused exposition.
- Value: ⭐⭐⭐⭐⭐ Offers a practical, low-cost efficiency axis for long-context MLLMs that pairs naturally with existing sequence-level pruning or KV compression methods.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs](bifocal_training-free_mixed_granularity_visual_token_pruning_for_multimodal_llms.md)
- [\[CVPR 2026\] VQRAE: Representation Quantization Autoencoders for Multimodal Understanding, Generation and Reconstruction](../../CVPR2026/vlm_efficiency/vqrae_representation_quantization_autoencoders_for_multimodal_understanding_gene.md)
- [\[ICCV 2025\] ShortV: Efficient Multimodal Large Language Models by Freezing Visual Tokens in Ineffective Layers](../../ICCV2025/vlm_efficiency/shortv_efficient_multimodal_large_language_models_by_freezing_visual_tokens_in_i.md)
- [\[CVPR 2026\] Quant Experts: Token-aware Adaptive Error Reconstruction with Mixture of Experts for Large Vision-Language Models Quantization](../../CVPR2026/vlm_efficiency/quant_experts_token_aware_vlm_quantization.md)
- [\[ICLR 2027\] VisionWeave: Weaving Elastic Visual Representations as a Native Capability of MLLMs](visionweave_weaving_elastic_visual_representations_as_a_native_capability_of_mll.md)

</div>

<!-- RELATED:END -->
