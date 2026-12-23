---
title: >-
  [Paper Note] SparseSAM: Structured Sparsification of Activations in Segment Anything Models
description: >-
  [ICLR 2027][Model Compression][Structured Sparsification] Training-free joint attention and MLP sparsification for SAM via Stripe-Sort Attention and Residual-Consistency MLP, achieving ~2x speedup and 2.8x memory reduction with minimal mIoU loss.
tags:
  - ICLR 2027
  - Model Compression
  - Structured Sparsification
  - Sparse Attention
  - Segment Anything Model
date: 2026-12-19
content_hash: 025a56d2b41abefd
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/sparsesam_structured_sparsification_of_activations_in_segment_anything_models/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/sparsesam_structured_sparsification_of_activations_in_segment_anything_models/) for clean math rendering, diagrams, and cross-venue search.

# SparseSAM: Structured Sparsification of Activations in Segment Anything Models

**Conference**: ICLR 2027  
**arXiv**: [2605.17633](https://arxiv.org/abs/2605.17633)  
**OpenReview**: [https://openreview.net/forum?id=B30R0qi7Dj](https://openreview.net/forum?id=B30R0qi7Dj)  
**Area**: Model Compression  
**Keywords**: structured sparsification, sparse attention, activation compression, Segment Anything Model, inference acceleration  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/sparsesam_structured_sparsification_of_activations_in_segment_anything_models/](https://en.papernotes.org/ICLR2027/model_compression/sparsesam_structured_sparsification_of_activations_in_segment_anything_models/)  

## TL;DR
SparseSAM is a training-free structured activation sparsification framework that jointly accelerates SAM's attention and MLP layers via one-shot deterministic Stripe-Sort Attention and Residual-Consistency MLP while preserving full spatial token identity, achieving ~2× inference speedup and 2.8× memory reduction with only 0.004 mIoU drop at 0.4 density.

## Background & Motivation
The Segment Anything Model (SAM) delivers strong zero-shot open-vocabulary segmentation, yet its ViT-based image encoder accounts for over 99% of parameters and compute, making latency-sensitive or edge deployment costly. Prior acceleration paradigms each hit structural walls on SAM. Replacing the encoder with compact models (such as MobileSAM, FastSAM, EfficientSAM, and EdgeSAM) or applying structured pruning (such as SlimSAM) requires expensive retraining or distillation and often degrades mask accuracy. Meanwhile, porting training-free sparse attention methods designed for long-context LLMs or diffusion models (such as SpargeAttention and PISA) encounters an architectural mismatch: SAM encoders are dominated by local-window blocks (e.g., 20 local blocks versus 4 global blocks in SAM-L) with fewer than 200 tokens per head. At this granularity, online importance estimation and dynamic mask construction frequently outweigh any theoretical savings, while leaving the substantial MLP latency in local blocks completely untouched.

Activation compression methods targeting both attention and MLPs fare no better under dense segmentation requirements. Post-training quantization (such as PTQ4SAM, Mix-QSAM, and AHCPTQ) struggles to deliver real GPU speedups because SAM's small matrix tiles (typically 64 to 1024) underutilize INT4 Tensor Cores and are dominated by scaling and kernel-launch overhead. Token merging (such as ToMe and StructSAM) reduces sequence length, but SAM's mask decoder demands full spatial resolution at the output; restoring it forces repeated per-layer merge-and-unmerge cycles whose scatter-gather overhead often makes end-to-end inference slower than the dense baseline while eroding fine boundaries under aggressive compression.

Three empirical observations point to a clean alternative. First, preserving global spatial diversity matters far more for segmentation than keeping contiguous foreground patches, suggesting a deterministic token layout can induce reusable sparse patterns. Second, replacing SAM's 4096 post-MLP tokens with $k$-means centroids at $k=128$ (roughly 3% of tokens) still retains 93% of baseline mIoU on COIFT, indicating that the mask decoder relies on inter-region feature contrast rather than exact per-token representations. Third, MLP update norms $\|\Delta_{\mathrm{MLP}}\|_2$ are heavily skewed and strongly correlated with token feature dissimilarity ($\rho \approx 0.62\text{--}0.78$), meaning most smooth background tokens remain close to the residual pathway. **Core idea: compute a single parameter-free Sobel gradient ordering with deterministic Z-order / stripe interleaving at the first layer and reuse it across all encoder blocks to drive both a fused static block-sparse attention kernel (Stripe-Sort Attention) and a selective residual-bypass feed-forward module (Residual-Consistency MLP), jointly accelerating attention and MLP layers with zero dynamic mask overhead and full token-grid preservation.**

## Method

### Overall Architecture
SparseSAM accelerates pretrained SAM encoders without retraining. Given an input image's first-layer feature map, it computes a one-shot gradient saliency ordering and deterministic stripe-interleaved permutation that is statically reused across every encoder block. Within each local or global Transformer block, tokens ordered by this fixed permutation first pass through Stripe-Sort Attention—executed by a fused CUDA kernel with a static A-shaped block-sparse mask and decomposed 2D relative positional bias—and then through Residual-Consistency MLP, which routes only the high-information prefix through the MLP while letting remaining tokens bypass via the residual pathway. The full spatial token grid is preserved intact for SAM's original mask decoder.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input image & first-layer features"] --> B["Gradient-Based Ordering & Stripe-Sort Permutation<br/>One-shot static permutation reused across layers"]
    B --> C["Stripe-Sort Attention<br/>Static A-shape block sparsity + fused rel-pos CUDA kernel"]
    C --> D["Residual-Consistency MLP<br/>Keep-set through MLP; residual set bypasses"]
    D -->|Reuse same static permutation per layer| C
    D --> E["Full spatial token grid → SAM mask decoder"]
```

### Key Designs

**1. Gradient-Based Ordering & Stripe-Sort Permutation: building a one-shot static order with global spatial coverage**

Dynamic sparse attention stalls on SAM's small local windows ($\le 196$ tokens per head) because per-layer importance estimation and mask construction are too expensive, whereas sorting solely by saliency clusters foreground tokens at the front and sacrifices spatial coverage once truncated. SparseSAM resolves both issues in the first layer using a parameter-free, deterministic pipeline. It linearizes 2D tokens via a Z-order (Morton) traversal to preserve local neighborhoods and computes local gradient magnitudes with fixed $3\times 3$ horizontal and vertical Sobel kernels summed across channels as an information-density proxy:

$$\mathbf{M}[i,j] = \sqrt{(\mathbf{S}_x * \mathbf{X})^2[i,j] + (\mathbf{S}_y * \mathbf{X})^2[i,j]}$$

High-gradient positions mark object boundaries and rich textures, while low-gradient positions correspond to smooth regions. Sorting spatial positions in descending order of $\mathbf{M}$ yields the base permutation $\pi$. To prevent foreground tokens from clumping together, $\pi$ is reshaped into an $(N/G)\times G$ matrix $\mathbf{T}$ with $\mathbf{T}[t,g] = \pi[t\cdot G + g]$ and flattened after transposition into the final scan order $\sigma = \operatorname{flatten}(\mathbf{T}^\top)$. Visiting every $G$-th entry distributes tokens evenly across the image so that each block forms a phase-shifted, half-resolution view covering the full scene, computed once and reused across every encoder layer at negligible cost.

**2. Stripe-Sort Attention: accelerating local and global attention with static A-shape sparsity and flexible CUDA tiling**

Under the reordered sequence $\sigma$, the dense $N\times N$ attention matrix naturally becomes a hardware-friendly static A-shaped block-sparse structure: each query tile $i$ attends only to a dense global prefix of the first $\lfloor r T_{\text{col}} \rfloor$ key tiles (controlled by density ratio $r$) plus its own diagonal tile $j=i$, eliminating runtime mask generation, semantic clustering, and online scheduling. Because every subset retains full-image spatial coverage and the complete key/value set remains intact, segmentation fidelity holds up even at 25% density (75% sparsity).

To translate this sparsity into wall-clock speedups on SAM, the authors implement Stripe-Sort Attention as a fused FlashAttention-2-style CUDA kernel. Standard FlashAttention and FlashInfer rely on fixed $128\times 128$ tiles that underperform on SAM's local windows (at most 196 tokens); SparseSAM instead uses flexible tiling—$32\times 32$ tiles for local layers and $128\times 128$ tiles for global layers—while retaining `mma.sync.aligned.m16n16k16` Tensor Core execution. In addition, SAM's decomposed 2D relative positional bias $\mathbf{B}[q,k] = \mathbf{B}^H[q, k_{\text{row}}] + \mathbf{B}^W[q, k_{\text{col}}]$ is indexed via permutations $\sigma_Q, \sigma_K$ and fused directly inside the online softmax loop, avoiding intermediate memory scattering and extra kernel launches.

**3. Residual-Consistency MLP: routing high-saliency prefixes through the MLP while preserving background geometry**

In SAM's abundant local blocks, attention and MLP layers form a dual latency bottleneck, so attention-only sparsity caps end-to-end speedup; meanwhile, token merging incurs costly per-layer merge-unmerge overhead and degrades thin structures. Guided by the finding that SAM's decoder depends on inter-region contrast and that dense MLPs concentrate large updates on dissimilar foreground and boundary tokens, Residual-Consistency MLP reuses the deterministic ordering $\pi$ to partition tokens into a high-rank keep-set $\mathbf{X}_k$ and a residual set $\mathbf{X}_r$. Only $\mathbf{X}_k$ passes through the MLP, while $\mathbf{X}_r$ bypasses it via the residual pathway:

$$\mathbf{Y}_k = \mathbf{X}_k + \mathrm{MLP}(\mathrm{LN}(\mathbf{X}_k)), \quad \mathbf{Y}_r = \mathrm{LN}(\mathbf{X}_r)$$

This preserves the full token grid and inter-token similarity geometry required by the mask decoder without any similarity matching or unmerging overhead. As the authors demonstrate in Appendix A.5, this spatial selectivity is an inductive bias of dense-prediction pretraining: in contrastively pretrained backbones such as Perception Encoder (PE-Core-L14-336), late-layer MLP updates become spatially uniform, causing residual-bypass routing to fail there while excelling on segmentation encoders.

### Loss & Training
SparseSAM is designed as a fully training-free framework applied directly to official SAM-B, SAM-L, SAM-H, and SAM2 (HQ-Hiera-L) checkpoints. For extreme compression regimes (25% or 50% density), the authors also evaluate an optional lightweight recovery step that fine-tunes only the MLP layers for 15 minutes, substantially narrowing the mIoU gap with zero change to inference latency.

## Key Experimental Results

### Main Results

Zero-shot segmentation performance (mAP) and single-A100 inference speedup on MS-COCO with DINO box prompts across SAM-B, SAM-L, and SAM-H ($\circ$ denotes attention-only compression; $\bullet$ denotes joint attention + MLP compression):

| Method | Density | SAM-B mAP | SAM-B Speedup | SAM-L mAP | SAM-L Speedup | SAM-H mAP | SAM-H Speedup |
|--------|---------|-----------|---------------|-----------|---------------|-----------|---------------|
| Base (Dense) | 100% | 0.468 | ×1.00 | 0.495 | ×1.00 | 0.499 | ×1.00 |
| $\circ$ SpargeAttention | 25% | 0.447 | ×1.25 | 0.461 | ×1.23 | – | – |
| $\circ$ SpargeAttention | 50% | 0.463 | ×1.24 | 0.491 | ×1.21 | – | – |
| $\circ$ PISA | 25% | 0.455 | ×0.73 | 0.483 | ×0.68 | 0.486 | ×0.69 |
| $\circ$ PISA | 50% | 0.465 | ×0.72 | 0.494 | ×0.67 | 0.498 | ×0.65 |
| $\circ$ SparseSAM (Ours) | 25% | 0.459 | ×1.63 | 0.487 | ×1.64 | 0.494 | ×1.28 |
| $\circ$ SparseSAM (Ours) | 50% | 0.467 | ×1.55 | 0.494 | ×1.57 | 0.499 | ×1.22 |
| $\bullet$ ToMe | 25% | 0.403 | ×0.83 | 0.425 | ×0.86 | 0.430 | ×0.80 |
| $\bullet$ ToMe | 50% | 0.467 | ×0.74 | 0.494 | ×0.75 | 0.498 | ×0.64 |
| $\bullet$ StructSAM | 25% | 0.306 | ×0.86 | 0.318 | ×0.89 | 0.318 | ×0.94 |
| $\bullet$ StructSAM | 50% | 0.422 | ×0.71 | 0.445 | ×0.74 | 0.451 | ×0.79 |
| $\bullet$ SparseSAM (Ours) | 25% | 0.451 | ×2.15 | 0.468 | ×2.05 | 0.472 | ×1.59 |
| $\bullet$ SparseSAM (Ours) | 50% | 0.459 | ×1.89 | 0.482 | ×1.83 | 0.487 | ×1.40 |

High-quality fine-grained segmentation results across the four HQ-44K benchmarks (DIS5K-VD, COIFT, ThinObject5K-TE, HRSOD):

| Method | Density | DIS5K-VD mIoU | COIFT mIoU | ThinObject5K mIoU | HRSOD mIoU | Speedup Range |
|--------|---------|---------------|------------|-------------------|------------|---------------|
| Base Model | 100% | 78.63 | 94.55 | 89.56 | 92.91 | ×1.00 |
| $\circ$ SpargeAttn | 25% | 73.48 | 91.67 | 84.94 | 90.99 | ×1.24–1.26 |
| $\circ$ PISA | 25% | 76.79 | 93.37 | 87.74 | 92.18 | ×0.70–0.72 |
| $\circ$ SparseSAM (Ours) | 25% | 77.13 | 93.83 | 88.68 | 92.41 | ×1.63–1.75 |
| $\circ$ SparseSAM (Ours) | 50% | 78.38 | 94.44 | 89.40 | 92.83 | ×1.56–1.67 |
| $\bullet$ ToMe | 50% | 69.69 | 90.33 | 84.17 | 87.98 | ×0.81–0.84 |
| $\bullet$ GradToMe | 25% | 54.97 | 75.22 | 69.76 | 76.19 | ×0.74–0.77 |
| $\bullet$ SparseSAM (Ours) | 25% | 74.79 | 91.79 | 85.95 | 91.29 | ×2.02–2.12 |
| $\bullet$ SparseSAM (Ours) | 50% | 77.56 | 93.12 | 87.82 | 92.40 | ×1.81–1.89 |
| $\bullet$ SparseSAM (+15m FT) | 25% | 76.92 | 93.01 | 88.05 | 91.96 | ×2.02–2.12 |
| $\bullet$ SparseSAM (+15m FT) | 50% | 78.28 | 93.97 | 89.41 | 92.71 | ×1.81–1.89 |

### Ablation Study

Lightweight MLP fine-tuning recovery (Table 3) and transfer to SAM2 with the HQ-Hiera-L backbone (Table 4):

| Config | Density | DIS5K-VD | COIFT | HRSOD | ThinObject5K | Latency / Note |
|--------|---------|----------|-------|-------|--------------|----------------|
| SAM Base (Table 3) | 100% | 78.63 | 94.55 | 92.91 | – | 50.23–55.02 ms |
| SparseSAM (Training-Free) | 25% | 74.79 | 91.79 | 91.29 | – | 24.90–26.69 ms |
| SparseSAM (+15m MLP FT) | 25% | 76.92 | 93.01 | 91.96 | – | 24.90–26.69 ms (unchanged) |
| SparseSAM (+15m MLP FT) | 50% | 78.28 | 93.97 | 92.71 | – | 27.79–29.31 ms (near base) |
| SAM2 HQ-Hiera-L (Table 4) | 100% | 75.3 mIoU | 95.1 mIoU | 90.9 mIoU | 90.3 mIoU | Dense baseline |
| SAM2 + SparseSAM | 50% | 76.1 mIoU | 95.1 mIoU | 91.6 mIoU | 91.3 mIoU | Matches or exceeds base |
| SAM2 + SparseSAM | 30% | 76.7 mIoU | 94.6 mIoU | 92.5 mIoU | 91.2 mIoU | Only -0.5 on COIFT |

### Key Findings
- **Content-aware ranking dominates under heavy compression while stripe interleaving protects thin objects**: In permutation ablations on SAM-HQ ViT-L (Fig. 9), variants behave similarly at $r=0.75$, but at $r=0.25$ removing content-aware sorting (`w/o sort`) drops mIoU by 0.038 on ThinObject5K and 0.022 on COIFT, while removing interleaving (`w/o interleave`) degrades DIS5K-VD by up to 0.020 mIoU.
- **Dynamic masking and token merging often slow down SAM**: PISA (×0.65–0.73), ToMe (×0.51–0.86), and StructSAM (×0.71–0.94) run slower than the dense baseline in most settings, confirming SAM's sensitivity to per-layer management and unmerging overheads; SparseSAM consistently achieves 1.4×–2.16× speedup with 2.8× lower peak memory.
- **Positive scaling across batch sizes and GPUs**: Appendix A.4 shows joint attention + MLP compression outperforms attention-only across batch sizes 1 to 8 on both A100 (up to ×2.05 speedup) and RTX 3090 (up to ×1.57 speedup).
- **Clear inductive-bias boundary across pretraining objectives**: Visualizing $\|\Delta_{\mathrm{MLP}}\|_2$ on PE-Core-L14-336 shows uniform late-layer MLP updates where Residual-Consistency MLP fails, whereas pairing Stripe-Sort Attention with standard token merging on ImageNet still yields 1.4× speedup near the 0.835 Top-1 baseline.

## Highlights & Insights
- **Architecture-aware elimination of dynamic overhead**: Rather than adapting LLM sparse attention as-is, the authors profile SAM's local-block dominance (<200 tokens per head) and replace online mask search with a one-shot Sobel + stripe-interleaved static layout reused across all layers.
- **Co-designed flexible-tile CUDA kernel with fused 2D relative positional bias**: Customizing $32\times 32$ local tiles and $128\times 128$ global tiles while fusing decomposed 2D relative positional bias directly into FlashAttention-2's online softmax closes the classic gap between theoretical sparsity and real GPU latency.
- **Decoder-driven MLP routing without merge-unmerge**: Demonstrating via $k$-means replacement and norm-dissimilarity correlation that SAM's decoder relies on inter-region contrast motivates residual-bypass MLP routing; this insight transfers naturally to other dense-prediction ViTs such as SAM2, panoptic segmentation, or depth estimation.

## Limitations & Future Work
- **Static first-layer ordering cannot adapt to deeper semantics**: Because the Sobel-based permutation is computed once at layer 0, it does not reflect high-level semantic shifts in deeper blocks; the authors highlight hybrid semantic-aware static strategies and layer-adaptive MLP routing ratios as promising next steps.
- **Dependence on dense-prediction inductive bias**: Residual-Consistency MLP requires spatially selective MLP updates and breaks down on globally pooled contrastive backbones like Perception Encoder, limiting direct transfer to classification-oriented ViTs without swapping the MLP compression module.
- **Backend coverage and minor reporting inconsistencies**: Kernel evaluations are currently restricted to NVIDIA CUDA GPUs (A100 and RTX 3090) rather than mobile OpenCL or DSP backends; in addition, a few minor table-to-text inconsistencies appear in the paper (e.g., Table 2 vs. prose for ToMe at 50% density and the "Sparsity" vs. density header in Table 7), warranting careful verification against the source tables.

## Related Work & Insights
- **vs SpargeAttention / PISA (Dynamic Sparse Attention)**: Both estimate block importance online or via Taylor approximations and leave MLPs dense; SparseSAM eliminates dynamic mask overhead with a static A-shaped layout and jointly compresses MLPs, delivering substantially higher real-world speedups and better low-density accuracy on SAM.
- **vs ToMe / StructSAM (Token Merging)**: Both reduce token count for attention and MLPs but require per-layer unmerging to restore spatial resolution for segmentation, causing scatter-gather slowdowns and sharp accuracy drops on thin objects; SparseSAM preserves the full spatial grid via residual bypass with zero unmerging overhead.
- **vs MobileSAM / FastSAM / SlimSAM / PTQ4SAM (Retraining & Quantization)**: Lightweight replacements and pruning require costly retraining or distillation, while PTQ struggles to accelerate SAM's small matrix tiles on GPUs; SparseSAM works out of the box on official SAM and SAM2 checkpoints and optionally benefits from 15-minute MLP fine-tuning.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clean algorithm-system co-design grounded in SAM's local-window bottleneck and decoder contrast properties.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong coverage across MS-COCO (3 detectors × 3 scales), HQ-44K, SAM2, multi-GPU throughput, and negative-case backbone analysis.
- Writing Quality: ⭐⭐⭐⭐☆ Clear motivation and well-structured method, with only minor numerical/labeling mismatches between a couple of tables and prose.
- Value: ⭐⭐⭐⭐⭐ Immediately practical training-free ~2× speedup and 2.8× memory reduction for official SAM and SAM2 models.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ECCV 2024\] PQ-SAM: Post-training Quantization for Segment Anything Model](../../ECCV2024/model_compression/pq-sam_post-training_quantization_for_segment_anything_model.md)
- [\[ICLR 2027\] ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery](recal_calibrating_structured_pruning_for_on-policy_distillation_recovery.md)
- [\[CVPR 2026\] CAR-SAM: Cross-Attention Reconstruction for Post-Training Quantization of the Segment Anything Model](../../CVPR2026/model_compression/car-sam_cross-attention_reconstruction_for_post-training_quantization_of_the_seg.md)
- [\[ICML 2025\] SepLLM: Accelerate Large Language Models by Compressing One Segment into One Separator](../../ICML2025/model_compression/sepllm_accelerate_large_language_models_by_compressing_one_segment_into_one_sepa.md)
- [\[ICLR 2027\] MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models](matgptq_efficient_and_accurate_inference_over_nested_quantized_models.md)

</div>

<!-- RELATED:END -->
