---
title: >-
  [Paper Note] MoETok: Sparse Expert Routing for 1D Visual Tokenizers
description: >-
  [ICLR 2027][Image Generation][1D Visual Tokenization] MoETok uncovers emergent Content and Detail query roles in 1D visual tokenizers and introduces sparse encoder MoE routing, achieving 0.76 rFID, 80.4% zero-shot accuracy, and 1.39 gFID on ImageNet plus 87.61 on DPG-Bench.
tags:
  - ICLR 2027
  - Image Generation
  - 1D Visual Tokenization
  - Sparse Mixture of Experts
  - Autoregressive Image Generation
date: 2026-12-19
content_hash: 33997cc4cb857243
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/image_generation/moetok_sparse_expert_routing_for_1d_visual_tokenizers/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/image_generation/moetok_sparse_expert_routing_for_1d_visual_tokenizers/) for clean math rendering, diagrams, and cross-venue search.

# MoETok: Sparse Expert Routing for 1D Visual Tokenizers

**Conference**: ICLR 2027  
**arXiv**: [2610.41992](https://arxiv.org/abs/2610.41992)  
**OpenReview**: [https://openreview.net/forum?id=iDTOFa9PjK](https://openreview.net/forum?id=iDTOFa9PjK)  
**Paper**: [Project Page](https://gjhhust.github.io/moetok-project)  
**Area**: Image Generation  
**Keywords**: 1D visual tokenization, sparse expert routing, mixture of experts, autoregressive image generation, unified multimodal modeling  
**Web**: [https://en.papernotes.org/ICLR2027/image_generation/moetok_sparse_expert_routing_for_1d_visual_tokenizers/](https://en.papernotes.org/ICLR2027/image_generation/moetok_sparse_expert_routing_for_1d_visual_tokenizers/)  

## TL;DR
This paper reveals that semantically supervised 1D visual tokenizers spontaneously differentiate learnable queries into semantic Content queries and fine-grained Detail queries, and introduces MoETok with sparse encoder MoE routing to achieve 0.76 rFID, 80.4% zero-shot accuracy, and 1.39 gFID on ImageNet under matched active compute, while reaching 87.61 on DPG-Bench and 40.04 GM on GenEval2 in a unified 4B autoregressive model.

## Background & Motivation
Visual tokenizers have evolved from pure pixel-reconstruction models such as VQ-VAE and VQGAN toward unified discrete representations that preserve fine-grained visual details while encoding high-level semantics for downstream generation and understanding. Query-based 1D visual tokenizers—including TiTok, GigaTok, FlexTok, and ReTok—replace rigid 2D latent grids with compact 1D sequences of learnable queries and show strong scaling once semantic supervision is introduced. Yet prior work almost exclusively evaluates the token sequence as a whole, leaving open how individual learnable queries gather image information and divide labor inside the 1D bottleneck.

Through encoder attention analysis and per-query linear-probe interventions across diverse 1D tokenizers, the authors uncover a consistent emergent specialization under semantic supervision: a small subset of **Content queries** dynamically shifts attention toward foreground objects and carries almost all semantic classification signal (while failing completely if decoded alone), whereas the majority of **Detail queries** attend to stable spatial regions and preserve local textures required for faithful reconstruction. Despite these sharply distinct functional roles across patch, Detail, and Content tokens, existing 1D tokenizers process every token through identical dense feed-forward networks (FFNs). Forcing high-level semantic abstraction and low-level detail preservation to share the same static weights creates capacity interference, reflected in a steep collapse of query attention variance near the discrete bottleneck in dense encoders.

Motivated by this token-role heterogeneity, the paper allocates parameter capacity conditionally per token while keeping active computation matched to a dense baseline. **Core idea: replace every dense FFN in the 1D tokenizer encoder with a sparse Mixture-of-Experts (MoE) layer so that patch, Detail, and Content tokens learn role-specialized processing paths directly from joint reconstruction and semantic regularization objectives, while keeping the decoder dense for stable pixel reconstruction.**

## Method

### Overall Architecture
MoETok follows the query-based 1D visual tokenizer pipeline: an input image is embedded into patch tokens, concatenated with a fixed sequence of learnable queries (256 by default, also tested at 64), and passed through a Transformer encoder. Only the final query states are projected and discretized via StableVQ into a 1D visual token sequence, which is consumed either by a dense decoder for image reconstruction or by downstream autoregressive models (LlamaGen for class-conditional generation and a Qwen3.5-4B unified model for multimodal understanding and text-to-image generation). Inside every encoder block, MoETok keeps shared multi-head self-attention so queries can aggregate global patch context, but replaces the dense FFN with a layer-local pool of sparse experts selected per token by a lightweight router; no explicit role labels or load-balancing losses are used.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image<br/>Patch Embeddings + Learnable Queries"] --> B["Shared Self-Attention<br/>Queries Aggregate Global Patch Context"]
    B --> C["Full-Encoder Sparse Expert Routing<br/>Shared Expert Pool with Top-k Selection"]
    C -->|Stacked Layers Form Role-Specialized Paths| D["Query-Role Differentiation & Bottleneck Preservation<br/>Content Semantics + Detail Reconstruction"]
    D --> E["StableVQ Quantization<br/>1D Discrete Visual Token Sequence"]
    E --> F["Task-Driven Joint Optimization<br/>Dense Decoder Reconstruction + SigLIP2 Alignment"]
    E --> G["Downstream Autoregressive Models<br/>ImageNet Generation / Unified Understanding & Generation"]
```

### Key Designs

**1. Query-Role Differentiation & Bottleneck Preservation: Diagnosing and Sustaining Complementary Content and Detail Queries**

To test whether each learnable query tracks image-specific semantics or anchors to a fixed spatial location, the authors define layer-by-query attention variance $V_{\ell,q}$. Given the normalized query-to-patch attention map $\mathbf{A}_{\ell,q}(x)$ of query $q$ at layer $\ell$ on image $x$ and uniform attention $\mathbf{U}$, the metric measures the share of cross-image variation relative to total deviation from uniformity:

$$V_{\ell,q}=\frac{\operatorname{Var}_{x}\!\left[\mathbf{A}_{\ell,q}(x)\right]}{\operatorname{Var}_{x}\!\left[\mathbf{A}_{\ell,q}(x)\right]+\left\|\mathbb{E}_{x}\!\left[\mathbf{A}_{\ell,q}(x)\right]-\mathbf{U}\right\|_{2}^{2}}$$

Averaging across depth yields $V_q \in [0,1]$, with the midpoint $V_q > 0.5$ separating **Content queries** from **Detail queries**. Across 50,000 ImageNet validation images and 30,000 COCO images, per-query $V_q$ rankings remain highly consistent (Pearson $r \in [0.93, 1.00]$). Subset linear probing and zero-masking reconstruction interventions confirm their complementary functions: in the Dense model, just 2 Content queries retain nearly full-sequence linear probe accuracy (66.97% vs. 69.80%) yet fail to decode (rFID > 300), whereas masking a Detail query produces localized RGB $L_2$ reconstruction error matching its attention footprint. Sparse routing expands the Content subset from 2 to 20 queries and prevents the sharp final-layer drop in attention variance observed in Dense encoders, preserving image-adaptive query attention right up to the discrete bottleneck.

**2. Full-Encoder Sparse Expert Routing: Conditional FFN Capacity for Heterogeneous Visual Tokens**

Because Patch, Detail, and Content tokens require different transformations, passing all of them through a single dense FFN causes representation interference. MoETok retains shared self-attention in every encoder Transformer block but replaces each dense FFN with $M$ two-layer FFN experts of hidden width $nD$ (default E8/T2: 8 experts of width $4D$ with Top-2 routing, matching an $8D$ active FFN). After LayerNorm, a linear router predicts expert probabilities for each token, selects the Top-$k$ experts, renormalizes their weights, and sums the weighted expert outputs.

Two architectural choices prove decisive. First, **patch and query tokens share the same layer-local expert pool**, letting task gradients determine expert specialization without hard-coding token types. Second, **sparse routing is applied across all encoder layers while the decoder stays dense**. Controlled ablations show that adding MoE to the decoder slightly raises semantic scores but degrades both reconstruction (rFID rises from 1.368 to 1.458/1.813) and generation (gFID rises from 9.59 to 11.23), reflecting that encoding benefits from separating heterogeneous token roles whereas decoding favors uniform spatial reconstruction.

**3. Task-Driven Routing Without Load Balancing: Respecting Depth-Dependent Specialization**

Language-model MoEs typically enforce uniform expert usage via auxiliary or loss-free balancing. Measuring the entropy-equivalent effective expert count $N_{\mathrm{eff},\ell} = \exp H(p_\ell)$ and normalized Jensen–Shannon divergence across role-conditioned routing distributions reveals that 1D visual tokenizers naturally operate non-uniformly across depth: early layers concentrate on a small set of shared experts, while middle layers (peaking around layer 5) and the output layer broaden expert utilization and separate Patch, Detail, and Content tokens into distinct experts.

MoETok therefore **omits load-balancing constraints** and lets reconstruction, quantization, and semantic objectives govern expert allocation. Enabling DeepSeek-V3-style loss-free balancing flattens $N_{\mathrm{eff}}$ across depth but consistently harms every metric (rFID degrades from 1.368 to 1.491, linear probe drops from 60.22% to 55.39%, and unguided gFID worsens from 9.59 to 12.65), showing that forced uniformity disrupts naturally emergent role specialization.

### Loss & Training
MoETok is optimized end to end with the GigaTok objective combining reconstruction, vector quantization, and visual feature regularization:

$$\mathcal{L}=\lambda_{\mathrm{rec}}\mathcal{L}_{\mathrm{rec}}+\lambda_{\mathrm{vq}}\mathcal{L}_{\mathrm{vq}}+\lambda_{\mathrm{reg}}\mathcal{L}_{\mathrm{reg}}$$

The reconstruction term combines pixel $\ell_2$ loss (weight 1.0), perceptual loss (1.1), and adversarial GAN loss (0.1, activated after 30% of training); quantization uses StableVQ; and feature regularization aligns features decoded from quantized queries to a frozen SigLIP2-L teacher (patch weight 1.0, global weight 0.1). The main tokenizer is trained on ImageNet $256\times 256$ for 100 epochs (global batch size 512, AdamW with $\beta_1=0.9, \beta_2=0.95$, cosine learning rate $2\times 10^{-4} \to 1\times 10^{-5}$, 3,000 warmup steps) using 256 latent tokens, latent dimension 256, an 8K codebook, and E8/T2 routing (505M active / 845M total parameters).

For unified multimodal modeling, the authors initialize from Qwen3.5-4B, expand its vocabulary with MoETok's 8K visual tokens, and train jointly for understanding and generation via next-token cross-entropy in two stages: pretraining for 100,000 iterations (1,048,576 packed tokens/iter, 60%:40% generation-to-understanding token ratio, 1.5:1.0 loss weights, peak LR $10^{-4}$) followed by supervised fine-tuning (SFT) for 19,073 iterations that shifts emphasis to understanding (40%:60% token ratio, 1.0:1.5 loss weights, cosine LR $5\times 10^{-5} \to 10^{-6}$).

## Key Experimental Results

### Main Results
On ImageNet $256\times 256$, MoETok improves reconstruction (rFID), zero-shot Top-1 classification, and class-conditional autoregressive generation (LlamaGen trained for 300 epochs) simultaneously over a matched Dense baseline, setting a new state of the art among 1D visual tokenizers.

| Method | Tokens | Tok. Params (A/T) | rFID ↓ | Zero-shot ↑ | Gen. Params | gFID (w/o CFG) ↓ | gFID (w/ CFG) ↓ |
|--------|--------|-------------------|--------|-------------|-------------|------------------|-----------------|
| TiTok-L | 32 | 641M | 2.21 | – | 177M | 3.15 | 2.77 |
| FlexTok d18-d18 | 32 | 950M | 1.61 | – | 1.33B | – | 2.00 |
| ReTok-S-B | 256 | 232M | 1.01 | – | 775M | – | 2.27 |
| GigaTok-XL-XXL | 256 | 2.9B | 0.79 | – | 1.4B | 1.98 | – |
| Dense (GigaTok baseline) | 256 | 505M | 0.82 | 78.5 | 111M | 5.06 | 2.37 |
| **MoETok (B generator)** | 256 | 505M / 845M | **0.76** | **80.4** | 111M | 4.44 | 1.99 |
| **MoETok (XL generator)** | 256 | 505M / 845M | **0.76** | **80.4** | 775M | **1.61** | **1.39** |

Integrated into a 4B unified discrete autoregressive model (Qwen3.5-4B backbone), MoETok leads all compared autoregressive baselines across text-to-image benchmarks and matches or exceeds larger diffusion models (such as BAGEL, FLUX.1-dev, and Qwen-Image) on compositional and world-knowledge generation while remaining competitive with 7B–8B discrete models on multimodal understanding.

| Model | Type / Params | GenEval ↑ | DPG-Bench ↑ | WISE Avg ↑ | GenEval2 GM ↑ | MME-Perc ↑ | SEED ↑ |
|-------|---------------|-----------|-------------|------------|---------------|------------|--------|
| FLUX.1-dev | Diffusion | 0.66 | 83.84 | 0.42 | 21.10 | – | – |
| BAGEL | Unified Diff. (7B) | 0.82 | – | 0.35 | 23.10 (+CoT) | 1687 | – |
| Qwen-Image | Diffusion | 0.87 | 88.32 | 0.51 | 33.80 | – | – |
| Emu3 | Unified Discrete AR (8B) | 0.54 | 80.60 | – | – | – | 68.2 |
| Janus-Pro-7B | Unified AR (7B) | 0.80 | 84.19 | 0.33 | – | 1567 | 72.1 |
| ARM | Unified Discrete AR (7B) | 0.79 | 84.48 | – | – | 1463 | 73.1 |
| **MoETok** | **Unified Discrete AR (4B)** | **0.86** | **87.61** | **0.49** | **40.04** | **1525** | **74.2** |

### Ablation Study
Controlled ablations are trained on ImageNet $256\times 256$ for 20 epochs and evaluated with unguided (CFG=1) LlamaGen-B autoregressive generation.

| Dimension | Config | rFID ↓ | Linear Probe ↑ | Zero-shot ↑ | gFID (w/o CFG) ↓ |
|-----------|--------|--------|----------------|-------------|------------------|
| 2D vs. 1D Routing | 2D Patch Dense | 1.566 | 41.83 | 61.52 | 12.18 |
| 2D vs. 1D Routing | 2D Patch MoETok (E4/T2) | 1.494 | 44.26 | 63.16 | 11.59 |
| 2D vs. 1D Routing | 1D Query Dense | 1.522 | 48.72 | 59.17 | 10.35 |
| 2D vs. 1D Routing | 1D Query MoETok (E4/T2) | **1.368** | **60.22** | **65.03** | **9.59** |
| Experts & Top-$k$ | E4/T2 (width 4D, 16D/8D) | – | 60.22 | 65.03 | 9.59 |
| Experts & Top-$k$ | E8/T1 (width 4D, 32D/4D) | – | 52.02 | 56.65 | 10.56 |
| Experts & Top-$k$ | **E8/T2 (width 4D, 32D/8D)** | – | 60.63 | 66.37 | **8.99** |
| Experts & Top-$k$ | E16/T2 (width 4D, 64D/8D) | – | 62.92 | 67.02 | 9.14 |
| Experts & Top-$k$ | E8/T8 (all active, 32D/32D) | – | 63.96 | 67.62 | 8.66 |
| Routing Placement | Decoder-only MoE (Dense/MoE) | 1.813 | 49.41 | 60.39 | 9.95 |
| Routing Placement | Both MoE (MoE/MoE) | 1.458 | 62.75 | 66.61 | 11.23 |
| Load Balancing | E4/T2 w/ Loss-free balancing | 1.491 | 55.39 | 63.29 | 12.65 |

### Key Findings
- **1D query tokenization amplifies sparse routing gains**: Under matched active FFN capacity, MoE improves linear probe by only +2.43% on a 2D patch tokenizer (41.83% → 44.26%) but by +11.50% on a 1D query tokenizer (48.72% → 60.22%), alongside a +5.86% jump in zero-shot accuracy, confirming that heterogeneous 1D query roles benefit far more from conditional computation.
- **E8/T2 hits the efficiency–generation sweet spot**: Raising Top-$k$ from 1 to 2 yields a major jump (gFID 10.56 → 8.99, linear probe +8.61%), whereas activating all 8 experts at 4× active FFN compute offers only marginal extra gains (gFID 8.66); at fixed total/active capacity (16D/8D), E4/T2 (width 4D) also outperforms both coarser E2/T1 (8D) and finer E8/T4 (2D).
- **Full-encoder task-driven routing scales cleanly**: Routing the late 4 encoder layers outperforms the early 4 (51.21% vs. 46.85% linear probe), while full-depth routing reaches 60.22%; across Small, Base, and Large scales and both 64- and 256-token budgets, MoETok consistently outperforms matched Dense models.

## Highlights & Insights
- **Mechanism-first architectural design**: Rather than dropping MoE into a visual tokenizer blindly, the authors first establish the spontaneous Content/Detail query split via attention variance $V_{\ell,q}$ and masking interventions, creating a tight analytical loop from diagnosis to routing design and layer-wise specialization analysis.
- **Counter-intuitive removal of MoE load balancing**: Unlike LLM pretraining where load balancing is standard, this work demonstrates quantitatively that 1D visual tokenizers naturally need concentrated shared processing in early layers and role-specialized routing in middle/late layers, making unconstrained task-driven routing substantially stronger (unguided gFID 9.59 vs. 12.65).
- **Broad transferability to query-bottleneck models**: Any architecture using learnable queries to compress visual inputs under joint semantic and reconstructive/spatial objectives—such as Q-Formers, 1D video tokenizers, or 3D embodied perception bottlenecks—likely exhibits similar query-role heterogeneity and can directly adopt the shared-attention + encoder-MoE + dense-decoder pattern.

## Limitations & Future Work
- **Fixed resolution and single-image scope**: Both ImageNet and unified multimodal evaluations are restricted to $256\times 256$ resolution with 256 discrete tokens, leaving high-resolution synthesis, dynamic aspect ratios, and temporal video tokenization untested.
- **Understanding gap vs. continuous visual encoders**: Although the 4B unified MoETok model matches 7B discrete peers, its MMB (75.6) and MMMU (39.7) scores still trail continuous-representation models such as Qwen3.5-4B (MMB 89.4, MMMU 77.6) and BAGEL (MMMU 55.3), indicating remaining capacity limits in the 256-token, 8K-codebook discrete bottleneck for fine-grained reasoning.
- **Missing wall-clock latency and throughput profiling**: Compute parity is evaluated via active parameter count (505M) and active FFN width rather than measured GPU throughput, routing overhead, or memory footprint; combining MoETok with variable-length token budgets and hardware-aware expert dispatch is a natural next step.

## Related Work & Insights
- **vs GigaTok**: GigaTok showed that semantic feature regularization enables scaling dense 1D visual tokenizers up to 3B parameters for autoregressive generation. MoETok uses the same SigLIP2-L regularization and reconstruction objectives but introduces sparse encoder MoE, surpassing the 2.9B GigaTok-XL-XXL on both rFID (0.76 vs. 0.79) and unguided gFID (1.61 vs. 1.98) with only 505M active parameters (845M total).
- **vs FlexTok / ReTok / Semanticist**: These approaches organize 1D sequences externally via nested dropout, redundant padding, or PCA-like continuous hierarchies to balance semantics and detail. MoETok works along an orthogonal axis—conditional computation inside the encoder—making it potentially composable with ordered or adaptive-length 1D tokenizers.
- **vs UniTok / VILA-U / Emu3 / ARM**: Existing unified discrete multimodal models rely on 2D grid tokenizers or multi-codebook expansions (e.g., $256\times 8$ in UniTok, $256\times 4$ in VILA-U) that increase sequence length or decoding overhead. MoETok achieves stronger text-to-image generation on GenEval, DPG-Bench, WISE, and GenEval2 using a single 8K codebook of 256 1D tokens paired with a 4B backbone.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ First systematic discovery of emergent Content/Detail query differentiation in 1D visual tokenizers, paired with a well-motivated sparse MoE tokenizer architecture.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Covers cross-dataset attention analysis, 2D vs. 1D controlled studies, multi-scale and multi-budget scaling, comprehensive routing ablations, ImageNet benchmarks, and 4B unified multimodal training.
- Writing Quality: ⭐⭐⭐⭐⭐ Tightly structured narrative linking diagnostic metrics, architectural choices, routing analysis, and large-scale empirical validation with clear figures and tables.
- Value: ⭐⭐⭐⭐⭐ Establishes conditional token-dependent computation as an effective, scalable paradigm for unified discrete visual tokenizers serving both generation and understanding.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] Prompt Yourself: Awakening Textual Semantics in 1D Visual Tokenizers](../../CVPR2026/image_generation/prompt_yourself_awakening_textual_semantics_in_1d_visual_tokenizers.md)
- [\[ICLR 2027\] FeaTok: Feature-Loss Tokenization for Image Generation](featok_feature-loss_tokenization_for_image_generation.md)
- [\[ICLR 2027\] AffineTok: Semantic Affine Consistency for Diffusion-Friendly Visual Tokenizer](affinetok_semantic_affine_consistency_for_diffusion-friendly_visual_tokenizer.md)
- [\[NeurIPS 2026\] Improving Flexible Image Tokenizers for Autoregressive Image Generation](../../NeurIPS2026/image_generation/improving_flexible_image_tokenizers_for_autoregressive_image_generation.md)
- [\[CVPR 2026\] VibeToken: Scaling 1D Image Tokenizers and Autoregressive Models for Dynamic Resolution Generations](../../CVPR2026/image_generation/vibetoken_scaling_1d_image_tokenizers_and_autoregressive_models_for_dynamic_reso.md)

</div>

<!-- RELATED:END -->
