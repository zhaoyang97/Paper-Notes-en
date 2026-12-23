---
title: >-
  [Paper Note] Do Vision Transformers Need All-to-All Attention? Global Communication Through Elastic Learned Cores
description: >-
  [ICLR 2027][Model Compression][Linear Attention] VECA replaces all-to-all ViT self-attention with core-periphery block-sparse attention mediated by elastic learned cores, achieving linear complexity and test-time compute scaling while staying competitive with full-attention backbones.
tags:
  - ICLR 2027
  - Model Compression
  - Vision Transformer
  - Linear Attention
  - Elastic Inference
date: 2026-12-19
content_hash: 44a8fc312b3ae449
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/model_compression/do_vision_transformers_need_all-to-all_attention_global_communication_through_el/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/model_compression/do_vision_transformers_need_all-to-all_attention_global_communication_through_el/) for clean math rendering, diagrams, and cross-venue search.

# Do Vision Transformers Need All-to-All Attention? Global Communication Through Elastic Learned Cores

**Conference**: ICLR 2027  
**arXiv**: [2605.12491](https://arxiv.org/abs/2605.12491)  
**OpenReview**: [https://openreview.net/forum?id=oYxVTGVK6I](https://openreview.net/forum?id=oYxVTGVK6I)  
**Area**: Model Compression  
**Keywords**: Vision Transformer, Linear Attention, Core-Periphery Architecture, Elastic Inference, Visual Representation Learning  
**Web**: [https://en.papernotes.org/ICLR2027/model_compression/do_vision_transformers_need_all-to-all_attention_global_communication_through_el/](https://en.papernotes.org/ICLR2027/model_compression/do_vision_transformers_need_all-to-all_attention_global_communication_through_el/)  

## TL;DR
This paper introduces VECA (Visual Elastic-Core Attention), which eliminates direct patch-to-patch self-attention by routing global communication through a small set of elastic learned core tokens while preserving and iteratively updating all dense patches, reducing attention complexity from $O(N^2)$ to $O(N)$, outperforming controlled linear-complexity baselines on 6 of 7 benchmarks, and supporting retraining-free elastic compute scaling at inference time.

## Background & Motivation
Standard Vision Transformers (ViTs) rely on all-to-all self-attention across image patches to establish global receptive fields at every layer, enabling strong representations for both recognition and dense prediction. However, dense pairwise patch interactions incur $O(N^2)$ computation and memory overhead, which rapidly becomes prohibitive at high resolutions such as $512 \times 512$ or $1024 \times 1024$. Prior attempts to achieve linear complexity broadly fall into two camps: kernelized or low-rank attention approximations (such as Efficient Attention, Flowformer, PolaFormer, and Nyströmformer) that avoid exact softmax at the cost of expressivity or extra local convolutions, and latent-mediated architectures (such as Perceiver IO and Set Transformer) that summarize inputs into a compact latent set. Yet compressing visual inputs into a fixed latent bottleneck—as in Perceiver IO—discards spatially aligned intermediate patch representations and causes performance to degrade as resolution increases.

This raises a foundational question: do Vision Transformers genuinely require direct pairwise interaction between every pair of patches, or merely an effective mechanism for global communication? The core tension lies in reconciling linear-time global mixing with high-resolution dense spatial fidelity—removing all-to-all interactions typically erodes fine-grained spatial structure, while keeping dense per-layer updates seems tied to quadratic attention matrices. Moreover, standard visual backbones lock in a fixed computational budget after training, offering no native way to trade accuracy for speed across varying resolutions or deployment constraints.

Drawing inspiration from core-periphery network topologies, the authors treat image patches as peripheral nodes and introduce a compact clique of learnable core tokens that mediate all global communication while every dense patch token remains preserved and updated at every layer. **Core idea: replace quadratic patch self-attention with exact-softmax core-periphery block-sparse attention (VECA) paired with layer-wise evolving 2D core coordinates and nested prefix training, achieving linear-complexity dense visual representations and lossless test-time elastic computation.**

## Method

### Overall Architecture
VECA is designed to produce both global semantic features and spatially aligned dense patch features without any direct patch-to-patch attention, while letting a single trained model vary its compute budget at test time. An input RGB image is first embedded via a strided convolution into $N = (H/P) \times (W/P)$ non-overlapping $16 \times 16$ patch tokens with fixed 2D grid coordinates, then concatenated with an active prefix of $C$ learned core tokens sampled from an ordered bank to form $X = [R_C; Z]$. Across $L$ transformer blocks, core coordinates are residually updated from core features for 2D axial RoPE modulation, followed by core-periphery block-sparse attention and a shared SwiGLU feed-forward network that jointly refine both cores and patches; at the output, the first core token $r_1^L$ serves as the global `[CLS]` representation while all final patch tokens $Z^L$ provide dense spatial features.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["Input RGB Image<br/>Patch Embed -> N Patch Tokens"] --> B["Nested Prefix Core Sampling<br/>Slice Prefix R_C from Core Bank<br/>Concat Sequence X = [R_C; Z]"]
    subgraph S1["VECA Encoder Block (x L Layers)"]
        direction TB
        C["Learned Dynamic Core Coordinates<br/>Residual 2D Coord Update from Cores<br/>Apply 2D Axial RoPE with Patch Grid"] --> D["Core-Periphery Block-Sparse Attention<br/>Cores -> All / Patches -> Cores Only<br/>SwiGLU FFN Updates Both Streams"]
    end
    B --> C
    D --> E["Output Representations<br/>First Core r_1^L (Global) + Z^L (Dense)"]
```

### Key Designs

**1. Nested Prefix Core Sampling: enabling retraining-free elastic inference within one backbone**

Conventional ViTs and latent-token encoders operate at a fixed computational budget, whereas width-adaptive elastic networks require modifying channel dimensions or training auxiliary routing modules. VECA maintains an ordered bank of $M=64$ learnable core tokens organized into 8 chunks of 8 tokens; for any active budget $C \in \{8, 16, 24, 32, 40, 48, 56, 64\}$, the model slices the prefix $R_C = R_M[:C]$ and prepends it to the $N$ patch tokens. At each training step, a single budget $C$ is sampled with weights $(1, 1, 2, 2, 3, 3, 4, 4)$ and broadcast across all distributed ranks.

Because every budget activates a prefix of the same ordered bank, earlier cores participate in nearly all forward passes and are incentivized to capture the most broadly useful global and coarse-grained scene information—with the very first core $r_1$ serving directly as the global `[CLS]` token. Later cores activate only under larger budgets and naturally specialize in finer local parts and spatial boundaries. At inference time, a single checkpoint can smoothly trade accuracy for speed simply by varying $C$, incurring zero degradation at the full $C=64$ budget compared to fixed-budget training.

**2. Learned Dynamic Core Coordinates: giving abstract cores evolving spatial anchors for 2D RoPE**

Modern vision backbones such as DINOv3 rely on 2D axial rotary positional embeddings (2D RoPE) to maintain geometric consistency across resolutions, yet abstract core tokens have no fixed grid position—omitting spatial coordinates (as in Perceiver IO) weakens geometric awareness, while freezing static core coordinates restricts cores from tracking objects that appear at arbitrary locations. VECA assigns each core a continuous, image- and layer-dependent 2D coordinate initialized by farthest-point sampling over the normalized image plane $[-1, 1]^2$. At each layer $\ell > 0$, a lightweight linear head $f_\ell$ predicts a coordinate shift from each core's feature, scaled by a learned layer-wise scalar $\alpha_\ell$ and bounded via $\tanh$:

$$\rho_i^{\ell+1} = \rho_i^{\ell} + \alpha_{\ell} f_{\ell}(r_i^{\ell}), \qquad u_i^{\ell+1} = \tanh(\rho_i^{\ell+1})$$

These evolving core coordinates are concatenated with the fixed patch grid coordinates and fed into 2D axial RoPE to modulate queries and keys. Each core thus couples a semantic state with a movable spatial anchor that progressively locks onto distinct scene structures across depth; ablating these updates to fixed coordinates drops ADE20K by 0.89 mIoU and ImageNet-1K by 0.47%.

**3. Core-Periphery Block-Sparse Attention: preserving exact softmax and dense patch updates in linear time**

Latent-bottleneck models like Perceiver IO stop updating patch tokens through intermediate layers, which harms high-resolution dense prediction, while kernelized linear attention sacrifices exact softmax selectivity. VECA retains standard PyTorch scaled dot-product softmax attention and achieves linear scaling purely through block-sparse connectivity: active core tokens $R_C$ attend to the entire sequence $X = [R_C; Z]$ to form a fully connected clique that aggregates global context, whereas all $N$ patch tokens $Z$ attend exclusively to the active cores $R_C$, completely zeroing out the $N \times N$ patch-to-patch block:

$$R' = \mathrm{Attn}(R_C, X, X), \qquad Z' = \mathrm{Attn}(Z, R_C, R_C)$$

The updated streams are concatenated as $X' = [R'; Z']$ and passed through a shared SwiGLU FFN, continuously co-evolving cores and dense patches at every depth. This reduces attention interactions from $N^2$ to $2NC + C^2$—strictly linear in $N$ for fixed $C$—while maintaining a graph diameter of 2 so any patch can influence any other patch within two blocks. Unlike Set Transformer's layer-local inducing tokens, VECA's cores persist across all layers and share a single attention operator with patches, allowing structured object- and part-level semantic specialization to emerge without supervision.

### Loss & Training
To isolate the effect of the attention topology from training recipes, VECA and all controlled baselines are trained by distilling from a frozen scale-matched DINOv3 teacher (`facebook/*-pretrain-lvd1689m` across S / S+ / B / L) on unlabeled Objects365 images without class labels. For each sampled budget $C$, the objective aligns the first core token's global feature via cosine distance and all dense patch tokens via patch-wise cosine distance plus MSE ($\lambda_{\mathrm{dense}} = 1.0, \beta_{\mathrm{mse}} = 1.0$), leaving all remaining cores unconstrained by teacher targets:

$$\mathcal{L}(x, C) = \mathcal{L}_{\mathrm{global}}\!\left(y^{(C)}(x), y^{\star}(x)\right) + \lambda_{\mathrm{dense}}\mathcal{L}_{\mathrm{dense}}\!\left(Z^{(C)}(x), Z^{\star}(x)\right)$$

Training runs in two stages on 6 NVIDIA L40S GPUs in `bfloat16`: Stage 1 trains at $256 \times 256$ for 135 epochs (effective batch size 128, peak LR $4 \times 10^{-4}$), and Stage 2 finetunes across multi-resolution crops $\{256, 384, 512, 768\}$ for 50,000 steps (LR $8 \times 10^{-5}$). Optimization uses a dual-optimizer setup: NorMuon ($\mu = 0.95$, 5 Polar Express orthogonalization iterations, cautious weight decay) for most 2D linear weights, and AdamW for core tokens, core coordinates, coordinate-update heads, patch embeddings, biases, and normalization layers.

## Key Experimental Results

### Main Results
All downstream benchmarks freeze the visual backbone and train only a linear head (linear probing). ImageNet-1K is evaluated at $256 \times 256$ ($252 \times 252$ for patch-14), and segmentation (VOC, Context, ADE, Stuff) plus monocular depth (NYUv2, KITTI) at $512 \times 512$ ($518 \times 518$ for patch-14). Table 1 compares ~86M-parameter models trained under the identical DINOv3 distillation protocol:

| Method | Params (M) | IN1K Top-1 ↑ | VOC mIoU ↑ | Context mIoU ↑ | ADE mIoU ↑ | Stuff mIoU ↑ | NYUv2 RMSE ↓ | KITTI RMSE ↓ |
|--------|------------|--------------|------------|----------------|------------|--------------|--------------|--------------|
| DINOv3-B/16 (Teacher) | 85.6 | 83.56 | 87.50 | 57.74 | 51.35 | 48.41 | 0.3684 | 2.6915 |
| ViT-B/16 (Controlled Quadratic) | 85.7 | 82.30 | 87.60 | 58.01 | 50.94 | 48.49 | 0.3683 | 2.6121 |
| Set Transformer (64 inducing) | 85.7 | 80.15 | 85.87 | 56.07 | 48.34 | 46.28 | 0.3958 | 2.8072 |
| Perceiver IO (256 latents) | 86.1 | 79.49 | 79.05 | 51.18 | 42.50 | 41.23 | 0.4418 | 3.5240 |
| Efficient Attention | 85.7 | 81.24 | 86.40 | 56.85 | 49.47 | 47.13 | 0.3836 | 2.7087 |
| Flowformer | 85.7 | 81.11 | 86.69 | 56.60 | 50.01 | 46.94 | 0.3857 | 2.7355 |
| Hydra Attention | 85.7 | 79.12 | 83.59 | 53.46 | 43.60 | 43.20 | 0.4362 | 2.9828 |
| PolaFormer | 85.7 | 81.85 | 86.74 | 57.27 | 50.07 | 47.54 | 0.3792 | **2.6718** |
| Nyströmformer | 85.7 | 81.34 | 86.48 | 56.86 | 50.08 | 47.26 | 0.3843 | 2.7949 |
| **VECA-B/16 ($C=64$)** | 85.7 | **82.18** | **87.07** | **57.46** | **50.69** | **47.92** | **0.3705** | 2.7252 |

For high-resolution efficiency (Table S.14, single attention layer at $1024 \times 1024$ on an NVIDIA L40S 48GB GPU in `bfloat16`, batch size 8), VECA-S / B / L cut FLOPs by $5.36\times$, $3.34\times$, and $2.79\times$ relative to DINOv3, translating to measured latency speedups of $2.19\times$ (1.57ms to 0.72ms), $1.86\times$ (4.08ms to 2.20ms), and $1.80\times$ (6.07ms to 3.37ms). Scaling up to Large, VECA-L at $768 \times 768$ matches or slightly exceeds its DINOv3-L teacher on Context (60.23 vs. 59.70), ADE20K (55.54 vs. 55.52), and NYUv2 (0.3382 vs. 0.3445).

### Ablation Study
The table below consolidates the architectural and training ablations from Table 2 and Figure 5 (FLOPs measured for a full $256 \times 256$ forward pass):

| Config | IN1K Top-1 ↑ | ADE mIoU ↑ | NYUv2 RMSE ↓ | FLOPs (G) | Note |
|--------|--------------|------------|--------------|-----------|------|
| **VECA-B ($C=64$, nested elastic)** | **82.18** | **50.69** | **0.3705** | 28.01 | Full model; elasticity costs no full-budget accuracy |
| Fixed-budget training ($C=64$) | 82.14 | 50.66 | 0.3713 | 28.01 | Nested training matches or slightly beats fixed budget |
| Fixed core coordinates ($C=64$) | 81.71 | 49.80 | 0.3771 | 28.01 | Removing dynamic coordinate updates drops ADE by 0.89 |
| VECA-B ($C=8$) | 80.45 | 44.51 | 0.4330 | 22.65 | 1/8 core budget still retains 80.45% IN1K accuracy |
| VECA-CoreOnly ($C=256$) | 80.30 | 49.10 | 0.3857 | 27.13 | No intermediate patch updates; 256 cores lag full VECA |
| VECA-CoreOnly ($C=64$) | 71.08 | 40.49 | 0.4584 | 9.39 | Removing dense patch updates causes severe degradation |
| Perceiver IO (256 latents) | 79.49 | 42.50 | 0.4418 | 23.36 | Fixed latent bottleneck lags by 8.19 mIoU on ADE |

In cross-frame video object label propagation on DAVIS-2017 (Table 3, propagating first-frame masks using only compressed reference tokens), 64 VECA cores ($25.3\times$ token compression) achieve 49.6 $\mathcal{J}\&\mathcal{F}$, retaining 81.0% of the full 1,620-patch baseline (61.2) and outperforming equal-budget post-hoc K-means centroids (44.7, 73.0%) and uniform sampling (35.5, 58.0%), whereas 256-core VECA-CoreOnly collapses completely (1.3 $\mathcal{J}\&\mathcal{F}$).

### Key Findings
- **Persistent dense patch updates are the decisive factor**: Removing intermediate patch updates and core-patch interaction (VECA-CoreOnly) causes the largest drop across every task (-11.10% IN1K and -10.20 mIoU on ADE at $C=64$); even VECA-B with $C=8$ cores (80.45%) outperforms VECA-CoreOnly with $C=256$ cores (80.30%) on ImageNet-1K.
- **Advantages widen monotonically with resolution**: Scaling from $256 \times 256$ to $768 \times 768$ boosts VECA by +5.37 mIoU on ADE20K and lowers NYUv2 RMSE by 0.0216, leading all linear-complexity baselines at $768 \times 768$, whereas Perceiver IO degrades at higher resolution (VOC drops from 80.81 to 78.40).
- **Global recognition is far more budget-tolerant than dense prediction**: Halving VECA-B cores from $C=64$ to $C=32$ shifts ImageNet-1K by only 0.16 points, and at $512 \times 512$ on VOC, $C=8$ retains 95.7% of ViT-B/16 performance (83.84 vs. 87.60) using just 1.6% of the attention interactions; fine-grained tasks like ADE20K and NYUv2 benefit much more from larger core budgets.
- **Unsupervised semantic specialization emerges with depth**: On PartImageNet, value-weighted core-to-patch attention becomes progressively more semantic across layers—at $C=64$, many-to-one (M2O) IoU rises from 22.08 (L1) to 72.98 (L10), far outpacing one-to-one IoU (17.94 to 26.70), indicating that additional cores partition objects into finer semantic parts.

## Highlights & Insights
- **Turning a latent bottleneck into a communication hub**: Rather than compressing spatial tokens into a fixed latent array as Perceiver IO does, VECA preserves all dense patches and uses learned cores purely as a diameter-2 global switchboard, retaining exact softmax attention without sacrificing high-resolution spatial alignment.
- **Differentiable 2D coordinates bridge abstract tokens and RoPE**: Initializing core positions via farthest-point sampling and residually updating them from core features via $\tanh(\rho)$ allows grid-free latent tokens to participate natively in 2D axial RoPE—a clean trick transferable to video memory tokens, multi-view 3D transformers, and register-augmented ViTs.
- **Rigorous controlled evaluation and emergent-structure probing**: Training 8 competing architectures under the exact same DINOv3 teacher and multi-resolution recipe cleanly isolates the attention topology, while PartImageNet part-IoU and DAVIS cross-frame propagation prove that cores self-organize into reusable object representations rather than opaque scratchpads.

## Limitations & Future Work
- **Overhead at low resolutions**: At $256 \times 256$ ($N=256$), the extra $C=64$ core tokens make VECA slightly more expensive than standard attention due to projection and kernel overheads; FLOPs savings begin at $384 \times 384$, while wall-clock GPU latency wins appear only from $512 \times 512$ (Base/Large) or $768 \times 768$ (Small) onward.
- **Reliance on pretrained teacher distillation**: All main models are distilled from frozen DINOv3 teachers on Objects365; whether core-periphery attention converges to comparable representation quality when trained from scratch under supervised or native self-supervised objectives remains untested.
- **Frozen linear-probe scope and static images**: Evaluation is currently restricted to frozen-backbone linear probing on single images; end-to-end fine-tuning (e.g., object detection and instance segmentation) and extending shared elastic cores across video frames or multi-view 3D scenes are natural next steps.

## Related Work & Insights
- **vs Perceiver IO / Set Transformer**: Perceiver IO compresses inputs into a fixed latent array and decodes only at the end, causing high-resolution dense degradation, while Set Transformer resets its inducing tokens at each block. VECA keeps cores persistent across depth and co-updates all dense patches at every layer, combining linear scaling with strong dense fidelity.
- **vs PolaFormer / Efficient Attention / Nyströmformer**: These methods approximate softmax via kernel factorization or landmark pseudoinverses (with PolaFormer also adding a $5 \times 5$ depthwise convolution for locality), whereas VECA keeps exact softmax attention, beats them on 6 of 7 main benchmarks (and 6 of 8 extended classification benchmarks), and natively supports test-time elasticity.
- **vs MatFormer / MQT (Matryoshka Query Transformer)**: MatFormer slices network width for elastic inference and MQT applies elastic queries only as a single layer atop a frozen quadratic CLIP encoder; VECA embeds nested core prefixes directly inside the backbone attention to unify linear complexity and lossless elastic computation.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Combining core-periphery sparse attention, evolving 2D core coordinates, and nested prefix elasticity directly and elegantly challenges ViT's all-to-all assumption.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Rigorously controlled distillation comparisons across 8 baselines, 4 scales, 4 resolutions, hardware latency benchmarks, and emergent semantic transfer analyses.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, clear figures, and complete PyTorch pseudocode plus hyperparameter tables in the appendix make the paper straightforward to read and reproduce.
- Value: ⭐⭐⭐⭐☆ Offers a clean, practical architectural blueprint for high-resolution visual backbones and future cross-frame video or multi-view 3D global communication.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Does the VGGT Family Need All Its Layers?](does_the_vggt_family_need_all_its_layers.md)
- [\[ICLR 2027\] Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?](do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod.md)
- [\[ICLR 2027\] On State Reduction in Linear Attention](on_state_reduction_in_linear_attention.md)
- [\[ICLR 2027\] LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization](leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization.md)
- [\[NeurIPS 2025\] Uni-LoRA: One Vector is All You Need](../../NeurIPS2025/model_compression/uni-lora_one_vector_is_all_you_need.md)

</div>

<!-- RELATED:END -->
