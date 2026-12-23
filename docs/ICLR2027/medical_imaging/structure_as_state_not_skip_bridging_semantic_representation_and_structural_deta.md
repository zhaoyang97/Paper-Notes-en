---
title: >-
  [Paper Note] Structure as State, Not Skip: Bridging Semantic Representation and Structural Detail for 3D Medical Image Segmentation
description: >-
  [ICLR 2027][Medical Imaging][3D Medical Image Segmentation] Flumina removes U-Net skip connections and maintains multi-scale structural features as persistent states inside a shared ViT backbone via identity residuals and asymmetric read-write gating, outperforming strong CNN and Transformer baselines across five 3D benchmarks.
tags:
  - ICLR 2027
  - Medical Imaging
  - 3D Medical Image Segmentation
  - Vision Transformer
  - Multi-Stream Network
date: 2026-12-19
content_hash: ff7310eed01a5bb8
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/medical_imaging/structure_as_state_not_skip_bridging_semantic_representation_and_structural_deta/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/medical_imaging/structure_as_state_not_skip_bridging_semantic_representation_and_structural_deta/) for clean math rendering, diagrams, and cross-venue search.

# Structure as State, Not Skip: Bridging Semantic Representation and Structural Detail for 3D Medical Image Segmentation

**Conference**: ICLR 2027  
**arXiv**: [2612.28922](https://arxiv.org/abs/2612.28922)  
**OpenReview**: [https://openreview.net/forum?id=U1IsCTzxjN](https://openreview.net/forum?id=U1IsCTzxjN)  
**Code**: [https://github.com/Hooorace-S/Flumina](https://github.com/Hooorace-S/Flumina)  
**Area**: Medical Imaging  
**Keywords**: 3D medical image segmentation, Vision Transformer, multi-stream network, persistent states, skip connections  
**Web**: [https://en.papernotes.org/ICLR2027/medical_imaging/structure_as_state_not_skip_bridging_semantic_representation_and_structural_deta/](https://en.papernotes.org/ICLR2027/medical_imaging/structure_as_state_not_skip_bridging_semantic_representation_and_structural_deta/)  

## TL;DR
Flumina eliminates encoder-decoder skip connections and instead maintains multi-scale structural features as persistent states inside a shared Vision Transformer backbone using identity residual paths and asymmetric read-write gates, outperforming strong CNN and Transformer baselines across five 3D medical image segmentation benchmarks.

## Background & Motivation
Volumetric 3D medical image segmentation demands two complementary ingredients: high-level semantic representations to recognize organs or lesions, and fine-grained spatial detail to delineate crisp anatomical boundaries. In the convolutional era, the U-shaped encoder-decoder architecture pioneered by U-Net and refined by nnU-Net aligned naturally with hierarchical local convolutions, using skip connections to route shallow high-resolution features directly to the decoder. When Vision Transformers (ViTs) and sequence models entered the field through hybrid designs such as TransUNet, SwinUNETR, UNETR, and SegMamba, most retained this U-shaped scaffold, yet their empirical gains over strong convolutional baselines remained modest.

The authors trace this stagnation to a representation-structure dilemma. When skip connections stay in place, the decoder can rely directly on shallow encoder maps, turning the Transformer blocks into minor refinement layers whose features barely evolve across depth. Removing skip connections altogether—as in recent Transformer-centric models such as Primus and Primus-V2—forces the ViT to learn representations, but deprives the network of an explicit carrier for multi-scale spatial detail, limiting performance across diverse segmentation regimes.

Crucially, this trade-off is not intrinsic to dense prediction; it arises from conflating a task requirement (preserving and forwarding structural information) with a historical U-Net mechanism (passing it through encoder-decoder skips). Separating the two opens a third architectural path. **Core idea: treat multi-scale structural features as persistent states inside a shared ViT backbone (structure as state, not skip), preserving each state across depth via identity residual mappings while letting asymmetric dynamic read-write gates mediate cross-scale representation learning through shared Transformer sublayers.**

## Method

### Overall Architecture
Flumina (Latin for "streams") removes all encoder-decoder bypasses and structures the network into three stages: multi-scale state initialization, shared ViT multi-stream interaction, and progressive state decoding. A lightweight four-stage iterative tokenizer extracts multi-scale 3D features and projects them onto a common stride-8 token grid to initialize four scale-specific states. Across the shared ViT backbone, every attention and feed-forward sublayer dynamically reads the four states into a single sequence, applies one shared transformation, and writes token-level updates back to each state while identity residual paths carry each state unmixed across depth. After the final block, independent transposed convolutions restore each state to its native resolution for coarse-to-fine decoding into voxel-wise logits.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["3D Medical Volume Input"] --> B["Multi-Scale State Initialization<br/>Lightweight CNN Tokenizer + Stride Projectors + RMSNorm"]
    B --> C["Asymmetric Read-Write & Shared ViT Interaction<br/>Feature-Wise Read -> Shared Attention / FFN -> Token-Wise Write"]
    C --> D["Identity Residual Mapping<br/>Unmixed Unit-Gain Paths Preserving 4 Persistent States"]
    D -->|Repeat across T ViT blocks| C
    D --> E["Multi-Scale State Decoding<br/>Transposed Convs + Coarse-to-Fine Fusion"]
    E --> F["Voxel-Wise Segmentation Mask"]
```

### Key Designs

**1. Multi-Scale State Initialization: Breaking Stream Symmetry and Balancing Feature Scales**

Prior multi-stream architectures such as Hyper-Connections (HC) and mHC initialize all $k$ streams by replicating the same feature tensor, creating an initial symmetry that invites stream collapse and offers no scale specialization for dense prediction. Flumina instead uses a lightweight four-stage residual CNN iterative tokenizer with narrow channel widths $(32, 64, 128, 256)$, each stage consisting of a single residual block of two $3\times3\times3$ convolutions with channel-wise LayerNorm and GELU. Keeping the tokenizer shallow and narrow intentionally shifts representation learning onto the ViT. Four single-convolution projectors with kernel sizes and strides $p_i = 8/2^{i-1}$ ($8, 4, 2, 1$) map all four resolutions onto the same $(D/8)\times(H/8)\times(W/8)$ grid. Using stride 8 instead of the conventional stride 16 preserves finer spatial detail and limits the initial receptive field so the Transformer performs more contextual modeling.

A subtle issue arises right after projection: although the tokenizer stages have comparable RMS magnitudes, single-convolution projectors with different strides produce states whose magnitudes differ drastically, with shallow high-stride states dominating. Without correction, updates from the Transformer become negligible relative to shallow states and stall their evolution across depth. Applying independent RMSNorm to each projected state before flattening and adding a shared learnable positional embedding equalizes state scales so all four streams participate effectively in read-write interaction.

**2. Asymmetric Read-Write & Shared ViT Interaction: Fine-Grained Cross-Scale Mixing at Single-Sequence Cost**

Concatenating $k=4$ states along the sequence axis would inflate self-attention cost by $k^2=16\times$. Instead, Flumina wraps every attention and FFN sublayer with its own asymmetric read-write gates. The read step normalizes each state independently, concatenates them along the channel axis, and passes them through a bias-free low-rank MLP (bottleneck width $C/8$) to predict feature-wise read gates $\bm{\alpha}_t^{(i)} \in (0, 1)$, averaging the gated states into a single length-$L$ sequence $\bm{y}_t$. Attention therefore operates strictly on $L$ tokens, preserving standard $\mathcal{O}(LC^2 + L^2C)$ complexity—for Flumina-B on a $128^3$ crop ($L=4096, C=480$), the two reads and two writes account for only $6.42\%$ and $0.21\%$ of block MACs.

The write step is deliberately coarser: it applies a joint RMSNorm over the concatenated states $\bm{Z}_{t-1}$ and a single linear projection to emit $k$ token-wise scalar write gates $\bm{\beta}_t^{(i)} \in (0, 2)$ shared across channels (modulated by a learnable scalar $\lambda_t$ and state-wise bias), scaling how strongly each shared sublayer output $f_t(\bm{y}_t)$ updates each state:

$$\bm{y}_t = \frac{1}{k}\sum_{i=1}^{k} \bm{\alpha}_t^{(i)} \odot \operatorname{RMSNorm}\!\left(\bm{X}_{t-1}^{(i)}\right), \qquad \bm{X}_t^{(i)} = \bm{X}_{t-1}^{(i)} + \bm{\beta}_t^{(i)} \odot f_t(\bm{y}_t)$$

Inside the shared backbone, each ViT block incorporates modern stabilization and 3D spatial modeling: 3D RoPE splits head dimensions equally across depth, height, and width axes for queries and keys; SwiGLU replaces the standard MLP; extra RMSNorm layers are placed both at each sublayer input and before its output projection; and channel-wise LayerScale plus stochastic depth stabilize training from scratch.

**3. Identity Residual Mapping: Decoupling State Preservation from Cross-State Interaction**

In the generalized multi-stream recurrence $\bm{X}_t = \bm{H}_t^{\mathrm{res}}\bm{X}_{t-1} + \bm{\Delta}_t$, unconstrained mixing matrices in HC risk unstable propagation across depth. Manifold-Constrained Hyper-Connections (mHC) enforce doubly stochastic $\bm{H}_t^{\mathrm{res}}$ so that the spectral norm stays bounded by 1, but Appendix C proves via the Dobrushin contraction coefficient that any uniformly positive doubly stochastic mixing (which Sinkhorn-Knopp normalization guarantees) exponentially shrinks the state diameter at rate $(1 - k\delta)^T$, pulling the carried component $\bm{P}_{T:1}\bm{X}_0$ toward the mean of the initial states and washing out scale-specific structure.

Flumina sets $\bm{H}_t^{\mathrm{res}} = \bm{I}_k$ at every depth, yielding $\bm{X}_T = \bm{X}_0 + \sum_{t=1}^T \bm{\Delta}_t$. This choice guarantees unit-gain stability, exactly preserves the initial state diameter ($\operatorname{diam}(\bm{P}_{T:1}\bm{X}_0) = \operatorname{diam}(\bm{X}_0)$), and eliminates Sinkhorn-Knopp overhead. Conceptually, it cleanly separates responsibilities: identity paths preserve scale-grounded structural detail, while the shared Transformer updates $\bm{\Delta}_t$ handle all cross-scale interaction.

**4. Multi-Scale State Decoding: Lightweight Skip-Free Reconstruction**

After the final ViT block, each state passes through RMSNorm, is reshaped into a 3D grid, and is upsampled back to its original tokenizer resolution and channel width $(32, 64, 128, 256)$ via an independent transposed convolution mirroring its projector. Starting from the coarsest scale, each decoder stage performs trilinear upsampling, aligns channels with a $1\times1\times1$ convolution, adds the next finer restored state, and refines the sum with a single $3\times3\times3$ convolution (followed by channel-wise LayerNorm and GELU), ending with a $1\times1\times1$ prediction head. Because no encoder skips enter the decoder, all structural and semantic cues must flow through the ViT states. For BF16 inference, the authors also implement a fused Triton upsampling kernel that retains FP32 interpolation arithmetic while storing directly in BF16, cutting peak GPU memory by $46.6\%\text{--}57.6\%$ and speeding up full-case inference by $1.10\times\text{--}1.23\times$.

### Loss & Training
All models are trained from scratch under direct supervision using a compound Dice plus weighted cross-entropy loss for 1,000 epochs (250 iterations/epoch, 250,000 total updates) with batch size 2, BF16 AMP, and PyTorch native SDPA. All four Flumina scales—S, B, M, and L (embedding dims 288/480/792/864, depths 8/12/12/16, 27.3M–213.5M parameters)—share identical optimization settings: AdamW (base LR $3\times10^{-4}$, weight decay $0.05$, $\beta_1=0.9, \beta_2=0.98$), 5% linear warmup (12,500 steps) from $10^{-5}$, cosine decay to $10^{-6}$, and global $\ell_2$ gradient clipping at 1. Inference uses sliding windows with 50% overlap and Gaussian weighting ($\sigma = \text{window}/8$) in FP32.

## Key Experimental Results

### Main Results
Evaluated across five public 3D benchmarks spanning CT and MRI as well as multi-organ and lesion tasks (AMOS-22, LiTS, KiTS-23, BraTS-25-GLI, and MAMA-MIA) over three random seeds against 12 baselines, Flumina consistently leads on region overlap (DSC %) and boundary accuracy (full IoU and HD95 tables appear in Appendix G):

| Model | Params (M) | MACs (T) | AMOS-CT | AMOS-MRI | LiTS | KiTS-23 | BraTS-25 | MAMA-MIA | 4-Tumor Mean |
|-------|------------|----------|---------|----------|------|---------|----------|----------|--------------|
| U-Net (3D) | 90.3 | 1.91 | 86.57 | 82.21 | 80.77 | 82.68 | 80.95 | 74.17 | 79.64 |
| SwinUNETR | 62.2 | 0.77 | 82.80 | 78.96 | 79.53 | 81.61 | 81.49 | 74.60 | 79.31 |
| MedNeXt | 10.5 | 0.17 | 87.29 | 82.46 | 83.88 | 84.14 | 81.67 | 76.24 | 81.48 |
| SegMamba-V2 | 138.8 | 1.87 | 87.09 | 82.71 | 80.37 | 82.74 | 80.70 | 74.84 | 79.66 |
| Primus-V2 | 149.6 | 1.15 | 87.58 | 83.48 | 84.17 | 84.88 | 80.96 | 75.58 | 81.40 |
| Flumina-S | 27.3 | 0.42 | 88.18 | 83.59 | 84.89 | 85.57 | 81.80 | 76.31 | 82.14 |
| Flumina-B | 66.1 | 0.69 | 88.55 | **84.56** | 85.69 | 85.82 | 82.05 | 76.45 | 82.50 |
| Flumina-M | 147.9 | 1.15 | 88.50 | 84.26 | 86.40 | 85.81 | 81.88 | 76.55 | 82.66 |
| Flumina-L | 213.5 | 1.56 | **88.66** | 83.65 | **86.62** | **86.25** | **82.12** | **76.83** | **82.95** |

Boundary accuracy improves even more clearly: mean HD95 across the four tumor benchmarks drops monotonically from Flumina-S to Flumina-L (28.59 → 27.18 → 24.77 → **22.78 mm**), far below the strongest baselines Primus-V2 (33.07 mm) and MedNeXt (36.64 mm). Against dataset-adaptive nnU-Net (Appendix G.4, six-split average), nnU-Net scores 81.49% DSC, whereas Flumina-S/B/M/L reach 83.39% / 83.85% / 83.90% / **84.02%**. All four Flumina variants achieve statistically significant improvements over every baseline on pooled DSC, IoU, and HD95 (two-sided Wilcoxon signed-rank test, $p < 0.05$).

### Ablation Study
Single-seed ablations across all five benchmarks (original Tables 4 and 5) isolate the architectural paradigm and each multi-state micro-design:

| Config | 5-Dataset Mean DSC (%) | Delta vs. Full | Note |
|--------|------------------------|----------------|------|
| Flumina (full model: Iter. Tok. + Multi-State, no skips) | **83.79** | 0.00 | Scale-grounded states + identity residual + dynamic read/write |
| Flumina with ViT blocks replaced by identity (Tr. → Id.) | 75.99 | -7.80 | Confirms the ViT performs essential representation learning |
| Semantic Encoder + Skips + ViT (single state, TransUNet-like) | 81.08 | -2.71 | Replacing ViT with identity rises to 81.33%, showing ViT bypass |
| Iter. Tok. + No Skips + Single State | 81.45 | -2.34 | Losing multi-state hurts all 5 benchmarks; adding skips drops further to 80.76% |
| Flumina + Encoder-Decoder Skips | 82.76 | -1.03 | Adding skips back degrades performance on every dataset |
| Replicated Initialization (mean copied to 4 streams) | 82.28 | -1.51 | Loses scale specificity; LiTS drops by -4.30 pp |
| Early-Fused Initialization (4 scales merged into 1 stream) | 81.49 | -2.30 | Premature fusion weakens structural preservation |
| Residual Mapping: Unconstrained HC / Doubly Stochastic mHC | 82.75 / 83.32 | -1.04 / -0.47 | Cross-state mixing erodes scale diversity; identity is best and cheapest |
| Without Projector RMSNorm | 82.82 | -0.97 | High-magnitude shallow states drown out ViT updates |
| Uniform Read / Shared Write (fixed to 1) | 82.89 / 83.21 | -0.90 / -0.58 | Feature-wise read gating contributes more than token-wise write gating |

### Key Findings
- **Skip connections actively sideline the Transformer**: In the semantic-encoder + skips variant, replacing all Transformer blocks with identity mappings actually increases average DSC from 81.08% to 81.33%. Even inside Flumina, reintroducing skips lowers DSC across all five benchmarks (-1.03 pp on average). Inference-time progressive block removal (Appendix I) corroborates this: skips slash the DSC drop upon removing all Transformer blocks from 46.81 pp down to 28.44 pp.
- **Scale-grounded persistent states and identity residuals are both critical**: Moving from a single skip-free state to four scale-grounded states adds +2.34 pp. Replacing scale-grounded initialization with replicated streams or early fusion costs 1.51 pp and 2.30 pp, while swapping identity residuals for HC or mHC costs 1.04 pp and 0.47 pp.
- **Global attention is fast in practice**: On an RTX 5090 (BF16) with SDPA, FlashAttention-4, or SageAttention2++ plus Triton fused upsampling, Flumina-S runs $1.70\times\text{--}1.92\times$ faster per case than U-Net and Flumina-B runs $1.30\times\text{--}1.42\times$ faster. Even 213.5M-parameter Flumina-L outperforms linear-time SegMamba-V2 in wall-clock speed across all five datasets.
- **Scaling exhibits diminishing returns beyond Flumina-B**: Scaling from S to B improves DSC on every benchmark, whereas scaling further to M and L yields strong gains on difficult tumor datasets (e.g., LiTS tumor DSC rises from 73.78% to 77.29%) but plateaus or slightly regresses on AMOS-MRI (where Flumina-B peaks at 84.56%).

## Highlights & Insights
- **Clean conceptual decoupling of U-Net's legacy**: Rather than engineering yet another attention-gated skip connection, the paper separates *preserving multi-scale structure* (a dense-prediction requirement) from *routing it through skips* (a U-Net convention), opening a clean skip-free paradigm for ViTs.
- **Principled simplicity over complex residual mixing**: While recent multi-stream work focuses on ever-richer residual matrices (HC, mHC), proving that doubly stochastic mixing contracts state diameter justifies fixing $\bm{H}_t^{\mathrm{res}} = \bm{I}_k$—delivering both higher accuracy and zero Sinkhorn-Knopp overhead.
- **Transferable "multi-state storage, single-sequence compute" pattern**: Folding $k$ persistent states into one length-$L$ sequence via feature-wise read gates avoids quadratic $k^2$ attention blowup. This pattern can transfer directly to 2D semantic segmentation, remote sensing, dense depth estimation, and long-horizon video modeling where fine spatial structure must persist across deep layers.
- **Concrete diagnosis of stride-induced scale mismatch**: Showing that different projector strides create severe RMS magnitude disparities that freeze shallow-state evolution—and fixing it with a single RMSNorm per projector (+0.97 pp)—is a practical insight for any multi-scale tokenizer.

## Limitations & Future Work
- **Non-monotonic scaling at larger model sizes**: The authors note that scaling from Flumina-B to M and L brings smaller and less uniform overlap gains, likely because recurring anatomical patterns and limited labeled 3D volumes saturate supervised capacity. Pairing Flumina with self-supervised pretraining or latent visual reasoning is a promising next step.
- **Evaluated solely under from-scratch supervised training**: All experiments train from random initialization on single-dataset splits; how the structure-as-state design behaves under large-scale 3D foundation-model pretraining, cross-center domain shift, or few-shot adaptation remains untested.
- **Quadratic attention scaling for very large fields of view**: While stride-8 tokenization on $128^3$ crops ($L=4096$) is highly efficient on modern GPUs, clinical workflows requiring much larger volumetric crops (e.g., $256^3$ yielding 32,768 tokens) would face substantial attention memory and compute pressure without sparse or windowed attention extensions.

## Related Work & Insights
- **vs U-Shaped Hybrids (TransUNet / SwinUNETR / UNETR / SegMamba)**: These models keep encoder-decoder skip pathways alongside sequence blocks, which lets the decoder bypass deep Transformer representations. Flumina replaces skips with backbone-internal persistent states, retaining sharp boundaries while making the ViT genuinely responsible for representation learning.
- **vs Skip-Free ViTs (Primus / Primus-V2)**: Primus removes skips to enforce Transformer usage, but its single-state bottleneck sacrifices fine multi-scale structure. Flumina adopts stride-8 tokenization and lightweight decoding while adding four scale-grounded persistent states—at identical compute (Flumina-M vs. Primus-V2, both 1.15T MACs), Flumina gains +1.26 pp mean DSC across the four tumor benchmarks and cuts HD95 from 33.07 mm to 24.77 mm.
- **vs General Multi-Stream Networks (Hyper-Connections / mHC)**: HC and mHC replicate a single initial feature across streams and mix them with learnable or doubly stochastic residual matrices to widen residual capacity. Flumina initializes streams from distinct spatial scales and locks the residual matrix to the identity to prevent contraction from erasing structural diversity.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Sharp reframing of the representation-structure dilemma into "structure as state, not skip," backed by a clean theoretical proof for identity residuals.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Five multi-modal 3D benchmarks, 12 baselines plus nnU-Net, 3-seed statistical testing, deep ablations, and real GPU latency benchmarks.
- Writing Quality: ⭐⭐⭐⭐⭐ Crisp motivation, cohesive representation visualizations, and well-matched theoretical and empirical analyses.
- Value: ⭐⭐⭐⭐⭐ Provides a simple, fast, and reusable architectural blueprint for replacing U-Net skip connections in dense-prediction Transformers.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[CVPR 2026\] GeoSemba: Reconstructing State Space Model for Cross Paradigm Representation in Medical Image Segmentation](../../CVPR2026/medical_imaging/geosemba_reconstructing_state_space_model_for_cross_paradigm_representation_in_m.md)
- [\[CVPR 2026\] VoxTell: Free-Text Promptable Universal 3D Medical Image Segmentation](../../CVPR2026/medical_imaging/voxtell_free-text_promptable_universal_3d_medical_image_segmentation.md)
- [\[ICML 2026\] Are We Overconfident in Models and Results for Semi-Supervised 3D Medical Image Segmentation?](../../ICML2026/medical_imaging/are_we_overconfident_in_models_and_results_for_semi-supervised_3d_medical_image_.md)
- [\[CVPR 2026\] AD-GBC: Anisotropic Granular-Ball Skip-Connection Refiner for UNet-Based Medical Image Segmentation](../../CVPR2026/medical_imaging/ad-gbc_anisotropic_granular-ball_skip-connection_refiner_for_unet-based_medical_image_seg.md)
- [\[NeurIPS 2025\] Mamba Goes HoME: Hierarchical Soft Mixture-of-Experts for 3D Medical Image Segmentation](../../NeurIPS2025/medical_imaging/mamba_goes_home_hierarchical_soft_mixture-of-experts_for_3d_medical_image_segmen.md)

</div>

<!-- RELATED:END -->
