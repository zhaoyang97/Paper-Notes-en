---
title: >-
  [Paper Note] Scalable Patch-Level Self-Supervised Learning
description: >-
  [ICLR 2027][Self-Supervised Learning][Patch-Level SSL] Derives JEM from a multi-view InfoMax variational bound, scaling pure latent-space patch-level SSL to 7B parameters and surpassing DINOv2 across segmentation benchmarks and DINOv3 on panoptic segmentation with 12x less data.
tags:
  - ICLR 2027
  - Self-Supervised Learning
  - Patch-Level SSL
  - Multi-View InfoMax
  - Dense Prediction
date: 2026-12-19
content_hash: 29d6737903700cad
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/self_supervised/scalable_patch-level_self-supervised_learning/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/self_supervised/scalable_patch-level_self-supervised_learning/) for clean math rendering, diagrams, and cross-venue search.

# Scalable Patch-Level Self-Supervised Learning

**Conference**: ICLR 2027  
**arXiv**: [2610.10013](https://arxiv.org/abs/2610.10013)  
**OpenReview**: [https://openreview.net/forum?id=BA5DBUsGbS](https://openreview.net/forum?id=BA5DBUsGbS)  
**Area**: Self-Supervised Learning  
**Keywords**: self-supervised learning, patch-level representation learning, multi-view InfoMax, vision foundation models, dense prediction  
**Web**: [https://en.papernotes.org/ICLR2027/self_supervised/scalable_patch-level_self-supervised_learning/](https://en.papernotes.org/ICLR2027/self_supervised/scalable_patch-level_self-supervised_learning/)  

## TL;DR
Grounded in the multi-view InfoMax principle, this paper introduces JEM, a purely patch-level student-teacher SSL algorithm combining cross-view KL alignment with explicit global and structural anti-collapse regularizers, scaling stably to 7B parameters and surpassing DINOv2 across segmentation benchmarks while outperforming DINOv3 on panoptic segmentation with 12x less data.

## Background & Motivation
Large-scale self-supervised learning (SSL) has become a primary path toward general-purpose visual encoders, with foundation models such as DINOv2 and DINOv3 rivaling or surpassing supervised pretraining across both global and dense benchmarks. Yet this empirical strength has come at the cost of accumulating ad hoc objectives and delicate stabilization mechanisms: DINOv2 combines a `[CLS]`-token DINO loss, a masked-patch iBOT loss, and a KoLeo regularizer alongside Sinkhorn-Knopp balancing, asymmetric teacher temperature schedules, and prototype-layer freezing, while DINOv3 adds late-stage Gram anchoring and high-resolution refinement to prevent dense patch maps from losing spatial locality over long training runs.

The underlying tension is that strong visual representations must simultaneously achieve cross-view semantic invariance, avoid global representation collapse, and preserve fine-grained spatial structure across patches—yet stitching together separate global and local heuristic objectives makes components interfere with one another and leaves open whether multi-objective complexity or a `[CLS]` token is truly necessary at billion-parameter scale. Returning to first principles, the multi-view assumption states that if each view is sufficient for downstream tasks, an ideal representation should capture the mutual information shared across views.

This paper operationalizes that information-theoretic principle through a variational lower bound on multi-view InfoMax, decomposing it directly into interpretable alignment and anti-collapse terms without any `[CLS]` token or heuristic balancing tricks. **Core idea: introduce JEM (Joint-Embedding Multi-view), a purely patch-level student-teacher SSL framework that unifies cropping and masking on a shared patch lattice and jointly optimizes multi-depth cross-view KL alignment, per-position mutual information regularization against global/positional collapse, and cross-layer pairwise similarity regularization against structural collapse, enabling stable scaling from 300M to 7B parameters.**

## Method

### Overall Architecture
JEM uses a Vision Transformer (ViT) backbone without a `[CLS]` token (augmented with four register tokens and Axial RoPE) in an asymmetric student-teacher setup where the teacher is an exponential moving average (EMA) of the student. Given an image, the pipeline first constructs partially overlapping, independently augmented, and masked student views aligned with an unmasked teacher view on a shared integer patch grid. Both encoders output discrete categorical distributions at multiple depths, and JEM minimizes an element-wise KL alignment loss $\mathcal{L}_{\text{align}}$ over all geometrically overlapping visible and masked patches, alongside a global anti-collapse regularizer $\mathcal{R}_{\text{global}}$ on student patch distributions and a structural regularizer $\mathcal{R}_{\text{struct}}$ matching early-to-middle teacher pairwise patch similarities from the final student layer.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input Image"] --> B["Unified Patch-Grid View Construction<br/>Overlapping Crops + Independent Augs + Masking"]
    B --> C["ViT Student Encoder<br/>No CLS + 4 Registers"]
    B --> D["EMA ViT Teacher Encoder<br/>Unmasked Target View"]
    C --> E["Multi-Depth Patch-Wise Alignment<br/>Layer-Matched KL on Overlapping Patches"]
    D --> E
    C --> F["Per-Patch Global Anti-Collapse<br/>Per-Position Marginal - Conditional Entropy"]
    C --> G["Cross-Layer Structural Anti-Collapse<br/>Nonlinear Projection to Teacher Similarities"]
    D --> G
    E --> H["Weighted Total Loss Updating Student"]
    F --> H
    G --> H
```

### Key Designs

**1. Unified Patch-Grid View Construction: Combining Cropping and Masking Without Interpolation**

Dense SSL methods have historically split into two camps: crop-based approaches that align partially overlapping views via RoIAlign or bilinear interpolation (which blurs dense targets), and masked modeling methods like MAE or I-JEPA that require fully coinciding student and teacher crops. Viewing cropping and masking as complementary levers for controlling shared view information, JEM extracts a super-crop resized to an integer multiple of the patch size and samples both the teacher view (scale $[0.32, 1.0]$) and overlapping student global/local views (at least 10% overlap) at integer patch offsets on the same lattice. Every overlapping student patch therefore maps one-to-one to a teacher patch without interpolation artifacts.

Unlike DINO, where the teacher shares the student's global augmentations, every student and teacher crop receives independent photometric distortions (color jitter, grayscale, Gaussian blur, solarization) to block low-level pixel shortcuts. In addition, 80% of student views are masked—65% via cyclically shifted multi-block masking on global crops and 50% via uniform random masking on local crops—subsuming standard masked prediction as a special case while injecting local-to-global scale invariance.

**2. Multi-Depth Patch-Wise Alignment: Variational InfoMax Alignment Over Visible and Masked Patches**

To replace DINOv2's separate `[CLS]` and masked-patch heads with a single unified objective, the authors lower-bound the mutual information $I(R; T)$ between the student representation and teacher discrete targets via Barber-Agakov: $I(R; T) \ge I(X_T; T) - \mathbb{E}[D_{\mathrm{KL}}(p(T \mid X_T) \| q(T \mid X_S))]$. JEM instantiates $T$ as a collection of $K=4096$-way categorical distributions indexed jointly by spatial patch and transformer depth (supervising layers $\{8, 16, 24\}$ for ViT-L and $\{10, 20, 30, 40\}$ for ViT-g/7B, each with a single head). Assuming conditional factorization across elements, cross-view alignment becomes an average KL divergence over all overlapping patch-layer indices $\mathcal{O}_S$:

$$\mathcal{L}_{\text{align}}(x_S, x_T) = \frac{1}{|\mathcal{O}_S|} \sum_{\ell \in \mathcal{O}_S} D_{\text{KL}}\!\left(p(T^{(m(\ell))} \mid x_T) \,\|\, q(T^{(\ell)} \mid x_S)\right)$$

Here $m(\ell)$ maps student element $\ell$ to its spatially corresponding teacher patch at the same depth. Crucially, unlike iBOT or CAPI which supervise only masked tokens, JEM applies $\mathcal{L}_{\text{align}}$ to both visible ($w_{\text{vis}}=0.2$) and masked ($w_{\text{msk}}=0.8$) overlapping patches; removing the visible-patch term causes ADE20k mIoU to drop by 20 points because unmasked tokens drift out of spatial alignment.

**3. Per-Patch Global Anti-Collapse: Explicit Mutual Information Maximization Replacing Heuristic Balancing**

Because the teacher is updated solely via EMA rather than gradient descent, the anti-collapse term $I(X_T; T)$ is not automatically maximized and representations collapse to trivial distributions without intervention. While the DINO family relies on centering, Sinkhorn-Knopp normalization, asymmetric teacher temperature sharpening, and prototype freezing to implicitly regulate entropy, JEM decomposes $I(X_T; T) = \sum_{\ell=1}^L I(X_T; T^{(\ell)}) - \mathrm{TC}(T)$ and explicitly maximizes the batch-estimated per-element mutual information on the student (which transfers to the teacher through EMA):

$$\hat{I}(\mathbf{x}; \mathbf{z}^{(\ell)}) = -\sum_{j=1}^{K}\bar{q}_j\log\bar{q}_j + \frac{1}{N}\sum_{i=1}^{N}\sum_{j=1}^{K}q_j(z_i^{(\ell)})\log q_j(z_i^{(\ell)})$$

Minimizing $\mathcal{R}_{\text{global}} = -\frac{1}{L}\sum_{\ell=1}^L \hat{I}(\mathbf{x}; \mathbf{z}^{(\ell)})$ simultaneously raises marginal entropy across the batch and sharpens individual predictions, allowing student and teacher to share a constant temperature of $0.1$ with no temperature schedule or prototype freezing. Computing marginal entropy independently at each patch grid index estimates $I(X_T; T \mid \text{Pos})$ rather than pooling across patches, directly preventing positional collapse where the model maximizes entropy merely by assigning fixed categories to spatial coordinates.

**4. Cross-Layer Structural Anti-Collapse: Preserving Spatial Geometry at Billion-Parameter Scale**

Maximizing per-patch mutual information alone leaves the total correlation redundancy $\mathrm{TC}(T)$ unconstrained: all patches within an image can still converge to the same image-level representation, maintaining high per-patch MI while destroying spatial diversity ("structural collapse"). This degradation accelerates sharply beyond 1B parameters during long training. Since estimating discrete total correlation directly is intractable, JEM uses the pairwise cosine similarity matrices of early-to-middle teacher layers ($\mathcal{K}=\{0, 8, 16\}$ for ViT-L; $\{0, 10, 20, 30\}$ for ViT-g/7B, after affine-free LayerNorm) as a proxy for input spatial structure, training a 3-layer MLP projection $g_k$ (output dimension 1024) on the final student representation $r$ to reconstruct those similarities:

$$\mathcal{R}_{\text{struct}}(x_S, x_T) = \frac{1}{|\mathcal{K}||\mathcal{O}_S|(|\mathcal{O}_S|-1)} \sum_{k \in \mathcal{K}} \sum_{i \in \mathcal{O}_S} \sum_{\substack{j \in \mathcal{O}_S \\ i \neq j}} \left(\cos(g_k(r^{(i)}), g_k(r^{(j)})) - \cos(h_k^{(m(i))}, h_k^{(m(j))})\right)^2$$

Unlike DINOv3's Gram anchoring—which freezes an earlier checkpoint after 1M steps to anchor final-layer similarities directly—JEM applies $\mathcal{R}_{\text{struct}}$ from iteration 0 across global/local crops and visible/masked patches. Matching similarities through a learned nonlinear head $g_k$ lets the final representation freely organize around high-level semantics while ensuring fine-grained spatial relationships remain recoverable.

### Loss & Training
The full training objective combines visible/masked alignment with the two regularizers:

$$\mathcal{L} = w_{\text{vis}}\mathcal{L}_{\text{align}}^{\text{vis}} + w_{\text{msk}}\mathcal{L}_{\text{align}}^{\text{msk}} + w_{\text{global}}\mathcal{R}_{\text{global}} + w_{\text{struct}}\mathcal{R}_{\text{struct}}$$

Loss coefficients are set to $w_{\text{vis}}=0.2$, $w_{\text{msk}}=0.8$, final-layer weight $1.0$, and intermediate-layer weights $0.25$ (ViT-L) or $0.166$ (ViT-g/7B). The global regularizer weight $w_{\text{global}}$ linearly decays from $1.0$ to $0.1$ over the first 12.5k steps, while $w_{\text{struct}}$ warms up linearly from $0$ to $0.05$ over 12.5k steps and then ramps linearly to $1.0$ over the remainder of training. Each image yields two view sets, each comprising one $256\times 256$ global student view, four $112\times 112$ local student views, and one $256\times 256$ teacher view (global/local weight ratio $0.2:0.8$). All backbones (ViT-L/16, ViT-g/16, ViT-7B/16) train with AdamW, BF16/FP32 mixed precision, and 50k warmup steps; on A140M (a 140M-image curated dataset reproducing the LVD-142M protocol), models train for 500k steps with global batch sizes of 2048, 3072, and 4096, using a constant learning rate and fixed EMA momentum $0.994$ for ViT-g and ViT-7B.

## Key Experimental Results

### Main Results
All backbones are evaluated frozen with lightweight probes: single-layer attention probe Top-1 accuracy on ImageNet-1k, linear probe mIoU on semantic segmentation, a lightweight two-head semantic + pairwise-affinity probe for instance (mAP) and panoptic (PQ) segmentation, and binned linear probe RMSE (lower is better) for monocular depth. `DINOv2*` denotes the authors' controlled DINOv2 reproduction trained with the exact same architecture, data, and step budget as JEM; `†` marks models trained or fine-tuned above 256 px.

| Model | Size | Dataset | Tokens (T) | IN1k (Acc) | ADE (mIoU) | VOC (mIoU) | City. (mIoU) | COCO (mAP) | ADE (PQ) | COCONut (PQ) | NYU (RMSE↓) | KITTI (RMSE↓) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE | ViT-L | IN-1k | 0.40 | 78.4 | 31.6 | 66.1 | 53.1 | 6.0 | 6.5 | 9.7 | 0.489 | 2.903 |
| CAPI | ViT-L | IN-1k | 2.10 | 82.9 | 31.9 | 66.0 | 50.6 | 10.7 | 12.7 | 14.7 | **0.361** | **2.604** |
| DINOv2* | ViT-L | IN-1k | 0.23 | **83.8** | 45.7 | 83.3 | 66.5 | 12.1 | 18.0 | 22.1 | 0.408 | 2.718 |
| **JEM** | **ViT-L** | **IN-1k** | **0.23** | 82.8 | **46.4** | **84.9** | **67.4** | **13.5** | **20.1** | **24.3** | 0.396 | 2.627 |
| I-JEPA | ViT-g | IN-22k | 0.12 | 78.8 | 34.2 | 73.6 | 52.4 | 6.3 | 7.4 | 10.0 | 0.471 | 2.994 |
| Franca | ViT-g | IN-22k | 1.74 | 86.0 | 45.9 | 81.9 | 67.0 | 11.9 | 13.9 | 16.4 | 0.355 | 2.505 |
| DINOv2* | ViT-g | IN-22k | 1.39 | **86.5** | 50.0 | 83.6 | 68.5 | 13.0 | 18.1 | 21.1 | **0.343** | 2.494 |
| **JEM** | **ViT-g** | **IN-22k** | **1.39** | 85.5 | **51.2** | **85.9** | **69.6** | **14.7** | **22.4** | **25.7** | 0.363 | **2.472** |
| DINOv2* | ViT-g | A140M | 1.39 | 86.9 | 50.5 | 83.6 | 69.4 | 12.7 | 18.7 | 21.4 | 0.339 | 2.455 |
| LingBot-Vision† | ViT-g | Unk.-163M | 1.86 | 86.5 | 53.6 | 85.9 | 74.1 | 15.2 | 22.2 | 25.0 | 0.287 | 2.127 |
| **JEM** | **ViT-g** | **A140M** | **1.39** | 85.6 | 52.3 | 86.1 | 71.2 | 14.7 | 22.9 | 26.1 | 0.329 | 2.324 |
| WebSSL | ViT-7B | MC-8B | 7.23 | 87.5 | 42.2 | 75.7 | 61.5 | 9.3 | 9.9 | 13.7 | 0.460 | 2.945 |
| DINOv2* | ViT-7B | A140M | 1.85 | 87.7 | 51.9 | 84.5 | 71.1 | 14.0 | 17.9 | 22.0 | 0.289 | 2.218 |
| DINOv3† | ViT-7B | LVD-1689M | 4.06 | **89.0** | **55.9** | 86.7 | **75.2** | **16.0** | 21.6 | 27.0 | **0.278** | 2.242 |
| **JEM** | **ViT-7B** | **A140M** | **1.85** | 86.9 | 54.4 | **87.1** | 73.6 | 15.6 | **23.9** | **27.3** | 0.297 | **2.125** |

### Ablation Study
All ablations train ViT-L on ImageNet-22k for 250k steps and report ImageNet-1k attention-probe accuracy alongside ADE20k linear-probe mIoU:

| Group | Config | IN1k (Acc) | ADE20k (mIoU) | Note |
|---|---|---|---|---|
| Baseline | Full JEM model | 82.8 | 48.1 | full model |
| View construction | w/o local crops | 81.2 | 46.2 | -1.6 IN1k / -1.9 ADE |
| View construction | w/o masking | 82.3 | 45.3 | strong dense features via cropping alone (-2.8 ADE) |
| View construction | w/o stud.-teach. shift | 82.8 | 46.6 | fully overlapping crops; -1.5 ADE |
| View construction | w/o independ. aug. | 74.8 | 31.4 | severe drop from pixel-level shortcutting |
| KL alignment | w/o multi-layer loss | 81.7 | 48.3 | -1.1 IN1k, +0.2 ADE |
| KL alignment | w/o visible-patch loss | 70.8 | 28.1 | -20.0 ADE; visible patches anchor spatial alignment |
| KL alignment | w/o masked-patch loss | 81.3 | 46.0 | modest drop without masked prediction |
| KL alignment | w/o EMA | 83.0 | 47.0 | trains stably without EMA (with retuned global reg.) |
| Objective | w/o $\mathcal{L}_{\text{align}}$ | 63.1 | 22.4 | alignment carries the core semantic signal |
| Objective | w/o $\mathcal{R}_{\text{global}}$ | 10.3 | 0.5 | catastrophic global representation collapse |
| Objective | w/o $\mathcal{R}_{\text{struct}}$ | 82.3 | 48.0 | minor at ViT-L, but -2.7 ADE on ViT-g at 500k steps |

### Key Findings
- **First purely patch-level latent SSL scaled stably to 7B, widening its dense advantage with size**: In controlled comparisons against DINOv2* across ViT-L, ViT-g, and ViT-7B, JEM outperforms DINOv2* on every segmentation benchmark, with gains expanding to +4.0 to +6.0 PQ on panoptic segmentation at 1B and 7B scales. At 7B, JEM surpasses DINOv3 on Pascal VOC (87.1 vs. 86.7), ADE20k Panoptic (23.9 vs. 21.6), COCONut Panoptic (27.3 vs. 27.0), and KITTI depth (2.125 vs. 2.242) despite training on 12x fewer images (A140M vs. LVD-1689M), fewer than half the tokens (1.85T vs. 4.06T), and zero refinement stages.
- **Structural regularization is decisive at billion-parameter scale**: While $\mathcal{R}_{\text{struct}}$ appears nearly neutral on ViT-L at 250k steps (+0.1 ADE mIoU), disabling it on ViT-g (A140M, 500k steps) triggers progressive spatial homogenization after 250k steps—measured by a steady drop in mean patch $\ell_2$ distance from the image average—and costs 2.7 mIoU on ADE20k.
- **Challenges conventional SSL assumptions**: Performance is remarkably insensitive to the weight of $\mathcal{R}_{\text{global}}$ as long as it is non-zero. Surprisingly, neither masking nor an EMA teacher is strictly indispensable (reaching 82.3/45.3 without masking and 83.0/47.0 without EMA after retuning $\mathcal{R}_{\text{global}}$), whereas independent photometric augmentations and visible-patch alignment are essential to prevent shortcutting and spatial drift.

## Highlights & Insights
- **First-principles unification of heuristic SSL recipes**: JEM maps DINO's empirical stabilization machinery (Sinkhorn-Knopp, centering, temperature schedules, prototype freezing, KoLeo) directly onto the alignment and anti-collapse terms of the multi-view InfoMax bound, replacing fragile heuristics with transparent, hyperparameter-robust regularizers.
- **Clean taxonomy of three patch-level collapse modes**: Moving from image-level to patch-level SSL exposes distinct failure modes—global distribution collapse, positional collapse (solved by per-position marginal entropy), and structural collapse (solved by projecting final features to match early/middle teacher similarities). This decomposition transfers naturally to video spacetime tokens, 3D point clouds, and multimodal token pretraining.
- **Integer patch-lattice alignment eliminates interpolation blur**: Sampling shifted global and local crops on a shared discrete patch grid unifies multi-crop and masked modeling while guaranteeing exact 1:1 patch correspondences, providing a simple, low-overhead recipe for dense pretraining.

## Limitations & Future Work
- **Slight gap on pure image-level classification**: Removing the `[CLS]` token and global objective leaves JEM 0.8–1.3 points behind controlled DINOv2* on ImageNet-1k attention probing (86.9 vs. 87.7 at 7B; 89.0 for DINOv3). Incorporating a `[CLS]` token as one additional target element within the same InfoMax bound, as noted in the appendix, is a natural next step to close this gap.
- **Unexplored high-resolution refinement and billion-image scaling**: JEM 7B is trained only at 256 px for 500k steps on A140M (140M images), leaving its ceiling under 10x larger web datasets, high-resolution adaptation (e.g., 512 px), and downstream object detection, video, or VLM vision-encoder evaluations open.
- **Quadratic pairwise cost in $\mathcal{R}_{\text{struct}}$**: Computing all-pairs cosine similarities across overlapping patches scales as $O(N^2)$ with token count; extending JEM to high-resolution pretraining will likely benefit from patch subsampling or linear-time structural proxies.

## Related Work & Insights
- **vs DINOv2 / DINOv3**: DINOv2 combines `[CLS]` DINO, masked-patch iBOT, and KoLeo with heuristic entropy balancing, and DINOv3 adds post-1M-step Gram anchoring and high-resolution refinement. JEM achieves stronger dense and panoptic features from scratch with a single patch-level InfoMax objective and end-to-end structural regularization, trailing slightly only on global classification.
- **vs I-JEPA / CAPI / V-JEPA 2.1**: I-JEPA and CAPI rely on fully overlapping masked latent prediction and have not been demonstrated at 7B scale; JEM unifies shifted cropping with masking, includes visible-patch alignment, and substantially outperforms both on segmentation. Unlike V-JEPA 2.1's multi-layer continuous regression from fused student layers, JEM aligns discrete distributions independently at each depth while using early-to-middle teacher similarities solely to regularize the final layer.
- **vs TWIST / SimDINO**: TWIST applies a similar alignment plus explicit marginal/conditional entropy objective at the image level, and SimDINO simplifies continuous DINO via coding-rate regularization. JEM extends explicit mutual information regularization to patch-level 7B pretraining and introduces per-position and structural regularizers tailored to dense failure modes.

## Rating
- Novelty: ⭐⭐⭐⭐⭐ Derives a complete, principled patch-level SSL algorithm from multi-view InfoMax and cleanly resolves positional and structural collapse modes.
- Experimental Thoroughness: ⭐⭐⭐⭐⭐ Comprehensive 300M/1B/7B scaling curves, 9 frozen-backbone benchmarks, controlled DINOv2 reproductions, and thorough ablations.
- Writing Quality: ⭐⭐⭐⭐⭐ Cohesive progression from information-theoretic derivation to practical implementation and clear, well-documented appendices.
- Value: ⭐⭐⭐⭐⭐ First demonstration that purely patch-level latent SSL scales stably to 7B and rivals top multi-objective foundation models, offering a simpler blueprint for dense visual pretraining.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[ICLR 2027\] Predictive Closure: A Set-Level Characterization of JEPA’s Feature Selection](predictive_closure_a_set-level_characterization_of_jepas_feature_selection.md)
- [\[NeurIPS 2025\] Self-Supervised Contrastive Learning is Approximately Supervised Contrastive Learning](../../NeurIPS2025/self_supervised/self-supervised_contrastive_learning_is_approximately_supervised_contrastive_lea.md)
- [\[ICLR 2026\] On the Alignment Between Supervised and Self-Supervised Contrastive Learning](../../ICLR2026/self_supervised/on_the_alignment_between_supervised_and_self-supervised_contrastive_learning.md)
- [\[ICLR 2027\] Rethinking Representation Geometry in Supervised Contrastive Learning under Long-Tailed Data](rethinking_representation_geometry_in_supervised_contrastive_learning_under_long.md)
- [\[ICML 2025\] ReSA: Clustering Properties of Self-Supervised Learning](../../ICML2025/self_supervised/clustering_properties_of_self-supervised_learning.md)

</div>

<!-- RELATED:END -->
