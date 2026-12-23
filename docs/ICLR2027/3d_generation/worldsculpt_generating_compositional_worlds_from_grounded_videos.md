---
title: >-
  [Paper Note] WorldSculpt: Generating Compositional Worlds from Grounded Videos
description: >-
  [ICLR 2027][3D Generation & Editing][Compositional 3D Scene Generation] WorldSculpt equips the single-object 3D generative prior Pixal3D with a multi-view voxel conditioning pathway, enabling zero-shot compositional mesh generation for densely cluttered scenes of hundreds of objects and raising UE-MeshyScene F-Score from 0.813 to 0.951.
tags:
  - ICLR 2027
  - 3D Generation & Editing
  - Compositional 3D Scene Generation
  - Multi-View Conditioning
  - 3D Generative Prior
date: 2026-12-19
content_hash: 6b3459b9bd181506
lang: en
---

[![Read Online](https://img.shields.io/badge/Read%20Online-en.papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://en.papernotes.org/ICLR2027/3d_generation/worldsculpt_generating_compositional_worlds_from_grounded_videos/)  
📖 Read on [en.papernotes.org](https://en.papernotes.org/ICLR2027/3d_generation/worldsculpt_generating_compositional_worlds_from_grounded_videos/) for clean math rendering, diagrams, and cross-venue search.

# WorldSculpt: Generating Compositional Worlds from Grounded Videos

**Conference**: ICLR 2027  
**arXiv**: [2609.05416](https://arxiv.org/abs/2609.05416)  
**OpenReview**: [https://openreview.net/forum?id=OU5l8NvsOq](https://openreview.net/forum?id=OU5l8NvsOq)  
**Code**: [https://github.com/AlayaLab/WorldSculpt](https://github.com/AlayaLab/WorldSculpt)  
**Area**: 3D Generation & Editing  
**Keywords**: Compositional 3D Scene Generation, Multi-View Conditioning, Single-Object 3D Generative Prior, Amodal Completion, 3DGS-to-Mesh Conversion  
**Web**: [https://en.papernotes.org/ICLR2027/3d_generation/worldsculpt_generating_compositional_worlds_from_grounded_videos/](https://en.papernotes.org/ICLR2027/3d_generation/worldsculpt_generating_compositional_worlds_from_grounded_videos/)  

## TL;DR
WorldSculpt augments the single-image, single-object native-3D prior Pixal3D with a multi-view conditioning pathway finetuned purely on canonical single objects, generalizing zero-shot to cluttered scenes of hundreds of occluded objects as individually addressable world-frame meshes and improving UE-MeshyScene F-Score from 0.813 (ShapeR) to 0.951.

## Background & Motivation
Recent generative world models such as Marble and HY-World 2.0 synthesize persistent, explorable 3D environments from a single image or short prompt, yet they output a monolithic representation—typically a fused mesh or a 3D Gaussian Splatting (3DGS) field—where individual assets like chairs or vases cannot be selected, moved, or re-simulated independently. Downstream applications in gaming, AR/VR, physics simulation, and robotics cannot consume an undifferentiated soup of surface geometry; they require a compositional scene of separate object meshes situated in a shared world frame.

Recovering such compositional representations from multi-view videos of densely cluttered scenes poses a sharp tension. Geometry-centric reconstruction systems (DUSt3R, VGGT, Depth Anything 3) accurately recover visible surfaces but fuse the scene into one representation and leave holes in occluded regions. Conversely, native-3D generative priors (TRELLIS, Hunyuan3D, Pixal3D) excel at completing whole objects, yet they expect a single pose-free, unoccluded image and cannot natively condition on posed multi-view evidence in a known scene coordinate frame. Recent compositional scene generators (MIDI, PartCrafter, SceneGen, SceneMaker) attempt joint layout and multi-object synthesis, but in practice remain confined to simple single-image layouts such as sparse tabletops or clean room arrangements rather than scenes with hundreds of mutually occluding objects.

WorldSculpt bypasses expensive scene-level joint training by decoupling scene localization from per-object generative completion. Since upstream perception modules can already supply camera poses, per-view instance masks, and coarse 3D bounding boxes, each object can be mapped into a normalized canonical volume where multi-view visual evidence is aligned and injected into a frozen object prior. **Core idea: construct an anchor-aligned canonical cube for each object, lift multi-view DINOv3 features into its voxel grid via crop-aware projection and fuse them with a permutation-invariant IBR-style aggregator, then condition a frozen Pixal3D prior through zero-initialized injection layers, LoRA adapters, and a degradation curriculum so that single-object training generalizes directly to cluttered scenes with hundreds of objects.**

## Method

### Overall Architecture
Given a set of posed RGB images with known camera intrinsics and camera-to-world extrinsics, along with per-view 2D instance masks and a coarse world-space 3D bounding box for each object, WorldSculpt outputs a collection of independently addressable world-space meshes $\mathcal{M}^{\mathrm{w}} = \{\mathcal{M}_k^{\mathrm{w}}\}_{k=1}^{K}$. At inference time, each object is processed independently without cross-object fusion or joint shape optimization, passing through canonicalization, multi-view feature lifting and aggregation, two-stage native-3D geometry generation, and canonical-to-world placement.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["Input: Posed Multi-View RGB<br/>Instance Masks + Coarse 3D Boxes"] --> B["Anchor-Aligned Object Canonicalization<br/>Canonical Cube + Crop-Aware Projection"]
    B --> C["Multi-View Feature Lifting & IBR Aggregation<br/>DINOv3 Voxel Sampling + Permutation-Invariant Fusion"]
    C --> D["Zero-Initialized Injection & LoRA Adaptation<br/>Anchor Global Tokens + 3D Grid Driving Pixal3D"]
    D --> E["Canonical-to-World Placement<br/>Individual Object Meshes in Shared World Frame"]
```

### Key Designs

**1. Anchor-Aligned Object Canonicalization: mapping arbitrary coarse boxes into the prior's cubic frame**

Upstream 3D localization boxes typically have unequal side lengths, arbitrary orientations that mismatch the camera-relative canonical convention expected by a pretrained object prior, and tight boundaries that can clip object silhouettes. For each object, WorldSculpt selects an anchor view from its visible frames (the most completely observed view at inference time, or a random view during training) to induce a canonical rotation $R_k \in \mathrm{SO}(3)$ such that the anchor observes the object from the canonical front direction. Centered at the coarse box center $c_k$ with initial isotropic scale $s_k$ equal to the box's largest side length, the normalized cube $[-1/2, 1/2]^3$ is mapped to the world frame by a similarity transform $T_k^{\mathrm{ow}}$. If the projected cube fails to cover the object masks across all selected views, $s_k$ is expanded while holding $c_k$ and $R_k$ fixed so object proportions stay intact without clipping.

The canonical cube is projected into each selected view to crop the image, mask out the background with the instance mask, and resize to the generator's input resolution. Because cropping and resizing alter pixel coordinates, WorldSculpt computes the image-to-crop affine transform $A_{kn}$ and updates the intrinsics to $\bar{K}_{kn} = A_{kn} K_n$, yielding the exact crop-aware projection of any canonical voxel $x$:

$$\pi_{kn}(x) = \Pi\left(\bar{K}_{kn}\begin{bmatrix}I_3 & 0\end{bmatrix}(T_n^{\mathrm{cw}})^{-1} T_k^{\mathrm{ow}} \tilde{x}\right)$$

This projection explicitly accounts for world position, orientation, scale, and off-center placement without assuming the object is centered in any input frame, ensuring exact 3D alignment across views.

**2. Multi-View Feature Lifting & IBR Aggregation: fusing variable, unordered 2D views into one 3D condition**

The original Pixal3D prior only attends to a single pose-free image and therefore cannot resolve heavy occlusion or shape ambiguity using complementary viewpoints. WorldSculpt independently encodes each cropped canonical observation with DINOv3 into a dense 2D feature map, then samples each view's feature map at the projected location $\pi_{kn}(x)$ for every canonical voxel $x$. Lifting features into the shared canonical grid brings observations of the same 3D point into direct spatial correspondence before fusion.

Because objects in cluttered scenes appear in varying numbers of views with uneven visibility and occlusion quality, WorldSculpt aggregates the lifted features using a permutation-invariant IBRNet-style module. At each voxel, it computes the cross-view mean $\mu(x)$ and variance $\sigma^2(x)$, concatenates each view's feature with $(\mu(x), \sigma^2(x))$, and feeds the result into two lightweight MLPs to predict a refined residual feature $g_n'(x)$ and an aggregation logit $w_n(x)$:

$$g_{\mathrm{out}}(x) = \mu(x) + \sum_{n \in \mathcal{J}_k} \alpha_n(x) g_n'(x), \qquad \alpha_n(x) = \frac{\exp(w_n(x))}{\sum_{m \in \mathcal{J}_k} \exp(w_m(x))}$$

The final layer of the residual MLP is zero-initialized, so aggregation begins as an exact arithmetic mean across views and gradually learns view-dependent weighting that emphasizes clear observations while suppressing occluded or degraded ones.

**3. Zero-Initialized Injection & LoRA Adaptation: grounding a frozen 3D prior without harming completion**

Pixal3D builds on the TRELLIS.2 structured-latent backbone and synthesizes geometry in two flow-matching stages: a sparse-structure stage predicting coarse occupancy on a $64^3$ grid, and a shape stage generating high-resolution sparse structured latents decoded into a mesh. To preserve Pixal3D's strong amodal completion ability, WorldSculpt keeps all pretrained generator weights frozen and feeds global image tokens extracted solely from the anchor view into the original cross-attention interface. In parallel, the aggregated 3D feature grid $G_k$ is aligned with the 3D token coordinates at every transformer block, projected via zero-initialized linear layers, and added residually to the block features.

Only the multi-view aggregator, the zero-initialized injection projections, and LoRA adapters ($r=32, \alpha=32$) on the DiT attention and per-block projection layers are trained. Zero initialization ensures training starts from the exact behavior of the pretrained prior, allowing the denoiser to smoothly learn to ground visible regions in multi-view evidence while relying on the generative prior to hallucinate unobserved geometry.

**4. Conditioning-View Augmentation Curriculum: bridging clean single-object training to cluttered scenes**

Clean single-object synthetic renders differ drastically from crops extracted in real cluttered scenes, where objects suffer severe occlusion, pose jitter, noisy segmentation masks, and low pixel resolution. Training only on clean views would leave the multi-view pathway brittle at deployment.

WorldSculpt introduces an input-only augmentation curriculum that leaves ground-truth 3D targets untouched while independently sampling four degradations: random 2D occlusion masks or 3D-consistent occluders placed between the camera and object (creating view-coherent occlusion), pose perturbations on non-anchor views, segmentation boundary errors, and image downsampling to mimic distant small objects. Degradation strength ramps linearly from zero to full intensity over the first 3k iterations, letting the model learn clean multi-view alignment before adapting to severe clutter.

### Loss & Training
The sparse-structure and shape stages are initialized from official Pixal3D checkpoints and finetuned independently on the TexVerse single-object dataset against ground-truth anchor-aligned canonical latents. Conditioning images are resized to 512px (batch size 48) for the sparse-structure stage and 1024px (batch size 12, with gradient checkpointing on half of the blocks and a 32,768-token cap per view) for the shape stage. Each training step samples 1–20 views with a random anchor and trains for 15k iterations in bf16 using AdamW (learning rate $10^{-4}$, betas $(0.9, 0.95)$, zero weight decay, EMA 0.9999). Texture and PBR material generation are left for future work.

## Key Experimental Results

### Main Results
WorldSculpt is evaluated across three escalating regimes: canonical-space single-object stress tests on 500 Toys4k objects under varying view counts and occlusion fractions, controlled multi-object scenes on real-world HouseCat6D and synthetic Toys4k-Scene, and the newly introduced UE-MeshyScene benchmark (6 photorealistic Unreal Engine 5.8 scenes totaling 2,299 objects and 5,964 views, with 93–701 objects per scene). All scene-level benchmarks are evaluated directly in the shared world frame **without** per-object ICP alignment, jointly testing geometry quality and 3D placement.

**Multi-Object and Large-Scale Cluttered Scene Generation (World Frame, No ICP)**

| Dataset | Method | CD-$\ell_2$ ($\times 10^{-3}$, $\downarrow$) | CD-$\ell_1$ ($\times 10^{-2}$, $\downarrow$) | EMD ($\times 10^{-2}$, $\downarrow$) | F-Score ($\uparrow$) |
|---------|--------|---------------------------------------------|---------------------------------------------|--------------------------------------|----------------------|
| HouseCat6D (Real) | SAM3D | 17.7 | 11.45 | 12.1 | 0.630 |
| HouseCat6D (Real) | SceneGen | 31.4 | 13.08 | 15.9 | 0.626 |
| HouseCat6D (Real) | SceneMaker | 16.3 | 12.98 | 12.3 | 0.519 |
| HouseCat6D (Real) | RecGen | 7.22 | 6.98 | 8.6 | 0.805 |
| HouseCat6D (Real) | ShapeR | 1.26 | 1.88 | 4.8 | 0.973 |
| HouseCat6D (Real) | **WorldSculpt (Ours)** | **0.28** | **1.53** | **3.4** | **0.995** |
| Toys4k-Scene (Synth) | SAM3D | 52.7 | 17.45 | 17.5 | 0.457 |
| Toys4k-Scene (Synth) | SceneGen | 25.3 | 11.79 | 15.6 | 0.664 |
| Toys4k-Scene (Synth) | SceneMaker | 26.8 | 16.85 | 17.3 | 0.422 |
| Toys4k-Scene (Synth) | RecGen | 13.2 | 9.74 | 11.0 | 0.676 |
| Toys4k-Scene (Synth) | ShapeR | 8.38 | 7.81 | 9.4 | 0.746 |
| Toys4k-Scene (Synth) | **WorldSculpt (Ours)** | **0.61** | **1.78** | **3.7** | **0.981** |
| UE-MeshyScene (6 scenes) | ShapeR | 7.42 (med. 2.47) | 6.37 (med. 5.07) | 8.8 | 0.813 |
| UE-MeshyScene (6 scenes) | **WorldSculpt (Ours)** | **2.48 (med. 0.25)** | **2.66 (med. 1.69)** | **5.0** | **0.951** |

**Toys4k Canonical-Space Occlusion Stress Test (Selected View Counts & Occlusion Levels)**

| Method | #Views | 0% Occl. CD-$\ell_2$ / F@.05 | 50% Occl. CD-$\ell_2$ / F@.05 | 75% Occl. CD-$\ell_2$ / F@.05 |
|--------|--------|------------------------------|-------------------------------|-------------------------------|
| TRELLIS.2 | 1 | 7.55 / 0.839 | 27.09 / 0.587 | 56.71 / 0.367 |
| Pixal3D | 1 | **2.17** / **0.934** | 22.81 / 0.651 | 63.95 / 0.401 |
| TRELLIS | 16 | 9.46 / 0.835 | 18.51 / 0.687 | 34.39 / 0.484 |
| **WorldSculpt (Ours)** | 1 | 2.59 / 0.932 | 8.90 / 0.818 | 25.45 / 0.631 |
| **WorldSculpt (Ours)** | 4 | 1.35 / 0.964 | 2.56 / 0.925 | 5.67 / 0.849 |
| **WorldSculpt (Ours)** | 16 | **1.19** / **0.967** | **1.44** / **0.955** | **2.25** / **0.929** |

### Ablation Study
Comparing the learned IBR aggregator against simple arithmetic mean fusion (Avg) end-to-end across three progressively harder scene benchmarks (world frame, no ICP):

| Fusion | HouseCat6D CD-$\ell_2$ / F-Score | Toys4k-Scene CD-$\ell_2$ / F-Score | UE-MeshyScene CD-$\ell_2$ / F-Score | Note |
|--------|----------------------------------|------------------------------------|-------------------------------------|------|
| Mean (Avg) | **0.27** / **0.996** | 0.65 / 0.981 | 2.83 / 0.944 | Comparable on sparse scenes, degraded by occluded views in clutter |
| **IBR (Ours)** | 0.28 / 0.995 | **0.61** / **0.981** | **2.48** / **0.951** | Cuts UE-MeshyScene CD-$\ell_2$ by 12%, largest gain under heavy occlusion |

### Key Findings
- **Margins widen as clutter and occlusion intensify**: On sparse real tabletop scenes (HouseCat6D), WorldSculpt improves F-Score over ShapeR from 0.973 to 0.995; on heavily occluded Toys4k-Scene, F-Score jumps from 0.746 to 0.981 (over 13x lower CD-$\ell_2$); on UE-MeshyScene with hundreds of objects, median CD-$\ell_2$ drops nearly 10x from 2.47 to 0.25, confirming broad gains across typical objects rather than outliers.
- **Multi-view grounding plus curriculum augmentation strongly resists occlusion**: On Toys4k with 16 views, F@.05 dips only marginally from 0.967 (0% occlusion) to 0.955 (50% occlusion) and stays at 0.929 even under 75% occlusion, whereas single-view Pixal3D collapses to 0.401 and 16-view TRELLIS reaches only 0.484. Even with a single view, WorldSculpt far outperforms vanilla Pixal3D at 50%/75% occlusion (0.818/0.631 vs. 0.651/0.401), directly reflecting the impact of the degradation curriculum.
- **Learned view weighting pays off under heterogeneous visibility**: IBR fusion matches simple averaging on clean or sparse inputs (HouseCat6D and 1-view Toys4k) but pulls ahead as occlusion grows—reducing 2-view 75%-occlusion CD-$\ell_2$ on Toys4k from 12.91 to 10.03 and cutting UE-MeshyScene CD-$\ell_2$ by 12%.
- **Zero-shot conversion of generated 3DGS worlds into compositional meshes**: By rendering virtual posed RGB and metric depth trajectories from a Marble 3DGS scene, tracking instance masks with SAM3 (merging split tracklets via 2D IoU and 3D box overlap), and clustering back-projected point clouds with DBSCAN for coarse 3D boxes, WorldSculpt converts monolithic 3DGS worlds into editable per-object meshes without retraining.

## Highlights & Insights
- **Decoupling scene layout from object-level multi-view completion scales cleanly to hundreds of objects**: Instead of training a massive scene-level generator on scarce compositional 3D scene datasets, WorldSculpt delegates placement to upstream 3D localization and similarity transforms while focusing generative capacity on canonical single-object completion, yielding linear scaling with object count and zero scene-level training.
- **Anchor alignment, crop-aware projection, and dual zero-initialization form a portable recipe**: Keeping anchor global tokens in Pixal3D's native interface while injecting voxel-aligned multi-view features through zero-initialized projections and IBR residuals preserves the pretrained manifold from step zero. The same recipe transfers cleanly to other structured-latent 3D priors (e.g., TRELLIS.2, Hunyuan3D) and to their texture/PBR material stages.
- **UE-MeshyScene fills a major evaluation gap for compositional 3D generation**: Unlike sparse real tabletop benchmarks (HouseCat6D) or fused-mesh scan datasets (ScanNet), UE-MeshyScene supplies 6 photorealistic environments (93–701 objects each) with exact per-object meshes, poses, masks, 3D boxes, and metric depth for rigorous world-frame benchmarking.

## Limitations & Future Work
- **Dependence on upstream perception**: Although the augmentation curriculum tolerates moderate pose, mask, and box noise, severe localization failures, missed/corrupted masks, or unmodeled imaging degradations (low light, motion blur) still harm output geometry. Joint detection, localization, and generation is a natural next step.
- **Geometry-only output and static-scene assumption**: The current system adapts only the two geometry stages of Pixal3D without generating textures or PBR materials, and treats every object as rigid and static across views. Extending the same multi-view conditioning pathway to material stages and incorporating optical flow or articulated models (skeletons, SMPL-X) would address appearance and dynamic scenes.
- **No cross-object physical contact or collision constraints**: Generating each object independently and placing it via $T_k^{\mathrm{ow}}$ avoids scene-level optimization overhead, but can allow minor interpenetration or floating in tightly stacked arrangements. In addition, the paper does not ablate the four augmentation degradations individually, leaving their relative contributions unquantified.

## Related Work & Insights
- **vs Single-Image Compositional Scene Generators (MIDI / SceneGen / SceneMaker / SAM3D)**: These methods jointly predict layout and multiple object shapes from a single image, which works on sparse tabletops or clean indoor views but degrades severely under heavy multi-object occlusion; WorldSculpt leverages multi-view grounded observations and decoupled object priors to reach 0.981 F-Score on Toys4k-Scene (vs. 0.664 for SceneGen and 0.457 for SAM3D).
- **vs Multi-View Object / Scene Generators (ShapeR / Multi-View TRELLIS)**: ShapeR also aggregates multi-view observations for compositional scenes, but tends to produce over-smoothed or misplaced meshes in dense clutter; WorldSculpt outperforms ShapeR across all three scene benchmarks (0.951 vs. 0.813 F-Score on UE-MeshyScene) without requiring depth maps, even though depth-requiring baselines receive ground-truth depth in evaluation.
- **vs Monolithic World Models (Marble / HY-World 2.0)**: Rather than competing with 3DGS world generators, WorldSculpt acts as a complementary downstream assetization engine that turns non-editable 3DGS worlds into independently manipulable object meshes ready for simulation and authoring.

## Rating
- Novelty: ⭐⭐⭐⭐☆ Clean, effective paradigm for scaling compositional 3D generation to hundreds of objects via single-object multi-view adaptation, though individual building blocks (IBR aggregation, LoRA, zero-init injection) are well established.
- Experimental Thoroughness: ⭐⭐⭐⭐☆ Strong progression across single-object stress tests, real and synthetic multi-object scenes, a new 2,299-object benchmark, and 3DGS-to-mesh conversion, though ablations cover only the fusion module rather than individual augmentation components.
- Writing Quality: ⭐⭐⭐⭐⭐ Clear problem framing, transparent coordinate and projection math, well-defined world-frame evaluation protocol, and candid limitations.
- Value: ⭐⭐⭐⭐⭐ Bridges posed video and monolithic 3DGS world models to editable compositional mesh assets with zero scene-level training, plus a valuable new benchmark.

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## Related Papers

- [\[NeurIPS 2026\] MoCA: Mixture-of-Components Attention for Scalable Compositional 3D Generation](../../NeurIPS2026/3d_generation/moca_mixture-of-components_attention_for_scalable_compositional_3d_generation.md)
- [\[ICLR 2027\] Procedura: Agentic 3D Modeling with Procedural Control](procedura_agentic_3d_modeling_with_procedural_control.md)
- [\[ICLR 2027\] CADBench: A Multimodal Benchmark for AI-Assisted CAD Program Generation](cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation.md)
- [\[ICLR 2027\] GAE: Learning a Geometry-Native Latent Space for 3D-Consistent World Generation](gae_learning_a_geometry-native_latent_space_for_3d-consistent_world_generation.md)
- [\[AAAI 2027\] TraceCAD: Trace-Guided Repair for Agentic CAD Generation](../../AAAI2027/3d_generation/tracecad_trace-guided_repair_for_agentic_cad_generation.md)

</div>

<!-- RELATED:END -->
